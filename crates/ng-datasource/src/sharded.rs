//! The precomputed sharded format (`neuroglancer_uint64_sharded_v1`): a port
//! of `src/datasource/precomputed/sharded.ts`, with the chunk key of
//! `PrecomputedVolumeChunkSource.download` (`encodeZIndexCompressed3d`) and the
//! hash of `src/util/hash.ts`.
//!
//! A chunk's key is hashed (after `preshift_bits`) to a shard and a minishard.
//! The shard file starts with a fixed index of `2^minishard_bits` byte
//! ranges, one minishard index each; a minishard index lists (key, byte range)
//! for its chunks, delta-encoded.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{bail, ensure, Context, Result};
use ng_kvstore::{ByteRange, KvStoreLocation};

use crate::precomputed::{DataEncoding, ShardingHash, ShardingParameters};

pub use precomputed::sharding::{ceil_log2, encode_z_index_compressed_3d, murmurhash3_x86_128_hash64, volume_chunk_key};

/// A decoded minishard index: keys, then absolute start and end offsets.
struct MinishardIndex {
    keys: Vec<u64>,
    starts: Vec<u64>,
    ends: Vec<u64>,
    shard_path: String,
}

/// A value read, or one being read: those who asked meanwhile wait for it
/// (neuroglancer's minishard index is a chunk of its own, loaded once however
/// many chunks are in the minishard).
enum Cached<V> {
    /// With when it was last used.
    Ready(V, u64),
    Reading(Vec<futures::channel::oneshot::Sender<Result<V, String>>>),
}

/// Values by directory URL and a number, at most `max` read ones (the least
/// recently used go first).
struct Cache<V> {
    entries: HashMap<(String, u64), Cached<V>>,
    /// Counts uses, to order them.
    tick: u64,
    max: usize,
}

/// Indexes kept: a minishard index lists up to a few thousand chunks, so
/// this covers far more than any view needs at once.
const MAX_CACHED: usize = 8192;

/// Whole shard indexes kept, each at most `16 << WHOLE_INDEX_BITS` bytes.
const MAX_SHARD_INDEXES: usize = 1024;

/// A shard's index is read whole up to this many minishard bits (64 KB): one
/// request then serves each of its minishards, which otherwise read their
/// 16 bytes each, one round trip ahead of everything else.
const WHOLE_INDEX_BITS: u32 = 12;

impl<V> Cache<V> {
    fn new(max: usize) -> Self {
        Self { entries: HashMap::new(), tick: 0, max }
    }

    fn get(&self, key: &(String, u64)) -> Option<&Cached<V>> {
        self.entries.get(key)
    }

    fn remove(&mut self, key: &(String, u64)) -> Option<Cached<V>> {
        self.entries.remove(key)
    }

    fn insert_ready(&mut self, key: (String, u64), value: V) {
        self.tick += 1;
        self.entries.insert(key, Cached::Ready(value, self.tick));
        if self.entries.len() > self.max {
            // The oldest quarter of the read ones goes.
            let mut ready: Vec<(u64, (String, u64))> = self
                .entries
                .iter()
                .filter_map(|(k, c)| match c {
                    Cached::Ready(_, used) => Some((*used, k.clone())),
                    Cached::Reading(_) => None,
                })
                .collect();
            ready.sort_unstable_by_key(|(used, _)| *used);
            for (_, k) in ready.into_iter().take(self.max / 4) {
                self.entries.remove(&k);
            }
        }
    }
}

/// Reads each key once, however many ask at the same time, and keeps what
/// was read. Failures are not kept.
pub(crate) struct ReadOnce<V>(Mutex<Cache<V>>);

/// Ends a read: if it ends without a result (its future dropped), those
/// waiting are let go to read it themselves.
struct Reading<'a, V>(&'a ReadOnce<V>, (String, u64));

impl<V> Drop for Reading<'_, V> {
    fn drop(&mut self) {
        let mut cache = self.0 .0.lock().unwrap();
        if matches!(cache.get(&self.1), Some(Cached::Reading(_))) {
            cache.remove(&self.1);
        }
    }
}

impl<V: Clone> ReadOnce<V> {
    pub(crate) fn new(max: usize) -> Self {
        Self(Mutex::new(Cache::new(max)))
    }

    /// The value of `key`: kept, or being read by another, or from `read`.
    pub(crate) async fn get(&self, key: (String, u64), read: impl std::future::Future<Output = Result<V>>) -> Result<V> {
        loop {
            let waiting = {
                let mut cache = self.0.lock().unwrap();
                cache.tick += 1;
                let tick = cache.tick;
                match cache.entries.get_mut(&key) {
                    Some(Cached::Ready(hit, used)) => {
                        *used = tick;
                        return Ok(hit.clone());
                    }
                    Some(Cached::Reading(waiters)) => {
                        let (send, receive) = futures::channel::oneshot::channel();
                        waiters.push(send);
                        receive
                    }
                    None => {
                        cache.entries.insert(key.clone(), Cached::Reading(vec![]));
                        break;
                    }
                }
            };
            match waiting.await {
                Ok(result) => return result.map_err(anyhow::Error::msg),
                // The read was dropped: read it here.
                Err(_) => continue,
            }
        }
        let reading = Reading(self, key);
        let result = read.await;
        let mut cache = self.0.lock().unwrap();
        let waiters = match cache.remove(&reading.1) {
            Some(Cached::Reading(waiters)) => waiters,
            _ => vec![],
        };
        if let Ok(value) = &result {
            cache.insert_ready(reading.1.clone(), value.clone());
        }
        drop(cache);
        for w in waiters {
            let _ = w.send(result.as_ref().map(Clone::clone).map_err(|e| format!("{e:#}")));
        }
        result
    }
}

/// `None` where the minishard is empty or the shard absent.
fn minishard_indexes() -> &'static ReadOnce<Option<Arc<MinishardIndex>>> {
    static CACHE: OnceLock<ReadOnce<Option<Arc<MinishardIndex>>>> = OnceLock::new();
    CACHE.get_or_init(|| ReadOnce::new(MAX_CACHED))
}

/// `None` where the shard is absent.
fn shard_indexes() -> &'static ReadOnce<Option<Arc<Vec<u8>>>> {
    static CACHE: OnceLock<ReadOnce<Option<Arc<Vec<u8>>>>> = OnceLock::new();
    CACHE.get_or_init(|| ReadOnce::new(MAX_SHARD_INDEXES))
}

/// A read waiting to be merged with others of the same file.
struct Waiting {
    offset: u64,
    length: u64,
    reply: futures::channel::oneshot::Sender<std::result::Result<Option<Vec<u8>>, String>>,
}

type Batches = Mutex<HashMap<(String, String), Vec<Waiting>>>;

fn batches() -> &'static Batches {
    static BATCHES: OnceLock<Batches> = OnceLock::new();
    BATCHES.get_or_init(Default::default)
}

/// Ends a batch's wait: if its leader is dropped first (its chunk no longer
/// wanted), those waiting are let go to read for themselves.
struct Leading((String, String));

impl Drop for Leading {
    fn drop(&mut self) {
        batches().lock().unwrap().remove(&self.0);
    }
}

/// `length` bytes of `path` from `offset`, merged with the reads of that file
/// asked for at the same time: the chunks of a view are asked for together,
/// and are often stored side by side. The first to ask waits a moment and
/// reads for all of them.
pub async fn read_batched(location: &KvStoreLocation, path: &str, offset: u64, length: u64) -> Result<Option<Vec<u8>>> {
    let key = (location.url(), path.to_owned());
    let (reply, answer) = futures::channel::oneshot::channel();
    let leader = {
        let mut batches = batches().lock().unwrap();
        let batch = batches.entry(key.clone()).or_default();
        batch.push(Waiting { offset, length, reply });
        batch.len() == 1
    };
    if leader {
        let leading = Leading(key);
        ng_kvstore::tick().await;
        let batch = batches().lock().unwrap().remove(&leading.0).unwrap_or_default();
        let ranges: Vec<(u64, u64)> = batch.iter().map(|w| (w.offset, w.length)).collect();
        let mut batch: Vec<Option<Waiting>> = batch.into_iter().map(Some).collect();
        // A merged read at a time, each answered as it arrives: a chunk does
        // not wait on the slowest read of its file.
        let mut reads: futures::stream::FuturesUnordered<_> = ng_kvstore::merge_ranges(&ranges)
            .into_iter()
            .map(|(_, _, members)| {
                let read = location.read_many(path, members.iter().map(|&m| ranges[m]).collect());
                async move { (members, read.await) }
            })
            .collect();
        while let Some((members, results)) = futures::StreamExt::next(&mut reads).await {
            for (m, result) in members.into_iter().zip(results) {
                if let Some(waiting) = batch[m].take() {
                    let _ = waiting.reply.send(result.map_err(|e| format!("{e:#}")));
                }
            }
        }
    }
    match answer.await {
        Ok(result) => result.map_err(anyhow::Error::msg),
        // The leader was dropped: read it here.
        Err(_) => location.read(path, ByteRange::Range { offset, length }).await,
    }
}

/// A sharded file's gzip through the decode jobs ([`crate::decode::decode`]):
/// off the render thread where the host has given it workers.
async fn decode(data: Vec<u8>, encoding: DataEncoding) -> Result<Vec<u8>> {
    match encoding {
        DataEncoding::Raw => Ok(data),
        DataEncoding::Gzip => crate::decode::decode(crate::decode::DecodeJob::Gzip, data).await.context("gzip decoding failed"),
    }
}

/// `readFileHandle` with `strictByteRange`: a short read is an error.
async fn read_strict(location: &KvStoreLocation, path: &str, offset: u64, length: u64) -> Result<Option<Vec<u8>>> {
    let data = location.read(path, ByteRange::Range { offset, length }).await?;
    if let Some(d) = &data {
        ensure!(
            d.len() as u64 == length,
            "Received truncated response for {}{path}, expected {{\"offset\":{offset},\"length\":{length}}} but received length={}",
            location.url(),
            d.len()
        );
    }
    Ok(data)
}

async fn minishard_index(
    location: &KvStoreLocation,
    sharding: &ShardingParameters,
    shard_and_minishard: u64,
) -> Result<Option<Arc<MinishardIndex>>> {
    minishard_indexes().get((location.url(), shard_and_minishard), read_minishard_index(location, sharding, shard_and_minishard)).await
}

async fn read_minishard_index(
    location: &KvStoreLocation,
    sharding: &ShardingParameters,
    shard_and_minishard: u64,
) -> Result<Option<Arc<MinishardIndex>>> {
    let mask = |bits: u32| ((1u128 << bits) - 1) as u64;
    let minishard = shard_and_minishard & mask(sharding.minishard_bits);
    let shard = mask(sharding.shard_bits) & shard_and_minishard.checked_shr(sharding.minishard_bits).unwrap_or(0);
    let digits = sharding.shard_bits.div_ceil(4) as usize;
    let shard_path = format!("{shard:0digits$x}.shard");
    let shard_index_size = 16u64 << sharding.minishard_bits;

    let index = async {
        let entry = if sharding.minishard_bits <= WHOLE_INDEX_BITS {
            let whole = async { Ok(read_strict(location, &shard_path, 0, shard_index_size).await?.map(Arc::new)) };
            let index = shard_indexes().get((location.url(), shard), whole).await?;
            index.map(|i| i[(minishard << 4) as usize..][..16].to_vec())
        } else {
            read_strict(location, &shard_path, minishard << 4, 16).await?
        };
        let Some(entry) = entry else {
            return Ok(None);
        };
        let start = u64::from_le_bytes(entry[..8].try_into().unwrap());
        let end = u64::from_le_bytes(entry[8..].try_into().unwrap());
        if start == end {
            return Ok(None);
        }
        // Offsets are relative to the end of the shard index.
        let (start, end) = (start + shard_index_size, end + shard_index_size);
        ensure!(end >= start, "invalid minishard index range {start}..{end}");
        let raw = location
            .read(&shard_path, ByteRange::Range { offset: start, length: end - start })
            .await?
            .with_context(|| format!("{}{shard_path} not found", location.url()))?;
        let raw = decode(raw, sharding.minishard_index_encoding).await?;
        if raw.len() % 24 != 0 {
            bail!("Invalid minishard index length: {}", raw.len());
        }
        // deltas wrapping at 64 bits, as BigUint64Array arithmetic does
        let entries = precomputed::sharding::parse_minishard_index(&raw, shard_index_size)?;
        let keys = entries.iter().map(|e| e.0).collect();
        let starts = entries.iter().map(|e| e.1).collect();
        let ends = entries.iter().map(|e| e.2).collect();
        Ok::<_, anyhow::Error>(Some(Arc::new(MinishardIndex { keys, starts, ends, shard_path })))
    }
    .await?;
    Ok(index)
}

/// `ShardedKvStore.read`: the (decoded) value stored under `key`, or `None`
/// if it was never written.
pub async fn read(location: &KvStoreLocation, sharding: &ShardingParameters, key: u128) -> Result<Option<Vec<u8>>> {
    Ok(read_with_shard_info(location, sharding, key).await?.map(|(data, _)| data))
}

/// Where a value lies (`ShardInfo`): its shard file and byte offset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardInfo {
    pub shard_path: String,
    pub offset: u64,
}

/// `ShardedKvStore.readWithShardInfo`: [`read`], and where the value lies.
pub async fn read_with_shard_info(location: &KvStoreLocation, sharding: &ShardingParameters, key: u128) -> Result<Option<(Vec<u8>, ShardInfo)>> {
    let shifted = key.checked_shr(sharding.preshift_bits).unwrap_or(0);
    let hash = match sharding.hash {
        ShardingHash::Identity => shifted,
        // `Number(input >> 32n)` through `Math.imul`: bits past 64 drop out.
        ShardingHash::MurmurHash3X86_128 => murmurhash3_x86_128_hash64(0, shifted as u64) as u128,
    };
    let bits = sharding.minishard_bits + sharding.shard_bits;
    let shard_and_minishard = (hash & ((1u128 << bits.min(127)) - 1)) as u64;
    let Some(index) = minishard_index(location, sharding, shard_and_minishard).await? else {
        return Ok(None);
    };
    let Some(i) = index.keys.iter().position(|&k| k as u128 == key) else {
        return Ok(None);
    };
    let (start, end) = (index.starts[i], index.ends[i]);
    ensure!(end >= start, "invalid chunk byte range {start}..{end}");
    let data = read_batched(location, &index.shard_path, start, end - start)
        .await?
        .with_context(|| format!("{}{} not found", location.url(), index.shard_path))?;
    let info = ShardInfo { shard_path: index.shard_path.clone(), offset: start };
    Ok(Some((decode(data, sharding.data_encoding).await?, info)))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use ng_kvstore::{KvStore, MemoryStore, ReadFuture};

    /// A memory store counting its reads, each pending once (as a fetch
    /// is), so reads begun together overlap.
    struct Counting(MemoryStore, Arc<AtomicUsize>);

    impl KvStore for Counting {
        fn read(&self, key: &str, range: ByteRange) -> ReadFuture {
            self.1.fetch_add(1, Ordering::Relaxed);
            let read = self.0.read(key, range);
            let mut yielded = false;
            let yield_once = futures::future::poll_fn(move |cx| {
                if yielded {
                    return std::task::Poll::Ready(());
                }
                yielded = true;
                cx.waker().wake_by_ref();
                std::task::Poll::Pending
            });
            Box::pin(async move {
                yield_once.await;
                read.await
            })
        }
        fn url(&self, key: &str) -> String {
            format!("counting://{key}")
        }
    }

    #[test]
    fn the_index_cache_drops_the_least_recently_used_when_full() {
        let mut cache = Cache::<Option<()>>::new(MAX_CACHED);
        let key = |i: u64| ("memory://v/".to_owned(), i);
        for i in 0..MAX_CACHED as u64 {
            cache.insert_ready(key(i), None);
        }
        // Index 0 used again: the oldest is now 1.
        cache.tick += 1;
        if let Some(Cached::Ready(_, used)) = cache.entries.get_mut(&key(0)) {
            *used = cache.tick;
        }
        cache.insert_ready(key(MAX_CACHED as u64), None);
        assert_eq!(cache.entries.len(), MAX_CACHED + 1 - MAX_CACHED / 4);
        assert!(cache.get(&key(0)).is_some() && cache.get(&key(MAX_CACHED as u64)).is_some());
        assert!(cache.get(&key(1)).is_none());
    }

    #[test]
    fn chunks_read_at_once_share_their_minishard_index() {
        // One shard, one minishard holding keys 1 and 2: the shard index
        // (16 bytes), the chunks, then the minishard index (raw, deltas).
        let (a, b) = (b"first".to_vec(), b"second".to_vec());
        let index: Vec<u64> = vec![1, 1, 0, 0, a.len() as u64, b.len() as u64];
        let data_end = (a.len() + b.len()) as u64;
        let mut shard = vec![];
        shard.extend(data_end.to_le_bytes());
        shard.extend((data_end + 48).to_le_bytes());
        shard.extend(&a);
        shard.extend(&b);
        shard.extend(index.iter().flat_map(|w| w.to_le_bytes()));
        let memory = MemoryStore::new();
        memory.insert("v/0.shard", shard);
        let reads = Arc::new(AtomicUsize::new(0));
        let location = KvStoreLocation { store: Arc::new(Counting(memory, reads.clone())), path: "v/".into() };
        let sharding = ShardingParameters {
            hash: ShardingHash::Identity,
            preshift_bits: 0,
            minishard_bits: 0,
            shard_bits: 0,
            minishard_index_encoding: DataEncoding::Raw,
            data_encoding: DataEncoding::Raw,
        };
        let (x, y) = futures::executor::block_on(futures::future::join(read(&location, &sharding, 1), read(&location, &sharding, 2)));
        assert_eq!((x.unwrap().unwrap(), y.unwrap().unwrap()), (a, b));
        // The index entry and the minishard index once, then each chunk.
        assert_eq!(reads.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn the_minishards_of_a_shard_share_its_index() {
        // One shard, two minishards of one chunk each (keys 2 and 3).
        let (a, b) = (b"first".to_vec(), b"second".to_vec());
        let data_end = (a.len() + b.len()) as u64;
        let mut shard = vec![];
        for offset in [data_end, data_end + 24, data_end + 24, data_end + 48] {
            shard.extend(offset.to_le_bytes());
        }
        shard.extend(&a);
        shard.extend(&b);
        let minishards: [[u64; 3]; 2] = [[2, 0, a.len() as u64], [3, a.len() as u64, b.len() as u64]];
        shard.extend(minishards.iter().flatten().flat_map(|w| w.to_le_bytes()));
        let memory = MemoryStore::new();
        memory.insert("two/0.shard", shard);
        let reads = Arc::new(AtomicUsize::new(0));
        let location = KvStoreLocation { store: Arc::new(Counting(memory, reads.clone())), path: "two/".into() };
        let sharding = ShardingParameters {
            hash: ShardingHash::Identity,
            preshift_bits: 0,
            minishard_bits: 1,
            shard_bits: 0,
            minishard_index_encoding: DataEncoding::Raw,
            data_encoding: DataEncoding::Raw,
        };
        let (x, y) = futures::executor::block_on(futures::future::join(read(&location, &sharding, 2), read(&location, &sharding, 3)));
        assert_eq!((x.unwrap().unwrap(), y.unwrap().unwrap()), (a, b));
        // The shard index once, then each minishard index and chunk.
        assert_eq!(reads.load(Ordering::Relaxed), 5);
    }

    #[test]
    fn reads_asked_for_together_go_as_one_and_a_dropped_leader_strands_nobody() {
        use std::sync::atomic::AtomicBool;
        /// Counts `read_many` calls; never finishes the first when `hang`.
        struct Many(MemoryStore, Arc<AtomicUsize>, Arc<AtomicBool>);
        impl ng_kvstore::KvStore for Many {
            fn read(&self, key: &str, range: ByteRange) -> ng_kvstore::ReadFuture {
                self.0.read(key, range)
            }
            fn read_many(&self, key: &str, ranges: Vec<(u64, u64)>) -> ng_kvstore::ReadManyFuture {
                self.1.fetch_add(1, Ordering::SeqCst);
                let reads: Vec<_> = ranges.into_iter().map(|(offset, length)| self.0.read(key, ByteRange::Range { offset, length })).collect();
                let hang = self.2.clone();
                Box::pin(async move {
                    if hang.swap(false, Ordering::SeqCst) {
                        futures::future::pending::<()>().await;
                    }
                    futures::future::join_all(reads).await
                })
            }
            fn url(&self, key: &str) -> String {
                self.0.url(key)
            }
        }
        let memory = MemoryStore::new();
        memory.insert("batch/f", b"0123456789".to_vec());
        let (calls, hang) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicBool::new(false)));
        let location = KvStoreLocation { store: Arc::new(Many(memory, calls.clone(), hang.clone())), path: "batch/".into() };
        let (a, b, c) = futures::executor::block_on(async {
            futures::join!(read_batched(&location, "f", 0, 2), read_batched(&location, "f", 2, 2), read_batched(&location, "f", 7, 3))
        });
        assert_eq!((a.unwrap().unwrap(), b.unwrap().unwrap(), c.unwrap().unwrap()), (b"01".to_vec(), b"23".to_vec(), b"789".to_vec()));
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // A leader dropped, as a chunk no longer wanted is: before it reads,
        // and while it reads. Who was waiting on it reads for itself.
        futures::executor::block_on(async {
            let mut leader = Box::pin(read_batched(&location, "f", 0, 1));
            let mut follower = Box::pin(read_batched(&location, "f", 1, 1));
            assert!(futures::poll!(&mut leader).is_pending());
            assert!(futures::poll!(&mut follower).is_pending());
            drop(leader);
            assert_eq!(follower.await.unwrap().unwrap(), b"1");
            assert_eq!(calls.load(Ordering::SeqCst), 1, "it never reached its read");

            hang.store(true, Ordering::SeqCst);
            let mut leader = Box::pin(read_batched(&location, "f", 2, 1));
            let mut follower = Box::pin(read_batched(&location, "f", 3, 1));
            assert!(futures::poll!(&mut leader).is_pending());
            assert!(futures::poll!(&mut follower).is_pending());
            while calls.load(Ordering::SeqCst) < 2 {
                ng_kvstore::tick().await;
                assert!(futures::poll!(&mut leader).is_pending());
            }
            drop(leader);
            assert_eq!(follower.await.unwrap().unwrap(), b"3");
        });
    }

    #[test]
    fn a_slow_read_holds_up_only_its_own() {
        /// Reads past `SLOW` never finish.
        struct Stuck(MemoryStore);
        const SLOW: u64 = 1 << 20;
        impl ng_kvstore::KvStore for Stuck {
            fn read(&self, key: &str, range: ByteRange) -> ng_kvstore::ReadFuture {
                self.0.read(key, range)
            }
            fn read_many(&self, key: &str, ranges: Vec<(u64, u64)>) -> ng_kvstore::ReadManyFuture {
                let stuck = ranges.iter().any(|r| r.0 >= SLOW);
                let reads: Vec<_> = ranges.into_iter().map(|(offset, length)| self.0.read(key, ByteRange::Range { offset, length })).collect();
                Box::pin(async move {
                    if stuck {
                        futures::future::pending::<()>().await;
                    }
                    futures::future::join_all(reads).await
                })
            }
            fn url(&self, key: &str) -> String {
                self.0.url(key)
            }
        }
        let memory = MemoryStore::new();
        memory.insert("stuck/f", b"0123".to_vec());
        let location = KvStoreLocation { store: Arc::new(Stuck(memory)), path: "stuck/".into() };
        futures::executor::block_on(async {
            // The leader's own read is the stuck one; the other is far away.
            let mut leader = Box::pin(read_batched(&location, "f", SLOW, 1));
            let mut fast = Box::pin(read_batched(&location, "f", 1, 1));
            assert!(futures::poll!(&mut leader).is_pending());
            assert!(futures::poll!(&mut fast).is_pending());
            loop {
                ng_kvstore::tick().await;
                assert!(futures::poll!(&mut leader).is_pending());
                if let std::task::Poll::Ready(got) = futures::poll!(&mut fast) {
                    assert_eq!(got.unwrap().unwrap(), b"1");
                    break;
                }
            }
        });
    }

    #[test]
    fn a_failed_read_is_not_kept() {
        let once = ReadOnce::<u32>::new(4);
        let key = || ("memory://v/".to_owned(), 0);
        let get = |read: Result<u32>| futures::executor::block_on(once.get(key(), async { read }));
        assert!(get(Err(anyhow::anyhow!("blip"))).is_err());
        assert_eq!(get(Ok(7)).unwrap(), 7);
        assert_eq!(get(Err(anyhow::anyhow!("not asked"))).unwrap(), 7);
    }
}
