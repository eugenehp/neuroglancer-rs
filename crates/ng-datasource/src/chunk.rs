//! Reading one chunk of a volume source: fetch it, decode it, and lay it out
//! as neuroglancer holds chunk data — the spec's dimensions, first fastest
//! (x-fastest), little-endian, in the volume's data type.
//!
//! Ports `download` of `src/datasource/precomputed/backend.ts` and
//! `src/datasource/zarr/backend.ts`, and the decoders in
//! `src/sliceview/backend_chunk_decoders/`. Where neuroglancer keeps
//! compressed segmentation compressed on the GPU, this decodes it to plain
//! values.

use std::sync::Arc;

use crate::decode::DecodeJob;
use anyhow::{bail, ensure, Context, Result};
use zarr_codec::{IndexRange, ShardIndex};
use ng_kvstore::ByteRange;

use crate::model::{ChunkSourceParams, VolumeSource};
use crate::precomputed::Encoding;

/// One decoded chunk.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkData {
    /// Voxel origin of the chunk in its source.
    pub origin: Vec<f64>,
    /// Size along each spec dimension; edge chunks may be smaller than the
    /// spec's chunk size.
    pub size: Vec<u32>,
    /// `size` elements, first dimension fastest, little-endian.
    pub data: Vec<u8>,
    /// What neuroglancer holds for it (`gpuMemoryBytes`): the data, but a
    /// compressed segmentation chunk as it came (neuroglancer decodes it in
    /// its shader), and nothing for a chunk never written.
    pub memory_bytes: usize,
    /// Segmentation kept as compressed segmentation, as neuroglancer keeps it
    /// and its shader reads it: `data` is then empty. [`read`](Self::read)
    /// and [`voxels`](Self::voxels) give the values either way.
    pub compressed: Option<Arc<CompressedSegmentation>>,
    /// A brick of a volume held whole in memory (a NIfTI), read through in
    /// place: `data` is then empty, and the brick's bytes are cut out only
    /// when it is uploaded ([`voxels`](Self::voxels)) — kept as a copy, every
    /// brick on screen held the volume's voxels a second time (Ha1's
    /// direction map: 260 MB more).
    pub view: Option<Arc<VolumeView>>,
}

/// Where a chunk's voxels are in a volume held whole: the volume (first
/// dimension fastest), its full size, and the chunk's origin in it.
#[derive(Debug, Clone, PartialEq)]
pub struct VolumeView {
    pub volume: VolumeBytes,
    /// where its voxels start in it
    pub offset: usize,
    pub full: Vec<usize>,
    pub at: Vec<usize>,
    pub bytes_per_voxel: usize,
}

/// A volume held whole: in this module's memory, or (in a browser) in the
/// JS heap, where a decode worker left it — a 270 MB direction map then
/// never enters the module (whose memory only grows), and goes when the
/// volume does. Bricks are copied out of it as they are uploaded.
#[derive(Debug, Clone)]
pub enum VolumeBytes {
    Memory(Arc<Vec<u8>>),
    #[cfg(target_arch = "wasm32")]
    Js(JsBytes),
}

/// A JS byte array, compared by identity.
#[cfg(target_arch = "wasm32")]
#[derive(Debug, Clone)]
pub struct JsBytes(pub js_sys::Uint8Array);

#[cfg(target_arch = "wasm32")]
impl PartialEq for JsBytes {
    fn eq(&self, other: &Self) -> bool {
        js_sys::Object::is(&self.0, &other.0)
    }
}

impl PartialEq for VolumeBytes {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (VolumeBytes::Memory(a), VolumeBytes::Memory(b)) => Arc::ptr_eq(a, b),
            #[cfg(target_arch = "wasm32")]
            (VolumeBytes::Js(a), VolumeBytes::Js(b)) => a == b,
            #[cfg(target_arch = "wasm32")]
            _ => false,
        }
    }
}

impl VolumeBytes {
    pub fn len(&self) -> usize {
        match self {
            VolumeBytes::Memory(v) => v.len(),
            #[cfg(target_arch = "wasm32")]
            VolumeBytes::Js(j) => j.0.length() as usize,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Bytes `start..start + out.len()` into `out`.
    fn copy_into(&self, start: usize, out: &mut [u8]) {
        match self {
            VolumeBytes::Memory(v) => out.copy_from_slice(&v[start..start + out.len()]),
            #[cfg(target_arch = "wasm32")]
            VolumeBytes::Js(j) => j.0.subarray(start as u32, (start + out.len()) as u32).copy_to(out),
        }
    }
}

/// A chunk's compressed segmentation (`compressed_segmentation` encoding):
/// the words, and what they decode to.
#[derive(Debug, Clone, PartialEq)]
pub struct CompressedSegmentation {
    pub words: Vec<u32>,
    /// x, y, z, channels.
    pub size: [u32; 4],
    pub block: [u32; 3],
    pub uint64: bool,
}

impl CompressedSegmentation {
    /// Words checked to decode within themselves: every block header, its
    /// value table and its encoded values in range.
    pub fn new(words: Vec<u32>, size: [u32; 4], block: [u32; 3], uint64: bool) -> Result<Self> {
        let cs = CompressedSegmentation { words, size, block, uint64 };
        cs.check()?;
        Ok(cs)
    }

    fn check(&self) -> Result<()> {
        let [sx, sy, sz, channels] = self.size.map(|v| v as usize);
        let [bx, by, bz] = self.block.map(|v| v as usize);
        ensure!(bx > 0 && by > 0 && bz > 0, "zero compressed segmentation block size");
        let n = self.words.len();
        ensure!(n >= channels, "compressed segmentation shorter than its channel offsets");
        let blocks = sx.div_ceil(bx) * sy.div_ceil(by) * sz.div_ceil(bz);
        let per = if self.uint64 { 2 } else { 1 };
        for c in 0..channels {
            let base = self.words[c] as usize;
            ensure!(base + 2 * blocks <= n, "compressed segmentation block headers past the end of the data");
            for b in 0..blocks {
                let (h0, h1) = (self.words[base + 2 * b], self.words[base + 2 * b + 1]);
                let bits = h0 >> 24;
                ensure!(matches!(bits, 0 | 1 | 2 | 4 | 8 | 16 | 32), "invalid encoded bits {bits}");
                ensure!(base + (h0 & 0xff_ffff) as usize + per <= n, "compressed segmentation value table past the end of the data");
                let encoded = (bits as usize * bx * by * bz).div_ceil(32);
                ensure!(((base + h1 as usize) & 0xff_ffff) + encoded <= n, "compressed segmentation values past the end of the data");
            }
        }
        Ok(())
    }

    /// The value at `x, y, z` of `channel` (`None` outside the chunk, or
    /// where an encoded index points past the data).
    pub fn value(&self, [x, y, z]: [usize; 3], channel: usize) -> Option<u64> {
        let [sx, sy, sz, channels] = self.size.map(|v| v as usize);
        let [bx, by, bz] = self.block.map(|v| v as usize);
        if x >= sx || y >= sy || z >= sz || channel >= channels {
            return None;
        }
        let w = |i: usize| self.words.get(i).copied();
        let base = w(channel)? as usize;
        let block = x / bx + sx.div_ceil(bx) * (y / by + sy.div_ceil(by) * (z / bz));
        let (h0, h1) = (w(base + 2 * block)?, w(base + 2 * block + 1)?);
        let bits = h0 >> 24;
        let mut index = 0usize;
        if bits > 0 {
            let bit = (x % bx + bx * (y % by + by * (z % bz))) * bits as usize;
            let word = w(((base + h1 as usize) & 0xff_ffff) + bit / 32)?;
            let mask = if bits == 32 { u32::MAX } else { (1u32 << bits) - 1 };
            index = ((word >> (bit % 32)) & mask) as usize;
        }
        let v = base + (h0 & 0xff_ffff) as usize + if self.uint64 { 2 * index } else { index };
        Some(w(v)? as u64 | if self.uint64 { (w(v + 1)? as u64) << 32 } else { 0 })
    }

    /// Bytes held.
    pub fn bytes(&self) -> usize {
        self.words.len() * 4
    }
}

impl ChunkData {
    /// The `index`th voxel (first dimension fastest) as `t`.
    pub fn read(&self, t: ng_core::DataType, index: usize) -> ng_core::data_type::Scalar {
        if let Some(v) = &self.view {
            // the chunk's index → the volume's: digit by digit, first fastest
            let (mut rest, mut at, mut stride) = (index, 0usize, 1usize);
            for d in 0..v.full.len() {
                let n = self.size.get(d).map_or(1, |&s| s as usize);
                at += (v.at[d] + rest % n) * stride;
                rest /= n;
                stride *= v.full[d];
            }
            let mut one = [0u8; 8];
            let n = v.bytes_per_voxel.min(8);
            v.volume.copy_into(v.offset + at * v.bytes_per_voxel, &mut one[..n]);
            return t.read(&one[..n], 0);
        }
        let Some(cs) = &self.compressed else { return t.read(&self.data, index) };
        let [sx, sy, sz, _] = cs.size.map(|v| v as usize);
        let n = sx * sy * sz;
        let rest = index % n;
        let value = cs.value([rest % sx, rest / sx % sy, rest / (sx * sy)], index / n).unwrap_or(0);
        t.read(&value.to_le_bytes(), 0)
    }

    /// Every voxel, first dimension fastest: decoded where it is compressed.
    pub fn voxels(&self) -> std::borrow::Cow<'_, [u8]> {
        if let Some(v) = &self.view {
            let size: Vec<usize> = self.size.iter().map(|&s| s as usize).collect();
            return std::borrow::Cow::Owned(brick_of(&v.volume, v.offset, &v.full, &v.at, &size, v.bytes_per_voxel));
        }
        match &self.compressed {
            None => std::borrow::Cow::Borrowed(&self.data),
            Some(cs) => {
                let bytes: Vec<u8> = cs.words.iter().flat_map(|w| w.to_le_bytes()).collect();
                std::borrow::Cow::Owned(decode_compressed_segmentation(&bytes, cs.size, cs.block, cs.uint64).unwrap_or_default())
            }
        }
    }

    /// Bytes held: the data, or the compressed words (a view holds none of
    /// its own: the volume is the source's).
    pub fn held_bytes(&self) -> usize {
        self.data.len() + self.compressed.as_ref().map_or(0, |c| c.bytes())
    }

    /// Its voxels as bytes of its own (`data`), where they were a view.
    pub fn materialize(&mut self) {
        if self.view.is_some() {
            self.data = self.voxels().into_owned();
            self.view = None;
        }
    }
}

/// Reads the chunk at grid position `grid` of `source`. A chunk that was
/// never written comes back filled with the source's fill value (zero for
/// precomputed), as neuroglancer renders it.
pub async fn read_chunk(source: &VolumeSource, grid: &[u64]) -> Result<ChunkData> {
    match &source.params {
        ChunkSourceParams::Precomputed(p) => read_precomputed(source, p, grid).await,
        ChunkSourceParams::Zarr(p) => read_zarr(source, p, grid).await,
        ChunkSourceParams::N5(p) => read_n5(source, p, grid).await,
        ChunkSourceParams::DeepZoom(p) => crate::deepzoom::read_tile(source, p, grid).await,
        ChunkSourceParams::Nifti { data, offset, .. } => {
            let data = data.as_ref().context("NIfTI source without its data")?;
            let (origin, size) = source.spec.chunk_bounds(grid);
            nifti_brick(data, *offset, &source.spec, origin, size)
        }
    }
}

/// The chunk `origin` + `size` of a whole NIfTI volume in memory (first
/// dimension fastest): a view onto it, nothing copied.
fn nifti_brick(data: &VolumeBytes, offset: usize, spec: &crate::model::VolumeChunkSpec, origin: Vec<f64>, size: Vec<u32>) -> Result<ChunkData> {
    let bpv = spec.data_type.bytes();
    let full: Vec<usize> = spec.upper_voxel_bound.iter().map(|&u| u as usize).collect();
    let numel: usize = full.iter().product();
    ensure!(data.len() >= offset + numel * bpv, "NIfTI: {} bytes for {numel} voxels from byte {offset}", data.len());
    let at: Vec<usize> = origin.iter().zip(&spec.base_voxel_offset).map(|(&o, &b)| (o - b as f64) as usize).collect();
    ensure!(
        at.iter().zip(&size).zip(&full).all(|((&a, &s), &f)| a + s as usize <= f),
        "NIfTI: chunk at {at:?} of {size:?} is past the volume's {full:?}"
    );
    let memory_bytes = size.iter().map(|&s| s as usize).product::<usize>() * bpv;
    let view = VolumeView { volume: data.clone(), offset, full, at, bytes_per_voxel: bpv };
    Ok(ChunkData { origin, size, data: vec![], memory_bytes, compressed: None, view: Some(Arc::new(view)) })
}

/// The voxels of the box `at` + `size` out of a whole volume of `full`
/// (first dimension fastest, as both are; its voxels from byte `offset`).
/// Taken a plane of rows at a time — whole rows of the volume for the box's
/// rows, its columns picked out here — so a volume in the JS heap is read
/// in a few hundred copies a brick, not one per row.
fn brick_of(data: &VolumeBytes, offset: usize, full: &[usize], at: &[usize], size: &[usize], bpv: usize) -> Vec<u8> {
    let numel: usize = full.iter().product();
    let mut out = vec![0u8; size.iter().product::<usize>() * bpv];
    if at.iter().all(|&a| a == 0) && size == full {
        data.copy_into(offset, &mut out[..numel * bpv]);
        return out;
    }
    let (fx, fy) = (full[0], full.get(1).copied().unwrap_or(1));
    let (sx, sy) = (size[0], size.get(1).copied().unwrap_or(1));
    let (ax, ay) = (at[0], at.get(1).copied().unwrap_or(0));
    let row = sx * bpv;
    // the rest of the dimensions (z, channels…), counted like digits
    let rest_size: Vec<usize> = size.iter().skip(2).copied().collect();
    let planes: usize = rest_size.iter().product::<usize>().max(1);
    let mut idx = vec![0usize; rest_size.len()];
    let mut plane = vec![0u8; sy * fx * bpv];
    let mut o = 0;
    for _ in 0..planes {
        // the plane's first voxel in the volume: (0, ay, at[2] + idx…)
        let mut start = ay * fx;
        let mut stride = fx * fy;
        for (d, &i) in idx.iter().enumerate() {
            start += (at[d + 2] + i) * stride;
            stride *= full[d + 2];
        }
        data.copy_into(offset + start * bpv, &mut plane);
        for y in 0..sy {
            let from = (y * fx + ax) * bpv;
            out[o..o + row].copy_from_slice(&plane[from..from + row]);
            o += row;
        }
        for d in 0..idx.len() {
            idx[d] += 1;
            if idx[d] < rest_size[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    out
}

async fn read_precomputed(source: &VolumeSource, p: &crate::precomputed::ChunkParams, grid: &[u64]) -> Result<ChunkData> {
    let spec = &source.spec;
    let (origin, size) = spec.chunk_bounds(grid);
    let bytes_per = spec.data_type.bytes();
    let numel: usize = size.iter().map(|&s| s as usize).product();
    let bytes = match &p.sharding {
        None => {
            let key = crate::precomputed::ChunkParams::chunk_key(&origin, &size);
            p.location.read(&key, ByteRange::Full).await?
        }
        Some(sharding) => {
            // `gridShape`: chunks along x, y, z.
            let shape = spec.grid_shape();
            let key = crate::sharded::volume_chunk_key([shape[0], shape[1], shape[2]], [grid[0], grid[1], grid[2]]);
            crate::sharded::read(&p.location, sharding, key).await?
        }
    };
    // Compressed segmentation stays so: the shader decodes it, as
    // neuroglancer's does, at a fraction of the decoded size. One never
    // written is all zero, encoded the same way.
    if cfg!(feature = "compressed-segmentation") && p.encoding == Encoding::CompressedSegmentation {
        let block = spec.compressed_segmentation_block_size.context("compressed segmentation without a block size")?;
        let channels = size.get(3).copied().unwrap_or(1);
        let shape = [size[0], size[1], size[2], channels];
        let uint64 = spec.data_type == ng_core::DataType::Uint64;
        let (words, memory_bytes) = match bytes {
            Some(bytes) => {
                ensure!(bytes.len().is_multiple_of(4), "compressed segmentation data is not a whole number of uint32s");
                (le_words(&bytes), bytes.len())
            }
            None => {
                let zeros = vec![0u8; numel * bytes_per];
                (encode_compressed_segmentation(&zeros, shape.map(|v| v as usize), block.map(|v| v as usize), uint64), 0)
            }
        };
        let cs = CompressedSegmentation::new(words, shape, block, uint64)?;
        return Ok(ChunkData { origin, size, view: None, data: vec![], memory_bytes, compressed: Some(Arc::new(cs)) });
    }
    let Some(bytes) = bytes else {
        return Ok(ChunkData {
            origin,
            size,
            data: vec![0; numel * bytes_per],
            memory_bytes: 0,
            compressed: None,
            view: None,
        });
    };
    let encoded = bytes.len();
    let data = match p.encoding {
        Encoding::Raw => {
            ensure!(
                bytes.len() == numel * bytes_per,
                "Raw-format chunk is {} bytes, but {numel} * {bytes_per} = {} bytes are expected.",
                bytes.len(),
                numel * bytes_per
            );
            bytes
        }
        // Without the `compressed-segmentation` feature: decoded here.
        Encoding::CompressedSegmentation => {
            let block = spec.compressed_segmentation_block_size.context("compressed segmentation without a block size")?;
            let channels = size.get(3).copied().unwrap_or(1);
            let job = DecodeJob::CompressedSegmentation {
                size: [size[0], size[1], size[2], channels],
                block,
                uint64: spec.data_type == ng_core::DataType::Uint64,
            };
            crate::decode::decode(job, bytes).await?
        }
        Encoding::Jpeg => {
            let area = size[..3].iter().map(|&s| s as usize).product();
            crate::decode::decode(DecodeJob::Jpeg { area, channels: size.get(3).copied().unwrap_or(1) as usize }, bytes).await?
        }
        Encoding::Png => {
            let area = size[..3].iter().map(|&s| s as usize).product();
            let job = DecodeJob::Png { area, channels: size.get(3).copied().unwrap_or(1) as usize, bytes_per_sample: bytes_per };
            let png = crate::decode::decode(job, bytes).await?;
            ensure!(
                png.len() == numel * bytes_per,
                "Raw-format chunk is {} bytes, but {numel} * {bytes_per} = {} bytes are expected.",
                png.len(),
                numel * bytes_per
            );
            png
        }
        other => bail!("precomputed {other:?} chunks are not supported yet"),
    };
    // What neuroglancer holds: a compressed chunk as it came.
    let memory_bytes = if p.encoding == Encoding::CompressedSegmentation { encoded } else { data.len() };
    Ok(ChunkData { origin, size, view: None, data, memory_bytes, compressed: None })
}

/// `n5` `download`: the chunk at `<g0>/<g1>/…`; one never written is zeros.
/// Its header gives its shape; any part beyond the volume is cut off.
async fn read_n5(source: &VolumeSource, p: &crate::n5::ChunkParams, grid: &[u64]) -> Result<ChunkData> {
    let spec = &source.spec;
    let (origin, size) = spec.chunk_bounds(grid);
    let element = spec.data_type.bytes();
    let numel: usize = size.iter().map(|&s| s as usize).product();
    let key = grid.iter().map(u64::to_string).collect::<Vec<_>>().join("/");
    let Some(bytes) = p.location.read(&key, ByteRange::Full).await? else {
        return Ok(ChunkData { origin, size, view: None, data: vec![0; numel * element], memory_bytes: 0, compressed: None });
    };
    let job = DecodeJob::N5 { encoding: p.encoding, element, rank: spec.rank };
    let mut shape = crate::decode::decode(job, bytes).await.with_context(|| format!("decoding {}", p.location.child(&key).url()))?;
    let data = shape.split_off(spec.rank * 4);
    let shape: Vec<u32> = shape.as_chunks::<4>().0.iter().map(|s| u32::from_le_bytes(*s)).collect();
    if shape == size {
        let memory_bytes = data.len();
        return Ok(ChunkData { origin, size, view: None, data, memory_bytes, compressed: None });
    }
    // Copy the overlap, row by row along the first dimension.
    let mut out = vec![0u8; numel * element];
    let rank = size.len();
    let rows: usize = size[1..].iter().map(|&s| s as usize).product();
    let width = size[0].min(shape[0]) as usize * element;
    for row in 0..rows {
        let (mut src, mut dst, mut rest) = (0usize, 0usize, row);
        let (mut src_stride, mut dst_stride) = (shape[0] as usize, size[0] as usize);
        let mut inside = true;
        for d in 1..rank {
            let i = rest % size[d] as usize;
            rest /= size[d] as usize;
            inside &= i < shape[d] as usize;
            src += i * src_stride;
            dst += i * dst_stride;
            src_stride *= shape[d] as usize;
            dst_stride *= size[d] as usize;
        }
        if inside {
            out[dst * element..dst * element + width].copy_from_slice(&data[src * element..src * element + width]);
        }
    }
    let memory_bytes = out.len();
    Ok(ChunkData { origin, size, view: None, data: out, memory_bytes, compressed: None })
}

/// Shard indexes already read, per shard key; `None` for an absent shard.
type ShardIndexCache = crate::sharded::ReadOnce<Option<Arc<ShardIndex>>>;

/// Shard indexes kept: each lists a shard's sub-chunks.
const MAX_SHARD_INDEXES: usize = 4096;

fn shard_cache() -> &'static ShardIndexCache {
    static CACHE: std::sync::OnceLock<ShardIndexCache> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| ShardIndexCache::new(MAX_SHARD_INDEXES))
}

/// A chunk's or sub-chunk's bytes decoded: where the jobs run elsewhere, with
/// the metadata they need to parse the codecs there.
async fn decode_zarr(a: &crate::zarr::ZarrArray, bytes: Vec<u8>, sub_chunk: bool) -> Result<Vec<u8>> {
    if !crate::decode::offloaded() {
        return crate::decode::decode_zarr(&a.codec, &bytes, sub_chunk);
    }
    let s = &a.source;
    let mut data = Vec::with_capacity(s.meta.len() + s.attrs.len() + bytes.len());
    data.extend_from_slice(&s.meta);
    data.extend_from_slice(&s.attrs);
    data.extend_from_slice(&bytes);
    crate::decode::decode(DecodeJob::Zarr { v3: s.v3, meta: s.meta.len(), attrs: s.attrs.len(), sub_chunk }, data).await
}

async fn read_zarr(source: &VolumeSource, p: &crate::zarr::ChunkParams, grid: &[u64]) -> Result<ChunkData> {
    let spec = &source.spec;
    let a = &p.array;
    let m = &a.codec;
    let rank = a.rank();
    let p2l = &a.physical_to_logical;
    // Spec dimension i is physical dimension rank-1-i.
    let mut logical_grid = vec![0u64; rank];
    for (i, &g) in grid.iter().enumerate() {
        logical_grid[p2l[rank - 1 - i]] = g;
    }
    // The stored chunk (a shard, when sharded) and, within it, the sub-chunk.
    let key_coords: Vec<u64> = (0..rank)
        .map(|d| logical_grid[d] * a.read_chunk_shape[d] as u64 / m.chunk_shape[d] as u64)
        .collect();
    let key = m.chunk_key(&key_coords);
    let origin: Vec<f64> = (0..rank).map(|i| grid[i] as f64 * spec.chunk_data_size[i] as f64).collect();
    let size = spec.chunk_data_size.clone();
    let logical = match m.sharding() {
        None => match p.location.read(&key, ByteRange::Full).await? {
            Some(bytes) => Some(decode_zarr(a, bytes, false).await.with_context(|| format!("decoding {}", p.location.child(&key).url()))?),
            None => None,
        },
        Some(spec) => {
            let sub: Vec<usize> = (0..rank)
                .map(|d| (logical_grid[d] % spec.sub_chunk_grid_shape[d] as u64) as usize)
                .collect();
            let cache_key = p.location.child(&key).url();
            // Chunks of one shard are asked for together: one reads its index.
            let read_index = async {
                let range = match spec.index_range()? {
                    IndexRange::Prefix(n) => ByteRange::Range { offset: 0, length: n },
                    IndexRange::Suffix(n) => ByteRange::Suffix(n),
                };
                Ok(match p.location.read(&key, range).await? {
                    Some(bytes) => Some(Arc::new(spec.decode_index(&bytes, m.verify_checksums)?)),
                    None => None,
                })
            };
            let index = shard_cache().get((cache_key, 0), read_index).await?;
            match index.as_ref().and_then(|i| i.locate(&sub)) {
                None => None,
                Some(r) => match crate::sharded::read_batched(&p.location, &key, r.start, r.end - r.start).await? {
                    Some(bytes) => Some(decode_zarr(a, bytes, true).await?),
                    None => None,
                },
            }
        }
    };
    let elem = m.fill_value.len();
    let data = match logical {
        // Logical C order → physical C order, which is the spec's x-fastest
        // layout.
        Some(logical) => to_physical(&logical, &a.read_chunk_shape, p2l, elem),
        None => m.fill_value.repeat(a.read_chunk_shape.iter().product()),
    };
    let memory_bytes = data.len();
    Ok(ChunkData { origin, size, view: None, data, memory_bytes, compressed: None })
}

/// Reorders a logical C-order array of `shape` into physical C order, where
/// physical dimension `k` is logical dimension `p2l[k]`.
fn to_physical(logical: &[u8], shape: &[usize], p2l: &[usize], elem: usize) -> Vec<u8> {
    let rank = shape.len();
    if p2l.iter().enumerate().all(|(k, &l)| k == l) {
        return logical.to_vec();
    }
    let mut lstride = vec![1usize; rank];
    for d in (0..rank.saturating_sub(1)).rev() {
        lstride[d] = lstride[d + 1] * shape[d + 1];
    }
    let pshape: Vec<usize> = p2l.iter().map(|&l| shape[l]).collect();
    let numel: usize = shape.iter().product();
    let mut out = vec![0u8; logical.len()];
    let mut idx = vec![0usize; rank];
    for k in 0..numel {
        let src: usize = (0..rank).map(|pk| idx[pk] * lstride[p2l[pk]]).sum();
        out[k * elem..(k + 1) * elem].copy_from_slice(&logical[src * elem..(src + 1) * elem]);
        for d in (0..rank).rev() {
            idx[d] += 1;
            if idx[d] < pshape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    out
}

/// Decodes a JPEG chunk as `decodeJpegChunk` does: the image is the chunk's
/// x·y·z voxels in any width × height of that area, with one component per
/// channel; a colour image comes back planar (channel slowest).
pub fn decode_jpeg(data: &[u8], area: usize, channels: usize) -> Result<Vec<u8>> {
    let image = crate::jpeg::decode(data).context("JPEG decoding failed")?;
    let (width, height, components) = (image.width, image.height, image.num_components);
    ensure!(
        width * height == area,
        "JPEG data does not have the expected dimensions: width={width}, height={height}, \
         expected width=undefined, expected height=undefined, expected area={area}"
    );
    ensure!(
        components == channels,
        "JPEG data does not have the expected number of components: components={components}, expected={channels}"
    );
    let pixels = image.data;
    match components {
        1 => Ok(pixels),
        3 => Ok(transpose_2d(&pixels, area, 3)),
        _ => bail!("JPEG data has an unsupported number of components: components={components}"),
    }
}

/// Decodes a PNG chunk as `decodePngChunk` does (spng's `SPNG_FMT_PNG`:
/// samples as stored, host-endian, so little-endian here): 8- or 16-bit
/// grey, grey + alpha, RGB or RGBA, with one sample per channel and as many
/// bytes per sample as the data type has.
///
/// A multi-channel image is made planar with `transposeArray2d` over its
/// bytes, as neuroglancer does; for 16-bit samples that moves bytes rather
/// than samples and only covers the first half of the image. Reproduced, not
/// fixed.
pub fn decode_png(data: &[u8], area: usize, channels: usize, bytes_per_sample: usize) -> Result<Vec<u8>> {
    let mut decoder = png::Decoder::new(data);
    decoder.set_transformations(png::Transformations::IDENTITY);
    let mut reader = decoder.read_info().context("png: invalid header")?;
    let info = reader.info();
    let (sx, sy) = (info.width as usize, info.height as usize);
    let depth = info.bit_depth as usize;
    let (sample_bytes, components) = match info.color_type {
        png::ColorType::Grayscale => (if depth <= 8 { 1 } else { 2 }, 1),
        png::ColorType::Rgb => (depth / 8, 3),
        png::ColorType::Indexed => (1, 3),
        png::ColorType::GrayscaleAlpha => (depth / 8, 2),
        png::ColorType::Rgba => (depth / 8, 4),
    };
    ensure!(
        sx * sy == area && components == channels && sample_bytes == bytes_per_sample,
        "png: Image decode parameters did not match expected chunk parameters.  \
         Expected: width: undefined height: undefined area: {area} channels: {channels} \
         bytes per pixel: {bytes_per_sample}.  Decoded:  width: {sx} height: {sy} \
         channels: {components} bytes per pixel: {sample_bytes}.  Convert to Grayscale? false"
    );
    // spng's decoded size for indexed and sub-byte images is not
    // width·height·channels·bytes, so neuroglancer rejects them.
    ensure!(
        info.color_type != png::ColorType::Indexed && depth >= 8,
        "png: Failed to decode png image. decoder code: 8"
    );
    let mut image = vec![0; reader.output_buffer_size()];
    let frame = reader.next_frame(&mut image).context("png: Failed to decode png image. decoder code: 9")?;
    image.truncate(frame.buffer_size());
    ensure!(image.len() == sx * sy * components * sample_bytes, "png: unexpected decoded size");
    if sample_bytes == 2 {
        for pair in image.as_chunks_mut::<2>().0.iter_mut() {
            pair.swap(0, 1);
        }
    }
    Ok(if components == 1 { image } else { transpose_2d(&image, sx * sy, components) })
}

/// `transposeArray2d` on bytes: `major × minor` row-major to `minor × major`.
/// Like neuroglancer's, it reads only the first `major · minor` elements and
/// leaves the rest of the result zero.
pub(crate) fn transpose_2d(array: &[u8], major: usize, minor: usize) -> Vec<u8> {
    let mut out = vec![0; array.len()];
    for index in 0..major {
        for j in 0..minor {
            out[j * major + index] = array[index * minor + j];
        }
    }
    out
}

/// Decodes multi-channel compressed segmentation to plain values: x
/// fastest, then y, z, channel (`precomputed::compressed_segmentation`).
pub fn decode_compressed_segmentation(data: &[u8], size: [u32; 4], block: [u32; 3], uint64: bool) -> Result<Vec<u8>> {
    Ok(precomputed::compressed_segmentation::decode(data, size, block, uint64)?)
}

/// Little-endian `u32`s, copied whole where the machine is little-endian.
pub fn le_words(bytes: &[u8]) -> Vec<u32> {
    let mut words = vec![0u32; bytes.len() / 4];
    let n = words.len() * 4;
    bytemuck::cast_slice_mut::<u32, u8>(&mut words).copy_from_slice(&bytes[..n]);
    if cfg!(target_endian = "big") {
        for w in &mut words {
            *w = u32::from_le(*w);
        }
    }
    words
}

/// The size of [`encode_compressed_segmentation`]'s encoding, in bytes.
pub fn compressed_segmentation_encoded_bytes(data: &[u8], size: [usize; 4], block: [usize; 3], uint64: bool) -> usize {
    encode_compressed_segmentation(data, size, block, uint64).len() * 4
}

/// `encodeChannels`: `data` of `size` (x, y, z, channels) little-endian
/// `uint32` or `uint64` values as compressed segmentation in `block`s, word
/// for word as neuroglancer encodes (`precomputed::compressed_segmentation`).
pub fn encode_compressed_segmentation(data: &[u8], size: [usize; 4], block: [usize; 3], uint64: bool) -> Vec<u32> {
    precomputed::compressed_segmentation::encode(data, size, block, uint64)
}
