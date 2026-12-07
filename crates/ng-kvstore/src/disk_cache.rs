//! A cache of remote reads on disk, natively, off unless asked for
//! ([`set_disk_cache`], or the `NG_CACHE_DIR` environment variable): a
//! dataset seen before loads from disk. Neuroglancer keeps no such cache, so
//! data changed on the server since it was cached is served as cached;
//! "not found" answers are never kept, so data written since shows.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use crate::ByteRange;

struct DiskCache {
    dir: PathBuf,
    max_bytes: u64,
    /// Bytes in the directory, as counted when it was opened and since.
    used: u64,
    /// A thread is trimming: the rest carry on.
    trimming: bool,
}

/// Default size: 10 GB.
const DEFAULT_MAX_BYTES: u64 = 10_000_000_000;

fn state() -> &'static Mutex<Option<DiskCache>> {
    static STATE: std::sync::OnceLock<Mutex<Option<DiskCache>>> = std::sync::OnceLock::new();
    STATE.get_or_init(|| {
        let from_env = std::env::var_os("NG_CACHE_DIR").map(PathBuf::from);
        Mutex::new(from_env.and_then(|dir| open(dir, DEFAULT_MAX_BYTES)))
    })
}

fn open(dir: PathBuf, max_bytes: u64) -> Option<DiskCache> {
    if let Err(e) = std::fs::create_dir_all(&dir) {
        log::warn!("no disk cache at {}: {e}", dir.display());
        return None;
    }
    let used = std::fs::read_dir(&dir).map_or(0, |entries| entries.flatten().filter_map(|e| e.metadata().ok()).map(|m| m.len()).sum());
    Some(DiskCache { dir, max_bytes, used, trimming: false })
}

/// Keeps remote reads in `dir` (at most `max_bytes`, the least recently
/// used going first), and serves them from there; `None`: no cache.
pub fn set_disk_cache(dir: Option<PathBuf>, max_bytes: Option<u64>) {
    *state().lock().unwrap() = dir.and_then(|d| open(d, max_bytes.unwrap_or(DEFAULT_MAX_BYTES)));
}

/// The cached bytes of a read, if cached. A hit counts as a use, so what is
/// still read stays when the cache trims.
pub(crate) fn get(name: &str, range: ByteRange) -> Option<Vec<u8>> {
    let path = state().lock().unwrap().as_ref()?.dir.join(crate::cache_key(name, range));
    let bytes = std::fs::read(&path).ok()?;
    if let Ok(file) = std::fs::File::options().write(true).open(&path) {
        let _ = file.set_modified(std::time::SystemTime::now());
    }
    Some(bytes)
}

/// Keeps a read's bytes. The files are written with the lock released: every
/// I/O thread comes through here, and a write must not hold up the rest.
pub(crate) fn put(name: &str, range: ByteRange, bytes: &[u8]) {
    static TEMP: AtomicU64 = AtomicU64::new(0);
    let Some(path) = state().lock().unwrap().as_ref().map(|c| c.dir.join(crate::cache_key(name, range))) else { return };
    // Written whole, then renamed into place: a reader never sees half.
    let temp = path.with_extension(format!("tmp{}-{}", std::process::id(), TEMP.fetch_add(1, Ordering::Relaxed)));
    let replaced = std::fs::metadata(&path).map_or(0, |m| m.len());
    if std::fs::write(&temp, bytes).and_then(|()| std::fs::rename(&temp, &path)).is_err() {
        let _ = std::fs::remove_file(&temp);
        return;
    }
    let (dir, max_bytes) = {
        let mut guard = state().lock().unwrap();
        let Some(cache) = guard.as_mut() else { return };
        cache.used = (cache.used + bytes.len() as u64).saturating_sub(replaced);
        if cache.used <= cache.max_bytes || cache.trimming {
            return;
        }
        cache.trimming = true;
        (cache.dir.clone(), cache.max_bytes)
    };
    let used = trim(&dir, max_bytes);
    if let Some(cache) = state().lock().unwrap().as_mut() {
        cache.trimming = false;
        if cache.dir == dir {
            cache.used = used;
        }
    }
}

/// Deletes the least recently used files until `dir` is at 90 % of
/// `max_bytes`; returns the bytes left.
fn trim(dir: &Path, max_bytes: u64) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else { return 0 };
    let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = entries
        .flatten()
        .filter_map(|e| {
            let m = e.metadata().ok()?;
            Some((m.modified().ok()?, m.len(), e.path()))
        })
        .collect();
    files.sort();
    let mut used: u64 = files.iter().map(|f| f.1).sum();
    let target = max_bytes / 10 * 9;
    for (_, len, path) in files {
        if used <= target {
            break;
        }
        if std::fs::remove_file(&path).is_ok() {
            used -= len;
        }
    }
    used
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_come_back_from_disk_and_the_oldest_go_when_full() {
        let dir = std::env::temp_dir().join(format!("ng-disk-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        set_disk_cache(Some(dir.clone()), Some(100));
        let range = ByteRange::Range { offset: 8, length: 40 };
        assert_eq!(get("gs://b/x", range), None);
        put("gs://b/x", range, &[7; 40]);
        assert_eq!(get("gs://b/x", range), Some(vec![7; 40]));
        // Another range of the same object is another entry.
        assert_eq!(get("gs://b/x", ByteRange::Full), None);
        std::thread::sleep(std::time::Duration::from_millis(20));
        put("gs://b/y", range, &[1; 40]);
        std::thread::sleep(std::time::Duration::from_millis(20));
        // Over 100 bytes: the oldest (x) goes.
        put("gs://b/z", range, &[2; 40]);
        assert_eq!(get("gs://b/x", range), None);
        assert_eq!(get("gs://b/z", range), Some(vec![2; 40]));
        // Read since, y outlives z, written after it.
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert_eq!(get("gs://b/y", range), Some(vec![1; 40]));
        std::thread::sleep(std::time::Duration::from_millis(20));
        put("gs://b/w", range, &[3; 40]);
        assert_eq!(get("gs://b/z", range), None);
        assert_eq!(get("gs://b/y", range), Some(vec![1; 40]));
        // Written again, an entry is not counted twice.
        for _ in 0..5 {
            put("gs://b/w", range, &[3; 40]);
        }
        assert_eq!(get("gs://b/y", range), Some(vec![1; 40]));
        set_disk_cache(None, None);
        assert_eq!(get("gs://b/z", range), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
