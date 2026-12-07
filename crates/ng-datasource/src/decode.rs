//! Chunk decoding as a job that can run elsewhere. Natively a chunk loads on
//! a worker thread already, so its job runs in place; in a browser the page
//! has one thread, and the host can hand jobs to Web Workers
//! ([`set_offload`]), as neuroglancer decodes in its workers: images,
//! compressed segmentation, Zarr and N5 codecs, Draco meshes.

use anyhow::{bail, Context, Result};

/// How to decode one chunk's bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeJob {
    /// [`crate::chunk::decode_jpeg`].
    Jpeg { area: usize, channels: usize },
    /// [`crate::chunk::decode_png`].
    Png { area: usize, channels: usize, bytes_per_sample: usize },
    /// [`crate::chunk::encode_compressed_segmentation`], to little-endian
    /// words: raw segmentation transcoded as neuroglancer does, off the page.
    EncodeCompressedSegmentation { size: [u32; 4], block: [u32; 3], uint64: bool },
    /// [`crate::chunk::decode_compressed_segmentation`].
    CompressedSegmentation { size: [u32; 4], block: [u32; 3], uint64: bool },
    /// gzip (a sharded file's chunks and minishard indexes, a whole `.nii.gz`).
    Gzip,
    /// A Zarr chunk, or a sub-chunk of a shard. A codec chain has no wire
    /// form, so the data starts with the metadata it was parsed from: `meta`
    /// bytes of `.zarray` or `zarr.json`, then `attrs` of `.zattrs`.
    Zarr { v3: bool, meta: usize, attrs: usize, sub_chunk: bool },
    /// [`crate::multiscale_mesh::decode_fragment`], to
    /// [`Fragment::to_bytes`](crate::multiscale_mesh::Fragment::to_bytes).
    Draco { bits: u32, partition: bool },
    /// [`crate::n5::decode_chunk`]: its shape (`rank` little-endian `u32`s),
    /// then its data.
    N5 { encoding: crate::n5::Encoding, element: usize, rank: usize },
}

/// A Zarr chunk by its parsed metadata ([`DecodeJob::Zarr`]).
pub(crate) fn decode_zarr(m: &zarr_codec::ArrayMetadata, data: &[u8], sub_chunk: bool) -> Result<Vec<u8>> {
    match m.sharding().filter(|_| sub_chunk) {
        Some(spec) => Ok(spec.decode_sub_chunk(data, m.data_type, m.verify_checksums)?),
        None => Ok(m.decode_chunk(data)?),
    }
}

impl DecodeJob {
    /// Decodes `data`, here.
    pub fn run(&self, data: &[u8]) -> Result<Vec<u8>> {
        match *self {
            DecodeJob::Jpeg { area, channels } => crate::chunk::decode_jpeg(data, area, channels),
            DecodeJob::Png { area, channels, bytes_per_sample } => crate::chunk::decode_png(data, area, channels, bytes_per_sample),
            DecodeJob::CompressedSegmentation { size, block, uint64 } => crate::chunk::decode_compressed_segmentation(data, size, block, uint64),
            DecodeJob::EncodeCompressedSegmentation { size, block, uint64 } => {
                let element = if uint64 { 8 } else { 4 };
                let n: usize = size.iter().map(|&s| s as usize).product();
                anyhow::ensure!(data.len() == n * element, "{} bytes to encode, not the {} of {size:?}", data.len(), n * element);
                let words = crate::chunk::encode_compressed_segmentation(data, size.map(|s| s as usize), block.map(|b| b as usize), uint64);
                Ok(words.iter().flat_map(|w| w.to_le_bytes()).collect())
            }
            DecodeJob::Gzip => {
                use std::io::Read;
                let mut out = vec![];
                // several members too (a whole file gzipped in pieces)
                flate2::read::MultiGzDecoder::new(data).read_to_end(&mut out).map_err(|e| anyhow::anyhow!("gzip decoding failed: {e}"))?;
                Ok(out)
            }
            DecodeJob::Zarr { v3, meta, attrs, sub_chunk } => {
                use zarr_codec::ArrayMetadata;
                let (zarray, rest) = data.split_at_checked(meta).context("a Zarr job's metadata is cut short")?;
                let (zattrs, chunk) = rest.split_at_checked(attrs).context("a Zarr job's attributes are cut short")?;
                let m = if v3 { ArrayMetadata::from_v3(zarray)? } else { ArrayMetadata::from_v2(zarray, (attrs > 0).then_some(zattrs))? };
                decode_zarr(&m, chunk, sub_chunk)
            }
            DecodeJob::Draco { bits, partition } => Ok(crate::multiscale_mesh::decode_fragment(data, bits, partition)?.to_bytes()),
            DecodeJob::N5 { encoding, element, rank } => {
                let (shape, chunk) = crate::n5::decode_chunk(data, encoding, element, rank)?;
                let mut out = Vec::with_capacity(shape.len() * 4 + chunk.len());
                out.extend(shape.iter().flat_map(|s| s.to_le_bytes()));
                out.extend_from_slice(&chunk);
                Ok(out)
            }
        }
    }

    /// The job as words, to send to a worker ([`from_words`](Self::from_words)).
    pub fn to_words(&self) -> Vec<u32> {
        match *self {
            DecodeJob::Jpeg { area, channels } => vec![0, area as u32, channels as u32],
            DecodeJob::Png { area, channels, bytes_per_sample } => vec![1, area as u32, channels as u32, bytes_per_sample as u32],
            DecodeJob::CompressedSegmentation { size, block, uint64 } => {
                vec![2, size[0], size[1], size[2], size[3], block[0], block[1], block[2], uint64 as u32]
            }
            DecodeJob::Gzip => vec![3],
            DecodeJob::EncodeCompressedSegmentation { size, block, uint64 } => vec![7, size[0], size[1], size[2], size[3], block[0], block[1], block[2], uint64 as u32],
            DecodeJob::Zarr { v3, meta, attrs, sub_chunk } => vec![4, v3 as u32, meta as u32, attrs as u32, sub_chunk as u32],
            DecodeJob::Draco { bits, partition } => vec![5, bits, partition as u32],
            DecodeJob::N5 { encoding, element, rank } => vec![6, encoding as u32, element as u32, rank as u32],
        }
    }

    pub fn from_words(w: &[u32]) -> Result<Self> {
        Ok(match w {
            [0, area, channels] => DecodeJob::Jpeg { area: *area as usize, channels: *channels as usize },
            [1, area, channels, bytes] => DecodeJob::Png { area: *area as usize, channels: *channels as usize, bytes_per_sample: *bytes as usize },
            [2, s0, s1, s2, s3, b0, b1, b2, u] => DecodeJob::CompressedSegmentation { size: [*s0, *s1, *s2, *s3], block: [*b0, *b1, *b2], uint64: *u != 0 },
            [3] => DecodeJob::Gzip,
            [7, s0, s1, s2, s3, b0, b1, b2, u] => DecodeJob::EncodeCompressedSegmentation { size: [*s0, *s1, *s2, *s3], block: [*b0, *b1, *b2], uint64: *u != 0 },
            [4, v3, meta, attrs, sub_chunk] => DecodeJob::Zarr { v3: *v3 != 0, meta: *meta as usize, attrs: *attrs as usize, sub_chunk: *sub_chunk != 0 },
            [5, bits, partition] => DecodeJob::Draco { bits: *bits, partition: *partition != 0 },
            [6, encoding, element, rank] => {
                use crate::n5::Encoding;
                let encoding = match encoding {
                    0 => Encoding::Raw,
                    1 => Encoding::Zlib,
                    2 => Encoding::Gzip,
                    3 => Encoding::Blosc,
                    4 => Encoding::Zstd,
                    _ => bail!("not a decode job: {w:?}"),
                };
                DecodeJob::N5 { encoding, element: *element as usize, rank: *rank as usize }
            }
            _ => bail!("not a decode job: {w:?}"),
        })
    }
}

/// Runs jobs somewhere else: the decoded bytes, or why not.
#[cfg(target_arch = "wasm32")]
pub type Offload = std::rc::Rc<dyn Fn(DecodeJob, Vec<u8>) -> futures::future::LocalBoxFuture<'static, Result<Vec<u8>>>>;

#[cfg(target_arch = "wasm32")]
thread_local! {
    static OFFLOAD: std::cell::RefCell<Option<Offload>> = const { std::cell::RefCell::new(None) };
}

/// Where this thread's decode jobs run from now on (a browser's workers).
#[cfg(target_arch = "wasm32")]
pub fn set_offload(offload: Offload) {
    OFFLOAD.with(|o| *o.borrow_mut() = Some(offload));
}

/// Jobs run here again.
#[cfg(target_arch = "wasm32")]
pub fn clear_offload() {
    OFFLOAD.with(|o| *o.borrow_mut() = None);
    OFFLOAD_JS.with(|o| *o.borrow_mut() = None);
}

/// An off-loader for input that is still a JS array ([`decode_js`]); its
/// output stays one too.
#[cfg(target_arch = "wasm32")]
pub type OffloadJs = std::rc::Rc<dyn Fn(DecodeJob, js_sys::Uint8Array, Option<ng_kvstore::CacheEntry>) -> futures::future::LocalBoxFuture<'static, Result<js_sys::Uint8Array>>>;

#[cfg(target_arch = "wasm32")]
thread_local! {
    static OFFLOAD_JS: std::cell::RefCell<Option<OffloadJs>> = const { std::cell::RefCell::new(None) };
}

/// Where jobs whose input is a JS array run (the same workers, its bytes
/// sent on as they are).
#[cfg(target_arch = "wasm32")]
pub fn set_offload_js(offload: OffloadJs) {
    OFFLOAD_JS.with(|o| *o.borrow_mut() = Some(offload));
}

/// Whether [`decode_js`] sends its input on without copying it in here.
#[cfg(target_arch = "wasm32")]
pub fn offloaded_js() -> bool {
    OFFLOAD_JS.with(|o| o.borrow().is_some())
}

/// [`decode`] of bytes still in the JS heap (a fetched body): to the
/// workers as they are when they can take them, else copied in and decoded.
#[cfg(target_arch = "wasm32")]
pub async fn decode_js(job: DecodeJob, data: js_sys::Uint8Array) -> Result<Vec<u8>> {
    Ok(decode_js_to_js(job, data, None).await?.to_vec())
}

/// [`decode_js`], its output left in the JS heap too (a whole inflated
/// NIfTI, which then never enters this module).
/// `keep`: where the input is to be kept in the browser cache — done by
/// the worker it goes to, else here.
#[cfg(target_arch = "wasm32")]
pub async fn decode_js_to_js(job: DecodeJob, data: js_sys::Uint8Array, keep: Option<ng_kvstore::CacheEntry>) -> Result<js_sys::Uint8Array> {
    if let Some(offload) = OFFLOAD_JS.with(|o| o.borrow().clone()) {
        return offload(job, data, keep).await;
    }
    if let Some(k) = &keep {
        k.keep_here(&data);
    }
    Ok(js_sys::Uint8Array::from(&decode(job, data.to_vec()).await?[..]))
}

/// Whether jobs run elsewhere: a caller that would pack its data up for the
/// trip need not when they run here.
pub fn offloaded() -> bool {
    #[cfg(target_arch = "wasm32")]
    return OFFLOAD.with(|o| o.borrow().is_some());
    #[cfg(not(target_arch = "wasm32"))]
    false
}

/// Decodes `data` by `job`: through the off-loader if one is set, else here.
pub async fn decode(job: DecodeJob, data: Vec<u8>) -> Result<Vec<u8>> {
    #[cfg(target_arch = "wasm32")]
    if let Some(offload) = OFFLOAD.with(|o| o.borrow().clone()) {
        return offload(job, data).await;
    }
    job.run(&data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jobs_survive_the_trip_as_words() {
        for job in [
            DecodeJob::Jpeg { area: 4096, channels: 3 },
            DecodeJob::Png { area: 64, channels: 2, bytes_per_sample: 2 },
            DecodeJob::CompressedSegmentation { size: [64, 64, 64, 1], block: [8, 8, 8], uint64: true },
            DecodeJob::Gzip,
            DecodeJob::EncodeCompressedSegmentation { size: [64, 64, 64, 1], block: [8, 8, 8], uint64: true },
            DecodeJob::Zarr { v3: true, meta: 900, attrs: 0, sub_chunk: true },
            DecodeJob::Zarr { v3: false, meta: 300, attrs: 40, sub_chunk: false },
            DecodeJob::Draco { bits: 10, partition: true },
            DecodeJob::N5 { encoding: crate::n5::Encoding::Blosc, element: 2, rank: 3 },
            DecodeJob::N5 { encoding: crate::n5::Encoding::Raw, element: 1, rank: 2 },
            DecodeJob::N5 { encoding: crate::n5::Encoding::Zlib, element: 8, rank: 5 },
            DecodeJob::N5 { encoding: crate::n5::Encoding::Gzip, element: 4, rank: 4 },
            DecodeJob::N5 { encoding: crate::n5::Encoding::Zstd, element: 4, rank: 3 },
        ] {
            assert_eq!(DecodeJob::from_words(&job.to_words()).unwrap(), job);
        }
        assert!(DecodeJob::from_words(&[9]).is_err());
        assert!(DecodeJob::from_words(&[6, 9, 1, 3]).is_err());
    }

    /// A worker has only the job and its bytes: a chunk decodes there as it
    /// does from the parsed metadata here.
    #[test]
    fn a_zarr_job_decodes_from_its_metadata_alone() {
        let v2 = br#"{"zarr_format":2,"shape":[2,2],"chunks":[2,2],"dtype":"<u2","compressor":null,"fill_value":0,"order":"C","filters":null}"#;
        let chunk = [1u8, 0, 2, 0, 3, 0, 4, 0];
        let m = zarr_codec::ArrayMetadata::from_v2(v2, None).unwrap();
        let mut data = v2.to_vec();
        data.extend(chunk);
        let job = DecodeJob::Zarr { v3: false, meta: v2.len(), attrs: 0, sub_chunk: false };
        assert_eq!(job.run(&data).unwrap(), decode_zarr(&m, &chunk, false).unwrap());
        assert!(DecodeJob::Zarr { v3: false, meta: data.len() + 1, attrs: 0, sub_chunk: false }.run(&data).is_err());
    }

    #[test]
    fn an_encoding_job_gives_the_words_a_worker_would() {
        let values: Vec<u8> = (0..4 * 3 * 2u32).flat_map(|i| (i / 5).to_le_bytes()).collect();
        let job = DecodeJob::EncodeCompressedSegmentation { size: [4, 3, 2, 1], block: [2, 2, 2], uint64: false };
        let words = crate::chunk::le_words(&job.run(&values).unwrap());
        assert_eq!(words, crate::chunk::encode_compressed_segmentation(&values, [4, 3, 2, 1], [2, 2, 2], false));
        assert!(job.run(&values[4..]).is_err(), "the wrong size");
    }

    #[test]
    fn an_n5_job_gives_the_shape_then_the_data() {
        let mut bytes = vec![0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 1];
        bytes.extend([0x01, 0x02, 0x03, 0x04]);
        let out = DecodeJob::N5 { encoding: crate::n5::Encoding::Raw, element: 2, rank: 2 }.run(&bytes).unwrap();
        assert_eq!(out, [2, 0, 0, 0, 1, 0, 0, 0, 0x02, 0x01, 0x04, 0x03]);
    }
}
