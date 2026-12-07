//! NIfTI volumes. Port of `src/datasource/nifti/backend.ts` (volume info and
//! chunk decode); the header is parsed by bigneuro's `nifti-formats`.
//!
//! As in neuroglancer: values are shown as stored (no `scl_slope`/`scl_inter`),
//! int64 is read as uint64, float64 is narrowed to float32, and the geometry is
//! the qform alone, computed in `f32` the way gl-matrix computes it.

use anyhow::{anyhow, bail, ensure, Context, Result};
use ng_core::DataType;

use nifti_formats::DType as NiftiType;

/// What this reader takes from a header (`nifti_formats::Header`), in the
/// types neuroglancer reads it as.
#[derive(Debug, Clone)]
struct Header {
    nifti2: bool,
    big_endian: bool,
    /// `dim[0]`, clamped to 0..=7.
    n_dims: usize,
    /// `dim[1..8]`.
    dim: [i64; 7],
    /// `pixdim[1..8]`.
    pixdim: [f64; 7],
    /// `pixdim[0]` exactly as stored: neuroglancer flips the qform only on
    /// exactly −1.
    pixdim0: f64,
    datatype: NiftiType,
    xyzt_units: u8,
    quatern: [f64; 3],
    qoffset: [f64; 3],
    vox_offset: f64,
}

impl Header {
    /// The header at the start of `b` (NIfTI-1, NIfTI-2 or Analyze, either
    /// byte order).
    fn parse(b: &[u8]) -> Result<Self> {
        ensure!(b.len() >= 348, "file is {} bytes, too short for a NIfTI header", b.len());
        let h = nifti_formats::Header::parse(b).map_err(|e| anyhow!("{e}"))?;
        let mut dim = [1i64; 7];
        dim.copy_from_slice(&h.dim[1..]);
        let mut pixdim = [1f64; 7];
        pixdim.copy_from_slice(&h.pixdim[1..]);
        Ok(Self {
            nifti2: h.version == nifti_formats::Version::Nifti2,
            big_endian: h.big_endian,
            n_dims: h.dim[0].clamp(0, 7) as usize,
            dim,
            pixdim,
            pixdim0: h.pixdim[0],
            datatype: scalar(h.datatype)?,
            xyzt_units: h.xyzt_units as u8,
            quatern: h.quatern,
            qoffset: h.qoffset,
            vox_offset: h.vox_offset,
        })
    }

    /// The header's length on disk.
    fn len(&self) -> usize {
        if self.nifti2 { 540 } else { 348 }
    }

    /// Where the voxels start: `vox_offset`, or just past the header and
    /// its 4-byte extension flag when that is 0.
    fn data_offset(&self) -> usize {
        if self.vox_offset > 0.0 {
            self.vox_offset as usize
        } else if self.nifti2 {
            544
        } else {
            352
        }
    }

    /// The voxels' length in bytes: the used dimensions' product.
    fn data_len(&self) -> usize {
        let voxels: usize = (0..self.n_dims).map(|n| self.dim[n].max(1) as usize).product::<usize>().max(1);
        voxels * self.datatype.size()
    }
}

/// A datatype code's number type; a volume shows scalars only.
fn scalar(code: i16) -> Result<NiftiType> {
    let t = nifti_formats::DataType::from_code(code).map_err(|e| anyhow!("{e}"))?;
    ensure!(t.components == 1, "NIfTI datatype {code} is not a scalar volume");
    Ok(t.dtype)
}

/// A single-file NIfTI as stored: the header, its bytes, and the voxels in
/// its own datatype and byte order.
struct RawNifti {
    header: Header,
    header_bytes: Vec<u8>,
    data: Vec<u8>,
}

impl RawNifti {
    /// A `.nii` or `.nii.gz`, its voxels not decoded.
    fn parse(bytes: &[u8]) -> Result<Self> {
        let data: std::borrow::Cow<[u8]> = if is_gzip(bytes) {
            let mut out = Vec::new();
            std::io::Read::read_to_end(&mut flate2::read::GzDecoder::new(bytes), &mut out).context("gzip stream is corrupt")?;
            out.into()
        } else {
            bytes.into()
        };
        let header = Header::parse(&data)?;
        let (offset, len) = (header.data_offset(), header.data_len());
        let payload = data.get(offset..).unwrap_or_default();
        ensure!(payload.len() >= len, "NIfTI payload is {} bytes; the header promises {len}", payload.len());
        Ok(Self { header_bytes: data[..header.len()].to_vec(), data: payload[..len].to_vec(), header })
    }

    /// The voxels in little-endian byte order.
    fn into_little_endian(self) -> Vec<u8> {
        let mut data = self.data;
        if self.header.big_endian {
            for voxel in data.chunks_exact_mut(self.header.datatype.size()) {
                voxel.reverse();
            }
        }
        data
    }
}

/// Whether `bytes` start with gzip's magic.
fn is_gzip(bytes: &[u8]) -> bool {
    bytes.starts_with(&[0x1f, 0x8b])
}

/// Port of `NiftiVolumeInfo` (`src/datasource/nifti/base.ts`).
#[derive(Debug, Clone, PartialEq)]
pub struct NiftiVolumeInfo {
    pub rank: usize,
    /// `i, j, k, m, c^, c1^, c2^`, truncated to `rank`.
    pub source_names: Vec<String>,
    /// `x, y, z, t, c^, c1^, c2^`, truncated to `rank`.
    pub view_names: Vec<String>,
    pub view_scales: Vec<f64>,
    pub source_scales: Vec<f64>,
    pub units: Vec<String>,
    pub data_type: DataType,
    /// Homogeneous `(rank + 1) × (rank + 1)` source → view transform,
    /// column-major.
    pub transform: Vec<f64>,
    pub description: String,
    pub volume_size: Vec<u32>,
}

/// A whole NIfTI volume: its info and its voxels, little-endian, in
/// `info.data_type`, x fastest.
#[derive(Debug, Clone)]
pub struct NiftiVolume {
    pub info: NiftiVolumeInfo,
    /// the voxels from byte `offset` on (a file kept whole keeps its header
    /// before them: [`load_owned`])
    pub data: Vec<u8>,
    pub offset: usize,
}

impl NiftiVolume {
    /// The voxels alone.
    pub fn voxels(&self) -> &[u8] {
        &self.data[self.offset..]
    }
}

/// `NIFTI1.*` unit codes from nifti-reader-js.
mod units {
    pub const SPATIAL_MASK: u8 = 0x07;
    pub const TEMPORAL_MASK: u8 = 0x38;
    pub const METER: u8 = 1;
    pub const MM: u8 = 2;
    pub const MICRON: u8 = 3;
    pub const SEC: u8 = 8;
    pub const MSEC: u8 = 16;
    pub const USEC: u8 = 24;
    pub const HZ: u8 = 32;
    pub const RADS: u8 = 48;
}

/// `DATA_TYPE_CONVERSIONS`.
fn convert_data_type(t: NiftiType) -> DataType {
    match t {
        NiftiType::I8 => DataType::Int8,
        NiftiType::U8 => DataType::Uint8,
        NiftiType::I16 => DataType::Int16,
        NiftiType::U16 => DataType::Uint16,
        NiftiType::I32 => DataType::Int32,
        NiftiType::U32 => DataType::Uint32,
        NiftiType::I64 | NiftiType::U64 => DataType::Uint64,
        // Downcast unsupported float64 to float32 for visualization.
        NiftiType::F32 | NiftiType::F64 => DataType::Float32,
    }
}

/// Port of the `GET_NIFTI_VOLUME_INFO_RPC_ID` handler.
fn volume_info(raw: &RawNifti) -> Result<NiftiVolumeInfo> {
    let h = &raw.header;
    let (spatial_inv_scale, spatial_unit) = match h.xyzt_units & units::SPATIAL_MASK {
        units::METER => (1.0, "m"),
        units::MM => (1e3, "m"),
        units::MICRON => (1e6, "m"),
        _ => (1.0, ""),
    };
    let (time_inv_scale, time_unit) = match h.xyzt_units & units::TEMPORAL_MASK {
        units::SEC => (1.0, "s"),
        units::MSEC => (1e3, "s"),
        units::USEC => (1e6, "s"),
        units::HZ => (1.0, "Hz"),
        units::RADS => (1.0, "rad/s"),
        _ => (1.0, ""),
    };
    let rank = h.n_dims;
    if !(1..=7).contains(&rank) {
        bail!("NIfTI dim[0] = {rank} is out of range");
    }
    // nifti-reader-js reads pixdim as float32; nifti-formats widens the same values.
    let p = &h.pixdim;
    let units = [spatial_unit, spatial_unit, spatial_unit, time_unit, "", "", ""];
    let source_scales = [
        p[0] / spatial_inv_scale,
        p[1] / spatial_inv_scale,
        p[2] / spatial_inv_scale,
        p[3] / time_inv_scale,
        p[4],
        p[5],
        p[6],
    ];
    let view_scales = [
        1.0 / spatial_inv_scale,
        1.0 / spatial_inv_scale,
        1.0 / spatial_inv_scale,
        1.0 / time_inv_scale,
        1.0,
        1.0,
        1.0,
    ];
    let source_names = ["i", "j", "k", "m", "c^", "c1^", "c2^"];
    let view_names = ["x", "y", "z", "t", "c^", "c1^", "c2^"];

    let method2 = qform_transform(raw);
    let n = rank + 1;
    let mut transform = vec![0.0; n * n];
    for i in 0..n {
        transform[i * n + i] = 1.0;
    }
    let copy_rank = rank.min(3);
    for row in 0..copy_rank {
        for col in 0..copy_rank {
            transform[col * n + row] = method2[col * 4 + row] as f64;
        }
        transform[rank * n + row] = method2[12 + row] as f64;
    }

    Ok(NiftiVolumeInfo {
        rank,
        source_names: source_names[..rank].iter().map(|s| s.to_string()).collect(),
        view_names: view_names[..rank].iter().map(|s| s.to_string()).collect(),
        units: units[..rank].iter().map(|s| s.to_string()).collect(),
        source_scales: source_scales[..rank].to_vec(),
        view_scales: view_scales[..rank].to_vec(),
        data_type: convert_data_type(h.datatype),
        transform,
        description: description(raw),
        volume_size: h.dim[..rank].iter().map(|&d| d as u32).collect(),
    })
}

/// `descrip` as nifti-reader-js's `getStringAt` reads it: every byte of the
/// 80-byte field except NULs, each as a Latin-1 character, untrimmed. A C string
/// would stop at the first NUL; files do put text after one, and neuroglancer
/// shows it.
fn description(raw: &RawNifti) -> String {
    let offset = if raw.header.nifti2 { 240 } else { 148 };
    raw.header_bytes
        .get(offset..offset + 80)
        .unwrap_or_default()
        .iter()
        .filter(|&&b| b != 0)
        .map(|&b| b as char)
        .collect()
}

/// NIfTI "method 2" (qform) as neuroglancer computes it:
/// `translationRotationScaleZReflectionToMat4` over gl-matrix's
/// `fromRotationTranslationScale`. Inputs are stored in `Float32Array`s and so
/// rounded to `f32`; the arithmetic is JavaScript's (`f64`); each output is
/// rounded to `f32` when stored. Column-major 4×4.
fn qform_transform(raw: &RawNifti) -> [f32; 16] {
    let h = &raw.header;
    let [b, c, d] = h.quatern;
    // nifti-reader-js hands over float32 values; `quatern_a` is computed in
    // f64 and rounded as `quat.fromValues` stores it.
    let a = (1.0 - b * b - c * c - d * d).sqrt();
    let [x, y, z, w] = [b, c, d, a].map(|v| v as f32 as f64);
    // `qfac` is -1 only for exactly -1: neuroglancer compares `pixDims[0]`.
    let qfac = if h.pixdim0 == -1.0 { -1.0 } else { 1.0 };
    let (sx, sy, sz) = (1.0f32 as f64, 1.0f32 as f64, (1.0 * qfac) as f32 as f64);
    let v = h.qoffset.map(|o| o as f32);

    let (x2, y2, z2) = (x + x, y + y, z + z);
    let (xx, xy, xz) = (x * x2, x * y2, x * z2);
    let (yy, yz, zz) = (y * y2, y * z2, z * z2);
    let (wx, wy, wz) = (w * x2, w * y2, w * z2);
    let f = |v: f64| v as f32;
    [
        f((1.0 - (yy + zz)) * sx),
        f((xy + wz) * sx),
        f((xz - wy) * sx),
        0.0,
        f((xy - wz) * sy),
        f((1.0 - (xx + zz)) * sy),
        f((yz + wx) * sy),
        0.0,
        f((xz + wy) * sz),
        f((yz - wx) * sz),
        f((1.0 - (xx + yy)) * sz),
        0.0,
        v[0],
        v[1],
        v[2],
        1.0,
    ]
}

/// Parses a `.nii` / `.nii.gz` and decodes its voxels the way
/// `NiftiVolumeChunkSource.download` does.
pub fn load(bytes: &[u8]) -> Result<NiftiVolume> {
    let raw = RawNifti::parse(bytes)?;
    let info = volume_info(&raw)?;
    let narrow_f64 = raw.header.datatype == NiftiType::F64;
    let mut data = raw.into_little_endian();
    if narrow_f64 {
        data = data
            .as_chunks::<8>().0.iter()
            .flat_map(|c| (f64::from_le_bytes(*c) as f32).to_le_bytes())
            .collect();
    }
    Ok(NiftiVolume { info, data, offset: 0 })
}

/// A whole uncompressed file in the JS heap: its info and where its voxels
/// start, from a copy of its header alone; `None` where its voxels must be
/// changed before they are drawn (big-endian, float64), which
/// [`load_owned`] does.
#[cfg(target_arch = "wasm32")]
pub fn load_js(bytes: &js_sys::Uint8Array) -> Result<Option<(NiftiVolumeInfo, usize)>> {
    let head_len = (bytes.length() as usize).min(1024);
    let mut head = vec![0u8; head_len];
    bytes.subarray(0, head_len as u32).copy_to(&mut head);
    if is_gzip(&head) {
        return Ok(None);
    }
    let header = Header::parse(&head)?;
    if header.datatype == NiftiType::F64 || header.big_endian {
        return Ok(None);
    }
    let (len, offset) = (header.data_len(), header.data_offset());
    ensure!(bytes.length() as usize >= offset + len, "NIfTI payload is {} bytes; the header promises {len}", (bytes.length() as usize).saturating_sub(offset));
    let header_bytes = head[..header.len()].to_vec();
    let info = volume_info(&RawNifti { header, header_bytes, data: Vec::new() })?;
    Ok(Some((info, offset)))
}

/// [`load`], for a whole uncompressed file it may keep: the voxels are its
/// own bytes, read from past the header where they lie, rather than a copy
/// made while it is still held (a 270 MB direction map otherwise needed
/// 540 MB at once — and a wasm memory, once grown, never gives it back), or
/// moved down over the header (a pass over all of it, on the thread that
/// draws). Anything else (gzipped, float64) goes through [`load`].
pub fn load_owned(mut bytes: Vec<u8>) -> Result<NiftiVolume> {
    if is_gzip(&bytes) {
        return load(&bytes);
    }
    let header = Header::parse(&bytes)?;
    if header.datatype == NiftiType::F64 {
        return load(&bytes);
    }
    let (len, offset) = (header.data_len(), header.data_offset());
    ensure!(bytes.len() >= offset + len, "NIfTI payload is {} bytes; the header promises {len}", bytes.len().saturating_sub(offset));
    let header_bytes = bytes[..header.len()].to_vec();
    let size = header.datatype.size();
    let big = header.big_endian;
    let info = volume_info(&RawNifti { header, header_bytes, data: Vec::new() })?;
    bytes.truncate(offset + len);
    if big {
        for voxel in bytes[offset..].chunks_exact_mut(size) {
            voxel.reverse();
        }
    }
    Ok(NiftiVolume { info, data: bytes, offset })
}

impl NiftiVolumeInfo {
    /// The data source neuroglancer builds (`getDataSource` in
    /// `datasource/nifti/frontend.ts`) for the file at `url`.
    pub fn data_source(&self, url: &str) -> crate::model::DataSource {
        self.data_source_with(url, None, 0)
    }

    fn data_source_with(&self, url: &str, data: Option<crate::chunk::VolumeBytes>, offset: usize) -> crate::model::DataSource {
        use crate::model::*;
        use ng_core::coordinate_space::{BoundingBox, TransformedBoundingBox};
        use std::sync::Arc;
        let rank = self.rank;
        let size: Vec<f64> = self.volume_size.iter().map(|&s| s as f64).collect();
        let input = ng_core::CoordinateSpace::new(true, self.source_names.clone(), self.units.clone(), self.source_scales.clone())
            .with_bounding_boxes(vec![TransformedBoundingBox::identity(BoundingBox {
                lower_bounds: vec![0.0; rank],
                upper_bounds: size.clone(),
            })]);
        let output = ng_core::CoordinateSpace::new(true, self.view_names.clone(), self.units.clone(), self.view_scales.clone());
        let volume = MultiscaleVolume {
            data_type: self.data_type,
            volume_type: VolumeType::Unknown,
            rank,
            sources: vec![vec![VolumeSource {
                spec: VolumeChunkSpec {
                    rank,
                    data_type: self.data_type,
                    chunk_data_size: match data {
                        // in memory: bricks, read out of it as they are wanted
                        Some(_) => bricks(&self.volume_size),
                        None => self.volume_size.clone(),
                    },
                    lower_voxel_bound: vec![0.0; rank],
                    upper_voxel_bound: size.iter().map(|&s| s as f32).collect(),
                    base_voxel_offset: vec![0.0; rank],
                    compressed_segmentation_block_size: None,
                },
                params: ChunkSourceParams::Nifti { url: url.to_owned(), data, offset },
                chunk_to_multiscale_transform: {
                    let id = ng_core::matrix::identity(rank + 1, rank + 1);
                    id.iter().map(|&x| x as f32).collect()
                },
                lower_clip_bound: None,
                upper_clip_bound: None,
            }]],
        };
        let bounds = input.bounds.clone();
        DataSource::volume_with_bounds(
            format!("{url}|nifti:"),
            CoordinateSpaceTransform::new(Arc::new(input), Arc::new(output), self.transform.clone()),
            volume,
            &bounds,
        )
    }
}

/// The chunks a NIfTI in memory is served in (not neuroglancer's, whose one
/// chunk is the whole volume): [`BRICK`] voxels along each of the three
/// spatial axes, a channel or time axis whole. A slice through Ha1's 4-D
/// direction map (176 × 460 × 278 × 3 float32) then uploads the bricks it
/// crosses, a few at a frame, not 270 MB at once — the thread that draws
/// held for a second — and the GPU holds what is seen. A slice shows one
/// plane of each brick it crosses but uploads all of it, so what three
/// slices upload grows with the brick's side: at 32 (not 64) half as much
/// (Ha1's direction map: 259 → ~130 MB), each upload an eighth, the frame
/// that must take one held that much less.
pub const BRICK: u32 = 32;

fn bricks(size: &[u32]) -> Vec<u32> {
    size.iter().enumerate().map(|(i, &s)| if i < 3 { s.min(BRICK) } else { s }).collect()
}

impl NiftiVolume {
    /// The data source, with the voxels in memory (served as bricks).
    pub fn data_source(self, url: &str) -> crate::model::DataSource {
        self.info.data_source_with(url, Some(crate::chunk::VolumeBytes::Memory(std::sync::Arc::new(self.data))), self.offset)
    }
}

/// Reads the file at `location` (gzipped or not) and builds the data source.
pub async fn get(location: &ng_kvstore::KvStoreLocation, url: &str) -> anyhow::Result<crate::model::DataSource> {
    use anyhow::Context;
    // a gzipped file: inflated as a decode job — in a browser, in a worker
    // (`decode::set_offload`), not on the thread that draws: a 75 MB
    // `.nii.gz` held it for a second
    let bytes = match location.gzip_source() {
        // in a browser, with workers to inflate it: the compressed file goes
        // from the fetch to a worker as it came, never through this module
        // (a 75 MB copy in and out again, and that much more memory for good)
        // and inflated there, the volume left in the JS heap: bricks are
        // copied out of it as they upload
        #[cfg(target_arch = "wasm32")]
        Some(raw) if crate::decode::offloaded_js() && raw.read_js("", ng_kvstore::ByteRange::Full).is_some() => {
            let read = raw.read_js("", ng_kvstore::ByteRange::Full).expect("checked");
            let read = read.await?.with_context(|| format!("no NIfTI file at {}", location.url()))?;
            let inflated = crate::decode::decode_js_to_js(crate::decode::DecodeJob::Gzip, read.bytes, read.keep).await?;
            return match load_js(&inflated)? {
                Some((info, offset)) => Ok(info.data_source_with(url, Some(crate::chunk::VolumeBytes::Js(crate::chunk::JsBytes(inflated))), offset)),
                // big-endian or float64: decoded in here
                None => Ok(load_owned(inflated.to_vec())?.data_source(url)),
            };
        }
        Some(raw) => {
            let raw = raw.read("", ng_kvstore::ByteRange::Full).await?.with_context(|| format!("no NIfTI file at {}", location.url()))?;
            crate::decode::decode(crate::decode::DecodeJob::Gzip, raw).await?
        }
        None => location.read("", ng_kvstore::ByteRange::Full).await?.with_context(|| format!("no NIfTI file at {}", location.url()))?,
    };
    Ok(load_owned(bytes)?.data_source(url))
}
