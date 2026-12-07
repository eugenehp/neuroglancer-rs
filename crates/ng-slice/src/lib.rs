//! neuroglancer-rs without a GPU: a volume layer's cross-section composed
//! on the CPU, from the chunks of the scale its pixels need, as RGBA — for a
//! renderer that is not wgpu (a Metal one, a software one), or a picture.
//!
//! The data side is neuroglancer-rs's own: [`ng_datasource::url::get`] opens
//! any source it reads, [`ng_datasource::chunk::read_chunk`] reads a chunk,
//! [`ng_chunk::ChunkManager`] fetches them by priority within a budget and
//! evicts what is not asked for. What the GPU path does in its shaders is
//! done here per pixel: the scale picked by the pixel's size (a coarser one
//! standing in until it arrives), each voxel looked up through its chunk,
//! an image windowed to grey, a segmentation coloured by
//! [`ng_core::segment_color::SegmentColorHash`] as neuroglancer colours it.
//!
//! A plane is asked for again each frame (`compose`) until it is complete:
//! chunks arrive meanwhile, and [`Slicer::poll`] says when anything did.

pub use ng_core;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use anyhow::{Context, Result};
use ng_chunk::{ChunkManager, Executor, State, ThreadPool};
use ng_core::segment_color::SegmentColorHash;
use ng_datasource::chunk::ChunkData;
use ng_datasource::model::{MultiscaleVolume, VolumeSource, VolumeType};

/// A plane: where its first pixel's centre is, and a step across and down,
/// in the source's physical space (nm); its size in pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plane {
    pub origin_nm: [f64; 3],
    pub u_nm: [f64; 3],
    pub v_nm: [f64; 3],
    pub width: usize,
    pub height: usize,
}

impl Plane {
    /// Point `(i, j)` of the plane, nm.
    fn at(&self, i: f64, j: f64) -> [f64; 3] {
        std::array::from_fn(|k| self.origin_nm[k] + self.u_nm[k] * i + self.v_nm[k] * j)
    }

    /// One pixel's size, nm (the larger step).
    pub fn pixel_nm(&self) -> f64 {
        let n = |a: [f64; 3]| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        n(self.u_nm).max(n(self.v_nm))
    }
}

/// How a layer's values become colour.
#[derive(Debug, Clone, PartialEq)]
pub enum Look {
    /// An image: its values over `range` (the data type's own when `None`:
    /// 0..255 for uint8, 0..65535 for uint16, the value itself for float)
    /// to grey, `invert`ed if asked; zero, and values over `empty_above` or
    /// under `empty_below` (normalised 0..1: a histology's flat white or
    /// black outside the tissue), see-through.
    /// `cut`: what the window takes below this (0..1) see-through too.
    Image { range: Option<[f64; 2]>, invert: bool, empty_above: Option<f64>, empty_below: Option<f64>, cut: Option<f64>, opacity: f32 },
    /// Three channels as colour, each's magnitude (a fibre-direction map);
    /// none (or not a number) see-through.
    Rgb { opacity: f32 },
    /// A darkening over another layer: black, as opaque as `1 − v / scale`;
    /// zero see-through.
    Dim { scale: f64 },
    /// A segmentation: each id its hashed colour, at `alpha`, the
    /// `selected` ones at `selected_alpha`; zero see-through.
    Segmentation { alpha: f32, selected_alpha: f32, selected: HashSet<u64>, seed: u32 },
}

/// What [`Slicer::compose`] gives: the picture, and whether every pixel
/// was drawn at the scale it wants (else it is to be asked for again).
pub struct Composed {
    pub rgba: Vec<u8>,
    pub complete: bool,
    /// the scale drawn (0 finest)
    pub scale: usize,
}

type Key = (usize, Vec<u64>);

/// The most dimensions a volume composed into a plane has (x, y, z, a
/// channel and a few more): what the plane's loop keeps on the stack.
const MAX_RANK: usize = 8;

/// One volume layer, open.
pub struct Slicer {
    volume: MultiscaleVolume,
    /// physical nm per model coordinate, per dimension
    model_nm: Vec<f64>,
    /// the dimension that is channels, if any (the first not in metres)
    channel: Option<usize>,
    /// the source's dimensions that are x, y, z (in metres); any other (a
    /// channel) is read at 0
    spatial: [usize; 3],
    dims: Vec<(String, String, f64)>,
    /// each scale's model → chunk-voxel transform, `(rank + 1)²` column-major
    /// (the inverse of `chunk_to_multiscale_transform`, which need not be
    /// diagonal: an OME-Zarr's z, y, x)
    to_voxel: Vec<Vec<f64>>,
    chunks: ChunkManager<Key, ChunkData>,
    changed: Arc<std::sync::atomic::AtomicBool>,
    /// the source's own meshes, if it has them
    meshes: Option<ng_datasource::mesh::MeshSource>,
    /// the chunks the pictures composed since the last [`Slicer::fetch`]
    /// want, by priority
    wanted: HashMap<Key, f64>,
    /// chunks that failed (tried again later by the manager): not waited on
    failed: HashSet<Key>,
    /// drawn this much coarser than the pixels ask (neuroglancer's
    /// `crossSectionRenderScale`): a source with deep tiles, or many cells
    pub detail: f64,
}

/// The source at `url`, read once (successfully) a process: its info is
/// what it is, and reading it again for each slicer is a round trip each.
async fn source(url: &str) -> Result<ng_datasource::model::DataSource> {
    static READ: std::sync::OnceLock<std::sync::Mutex<HashMap<String, ng_datasource::model::DataSource>>> = std::sync::OnceLock::new();
    let read = READ.get_or_init(Default::default);
    if let Some(ds) = read.lock().unwrap().get(url) {
        return Ok(ds.clone());
    }
    let ds = ng_datasource::url::get(url).await.with_context(|| format!("opening {url}"))?;
    let mut read = read.lock().unwrap();
    // a few dozen at most: a session's layers
    if read.len() >= 64 {
        read.clear();
    }
    read.insert(url.to_owned(), ds.clone());
    Ok(ds)
}

/// The executor every slicer shares: a few threads decoding.
fn executor() -> Arc<dyn Executor> {
    static POOL: std::sync::OnceLock<Arc<ThreadPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| Arc::new(ThreadPool::new(4))).clone()
}

impl Slicer {
    /// Open the layer at `url` (any source neuroglancer-rs reads:
    /// `precomputed://`, `zarr://`, `n5://`, `gs://…`).
    ///
    /// What a source is (its info, its scales) is read once a process: a
    /// layer opened again (another slicer on it, a mesh read from it) starts
    /// at once.
    pub async fn open(url: &str) -> Result<Slicer> {
        let ds = source(url).await?;
        let volume = ds.volume().cloned().with_context(|| format!("{url} has no volume"))?;
        // the source's own space (a NIfTI's voxels i, j, k at their size; for
        // precomputed and zarr the same as the view's): a layer's transform
        // places it from there
        let space = &ds.model_transform.input_space;
        let model_nm = (0..volume.rank).map(|i| space.scales.get(i).copied().unwrap_or(1e-9) * 1e9).collect();
        let dims = (0..volume.rank).map(|i| (space.names.get(i).cloned().unwrap_or_default(), space.units.get(i).cloned().unwrap_or_default(), space.scales.get(i).copied().unwrap_or(f64::NAN))).collect();
        let metric: Vec<usize> = (0..volume.rank).filter(|&i| space.units.get(i).is_none_or(|u| u == "m")).collect();
        let spatial = if metric.len() >= 3 { [metric[0], metric[1], metric[2]] } else { [0, 1, 2] };
        let channel = (0..volume.rank).find(|d| !spatial.contains(d));
        let meshes = ds.subsources.iter().find_map(|s| match &s.subsource {
            ng_datasource::model::Subsource::Mesh(m) => Some((**m).clone()),
            _ => None,
        });
        let changed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = changed.clone();
        let mut chunks = ChunkManager::new(executor(), Arc::new(move || flag.store(true, std::sync::atomic::Ordering::Relaxed)));
        chunks.max_concurrent_downloads = 64;
        chunks.memory_budget = 400_000_000;
        let to_voxel = volume.sources.first().map_or(vec![], |ss| ss.iter().map(|s| invert(&s.chunk_to_multiscale_transform.iter().map(|&x| x as f64).collect::<Vec<_>>(), volume.rank + 1)).collect());
        Ok(Slicer { volume, model_nm, channel, spatial, dims, to_voxel, chunks, changed, meshes, wanted: HashMap::new(), failed: HashSet::new(), detail: 1.0 })
    }

    /// The source's dimensions: name, unit, size of a step (base units).
    pub fn dimensions(&self) -> Vec<(String, String, f64)> {
        self.dims.clone()
    }

    /// Image or segmentation.
    pub fn kind(&self) -> VolumeType {
        self.volume.volume_type
    }

    /// The scales' voxel sizes, nm (finest first).
    pub fn scales_nm(&self) -> Vec<[f64; 3]> {
        self.sources().iter().map(|s| std::array::from_fn(|k| self.relative(s, self.spatial[k]) * self.model_nm.get(self.spatial[k]).copied().unwrap_or(1.0))).collect()
    }

    /// The physical box of the data, nm (low, high).
    pub fn bounds_nm(&self) -> Option<([f64; 3], [f64; 3])> {
        let s = self.sources().first()?;
        // the voxel box's corners in the model, each spatial dimension's range
        let r = self.volume.rank;
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for corner in 0..(1usize << r) {
            let v: Vec<f64> = (0..r).map(|j| if corner >> j & 1 == 1 { s.spec.upper_voxel_bound[j] as f64 } else { 0.0 }).collect();
            for k in 0..3 {
                let d = self.spatial[k];
                let x = self.to_model(s, d, &v) * self.model_nm[d];
                lo[k] = lo[k].min(x);
                hi[k] = hi[k].max(x);
            }
        }
        Some((lo, hi))
    }

    /// Take the chunks that arrived; whether any did since last asked.
    pub fn poll(&mut self) -> bool {
        let got = self.chunks.poll();
        let mut failed = HashSet::new();
        self.chunks.for_each(|k, st, _, _, _| {
            if matches!(st, State::Failed(_)) {
                failed.insert(k.clone());
            }
        });
        self.failed = failed;
        self.changed.swap(false, std::sync::atomic::Ordering::Relaxed) || got
    }

    /// Why a chunk failed, the last that did (it is tried again later).
    pub fn last_error(&self) -> Option<String> {
        let mut out = None;
        self.chunks.for_each(|_, st, _, _, _| {
            if let State::Failed(e) = st {
                out = Some(e.to_string());
            }
        });
        out
    }

    /// Chunks downloading or waiting.
    pub fn in_flight(&self) -> usize {
        self.chunks.in_flight()
    }

    fn sources(&self) -> &[VolumeSource] {
        self.volume.sources.first().map_or(&[], Vec::as_slice)
    }

    /// Scale `s`'s voxel size over the model's, along `k`.
    fn relative(&self, s: &VolumeSource, k: usize) -> f64 {
        let n = self.volume.rank + 1;
        (0..self.volume.rank).map(|j| (s.chunk_to_multiscale_transform[n * j + k] as f64).abs()).sum()
    }

    /// Model coordinate `k` of chunk voxel `v` (every dimension).
    fn to_model(&self, s: &VolumeSource, k: usize, v: &[f64]) -> f64 {
        let n = self.volume.rank + 1;
        let m = &s.chunk_to_multiscale_transform;
        (0..self.volume.rank).map(|j| m[n * j + k] as f64 * v.get(j).copied().unwrap_or(0.0)).sum::<f64>() + m[n * self.volume.rank + k] as f64
    }

    /// The voxel of scale `s` (its chunk coordinates) at `p` (nm).
    fn voxel(&self, s: &VolumeSource, p: [f64; 3]) -> Vec<f64> {
        let r = self.volume.rank;
        let n = r + 1;
        // the point in the model (channels at 0), then through the inverse
        let mut m = vec![0.0; n];
        for k in 0..3 {
            m[self.spatial[k]] = p[k] / self.model_nm[self.spatial[k]];
        }
        m[r] = 1.0;
        let si = self.sources().iter().position(|x| std::ptr::eq(x, s)).unwrap_or(0);
        let Some(inv) = self.to_voxel.get(si).filter(|i| i.len() == n * n) else { return vec![0.0; r] };
        (0..r).map(|row| (0..n).map(|c| inv[n * c + row] * m[c]).sum()).collect()
    }

    /// The scale a pixel of `pixel_nm` wants: the coarsest no coarser than it.
    ///
    /// A voxel is measured across the plane, along its two directions — not
    /// by its smallest side: a stack of thin sections downsampled only
    /// across them (0.74 µm a pixel, 50 nm a section, at every scale) has
    /// that 50 nm at its coarsest too, and by its smallest side was read at
    /// 95 µm a pixel however close the plane was.
    fn scale_for(&self, plane: &Plane, pixel_nm: f64) -> usize {
        let unit = |a: [f64; 3]| {
            let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-12);
            a.map(|x| x / n)
        };
        let (u, v) = (unit(plane.u_nm), unit(plane.v_nm));
        // how far a voxel reaches along a direction (its box's width there)
        let across = |size: &[f64; 3], d: [f64; 3]| (0..3).map(|k| d[k].abs() * size[k]).sum::<f64>();
        let sizes = self.scales_nm();
        let mut best = 0;
        for (i, size) in sizes.iter().enumerate() {
            let fine = across(size, u).max(across(size, v));
            if fine <= pixel_nm * 1.01 {
                best = i;
            }
        }
        best
    }

    /// The chunk of scale `si` holding voxel `v` (every dimension), and
    /// where in it.
    fn locate(&self, si: usize, v: &[f64]) -> Option<(Key, Vec<u32>, Vec<u64>)> {
        let s = self.sources().get(si)?;
        let spec = &s.spec;
        let (mut grid, mut size, mut local) = (vec![], vec![], vec![]);
        for d in 0..self.volume.rank {
            let vi = v.get(d).copied().unwrap_or(0.0).floor() as i64;
            if vi < 0 || vi as f64 >= spec.upper_voxel_bound[d] as f64 {
                return None;
            }
            let cs = spec.chunk_data_size[d].max(1);
            let g = vi as u64 / cs as u64;
            grid.push(g);
            size.push(cs);
            local.push(vi as u64 - g * cs as u64);
        }
        Some(((si, grid), size, local))
    }

    /// The flat index of `local` in a chunk of sizes `sizes` (first fastest).
    fn index(sizes: &[u64], local: &[u64]) -> usize {
        let (mut i, mut stride) = (0u64, 1u64);
        for (d, l) in local.iter().enumerate() {
            i += l * stride;
            stride *= sizes.get(d).copied().unwrap_or(1);
        }
        i as usize
    }

    /// The plane as RGBA, by `look`: each pixel from the scale it wants,
    /// else the nearest coarser one held, else see-through. What is missing
    /// is noted, to be asked for by [`Slicer::fetch`] (finest wanted first,
    /// nearest the middle first) — once for every plane composed this frame,
    /// so one plane's chunks do not cancel another's.
    pub fn compose(&mut self, plane: &Plane, look: &Look) -> Composed {
        let want = self.scale_for(plane, plane.pixel_nm() * self.detail.max(1.0));
        let n_scales = self.sources().len();
        let (w, h) = (plane.width, plane.height);
        let mut rgba = vec![0u8; w * h * 4];
        let mut complete = true;
        let dtype = self.volume.data_type;
        let hash = match look {
            Look::Segmentation { seed, .. } => Some(SegmentColorHash::new(*seed)),
            _ => None,
        };
        let mut colours: HashMap<u64, [f32; 3]> = HashMap::new();
        let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
        // Per pixel this is the hot loop of a plane (512² of them, a layer
        // each, every time tiles come), so nothing in it allocates: each
        // scale's voxel is the plane's corner's plus a step per pixel across
        // and down (the plane is flat, the transform affine), the chunk it is
        // in an array, and a key (whose grid is a `Vec`) made only when the
        // chunk changes — at 250 ms a plane it was most of opening a volume.
        let rank = self.volume.rank.min(MAX_RANK);
        struct Steps {
            at: [f64; MAX_RANK],
            across: [f64; MAX_RANK],
            down: [f64; MAX_RANK],
            bound: [f64; MAX_RANK],
            chunk: [u64; MAX_RANK],
        }
        let steps: Vec<Steps> = (0..n_scales)
            .map(|si| {
                let s = &self.sources()[si];
                let (a, b, c) = (self.voxel(s, plane.at(0.0, 0.0)), self.voxel(s, plane.at(1.0, 0.0)), self.voxel(s, plane.at(0.0, 1.0)));
                let get = |v: &[f64], d: usize| v.get(d).copied().unwrap_or(0.0);
                Steps {
                    at: std::array::from_fn(|d| get(&a, d)),
                    across: std::array::from_fn(|d| get(&b, d) - get(&a, d)),
                    down: std::array::from_fn(|d| get(&c, d) - get(&a, d)),
                    bound: std::array::from_fn(|d| s.spec.upper_voxel_bound.get(d).map_or(0.0, |&u| u as f64)),
                    chunk: std::array::from_fn(|d| s.spec.chunk_data_size.get(d).map_or(1, |&c| c.max(1) as u64)),
                }
            })
            .collect();
        type Grid = (usize, [u64; MAX_RANK]);
        let key_of = |(si, g): Grid| -> Key { (si, g[..rank].to_vec()) };
        // the chunk the last pixel read (its sizes as it came), and the last
        // missing one (whether it failed)
        // (one of each a scale: a pixel missing at the scale it wants and
        // drawn from a coarser one goes through both)
        let mut last: Vec<Option<(Grid, Arc<ChunkData>, [u64; MAX_RANK])>> = vec![None; n_scales];
        let mut missing: Vec<Option<(Grid, bool)>> = vec![None; n_scales];
        let mut asked_at: HashMap<Grid, f64> = HashMap::new();
        let mut noting: Vec<Option<(Grid, f64)>> = vec![None; n_scales];
        let note = |asked: &mut HashMap<Grid, f64>, g: Grid, p: f64, wanted: bool| {
            let e = asked.entry(g).or_insert(p);
            if wanted {
                *e = e.max(p);
            }
        };
        for j in 0..h {
            for i in 0..w {
                // the wanted scale, else a coarser one held
                let mut got = None;
                for (si, st) in steps.iter().enumerate().skip(want) {
                    let (mut grid, mut local) = ([0u64; MAX_RANK], [0u64; MAX_RANK]);
                    let mut inside = true;
                    for d in 0..rank {
                        let v = (st.at[d] + st.across[d] * i as f64 + st.down[d] * j as f64).floor();
                        if v < 0.0 || v >= st.bound[d] {
                            inside = false;
                            break;
                        }
                        let v = v as u64;
                        grid[d] = v / st.chunk[d];
                        local[d] = v - grid[d] * st.chunk[d];
                    }
                    if !inside {
                        break;
                    }
                    let at: Grid = (si, grid);
                    if let Some((_, c, cs)) = last[si].as_ref().filter(|(g, ..)| *g == at) {
                        got = Some((c.read(dtype, Self::index(&cs[..rank], &local[..rank])), c.clone(), *cs, local));
                        break;
                    }
                    let failed = match missing[si] {
                        Some((g, f)) if g == at => f,
                        _ => {
                            let key = key_of(at);
                            if let Some(c) = self.chunks.get(&key) {
                                let cs: [u64; MAX_RANK] = std::array::from_fn(|d| c.size.get(d).map_or(st.chunk[d], |&x| x as u64));
                                got = Some((c.read(dtype, Self::index(&cs[..rank], &local[..rank])), c.clone(), cs, local));
                                last[si] = Some((at, c, cs));
                                break;
                            }
                            let f = self.failed.contains(&key);
                            missing[si] = Some((at, f));
                            f
                        }
                    };
                    // failed: what a coarser scale has, without waiting on it
                    if failed {
                        continue;
                    }
                    // asked for, nearest the middle first: noted as the pixels
                    // go, a chunk's run at a time (the wanted scale's at its
                    // nearest pixel, a coarser one's at its first)
                    let d = ((i as f64 - cx).powi(2) + (j as f64 - cy).powi(2)).sqrt();
                    let pri = -(si as f64) * 1e6 - d;
                    match &mut noting[si] {
                        Some((g, p)) if *g == at => {
                            if si == want {
                                *p = p.max(pri);
                            }
                        }
                        slot => {
                            if let Some((g, p)) = slot.replace((at, pri)) {
                                note(&mut asked_at, g, p, si == want);
                            }
                        }
                    }
                    complete = false;
                }
                let Some((value, chunk, cs, local)) = got else { continue };
                // channel `ch` of the same voxel
                let channel = |ch: u64| -> f64 {
                    let mut l = local;
                    if let Some(d) = self.channel.filter(|&d| d < rank) {
                        l[d] = ch.min(cs[d].saturating_sub(1));
                    }
                    chunk.read(dtype, Self::index(&cs[..rank], &l[..rank])).as_f64()
                };
                let o = (j * w + i) * 4;
                match look {
                    Look::Image { range, invert, empty_above, empty_below, cut, opacity } => {
                        let raw = value.as_f64();
                        if raw == 0.0 || raw.is_nan() {
                            continue;
                        }
                        let [lo, hi] = range.unwrap_or(match dtype {
                            ng_core::DataType::Uint8 => [0.0, 255.0],
                            ng_core::DataType::Uint16 => [0.0, 65535.0],
                            _ => [0.0, 1.0],
                        });
                        let mut t = ((raw - lo) / (hi - lo).max(1e-12)).clamp(0.0, 1.0);
                        let full = match dtype {
                            ng_core::DataType::Uint8 => raw / 255.0,
                            ng_core::DataType::Uint16 => raw / 65535.0,
                            _ => raw,
                        };
                        if empty_above.is_some_and(|e| full > e) || empty_below.is_some_and(|e| full < e) {
                            continue;
                        }
                        if cut.is_some_and(|c| t < c) {
                            continue;
                        }
                        if *invert {
                            t = 1.0 - t;
                        }
                        let g = (t * 255.0).round() as u8;
                        rgba[o..o + 4].copy_from_slice(&[g, g, g, (opacity * 255.0) as u8]);
                    }
                    Look::Rgb { opacity } => {
                        let v = [channel(0).abs(), channel(1).abs(), channel(2).abs()];
                        let sum = v[0] + v[1] + v[2];
                        if sum.is_nan() || sum <= 0.0 {
                            continue;
                        }
                        rgba[o..o + 4].copy_from_slice(&[(v[0].min(1.0) * 255.0) as u8, (v[1].min(1.0) * 255.0) as u8, (v[2].min(1.0) * 255.0) as u8, (opacity * 255.0) as u8]);
                    }
                    Look::Dim { scale } => {
                        let v = value.as_f64();
                        if v == 0.0 || v.is_nan() {
                            continue;
                        }
                        let a = 1.0 - (v / scale.max(1e-12)).clamp(0.0, 1.0);
                        rgba[o..o + 4].copy_from_slice(&[0, 0, 0, (a * 255.0) as u8]);
                    }
                    Look::Segmentation { alpha, selected_alpha, selected, .. } => {
                        let id = match value {
                            ng_core::data_type::Scalar::Uint(x) => x,
                            ng_core::data_type::Scalar::Int(x) => x as u64,
                            ng_core::data_type::Scalar::Float(x) => x as u64,
                        };
                        if id == 0 {
                            continue;
                        }
                        let c = *colours.entry(id).or_insert_with(|| hash.as_ref().map_or([1.0; 3], |h| h.compute(id)));
                        let a = if selected.contains(&id) { *selected_alpha } else { *alpha };
                        if a <= 0.0 {
                            continue;
                        }
                        rgba[o..o + 4].copy_from_slice(&[(c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8, (a * 255.0) as u8]);
                    }
                }
            }
        }
        for (si, n) in noting.into_iter().enumerate() {
            if let Some((g, p)) = n {
                note(&mut asked_at, g, p, si == want);
            }
        }
        for (at, p) in asked_at {
            let e = self.wanted.entry(key_of(at)).or_insert(p);
            *e = e.max(p);
        }
        Composed { rgba, complete, scale: want }
    }

    /// The value at `p` (nm), from the finest scale held there.
    pub fn value_at(&self, p: [f64; 3]) -> Option<u64> {
        let dtype = self.volume.data_type;
        for si in 0..self.sources().len() {
            let s = &self.sources()[si];
            let (key, size, local) = self.locate(si, &self.voxel(s, p))?;
            if let Some(c) = self.chunks.get(&key) {
                let cs: Vec<u64> = (0..size.len()).map(|d| c.size.get(d).copied().unwrap_or(size[d]) as u64).collect();
                let v = c.read(dtype, Self::index(&cs, &local));
                return Some(match v {
                    ng_core::data_type::Scalar::Uint(x) => x,
                    ng_core::data_type::Scalar::Int(x) => x as u64,
                    ng_core::data_type::Scalar::Float(x) => x as u64,
                });
            }
        }
        None
    }

    /// Ask for what the pictures composed since the last call want: one
    /// frame of the chunk manager (what is no longer wanted is let go).
    pub fn fetch(&mut self) {
        let asked = std::mem::take(&mut self.wanted);
        self.chunks.begin_frame();
        for (k, p) in &asked {
            let _ = self.chunks.request(k, *p);
        }
        let sources: Vec<VolumeSource> = self.sources().to_vec();
        self.chunks.end_frame(|(si, grid): &Key| {
            let s = sources[*si].clone();
            let grid = grid.clone();
            Box::pin(async move {
                let c = ng_datasource::chunk::read_chunk(&s, &grid).await?;
                let n = c.memory_bytes.max(c.data.len());
                Ok((c, n))
            })
        });
        let _ = State::<()>::Queued;
    }

    /// Segment `id`'s mesh from the layer's own meshes (none if it has
    /// none), in the source's physical nm: positions, triangles.
    pub async fn mesh(&self, id: u64) -> Result<Option<(Vec<f32>, Vec<u32>)>> {
        self.mesh_within(id, MESH_BYTES).await
    }

    /// [`mesh`](Self::mesh), a multi-resolution one read at its finest level
    /// whose fragments come to `max_bytes` at most (else its coarsest): a
    /// cell seen small, or many at once, read coarse and fast (each level is
    /// about a quarter of the one finer); one looked at closely, finer.
    pub async fn mesh_within(&self, id: u64, max_bytes: f64) -> Result<Option<(Vec<f32>, Vec<u32>)>> {
        let Some(src) = &self.meshes else { return Ok(None) };
        let m = match &src.multiscale {
            Some(ms) => multiscale_mesh(src, ms, id, max_bytes).await?,
            None => {
                let m = ng_datasource::mesh::load(src, id).await?;
                (m.positions, m.indices)
            }
        };
        // its own space → the model's (`to_model`, column-major) → nm
        let t = &src.to_model;
        let pos = m
            .0
            .as_chunks::<3>().0.iter()
            .flat_map(|p| {
                let (x, y, z) = (p[0] as f64, p[1] as f64, p[2] as f64);
                std::array::from_fn::<f32, 3, _>(|r| ((t[r] * x + t[4 + r] * y + t[8 + r] * z + t[12 + r]) * self.model_nm.get(self.spatial[r]).copied().unwrap_or(1.0)) as f32)
            })
            .collect();
        Ok(Some((pos, m.1)))
    }
}

/// Fragment bytes a whole segment is read at, at most, by [`Slicer::mesh`]
/// (its finest level within them; else its coarsest): a cell of a cortical
/// sample is drawn whole, not as neuroglancer's view-dependent levels
/// ([`Slicer::mesh_within`] for another budget).
const MESH_BYTES: f64 = 3e6;

/// A multi-resolution mesh (`neuroglancer_multilod_draco`) of segment
/// `id`, whole at one level of detail: its manifest (in the shards, or
/// `<id>.index`), each row's level from the octree (the root, the last row,
/// the coarsest), the level's fragments read and decoded, placed in the
/// mesh's stored space as ng-viewer places them.
async fn multiscale_mesh(src: &ng_datasource::mesh::MeshSource, ms: &ng_datasource::multiscale_mesh::MultiscaleInfo, id: u64, max_bytes: f64) -> Result<(Vec<f32>, Vec<u32>)> {
    use ng_datasource::multiscale_mesh as mm;
    let (bytes, shard) = match ms.sharding {
        Some(sharding) => match ng_datasource::sharded::read_with_shard_info(&src.location, &sharding, id as u128).await? {
            Some((b, info)) => (b, Some(info)),
            None => return Ok((vec![], vec![])),
        },
        None => match src.location.read(&format!("{id}.index"), ng_kvstore::ByteRange::Full).await? {
            Some(b) => (b, None),
            None => return Ok((vec![], vec![])),
        },
    };
    let mut manifest = mm::parse_manifest(&bytes, ms.lod_scale_multiplier)?;
    manifest.shard = shard;
    let rows = manifest.octree.len() / 5;
    if rows == 0 {
        return Ok((vec![], vec![]));
    }
    let mut lod = vec![u32::MAX; rows];
    let mut stack = vec![(rows - 1, manifest.lod_scales.len().saturating_sub(1) as u32)];
    while let Some((r, l)) = stack.pop() {
        if lod[r] != u32::MAX {
            continue;
        }
        lod[r] = l;
        let (begin, end) = (manifest.octree[r * 5 + 3] as usize, (manifest.octree[r * 5 + 4] & 0x7fff_ffff) as usize);
        if l > 0 {
            for c in begin..end.min(rows) {
                stack.push((c, l - 1));
            }
        }
    }
    let size = |r: usize| manifest.offsets[r + 1] - manifest.offsets[r];
    // the levels stored, and their bytes
    let levels = lod.iter().copied().filter(|&l| l != u32::MAX).max().map_or(0, |m| m + 1);
    let bytes_at = |l: u32| (0..rows).filter(|&r| lod[r] == l).map(size).sum::<f64>();
    let stored: Vec<u32> = (0..levels).filter(|&l| bytes_at(l) > 0.0).collect();
    let Some(&level) = stored.iter().find(|&&l| bytes_at(l) <= max_bytes).or(stored.last()) else { return Ok((vec![], vec![])) };
    let reads = (0..rows).filter(|&r| lod[r] == level && size(r) > 0.0).map(|row| {
        let (path, offset, length) = manifest.fragment_range(id, row);
        let location = src.location.clone();
        async move { (row, ng_datasource::sharded::read_batched(&location, &path, offset, length).await) }
    });
    let (mut positions, mut indices) = (vec![], vec![]);
    for (row, read) in futures::future::join_all(reads).await {
        let Some(bytes) = read? else { continue };
        let f = mm::decode_fragment(&bytes, ms.vertex_quantization_bits, level > 0)?;
        // `uFragmentOrigin` + `uFragmentShape` × the stored fraction
        let scale = (1u64 << level) as f64;
        let o = &manifest.octree[row * 5..row * 5 + 3];
        let origin: [f64; 3] = std::array::from_fn(|i| manifest.grid_origin[i] as f64 + o[i] as f64 * manifest.chunk_shape[i] as f64 * scale + manifest.vertex_offsets[level as usize * 3 + i] as f64);
        let shape: [f64; 3] = std::array::from_fn(|i| manifest.chunk_shape[i] as f64 * scale);
        let base = (positions.len() / 3) as u32;
        positions.extend(f.positions.as_chunks::<3>().0.iter().flat_map(|v| std::array::from_fn::<f32, 3, _>(|i| (origin[i] + shape[i] * v[i] as f64) as f32)));
        indices.extend(f.indices.iter().map(|i| i + base));
    }
    Ok((positions, indices))
}

/// The inverse of an `n × n` matrix (column-major), by Gauss–Jordan; the
/// identity when it has none.
fn invert(m: &[f64], n: usize) -> Vec<f64> {
    let at = |r: usize, c: usize| m.get(n * c + r).copied().unwrap_or(0.0);
    let mut a: Vec<Vec<f64>> = (0..n).map(|r| (0..2 * n).map(|c| if c < n { at(r, c) } else if c - n == r { 1.0 } else { 0.0 }).collect()).collect();
    for col in 0..n {
        let Some(piv) = (col..n).max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs())) else { break };
        if a[piv][col].abs() < 1e-12 {
            return (0..n * n).map(|i| if i % (n + 1) == 0 { 1.0 } else { 0.0 }).collect();
        }
        a.swap(col, piv);
        let d = a[col][col];
        for x in a[col].iter_mut() {
            *x /= d;
        }
        for r in 0..n {
            if r != col {
                let f = a[r][col];
                if f != 0.0 {
                    let pr = a[col].clone();
                    for (x, y) in a[r].iter_mut().zip(pr) {
                        *x -= f * y;
                    }
                }
            }
        }
    }
    let mut out = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            out[n * c + r] = a[r][n + c];
        }
    }
    out
}
