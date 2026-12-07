//! A NIfTI held in memory is served in bricks (`nifti::BRICK` voxels along
//! each spatial axis, channels whole): each brick holds exactly the voxels
//! of its box, so the bricks together are the volume.

use ng_datasource::chunk::read_chunk;
use ng_datasource::model::ChunkSourceParams;

/// A NIfTI-1 of `dims` (x, y, z, c) uint16 voxels, each its own index.
fn nifti(dims: [u16; 4]) -> Vec<u8> {
    let mut h = vec![0u8; 352];
    h[0..4].copy_from_slice(&348i32.to_le_bytes());
    let d: [i16; 8] = [4, dims[0] as i16, dims[1] as i16, dims[2] as i16, dims[3] as i16, 1, 1, 1];
    for (i, v) in d.iter().enumerate() {
        h[40 + 2 * i..42 + 2 * i].copy_from_slice(&v.to_le_bytes());
    }
    h[70..72].copy_from_slice(&512i16.to_le_bytes()); // uint16
    h[72..74].copy_from_slice(&16i16.to_le_bytes());
    let pix: [f32; 8] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    for (i, v) in pix.iter().enumerate() {
        h[76 + 4 * i..80 + 4 * i].copy_from_slice(&v.to_le_bytes());
    }
    h[108..112].copy_from_slice(&352f32.to_le_bytes());
    h[344..348].copy_from_slice(b"n+1\0");
    let n: usize = dims.iter().map(|&v| v as usize).product();
    for i in 0..n {
        h.extend_from_slice(&(i as u16).to_le_bytes());
    }
    h
}

#[test]
fn bricks_together_are_the_volume() {
    let dims = [70u16, 5, 3, 2];
    let source = ng_datasource::nifti::load(&nifti(dims)).unwrap().data_source("memory://test.nii");
    let volume = source
        .subsources
        .iter()
        .find_map(|e| match &e.subsource {
            ng_datasource::model::Subsource::Volume(v) => Some(v.clone()),
            _ => None,
        })
        .expect("a volume");
    let s = &volume.sources[0][0];
    assert!(matches!(s.params, ChunkSourceParams::Nifti { data: Some(_), .. }));
    assert_eq!(s.spec.chunk_data_size, vec![ng_datasource::nifti::BRICK, 5, 3, 2]);
    let full = [70usize, 5, 3, 2];
    let mut seen = vec![false; full.iter().product()];
    for gx in 0..s.spec.grid_shape()[0] {
        let c = futures::executor::block_on(read_chunk(s, &[gx, 0, 0, 0])).unwrap();
        let size: Vec<usize> = c.size.iter().map(|&v| v as usize).collect();
        let voxels = c.voxels();
        assert_eq!(voxels.len(), size.iter().product::<usize>() * 2);
        for (k, v) in voxels.as_chunks::<2>().0.iter().enumerate() {
            let local = [k % size[0], k / size[0] % size[1], k / (size[0] * size[1]) % size[2], k / (size[0] * size[1] * size[2])];
            let g = [c.origin[0] as usize + local[0], local[1], local[2], local[3]];
            let index = g[0] + full[0] * (g[1] + full[1] * (g[2] + full[2] * g[3]));
            assert_eq!(u16::from_le_bytes([v[0], v[1]]) as usize, index, "brick {gx}, voxel {local:?}");
            seen[index] = true;
        }
    }
    assert!(seen.iter().all(|&s| s), "every voxel in some brick");
}

/// A gzipped file under `|gzip:`: inflated as a decode job (a worker's, in a
/// browser) from the compressed bytes, to the same volume.
#[test]
fn a_gzipped_file_inflates_as_a_decode_job() {
    use std::io::Write;
    let plain = nifti([10, 4, 3, 1]);
    let mut gz = flate2::write::GzEncoder::new(vec![], flate2::Compression::fast());
    gz.write_all(&plain).unwrap();
    ng_kvstore::memory().insert("bricks-test.nii.gz", gz.finish().unwrap());
    let location = ng_kvstore::parse_pipeline("memory://bricks-test.nii.gz|gzip:").unwrap();
    assert!(location.gzip_source().is_some());
    let source = futures::executor::block_on(ng_datasource::nifti::get(&location, "memory://bricks-test.nii.gz|gzip:")).unwrap();
    let expected = ng_datasource::nifti::load(&plain).unwrap().data_source("memory://bricks-test.nii.gz|gzip:");
    assert_eq!(source.canonical_url, expected.canonical_url);
    let volume = |s: &ng_datasource::model::DataSource| {
        s.subsources.iter().find_map(|e| match &e.subsource {
            ng_datasource::model::Subsource::Volume(v) => Some(v.sources[0][0].spec.chunk_data_size.clone()),
            _ => None,
        })
    };
    assert_eq!(volume(&source), volume(&expected));
}

#[test]
fn a_file_kept_whole_loads_as_a_copy_does() {
    // the header cut off in place (`load_owned`): the same voxels and the
    // same placement as `load`'s copy
    let file = nifti([9, 4, 3, 2]);
    let copy = ng_datasource::nifti::load(&file).unwrap();
    let kept = ng_datasource::nifti::load_owned(file).unwrap();
    assert_eq!(kept.voxels(), copy.voxels());
    assert!(kept.offset >= 348, "the header kept before the voxels, not moved");
    assert_eq!(kept.info.transform, copy.info.transform);
    assert_eq!(kept.info.volume_size, copy.info.volume_size);
}

#[test]
fn a_brick_is_a_view_onto_the_volume() {
    // nothing copied: the brick holds no bytes of its own, reads its voxels
    // through the volume, and gives them up whole for an upload
    let dims = [70u16, 5, 3, 2];
    let source = ng_datasource::nifti::load(&nifti(dims)).unwrap().data_source("memory://test.nii");
    let volume = source
        .subsources
        .iter()
        .find_map(|e| match &e.subsource {
            ng_datasource::model::Subsource::Volume(v) => Some(v.clone()),
            _ => None,
        })
        .unwrap();
    let src = &volume.sources[0][0];
    let c = futures::executor::block_on(read_chunk(src, &[1, 0, 0, 0])).unwrap();
    assert!(c.view.is_some() && c.data.is_empty() && c.held_bytes() == 0);
    let (sx, sy, sz) = (c.size[0] as usize, c.size[1] as usize, c.size[2] as usize);
    // voxel (x, y, z, ch) of the brick is the volume's (BRICK + x, y, z, ch): its index there
    let b = ng_datasource::nifti::BRICK as usize;
    let at = |x: usize, y: usize, z: usize, ch: usize| ((b + x) + 70 * (y + 5 * (z + 3 * ch))) as u64;
    let voxels = c.voxels();
    for (x, y, z, ch) in [(0, 0, 0, 0), (5, 4, 2, 1), (3, 1, 2, 0)] {
        let i = x + sx * (y + sy * (z + sz * ch));
        assert_eq!(c.read(ng_core::DataType::Uint16, i), ng_core::data_type::Scalar::Uint(at(x, y, z, ch)), "read at {i}");
        assert_eq!(u16::from_le_bytes([voxels[2 * i], voxels[2 * i + 1]]) as u64, at(x, y, z, ch), "voxels at {i}");
    }
}
