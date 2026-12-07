//! `Viewer::defer_hidden_sources`: a layer hidden when a state is restored
//! opens nothing until it is shown; then its sources load as the others did.
//! Off (the default), every layer's sources load, as in neuroglancer. Skips
//! without a GPU.

use std::sync::Arc;

use ng_chunk::ThreadPool;
use ng_viewer::host::Loader;
use ng_viewer::Viewer;

fn state() -> serde_json::Value {
    let fixtures = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    serde_json::json!({
        "dimensions": { "x": [4e-9, "m"], "y": [4e-9, "m"], "z": [4e-8, "m"] },
        "layers": [
            { "type": "image", "name": "shown", "source": format!("precomputed://file://{fixtures}/image") },
            { "type": "image", "name": "hidden", "visible": false, "source": format!("precomputed://file://{fixtures}/image") }
        ]
    })
}

#[test]
fn a_hidden_layer_loads_its_sources_once_shown() {
    let Some(gpu) = threers::gpu::testing::context("ng-viewer deferred sources") else { return };
    let mut viewer = Viewer::new(gpu.device.clone(), gpu.queue.clone(), wgpu::TextureFormat::Rgba8Unorm, 64, 64, 1.0, Arc::new(ThreadPool::new(2)), Arc::new(|| {}));
    viewer.defer_hidden_sources = true;
    let pending = viewer.restore_state(&state()).unwrap();
    let ids: Vec<_> = viewer.layers().iter().map(|l| l.id).collect();
    assert_eq!(pending.len(), 1, "{pending:?}");
    assert_eq!(pending[0].layer, ids[0]);
    assert!(viewer.is_deferred(ids[1]) && !viewer.is_deferred(ids[0]));
    // nothing to hand over while it stays hidden
    assert!(viewer.take_shown_deferred().is_empty());
    // the shown one loaded, the hidden one not waited for
    for p in pending {
        let source = futures::executor::block_on(ng_datasource::url::get(&p.url));
        viewer.source_loaded(p.layer, p.index, source);
    }
    assert!(Loader::is_ready(&viewer));
    assert!(!viewer.layers()[1].is_ready());
    // shown: its source comes out, once
    viewer.layers_mut()[1].spec.visible = true;
    let later = viewer.take_shown_deferred();
    assert_eq!(later.len(), 1);
    assert_eq!(later[0].layer, ids[1]);
    assert!(!viewer.is_deferred(ids[1]));
    assert!(viewer.take_shown_deferred().is_empty());
}

#[test]
fn off_every_layer_loads_as_in_neuroglancer() {
    let Some(gpu) = threers::gpu::testing::context("ng-viewer deferred sources off") else { return };
    let mut viewer = Viewer::new(gpu.device.clone(), gpu.queue.clone(), wgpu::TextureFormat::Rgba8Unorm, 64, 64, 1.0, Arc::new(ThreadPool::new(2)), Arc::new(|| {}));
    assert!(!viewer.defer_hidden_sources);
    assert_eq!(viewer.restore_state(&state()).unwrap().len(), 2);
}
