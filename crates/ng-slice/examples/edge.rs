//! Temporary: values across the border of two neighbouring tiles.
use ng_slice::{Look, Plane, Slicer};
fn main() {
    let urls: Vec<String> = std::env::args().skip(1).collect();
    let mut ss: Vec<Slicer> = urls.iter().map(|u| futures::executor::block_on(Slicer::open(u)).unwrap()).collect();
    for s in &ss { let (lo, hi) = s.bounds_nm().unwrap(); eprintln!("bounds y {:.0}..{:.0} µm", lo[1] / 1000.0, hi[1] / 1000.0); }
    let (lo, hi) = ss[0].bounds_nm().unwrap();
    let z = (lo[0] + hi[0]) / 2.0;
    let x = (lo[2] + hi[2]) * 0.45;
    // a plane across the border at fine detail, so its chunks are read
    let px = 10_000.0;
    let plane = Plane { origin_nm: [z, 5_500_000.0, x - 256.0 * px], u_nm: [0.0, px / 4.0, 0.0], v_nm: [0.0, 0.0, px], width: 1024, height: 512 };
    let look = Look::Image { range: None, invert: false, empty_above: None, empty_below: None, cut: None, opacity: 1.0 };
    for s in ss.iter_mut() { for _ in 0..200 { let o = s.compose(&plane, &look); if o.complete { break; } s.fetch(); std::thread::sleep(std::time::Duration::from_millis(50)); s.poll(); } }
    for y in (5_800..8_200).step_by(50) {
        let p = [z, y as f64 * 1000.0, x];
        let v: Vec<String> = ss.iter().map(|s| s.value_at(p).map_or("-".into(), |v| v.to_string())).collect();
        eprintln!("y {y} µm: {}", v.join("  "));
    }
}
