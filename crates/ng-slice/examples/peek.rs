//! Temporary: a volume's bounds and scales, a plane through its middle (each
//! of its three axes' planes) saved as PNG, and the values there.
use ng_slice::{Look, Plane, Slicer};

fn main() {
    let url = std::env::args().nth(1).unwrap();
    let out = std::env::args().nth(2).unwrap();
    let mut s = futures::executor::block_on(Slicer::open(&url)).unwrap();
    let (lo, hi) = s.bounds_nm().unwrap();
    eprintln!("bounds nm {lo:?} .. {hi:?}; size µm {:?}", (0..3).map(|k| ((hi[k] - lo[k]) / 1000.0).round()).collect::<Vec<_>>());
    eprintln!("scales nm {:?}", s.scales_nm().iter().map(|v| v.map(|x| x.round())).collect::<Vec<_>>());
    eprintln!("dims {:?}", s.dimensions());
    let c: [f64; 3] = std::array::from_fn(|k| (lo[k] + hi[k]) / 2.0);
    let n = 512usize;
    for (name, a, b) in [("xy", 0, 1), ("xz", 0, 2), ("yz", 1, 2)] {
        let span = (hi[a] - lo[a]).max(hi[b] - lo[b]);
        let px = span / n as f64;
        let mut u = [0.0; 3];
        u[a] = px;
        let mut v = [0.0; 3];
        v[b] = px;
        let mut origin = c;
        origin[a] = c[a] - span / 2.0;
        origin[b] = c[b] - span / 2.0;
        let plane = Plane { origin_nm: origin, u_nm: u, v_nm: v, width: n, height: n };
        let look = Look::Image { range: None, invert: false, empty_above: None, empty_below: None, cut: None, opacity: 1.0 };
        for _ in 0..400 {
            let o = s.compose(&plane, &look);
            if o.complete { break; }
            s.fetch();
            std::thread::sleep(std::time::Duration::from_millis(50));
            s.poll();
        }
        let mut vals: Vec<u64> = vec![];
        for j in (0..n).step_by(2) { for i in (0..n).step_by(2) {
            let p: [f64; 3] = std::array::from_fn(|k| origin[k] + u[k] * i as f64 + v[k] * j as f64);
            if let Some(x) = s.value_at(p) { vals.push(x); }
        } }
        vals.sort();
        let q = |f: f64| vals.get(((vals.len() as f64 - 1.0) * f) as usize).copied().unwrap_or(0);
        eprintln!("{name}: {} samples; p1 {} p10 {} p50 {} p90 {} p99 {} p99.9 {}", vals.len(), q(0.01), q(0.1), q(0.5), q(0.9), q(0.99), q(0.999));
        // grey between p1 and p99.5
        let (lo_v, hi_v) = (q(0.01) as f64, q(0.995) as f64);
        let look = Look::Image { range: Some([lo_v, hi_v]), invert: false, empty_above: None, empty_below: None, cut: None, opacity: 1.0 };
        let o = s.compose(&plane, &look);
        let mut pgm = format!("P5 {n} {n} 255\n").into_bytes();
        pgm.extend(o.rgba.chunks(4).map(|p| p[0]));
        std::fs::write(format!("{out}_{name}.pgm"), pgm).unwrap();
    }
}
