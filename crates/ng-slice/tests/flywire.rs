//! A cross-section of FlyWire's EM and its neurons, composed on the CPU.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use ng_slice::{Look, Plane, Slicer};

fn ppm(path: &str, w: usize, h: usize, rgba: &[u8]) {
    let mut out = format!("P6 {w} {h} 255\n").into_bytes();
    for p in rgba.as_chunks::<4>().0 {
        let a = p[3] as u32;
        // over white
        out.extend(p[..3].iter().map(|&c| ((c as u32 * a + 255 * (255 - a)) / 255) as u8));
    }
    std::fs::write(path, out).unwrap();
}

fn settle(s: &mut Slicer, plane: &Plane, look: &Look, secs: u64) -> ng_slice::Composed {
    let start = Instant::now();
    loop {
        let c = s.compose(plane, look);
        s.fetch();
        if c.complete || start.elapsed() > Duration::from_secs(secs) {
            return c;
        }
        std::thread::sleep(Duration::from_millis(200));
        s.poll();
    }
}

#[test]
#[ignore = "reads FlyWire's buckets"]
fn flywire_em_and_neurons_cut_across_the_brain() {
    let (w, h) = (256usize, 160usize);
    // the middle of FlyWire's brain box, 512 nm a pixel, its xy (as imaged)
    let centre = [81_600.0 + 865_600.0 / 2.0, 23_040.0 + 450_560.0 / 2.0, 640.0 + 281_840.0 / 2.0];
    let px = 2048.0;
    let plane = Plane {
        origin_nm: [centre[0] - px * w as f64 / 2.0, centre[1] - px * h as f64 / 2.0, centre[2]],
        u_nm: [px, 0.0, 0.0],
        v_nm: [0.0, px, 0.0],
        width: w,
        height: h,
    };
    let mut em = futures::executor::block_on(Slicer::open("precomputed://gs://flywire_em/aligned/v1")).expect("the EM");
    eprintln!("EM scales (nm): {:?}", &em.scales_nm()[..em.scales_nm().len().min(4)]);
    let look = Look::Image { range: None, invert: false, empty_above: Some(240.0 / 255.0), empty_below: None, cut: None, opacity: 1.0 };
    let c = settle(&mut em, &plane, &look, 120);
    let drawn = c.rgba.as_chunks::<4>().0.iter().filter(|p| p[3] > 0).count();
    eprintln!("EM: scale {}, complete {}, {drawn} of {} px", c.scale, c.complete, w * h);
    ppm("/tmp/ng_slice_em.ppm", w, h, &c.rgba);
    assert!(c.complete && drawn > w * h / 4, "the EM drawn");

    let mut seg = futures::executor::block_on(Slicer::open("precomputed://gs://flywire_v141_m783")).expect("the neurons");
    let look = Look::Segmentation { alpha: 0.6, selected_alpha: 1.0, selected: HashSet::new(), seed: 0 };
    let c = settle(&mut seg, &plane, &look, 120);
    let drawn = c.rgba.as_chunks::<4>().0.iter().filter(|p| p[3] > 0).count();
    eprintln!("segments: scale {}, complete {}, {drawn} px", c.scale, c.complete);
    ppm("/tmp/ng_slice_seg.ppm", w, h, &c.rgba);
    let id = seg.value_at(centre);
    eprintln!("at the centre: {id:?}");
    assert!(drawn > w * h / 10, "neurons drawn");
}

#[test]
#[ignore = "reads EBRAINS"]
fn the_ccf_template_over_https() {
    let mut s = futures::executor::block_on(Slicer::open("precomputed://https://neuroglancer.humanbrainproject.eu/precomputed/AMBA/templates/v3/stpt")).expect("the template");
    let (lo, hi) = s.bounds_nm().expect("bounds");
    eprintln!("bounds {lo:?} {hi:?}, scales {:?}", s.scales_nm());
    let c: [f64; 3] = std::array::from_fn(|k| (lo[k] + hi[k]) / 2.0);
    let px = 50_000.0;
    let plane = Plane { origin_nm: [c[0] - px * 128.0, c[1] - px * 128.0, c[2]], u_nm: [px, 0.0, 0.0], v_nm: [0.0, px, 0.0], width: 256, height: 256 };
    let look = Look::Image { range: None, invert: false, empty_above: None, empty_below: None, cut: None, opacity: 1.0 };
    let start = Instant::now();
    let c = loop {
        let c = s.compose(&plane, &look);
        s.fetch();
        if c.complete || start.elapsed() > Duration::from_secs(60) {
            break c;
        }
        std::thread::sleep(Duration::from_millis(200));
        s.poll();
    };
    let drawn = c.rgba.as_chunks::<4>().0.iter().filter(|p| p[3] > 0).count();
    eprintln!("scale {}, complete {}, {drawn} px, in flight {}, error {:?}", c.scale, c.complete, s.in_flight(), s.last_error());
    assert!(drawn > 1000);
}

#[test]
#[ignore = "reads the male CNS and LINC"]
fn male_cns_and_linc_hb2() {
    for (url, px) in [("precomputed://gs://flyem-male-cns/em/em-clahe-jpeg", 2400.0), ("zarr3://https://dandiarchive.s3.amazonaws.com/zarr/53e4e1bf-d6a7-4346-9fc8-e500aad10b33/", 300_000.0)] {
        let mut s = futures::executor::block_on(Slicer::open(url)).expect(url);
        let (lo, hi) = s.bounds_nm().expect("bounds");
        eprintln!("{url}: bounds {lo:?} {hi:?}\n  dims {:?}\n  scales {:?}", s.dimensions(), &s.scales_nm()[..s.scales_nm().len().min(8)]);
        let c: [f64; 3] = std::array::from_fn(|k| (lo[k] + hi[k]) / 2.0);
        let plane = Plane { origin_nm: [c[0] - px * 128.0, c[1] - px * 128.0, c[2]], u_nm: [px, 0.0, 0.0], v_nm: [0.0, px, 0.0], width: 256, height: 256 };
        let look = Look::Image { range: None, invert: false, empty_above: None, empty_below: None, cut: None, opacity: 1.0 };
        let start = Instant::now();
        let c = loop {
            let c = s.compose(&plane, &look);
            s.fetch();
            if c.complete || start.elapsed() > Duration::from_secs(90) {
                break c;
            }
            std::thread::sleep(Duration::from_millis(200));
            s.poll();
        };
        let drawn = c.rgba.as_chunks::<4>().0.iter().filter(|p| p[3] > 0).count();
        eprintln!("  scale {}, complete {}, {drawn} px, error {:?}", c.scale, c.complete, s.last_error());
    }
}
