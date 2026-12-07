//! What a session's loading and frames cost, and the budget that keeps chunks
//! arriving together from stalling a frame.

/// Totals since the first frame with a layer. Times are from the viewer's
/// clock (ms), so all but the counts stay 0 without one.
#[derive(Debug, Clone, Copy, Default)]
pub struct Perf {
    /// From the first frame with a layer to the first chunk uploaded.
    pub first_tile_ms: Option<f64>,
    /// To the first frame with nothing loading or waiting to upload.
    pub loaded_ms: Option<f64>,
    pub frames: u64,
    /// CPU time spent in frames: in all, and in the longest.
    pub frame_ms: f64,
    pub worst_frame_ms: f64,
    pub uploads: u64,
    pub upload_bytes: u64,
    /// Upload time: laying the voxels out, then handing them to the GPU.
    pub prep_ms: f64,
    pub gpu_ms: f64,
    /// Most upload time in one frame.
    pub worst_upload_frame_ms: f64,
    /// Uploads of compressed segmentation, for the shader to decode.
    pub compressed_uploads: u64,
    /// Uploads put off to a later frame.
    pub deferred: u64,
    /// Textures dropped to stay within `gpuMemoryLimit`.
    pub evicted: u64,
    /// The longest frame's parts (ms): the caches polled, the panels drawn
    /// (slices, the 3D view, uploads among them), submitted, and the
    /// downloads asked for — what a stall was spent on.
    pub parts: [f64; 4],
}

/// Upload time a frame may spend (ms). A frame always gets one upload, so
/// chunks keep arriving however long each takes.
pub const UPLOAD_BUDGET_MS: f64 = 4.0;

/// Bytes a frame may upload, besides its time. A browser's `writeTexture`
/// returns at once while its buffer to the GPU process has room, so the
/// time budget let many through — then one waited for that buffer to drain
/// (120–230 ms, LINC's direction map opening). Under this, the uploads stay
/// within what the transfer takes in a frame. A frame still always gets one.
pub const UPLOAD_BUDGET_BYTES: usize = 4 << 20;

/// This frame's uploads.
#[derive(Debug, Default)]
pub(crate) struct Uploads {
    pub(crate) perf: Perf,
    started: Option<f64>,
    frame_start: f64,
    frame_upload_ms: f64,
    frame_upload_bytes: usize,
    frame_count: u32,
    /// Chunks waited this frame: another frame must follow.
    pub(crate) deferred: bool,
}

impl Uploads {
    pub(crate) fn begin_frame(&mut self, now: Option<f64>, has_layer: bool) {
        self.frame_upload_ms = 0.0;
        self.frame_upload_bytes = 0;
        self.frame_count = 0;
        self.deferred = false;
        if let Some(now) = now {
            self.frame_start = now;
            if has_layer && self.started.is_none() {
                self.started = Some(now);
            }
        }
    }

    pub(crate) fn end_frame(&mut self, now: Option<f64>, loading: bool) {
        self.perf.frames += 1;
        let Some(now) = now else { return };
        let ms = now - self.frame_start;
        self.perf.frame_ms += ms;
        self.perf.worst_frame_ms = self.perf.worst_frame_ms.max(ms);
        self.perf.worst_upload_frame_ms = self.perf.worst_upload_frame_ms.max(self.frame_upload_ms);
        if let (Some(start), true, None) = (self.started, !loading && self.perf.uploads > 0, self.perf.loaded_ms) {
            self.perf.loaded_ms = Some(now - start);
        }
    }

    /// Keeps a frame's parts if it is the longest yet.
    pub(crate) fn time_parts(&mut self, parts: [f64; 4]) {
        if parts.iter().sum::<f64>() > self.perf.parts.iter().sum::<f64>() {
            self.perf.parts = parts;
        }
    }

    /// Whether a chunk may upload now. Without a clock there is nothing to
    /// budget by, and every chunk may.
    pub(crate) fn allow(&mut self, timed: bool) -> bool {
        if !timed || self.frame_count == 0 || (self.frame_upload_ms < UPLOAD_BUDGET_MS && self.frame_upload_bytes < UPLOAD_BUDGET_BYTES) {
            return true;
        }
        self.deferred = true;
        self.perf.deferred += 1;
        false
    }

    /// Counts an upload that took `prep` then `gpu` ms.
    pub(crate) fn uploaded(&mut self, bytes: usize, prep: f64, gpu: f64, now: Option<f64>) {
        self.frame_count += 1;
        self.frame_upload_ms += prep + gpu;
        self.frame_upload_bytes += bytes;
        self.perf.uploads += 1;
        self.perf.upload_bytes += bytes as u64;
        self.perf.prep_ms += prep;
        self.perf.gpu_ms += gpu;
        if let (None, Some(start), Some(now)) = (self.perf.first_tile_ms, self.started, now) {
            self.perf.first_tile_ms = Some(now - start);
        }
    }
}

/// Which of `textures` (last used, bytes) to drop to fit `limit`: the least
/// recently used first, and none used in `frame`, which it is drawing.
pub(crate) fn over_limit(textures: &[(u64, usize)], limit: usize, frame: u64) -> Vec<usize> {
    let mut used: usize = textures.iter().map(|t| t.1).sum();
    if used <= limit {
        return vec![];
    }
    let mut order: Vec<usize> = (0..textures.len()).filter(|&i| textures[i].0 < frame).collect();
    order.sort_by_key(|&i| textures[i].0);
    let mut out = vec![];
    for i in order {
        if used <= limit {
            break;
        }
        used -= textures[i].1;
        out.push(i);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_uploads_until_its_budget_is_spent_but_at_least_once() {
        let mut u = Uploads::default();
        u.begin_frame(Some(0.0), true);
        assert!(u.allow(true));
        u.uploaded(10, 90.0, 10.0, Some(100.0));
        assert!(!u.allow(true), "over budget");
        assert!(u.deferred);
        assert_eq!(u.perf.deferred, 1);
        assert!(u.allow(false), "nothing to time by: never put off");

        u.begin_frame(Some(200.0), true);
        assert!(!u.deferred);
        assert!(u.allow(true), "the next frame gets one, however long the last took");
        u.uploaded(10, 1.0, 1.0, Some(202.0));
        assert!(u.allow(true), "under budget");
    }

    #[test]
    fn a_frame_stops_at_its_bytes_however_fast_the_calls_return() {
        let mut u = Uploads::default();
        u.begin_frame(Some(0.0), true);
        // each write returns at once (the browser queues it), 1.5 MB each
        for k in 0..2 {
            assert!(u.allow(true), "upload {k}");
            u.uploaded(3 << 19, 0.1, 0.1, Some(1.0));
        }
        assert!(u.allow(true), "3 MB so far: under the bytes");
        u.uploaded(3 << 19, 0.1, 0.1, Some(1.0));
        assert!(!u.allow(true), "4.5 MB: over the bytes, though well inside the time");
        u.begin_frame(Some(16.0), true);
        assert!(u.allow(true), "the next frame starts afresh");
    }

    #[test]
    fn loading_is_timed_from_the_first_frame_with_a_layer() {
        let mut u = Uploads::default();
        u.begin_frame(Some(1.0), false);
        u.end_frame(Some(2.0), false);
        u.begin_frame(Some(10.0), true);
        u.uploaded(4, 1.0, 1.0, Some(15.0));
        u.end_frame(Some(16.0), true);
        assert_eq!(u.perf.first_tile_ms, Some(5.0));
        assert_eq!(u.perf.loaded_ms, None, "still loading");
        u.begin_frame(Some(20.0), true);
        u.end_frame(Some(30.0), false);
        assert_eq!(u.perf.loaded_ms, Some(20.0));
        assert_eq!(u.perf.worst_frame_ms, 10.0);
        u.begin_frame(Some(40.0), true);
        u.end_frame(Some(41.0), false);
        assert_eq!(u.perf.loaded_ms, Some(20.0), "the first time only");
    }

    #[test]
    fn textures_go_oldest_first_and_never_those_in_use() {
        let t = [(5, 10), (9, 10), (1, 10), (7, 10)];
        assert!(over_limit(&t, 40, 9).is_empty());
        assert_eq!(over_limit(&t, 25, 9), [2, 0]);
        // Frame 9's own stays, even over the limit.
        assert_eq!(over_limit(&t, 0, 9), [2, 0, 3]);
    }
}
