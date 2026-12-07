//! HTTP(S), GCS and S3. Port of `src/kvstore/http/read.ts`:
//!
//! - 404 and 403 are "not found" (`isNotFoundError`; S3 answers 403 for an
//!   absent key). In the browser, a failed request (status 0, usually CORS) is
//!   too. Natively a transport error is reported, since there it means the
//!   server could not be reached rather than a policy refusal.
//! - A suffix range is a `HEAD` for the length and then a `Range` request, not
//!   `bytes=-N`, which forces a CORS preflight and which some servers mishandle.
//! - A redirect to `<url>/` (a directory listing) is "not found".
//! - A server that ignores `Range` and answers 200 is sliced locally.

use crate::{ByteRange, KvStore, ReadFuture};

pub struct HttpStore {
    /// No trailing `/`.
    base: String,
    /// `gs://` buckets go through the GCS JSON API.
    gcs_bucket: Option<String>,
}

impl HttpStore {
    pub fn new(base: impl Into<String>) -> Self {
        Self {
            base: base.into().trim_end_matches('/').to_owned(),
            gcs_bucket: None,
        }
    }

    /// A GCS bucket through the JSON API, as neuroglancer's `gs://` reads it.
    pub fn gcs(bucket: &str) -> Self {
        Self {
            base: "https://storage.googleapis.com".to_owned(),
            gcs_bucket: Some(bucket.to_owned()),
        }
    }

    fn object_url(&self, key: &str) -> String {
        match &self.gcs_bucket {
            // The random parameter keeps the browser from serving a cached
            // response whose CORS headers were for another origin
            // (`GcsKvStore.getObjectUrl`).
            Some(bucket) => format!(
                "https://storage.googleapis.com/storage/v1/b/{bucket}/o/{}?alt=media&neuroglancer={}",
                encode_uri_component(key),
                random_hex()
            ),
            None => format!("{}/{}", self.base, key.trim_start_matches('/')),
        }
    }
}

/// `encodeURIComponent`.
pub fn encode_uri_component(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.!~*'()".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// `encodePathForUrl` (`src/kvstore/url.ts`): `encodeURI`, then `?`, `#` and
/// `@` escaped too.
pub fn encode_path_for_url(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b";,/:&=+$-_.!~*'()".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn random_hex() -> String {
    format!("{:016x}", random_u64())
}

/// In [0, 1): a retry's jitter.
#[cfg(not(target_arch = "wasm32"))]
fn random_unit() -> f64 {
    (random_u64() >> 11) as f64 / (1u64 << 53) as f64
}

fn random_u64() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0x9E37_79B9_7F4A_7C15);
    // A splitmix64 step: distinct per call, which is all the parameter needs.
    let mut z = COUNTER.fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// `Range` header value for `[offset, offset + length)`.
fn range_header(offset: u64, length: u64) -> String {
    format!("bytes={}-{}", offset, offset + length - 1)
}

/// A ranged GET's body: a 200 means the server ignored the range and sent
/// the whole object, so the range is sliced out here (natively; in a
/// browser `fetch_range_js` cuts it out of the JS array).
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn ranged_body(status: u16, body: Vec<u8>, offset: u64, length: Option<u64>) -> Vec<u8> {
    match (status, length) {
        (200, Some(length)) => {
            let start = (offset as usize).min(body.len());
            let end = (start + length as usize).min(body.len());
            body[start..end].to_vec()
        }
        _ => body,
    }
}

impl KvStore for HttpStore {
    fn read(&self, key: &str, range: ByteRange) -> ReadFuture {
        let url = self.object_url(key);
        Box::pin(read(url, self.url(key), range))
    }

    #[cfg(target_arch = "wasm32")]
    fn read_js(&self, key: &str, range: ByteRange) -> Option<crate::JsReadFuture> {
        let url = self.object_url(key);
        Some(Box::pin(read_js(url, self.url(key), range)))
    }

    /// Merged, but cached range by range: the next session's merging will
    /// not fall the same way, and its chunks are to be found all the same.
    fn read_many(&self, key: &str, ranges: Vec<(u64, u64)>) -> crate::ReadManyFuture {
        let urls: Vec<String> = ranges.iter().map(|_| self.object_url(key)).collect();
        Box::pin(read_many(urls, self.url(key), ranges))
    }

    /// `getUrl`: what the key is called, stable across calls (caches key on
    /// it) — a bucket's `gs://bucket/key`, as `GcsKvStore` names it, not the
    /// fetched URL with its one-off parameter.
    fn url(&self, key: &str) -> String {
        match &self.gcs_bucket {
            Some(bucket) => format!("gs://{bucket}/{}", key.trim_start_matches('/')),
            None => self.object_url(key),
        }
    }
}

async fn read_many(mut urls: Vec<String>, name: String, ranges: Vec<(u64, u64)>) -> Vec<crate::ReadResult> {
    let mut out: Vec<Option<crate::ReadResult>> = ranges.iter().map(|_| None).collect();
    let mut missing = vec![];
    for (i, &(offset, length)) in ranges.iter().enumerate() {
        match cached(&name, ByteRange::Range { offset, length }).await {
            Some(bytes) => out[i] = Some(Ok(Some(bytes))),
            None => missing.push(i),
        }
    }
    let wanted: Vec<(u64, u64)> = missing.iter().map(|&i| ranges[i]).collect();
    let reads = crate::merge_ranges(&wanted);
    let fetches = reads.iter().map(|&(offset, length, _)| fetch(urls.pop().unwrap_or_default(), ByteRange::Range { offset, length }));
    let results = futures::future::join_all(fetches).await;
    for ((start, _, members), result) in reads.into_iter().zip(results) {
        match result {
            Ok(Some(bytes)) => {
                for m in members {
                    let (offset, length) = wanted[m];
                    // Clamped, as a read past a value's end is.
                    let from = ((offset - start) as usize).min(bytes.len());
                    let to = (from + length as usize).min(bytes.len());
                    let part = bytes[from..to].to_vec();
                    keep(&name, ByteRange::Range { offset, length }, &part);
                    out[missing[m]] = Some(Ok(Some(part)));
                }
            }
            Ok(None) => members.into_iter().for_each(|m| out[missing[m]] = Some(Ok(None))),
            Err(e) => {
                for m in members {
                    out[missing[m]] = Some(Err(anyhow::anyhow!("{e:#}")));
                }
            }
        }
    }
    out.into_iter().map(|r| r.unwrap_or(Ok(None))).collect()
}

// ── native ──────────────────────────────────────────────────────────────────

/// Which HTTP natively: 2 unless `NG_HTTP=1` or [`set_http_version`] says.
#[cfg(not(target_arch = "wasm32"))]
static HTTP1: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Native reads over HTTP/1.1 (`true`) or HTTP/2 where the server offers it
/// (`false`, the default; `NG_HTTP=1` in the environment starts with 1.1).
#[cfg(not(target_arch = "wasm32"))]
pub fn set_http1(http1: bool) {
    HTTP1.store(http1, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(all(not(target_arch = "wasm32"), feature = "http2"))]
fn http1() -> bool {
    static ENV: std::sync::Once = std::sync::Once::new();
    ENV.call_once(|| {
        if std::env::var("NG_HTTP").as_deref() == Ok("1") {
            set_http1(true);
        }
    });
    HTTP1.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(all(
    not(target_arch = "wasm32"),
    not(any(
        feature = "tls-rustcrypto",
        all(feature = "tls-graviola", any(target_arch = "x86_64", target_arch = "aarch64"))
    ))
))]
compile_error!(
    "https needs cryptography: enable `tls-graviola` (x86-64, aarch64) or `tls-rustcrypto` (any target)"
);

/// HTTP/1.1: one client for every request, connections (and TLS sessions)
/// kept alive and reused, as a browser does. A server gone quiet times out,
/// so it cannot hold an I/O thread for good; the read is then retried.
#[cfg(not(target_arch = "wasm32"))]
fn agent() -> &'static ureq::Agent {
    static AGENT: std::sync::OnceLock<ureq::Agent> = std::sync::OnceLock::new();
    AGENT.get_or_init(|| {
        // https in pure Rust: rustls with webpki's roots
        // graviola's cryptography where it runs and is enabled, else RustCrypto's
        #[cfg(all(feature = "tls-graviola", any(target_arch = "x86_64", target_arch = "aarch64")))]
        let crypto = rustls_graviola::default_provider();
        #[cfg(all(
            feature = "tls-rustcrypto",
            not(all(feature = "tls-graviola", any(target_arch = "x86_64", target_arch = "aarch64")))
        ))]
        let crypto = rustls_rustcrypto::provider();
        let tls = ureq::tls::TlsConfig::builder()
            .provider(ureq::tls::TlsProvider::Rustls)
            .root_certs(ureq::tls::RootCerts::WebPki)
            .unversioned_rustls_crypto_provider(std::sync::Arc::new(crypto))
            .build();
        ureq::Agent::config_builder()
            .tls_config(tls)
            .max_idle_connections(IO_THREADS)
            .max_idle_connections_per_host(IO_THREADS)
            .timeout_connect(Some(std::time::Duration::from_secs(10)))
            .timeout_recv_response(Some(std::time::Duration::from_secs(30)))
            .timeout_recv_body(Some(std::time::Duration::from_secs(30)))
            // a status is a reply here (`send` sorts them), not an error
            .http_status_as_error(false)
            .build()
            .into()
    })
}

/// rustls with a `tls-*` feature's cryptography and webpki's roots, for
/// reqwest; ALPN offers HTTP/2, then HTTP/1.1.
#[cfg(all(not(target_arch = "wasm32"), feature = "http2"))]
fn rustls_config() -> Option<rustls::ClientConfig> {
    let roots = rustls::RootCertStore { roots: webpki_roots::TLS_SERVER_ROOTS.to_vec() };
    // graviola's cryptography where it runs and is enabled, else RustCrypto's
    #[cfg(all(feature = "tls-graviola", any(target_arch = "x86_64", target_arch = "aarch64")))]
    let crypto = rustls_graviola::default_provider();
    #[cfg(all(
        feature = "tls-rustcrypto",
        not(all(feature = "tls-graviola", any(target_arch = "x86_64", target_arch = "aarch64")))
    ))]
    let crypto = rustls_rustcrypto::provider();
    let mut config = rustls::ClientConfig::builder_with_provider(std::sync::Arc::new(crypto))
        .with_safe_default_protocol_versions()
        .map_err(|e| log::warn!("no TLS for HTTP/2: {e}"))
        .ok()?
        .with_root_certificates(roots)
        .with_no_client_auth();
    config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    Some(config)
}

/// HTTP/2 connections to a host: requests go round them. One connection
/// carries a hundred requests at once but not their bytes, and hemibrain's
/// 464 requests from a cold start took 1480 ms on one, 720 on 32, against
/// 740 on HTTP/1.1's many: about as fast, and the first answer a fifth
/// sooner, with a fraction of the TLS handshakes.
#[cfg(all(not(target_arch = "wasm32"), feature = "http2"))]
const HTTP2_CONNECTIONS: usize = 32;

/// HTTP/2 clients, each its own connection to a host (ALPN decides: HTTP/1.1
/// with a server that has no HTTP/2). Windows large enough that a range of a
/// shard is not held up by flow control: hyper's adaptive window started
/// small enough to cost a tenth.
#[cfg(all(not(target_arch = "wasm32"), feature = "http2"))]
fn clients() -> &'static [reqwest::blocking::Client] {
    static CLIENTS: std::sync::OnceLock<Vec<reqwest::blocking::Client>> = std::sync::OnceLock::new();
    CLIENTS.get_or_init(|| {
        (0..HTTP2_CONNECTIONS)
            .filter_map(|_| {
                reqwest::blocking::Client::builder()
                    .use_preconfigured_tls(rustls_config()?)
                    .connect_timeout(std::time::Duration::from_secs(10))
                    .timeout(std::time::Duration::from_secs(60))
                    .http2_initial_stream_window_size(8 << 20)
                    .http2_initial_connection_window_size(64 << 20)
                    .build()
                    .map_err(|e| log::warn!("no HTTP/2 client: {e}"))
                    .ok()
            })
            .collect()
    })
}

/// Responses that came over HTTP/2 so far.
#[cfg(not(target_arch = "wasm32"))]
static HTTP2_RESPONSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many responses came over HTTP/2 so far (natively).
#[cfg(not(target_arch = "wasm32"))]
pub fn http2_responses() -> u64 {
    HTTP2_RESPONSES.load(std::sync::atomic::Ordering::Relaxed)
}

/// An answer: its status, the URL it came from (after redirects), its
/// `content-length` and `retry-after`, and its body (empty for `HEAD`).
#[cfg(not(target_arch = "wasm32"))]
struct Reply {
    status: u16,
    url: String,
    length: Option<u64>,
    body: Vec<u8>,
}

/// One request, through HTTP/2 or HTTP/1.1. Any status comes back as a
/// reply but those worth asking again, which are [`Failure::Refused`].
#[cfg(not(target_arch = "wasm32"))]
fn send(method: &str, url: &str, range: Option<String>) -> Result<Reply, Failure> {
    use anyhow::anyhow;
    let refused = |status: u16, after: Option<&str>| match status {
        429 | 500 | 502 | 503 | 504 => Some(Failure::Refused(after.and_then(|v| v.trim().parse::<f64>().ok()).map(|s| (s * 1000.0).min(30_000.0)))),
        _ => None,
    };
    #[cfg(feature = "http2")]
    if !http1() {
        if let Some(reply) = send_http2(method, url, range.clone()) {
            return reply;
        }
    }
    use ureq::ResponseExt;
    let mut request = ureq::http::Request::builder().method(method).uri(url);
    if let Some(r) = &range {
        request = request.header("Range", r);
    }
    let request = request.body(()).map_err(|e| Failure::Fatal(anyhow!("{method} {url}: {e}")))?;
    let mut response = agent().run(request).map_err(|e| Failure::Transport(anyhow!("{method} {url}: {e}")))?;
    let header = |name: &str| response.headers().get(name).and_then(|v| v.to_str().ok()).map(str::to_owned);
    let status = response.status().as_u16();
    if status >= 400 {
        if let Some(f) = refused(status, header("retry-after").as_deref()) {
            return Err(f);
        }
    }
    let final_url = response.get_uri().to_string();
    let length = header("content-length").and_then(|v| v.parse().ok());
    let mut body = Vec::new();
    if method != "HEAD" {
        // A connection lost mid-body is a transport failure like any other.
        std::io::Read::read_to_end(&mut response.body_mut().as_reader(), &mut body).map_err(|e| Failure::Transport(anyhow!("reading {url}: {e}")))?;
    }
    Ok(Reply { status, url: final_url, length, body })
}

/// [`send`] over HTTP/2 (`None` without a client to send it).
#[cfg(all(not(target_arch = "wasm32"), feature = "http2"))]
fn send_http2(method: &str, url: &str, range: Option<String>) -> Option<Result<Reply, Failure>> {
    use anyhow::anyhow;
    let clients = clients();
    if clients.is_empty() {
        return None;
    }
    let refused = |status: u16, after: Option<&str>| match status {
        429 | 500 | 502 | 503 | 504 => Some(Failure::Refused(after.and_then(|v| v.trim().parse::<f64>().ok()).map(|s| (s * 1000.0).min(30_000.0)))),
        _ => None,
    };
    Some((|| {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let client = &clients[NEXT.fetch_add(1, Ordering::Relaxed) % clients.len()];
    let mut request = client.request(method.parse().map_err(|e| Failure::Fatal(anyhow!("{method}: {e}")))?, url);
    if let Some(r) = range {
        request = request.header("range", r);
    }
    let response = request.send().map_err(|e| Failure::Transport(anyhow!("{method} {url}: {e}")))?;
    if response.version() == reqwest::Version::HTTP_2 {
        HTTP2_RESPONSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let status = response.status().as_u16();
    let header = |name: &str| response.headers().get(name).and_then(|v| v.to_str().ok()).map(str::to_owned);
    if let Some(f) = refused(status, header("retry-after").as_deref()) {
        return Err(f);
    }
    let length = header("content-length").and_then(|v| v.parse().ok());
    let final_url = response.url().to_string();
    let body = if method == "HEAD" { vec![] } else { response.bytes().map_err(|e| Failure::Transport(anyhow!("reading {url}: {e}")))?.to_vec() };
    Ok(Reply { status, url: final_url, length, body })
    })())
}

/// Threads that wait on the network (the clients block), so the chunk threads
/// do not. Volume chunks, meshes, skeletons and annotations each have a
/// limit of their own on one first-come queue: with threads to spare, one
/// kind's downloads do not wait behind another's.
#[cfg(not(target_arch = "wasm32"))]
const IO_THREADS: usize = 256;

#[cfg(not(target_arch = "wasm32"))]
type IoJob = Box<dyn FnOnce() + Send>;

#[cfg(not(target_arch = "wasm32"))]
fn io_queue() -> &'static std::sync::Mutex<std::sync::mpsc::Sender<IoJob>> {
    static QUEUE: std::sync::OnceLock<std::sync::Mutex<std::sync::mpsc::Sender<IoJob>>> = std::sync::OnceLock::new();
    QUEUE.get_or_init(|| {
        let (sender, receiver) = std::sync::mpsc::channel::<IoJob>();
        let receiver = std::sync::Arc::new(std::sync::Mutex::new(receiver));
        for i in 0..IO_THREADS {
            let receiver = receiver.clone();
            let _ = std::thread::Builder::new().name(format!("ng-http-{i}")).spawn(move || loop {
                let job = match receiver.lock().unwrap().recv() {
                    Ok(job) => job,
                    Err(_) => return,
                };
                job();
            });
        }
        std::sync::Mutex::new(sender)
    })
}

#[cfg(not(target_arch = "wasm32"))]
async fn cached(name: &str, range: ByteRange) -> Option<Vec<u8>> {
    crate::disk_cache::get(name, range)
}

#[cfg(not(target_arch = "wasm32"))]
fn keep(name: &str, range: ByteRange, bytes: &[u8]) {
    crate::disk_cache::put(name, range, bytes);
}

/// A read from the server on an I/O thread, past the cache.
#[cfg(not(target_arch = "wasm32"))]
async fn fetch(url: String, range: ByteRange) -> crate::ReadResult {
    let (send, receive) = futures::channel::oneshot::channel();
    let job: IoJob = Box::new(move || {
        if !send.is_canceled() {
            let result = read_blocking(url, range, &|| send.is_canceled());
            let _ = send.send(result);
        }
    });
    let _ = io_queue().lock().unwrap().send(job);
    receive.await.unwrap_or_else(|_| Err(anyhow::anyhow!("the download thread went away")))
}

/// [`crate::tick`]: long enough for the chunks of one frame to reach the
/// same point, and off the chunk threads.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn pause_for_batch() {
    let (send, receive) = futures::channel::oneshot::channel::<()>();
    let job: IoJob = Box::new(move || {
        std::thread::sleep(std::time::Duration::from_millis(1));
        let _ = send.send(());
    });
    let _ = io_queue().lock().unwrap().send(job);
    let _ = receive.await;
}

/// A read on an I/O thread (through the disk cache, if one is set: `name`
/// is the object's stable name); the future waits without holding its own.
#[cfg(not(target_arch = "wasm32"))]
async fn read(url: String, name: String, range: ByteRange) -> crate::ReadResult {
    let (send, receive) = futures::channel::oneshot::channel();
    let job: IoJob = Box::new(move || {
        // Dropped while it queued (the view moved on): no request at all.
        if send.is_canceled() {
            return;
        }
        let result = match crate::disk_cache::get(&name, range) {
            Some(bytes) => Ok(Some(bytes)),
            None => {
                let result = read_blocking(url, range, &|| send.is_canceled());
                if let Ok(Some(bytes)) = &result {
                    crate::disk_cache::put(&name, range, bytes);
                }
                result
            }
        };
        let _ = send.send(result);
    });
    let _ = io_queue().lock().unwrap().send(job);
    receive.await.unwrap_or_else(|_| Err(anyhow::anyhow!("the download thread went away")))
}

/// Why an attempt at a request did not finish.
#[cfg(not(target_arch = "wasm32"))]
enum Failure {
    /// The server pushed back or failed for now, naming a wait (ms) or not.
    Refused(Option<f64>),
    /// No whole response: a dropped connection, a timeout.
    Transport(anyhow::Error),
    /// Asking again would not help (only HTTP/2's client makes one).
    #[cfg_attr(not(feature = "http2"), allow(dead_code))]
    Fatal(anyhow::Error),
}

/// Sleeps `ms`, or until `cancelled`.
#[cfg(not(target_arch = "wasm32"))]
fn pause(ms: f64, cancelled: &dyn Fn() -> bool) {
    let end = std::time::Instant::now() + std::time::Duration::from_secs_f64(ms / 1000.0);
    loop {
        let left = end.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() || cancelled() {
            return;
        }
        std::thread::sleep(left.min(std::time::Duration::from_millis(50)));
    }
}

/// `once`, retried as the browser's reads are (`fetch` below): a server
/// pushing back is asked again after its `Retry-After`, else 0.5 s doubling
/// to 8 s, jittered, up to `RETRIES` times; a request that got no whole
/// response `NETWORK_RETRIES` times. Each retry counts in `RETRIED`, which
/// the download limit backs off on. Stops when `cancelled`: nobody is waiting.
#[cfg(not(target_arch = "wasm32"))]
fn retrying<T>(url: &str, cancelled: &dyn Fn() -> bool, mut once: impl FnMut() -> Result<T, Failure>) -> anyhow::Result<T> {
    const RETRIES: u32 = 6;
    const NETWORK_RETRIES: u32 = 2;
    let (mut attempt, mut network) = (0, 0);
    loop {
        let wait = match once() {
            Ok(value) => return Ok(value),
            Err(Failure::Fatal(e)) => return Err(e),
            Err(Failure::Refused(_)) if attempt >= RETRIES => anyhow::bail!("{url}: still refused after {RETRIES} retries"),
            Err(Failure::Transport(e)) if network >= NETWORK_RETRIES => return Err(e),
            Err(Failure::Refused(after)) => {
                attempt += 1;
                after.unwrap_or((500.0 * 2f64.powi(attempt as i32 - 1)).min(8000.0) * (0.5 + 0.5 * random_unit()))
            }
            Err(Failure::Transport(_)) => {
                network += 1;
                300.0 * (1.0 + random_unit()) * f64::from(network)
            }
        };
        if cancelled() {
            anyhow::bail!("{url}: no longer wanted");
        }
        crate::RETRIED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        pause(wait, cancelled);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn read_blocking(url: String, range: ByteRange, cancelled: &dyn Fn() -> bool) -> crate::ReadResult {
    use anyhow::{anyhow, Context};

    fn not_found(code: u16) -> bool {
        code == 404 || code == 403
    }

    let (offset, length) = match range {
        ByteRange::Full => (0, None),
        ByteRange::Range { offset, length } => (offset, Some(length)),
        ByteRange::Suffix(_) => {
            let head = retrying(&url, cancelled, || send("HEAD", &url, None))?;
            if not_found(head.status) {
                return Ok(None);
            }
            if head.status >= 400 {
                return Err(anyhow!("HEAD {url}: HTTP {}", head.status));
            }
            let total = head.length.with_context(|| format!("no content-length for {url}, needed to read a suffix"))?;
            let (offset, length) = range.resolve(total);
            (offset, Some(length))
        }
    };
    if length == Some(0) {
        return Ok(Some(vec![]));
    }
    let reply = retrying(&url, cancelled, || send("GET", &url, length.map(|l| range_header(offset, l))))?;
    if not_found(reply.status) || redirected_to_directory(&url, &reply.url) {
        return Ok(None);
    }
    if reply.status >= 400 {
        return Err(anyhow!("GET {url}: HTTP {}", reply.status));
    }
    Ok(Some(ranged_body(reply.status, reply.body, offset, length)))
}

/// `wasRedirectedToDirectoryListing`.
fn redirected_to_directory(requested: &str, final_url: &str) -> bool {
    let path = |u: &str| {
        let after_scheme = u.split_once("://").map_or(u, |(_, r)| r);
        let path = after_scheme.find('/').map_or("/", |i| &after_scheme[i..]);
        path.split(['?', '#']).next().unwrap_or("").to_owned()
    };
    format!("{}/", path(requested)) == path(final_url)
}

// ── browser ─────────────────────────────────────────────────────────────────

/// A read through the browser cache, if one is set (`name`: the object's
/// stable name).
#[cfg(target_arch = "wasm32")]
async fn read(url: String, name: String, range: ByteRange) -> crate::ReadResult {
    // Metadata is always asked for: it is small, and a stale one would
    // misread everything under it.
    let cached = !crate::is_metadata(&name);
    if cached {
        if let Some(bytes) = crate::browser_cache::get(&name, range).await {
            return Ok(Some(bytes));
        }
    }
    let body = fetch_range_js(url, range).await?;
    if let (true, Some(js)) = (cached, &body) {
        // Kept in the background, from the body as it came (the JS heap):
        // copied into the module and back out again for the write, a whole
        // 75 MB NIfTI cost the thread that draws a second pass over it.
        crate::browser_cache::keep_now(&name, range, js);
    }
    Ok(body.map(|b| b.to_vec()))
}

/// [`read`], its bytes left in the JS heap (`KvStore::read_js`): from the
/// browser cache, else fetched and kept.
#[cfg(target_arch = "wasm32")]
async fn read_js(url: String, name: String, range: ByteRange) -> anyhow::Result<Option<crate::JsRead>> {
    let cached = !crate::is_metadata(&name);
    if cached {
        if let Some(bytes) = crate::browser_cache::get_js(&name, range).await {
            return Ok(Some(crate::JsRead { bytes, keep: None }));
        }
    }
    // kept by the caller, where the bytes go next (`JsRead::keep`)
    let keep = if cached { crate::browser_cache::entry(&name, range) } else { None };
    Ok(fetch_range_js(url, range).await?.map(|bytes| crate::JsRead { bytes, keep }))
}

#[cfg(target_arch = "wasm32")]
async fn cached(name: &str, range: ByteRange) -> Option<Vec<u8>> {
    if crate::is_metadata(name) {
        return None;
    }
    crate::browser_cache::get(name, range).await
}

#[cfg(target_arch = "wasm32")]
fn keep(name: &str, range: ByteRange, bytes: &[u8]) {
    let (name, bytes) = (name.to_owned(), crate::browser_cache::to_js(bytes));
    wasm_bindgen_futures::spawn_local(async move { crate::browser_cache::put(&name, range, bytes).await });
}

#[cfg(target_arch = "wasm32")]
async fn fetch(url: String, range: ByteRange) -> crate::ReadResult {
    fetch_range(url, range).await
}

#[cfg(target_arch = "wasm32")]
async fn fetch_range(url: String, range: ByteRange) -> crate::ReadResult {
    Ok(fetch_range_js(url, range).await?.map(|b| b.to_vec()))
}

/// A ranged read's body as the browser gave it (a JS array, the range cut
/// out of a 200 there): the caller copies it into the module once, and may
/// keep it in the cache without copying it back out.
#[cfg(target_arch = "wasm32")]
async fn fetch_range_js(url: String, range: ByteRange) -> anyhow::Result<Option<js_sys::Uint8Array>> {
    use anyhow::{anyhow, Context};
    use wasm_bindgen::JsCast;
    use wasm_bindgen_futures::JsFuture;

    /// Aborts the request when the read is dropped before it finishes: a chunk
    /// nobody wants any more (a source switched away, a view moved on) stops
    /// holding one of the browser's connections to the host, which the
    /// chunks that are wanted now would otherwise queue behind.
    struct AbortOnDrop(Option<web_sys::AbortController>);
    impl Drop for AbortOnDrop {
        fn drop(&mut self) {
            if let Some(c) = self.0.take() {
                c.abort();
            }
        }
    }

    /// `fetch_once`, retried as neuroglancer's `fetchOk` does: a server
    /// pushing back (429) or failing for now (500, 502, 503, 504) is asked
    /// again after a pause — its `Retry-After` if it names one, else 0.5 s
    /// doubling to 8 s, jittered so many chunks do not come back at once —
    /// up to `RETRIES` times. Without it a rate limit's refusals were holes
    /// for good (FAFB at a 24-at-once limit: 9 tiles in 10 drawn missing).
    /// A request that never got a response (a dropped connection,
    /// `net::ERR_FAILED`) is asked again `NETWORK_RETRIES` times before it
    /// counts as absent: one blip on a `zarr.json` left a whole volume
    /// unopened. A CORS refusal fails the same way every time, so it
    /// costs only those few extra requests.
    async fn fetch(url: &str, method: &str, range: Option<String>, signal: Option<&web_sys::AbortSignal>) -> anyhow::Result<Option<web_sys::Response>> {
        const RETRIES: u32 = 6;
        const NETWORK_RETRIES: u32 = 2;
        let mut attempt = 0;
        let mut network = 0;
        loop {
            match fetch_once(url, method, range.clone(), signal).await? {
                Fetched::Retry(after) if attempt < RETRIES => {
                    crate::RETRIED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let backoff = (500.0 * 2f64.powi(attempt as i32)).min(8000.0) * (0.5 + 0.5 * js_sys::Math::random());
                    crate::global::sleep(after.unwrap_or(backoff) as i32).await;
                    attempt += 1;
                }
                Fetched::Retry(_) => return Err(anyhow!("{method} {url}: still refused after {RETRIES} retries")),
                Fetched::Unreached if network < NETWORK_RETRIES && !signal.is_some_and(|s| s.aborted()) => {
                    crate::RETRIED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    crate::global::sleep((300.0 * (1.0 + js_sys::Math::random()) * f64::from(network + 1)) as i32).await;
                    network += 1;
                }
                Fetched::Unreached => return Ok(None),
                Fetched::Done(r) => return Ok(r),
            }
        }
    }

    enum Fetched {
        Done(Option<web_sys::Response>),
        /// worth asking again, after this long (ms) if the server said
        Retry(Option<f64>),
        /// no response at all: a network or CORS failure, or an abort
        Unreached,
    }

    async fn fetch_once(url: &str, method: &str, range: Option<String>, signal: Option<&web_sys::AbortSignal>) -> anyhow::Result<Fetched> {
        let init = web_sys::RequestInit::new();
        init.set_method(method);
        if crate::low_priority() {
            let _ = js_sys::Reflect::set(&init, &"priority".into(), &"low".into());
        }
        if let Some(s) = signal {
            init.set_signal(Some(s));
        }
        if let Some(r) = range {
            let headers = web_sys::Headers::new().map_err(|e| anyhow!("{e:?}"))?;
            headers.set("range", &r).map_err(|e| anyhow!("{e:?}"))?;
            init.set_headers(&headers);
        }
        // the page's or a worker's `fetch`: an embedder may run the viewer in a worker
        let promise = crate::global::fetch(url, &init).context("no fetch in this global scope")?;
        let response = match JsFuture::from(promise).await {
            Ok(r) => r.dyn_into::<web_sys::Response>().map_err(|e| anyhow!("{e:?}"))?,
            // A network/CORS failure: status 0, "not found" to neuroglancer
            // once the retries are spent.
            Err(_) => return Ok(Fetched::Unreached),
        };
        match response.status() {
            404 | 403 => Ok(Fetched::Done(None)),
            s if (200..300).contains(&s) => Ok(Fetched::Done(Some(response))),
            429 | 500 | 502 | 503 | 504 => {
                // Retry-After in seconds (the HTTP-date form is left to the back-off)
                let after = response.headers().get("retry-after").ok().flatten().and_then(|v| v.trim().parse::<f64>().ok()).map(|s| (s * 1000.0).min(30_000.0));
                Ok(Fetched::Retry(after))
            }
            s => Err(anyhow!("{method} {url}: HTTP {s}")),
        }
    }

    let mut guard = AbortOnDrop(web_sys::AbortController::new().ok());
    let signal = guard.0.as_ref().map(|c| c.signal());
    let signal = signal.as_ref();
    let (offset, length) = match range {
        ByteRange::Full => (0, None),
        ByteRange::Range { offset, length } => (offset, Some(length)),
        ByteRange::Suffix(n) => {
            let Some(head) = fetch(&url, "HEAD", None, signal).await? else { return Ok(None) };
            let total: u64 = head
                .headers()
                .get("content-length")
                .ok()
                .flatten()
                .and_then(|v| v.parse().ok())
                .with_context(|| format!("no content-length for {url}, needed to read a suffix"))?;
            let (offset, length) = ByteRange::Suffix(n).resolve(total);
            (offset, Some(length))
        }
    };
    if length == Some(0) {
        return Ok(Some(js_sys::Uint8Array::new_with_length(0)));
    }
    // A connection lost mid-body is asked again too, as one lost before it is.
    const BODY_RETRIES: u32 = 2;
    let mut lost = 0;
    let (status, buffer) = loop {
        let Some(response) = fetch(&url, "GET", length.map(|l| range_header(offset, l)), signal).await? else {
            return Ok(None);
        };
        if redirected_to_directory(&url, &response.url()) {
            return Ok(None);
        }
        let status = response.status();
        match JsFuture::from(response.array_buffer().map_err(|e| anyhow!("{e:?}"))?).await {
            Ok(buffer) => break (status, buffer),
            Err(_) if lost < BODY_RETRIES && !signal.is_some_and(|s| s.aborted()) => {
                crate::RETRIED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                lost += 1;
            }
            Err(e) => return Err(anyhow!("reading {url}: {e:?}")),
        }
    };
    let body = js_sys::Uint8Array::new(&buffer);
    // read to the end: nothing left to abort
    guard.0 = None;
    // a 200 to a ranged GET: the server sent the whole object (`ranged_body`)
    Ok(Some(match (status, length) {
        (200, Some(length)) => {
            let start = (offset as u32).min(body.length());
            body.subarray(start, (start as u64 + length).min(body.length() as u64) as u32)
        }
        _ => body,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_uri_component_matches_js() {
        assert_eq!(encode_uri_component("a/b c?d=é"), "a%2Fb%20c%3Fd%3D%C3%A9");
        assert_eq!(encode_uri_component("A-z_0.9!~*'()"), "A-z_0.9!~*'()");
    }

    #[test]
    fn encode_path_for_url_matches_js() {
        // encodeURI("a b/c?d#e@f[g]é").replace(/[?#@]/g, …)
        assert_eq!(encode_path_for_url("a b/c?d#e@f[g]é"), "a%20b/c%3Fd%23e%40f%5Bg%5D%C3%A9");
        assert_eq!(encode_path_for_url("scale0/image"), "scale0/image");
    }

    #[test]
    fn a_buckets_urls_are_stable_and_its_fetches_are_not() {
        let gcs = HttpStore::gcs("bucket");
        // Caches key on `url`: the same key, the same name (`GcsKvStore.getUrl`).
        assert_eq!(gcs.url("a/0.shard"), "gs://bucket/a/0.shard");
        assert_eq!(gcs.url("a/0.shard"), gcs.url("a/0.shard"));
        // Each fetch its own parameter (cached CORS headers).
        let fetched = gcs.object_url("a/0.shard");
        assert!(fetched.starts_with("https://storage.googleapis.com/storage/v1/b/bucket/o/a%2F0.shard?alt=media&neuroglancer="), "{fetched}");
        assert_ne!(fetched, gcs.object_url("a/0.shard"));
    }

    #[test]
    fn directory_redirects() {
        assert!(redirected_to_directory("http://h/a/b", "http://h/a/b/"));
        assert!(!redirected_to_directory("http://h/a/b", "http://h/a/b"));
    }
}
