//! A cache of remote reads in the browser's Cache Storage, when the host sets
//! one ([`set_browser_cache`]): a dataset seen before loads without the
//! network. Neuroglancer keeps no such cache (it even keeps the browser's
//! HTTP cache off for buckets), so data changed on the server since it was
//! cached is served as cached; "not found" answers are never kept, and
//! metadata is always read from the server. Cache
//! Storage exists on secure pages only (HTTPS, localhost); elsewhere this
//! does nothing. The browser bounds its size.

use std::cell::RefCell;

use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;

use crate::ByteRange;

thread_local! {
    static CACHE: RefCell<Option<String>> = const { RefCell::new(None) };
    /// The cache, once opened.
    static OPENED: RefCell<Option<web_sys::Cache>> = const { RefCell::new(None) };
}

/// Keeps remote reads in the Cache Storage cache called `name`, and serves
/// them from there; `None`: no cache.
pub fn set_browser_cache(name: Option<&str>) {
    CACHE.with(|c| *c.borrow_mut() = name.map(str::to_owned));
    OPENED.with(|o| *o.borrow_mut() = None);
}

/// Where an entry is filed: a URL of its own (Cache Storage keys requests).
fn entry_url(name: &str, range: ByteRange) -> String {
    format!("https://neuroglancer-rs.cache.invalid/{}", crate::cache_key(name, range))
}

async fn open() -> Option<web_sys::Cache> {
    if let Some(cache) = OPENED.with(|o| o.borrow().clone()) {
        return Some(cache);
    }
    let cache_name = CACHE.with(|c| c.borrow().clone())?;
    let storage = crate::global::caches()?;
    let cache: web_sys::Cache = JsFuture::from(storage.open(&cache_name)).await.ok()?.dyn_into().ok()?;
    OPENED.with(|o| *o.borrow_mut() = Some(cache.clone()));
    Some(cache)
}

/// The cached bytes of a read, if cached.
pub(crate) async fn get(name: &str, range: ByteRange) -> Option<Vec<u8>> {
    Some(get_js(name, range).await?.to_vec())
}

/// [`get`], the bytes left in the JS heap.
pub(crate) async fn get_js(name: &str, range: ByteRange) -> Option<js_sys::Uint8Array> {
    let cache = open().await?;
    let hit = JsFuture::from(cache.match_with_str(&entry_url(name, range))).await.ok()?;
    let response: web_sys::Response = hit.dyn_into().ok()?;
    let buffer = JsFuture::from(response.array_buffer().ok()?).await.ok()?;
    Some(js_sys::Uint8Array::new(&buffer))
}

/// A read's bytes copied out of the module's memory, to be kept with
/// [`put`]: one copy into the JS heap, made before the write is queued, so
/// a big read (a whole 75 MB NIfTI) is not copied again inside the module
/// — its memory only ever grows.
pub(crate) fn to_js(bytes: &[u8]) -> js_sys::Uint8Array {
    js_sys::Uint8Array::from(bytes)
}

/// Keeps a read's bytes (from [`to_js`]).
pub(crate) async fn put(name: &str, range: ByteRange, bytes: js_sys::Uint8Array) {
    let Ok(response) = web_sys::Response::new_with_opt_buffer_source(Some(&bytes)) else { return };
    put_response(name, range, response).await;
}

/// Keeps a read's bytes as a response made from them at once: a `Response`
/// copies its body when it is made, so the array may be handed on (sent to
/// a worker, its buffer transferred) before the write itself runs.
pub(crate) fn keep_now(name: &str, range: ByteRange, bytes: &js_sys::Uint8Array) {
    let Ok(response) = web_sys::Response::new_with_opt_buffer_source(Some(bytes)) else { return };
    let name = name.to_owned();
    wasm_bindgen_futures::spawn_local(async move { put_response(&name, range, response).await });
}

async fn put_response(name: &str, range: ByteRange, response: web_sys::Response) {
    let Some(cache) = open().await else { return };
    let _ = JsFuture::from(cache.put_with_str(&entry_url(name, range), &response)).await;
}

/// Where a read is to be kept, if a cache is set.
pub(crate) fn entry(name: &str, range: ByteRange) -> Option<crate::CacheEntry> {
    let cache = CACHE.with(|c| c.borrow().clone())?;
    Some(crate::CacheEntry { cache, url: entry_url(name, range) })
}

/// [`keep_now`] at an entry made elsewhere.
pub(crate) fn keep_at(entry: &crate::CacheEntry, bytes: &js_sys::Uint8Array) {
    let Ok(response) = web_sys::Response::new_with_opt_buffer_source(Some(bytes)) else { return };
    let url = entry.url.clone();
    wasm_bindgen_futures::spawn_local(async move {
        let Some(cache) = open().await else { return };
        let _ = JsFuture::from(cache.put_with_str(&url, &response)).await;
    });
}
