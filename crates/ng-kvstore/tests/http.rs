//! `HttpStore` against a minimal local HTTP server that behaves like the
//! servers neuroglancer has to cope with.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;

use futures::executor::block_on;
use ng_kvstore::{parse_url, ByteRange};

const BODY: &[u8] = b"0123456789abcdef";

/// Serves: `/v` (honours `Range`), `/norange` (ignores it), `/forbidden`
/// (403), `/dir` (redirects to `/dir/`); anything else 404.
fn serve() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        // Requests seen per path, for those that fail at first.
        let mut seen = std::collections::HashMap::<String, usize>::new();
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut request = String::new();
            reader.read_line(&mut request).unwrap();
            let mut range = None;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
                let lower = line.to_ascii_lowercase();
                if let Some(v) = lower.strip_prefix("range: bytes=") {
                    let (a, b) = v.trim().split_once('-').unwrap();
                    range = Some((a.parse::<usize>().unwrap(), b.parse::<usize>().unwrap()));
                }
            }
            let mut parts = request.split_whitespace();
            let (method, path) = (parts.next().unwrap(), parts.next().unwrap());
            let count = seen.entry(path.to_owned()).or_default();
            *count += 1;
            let count = *count;
            let reply = |status: &str, headers: &str, body: &[u8]| {
                let body = if method == "HEAD" { &[][..] } else { body };
                format!("HTTP/1.1 {status}\r\n{headers}connection: close\r\n\r\n").into_bytes().into_iter().chain(body.iter().copied()).collect::<Vec<u8>>()
            };
            let out = match path {
                "/v" => match range.map(|(a, b)| (a, b.min(BODY.len() - 1))) {
                    Some((a, b)) => reply(
                        "206 Partial Content",
                        &format!("content-length: {}\r\ncontent-range: bytes {a}-{b}/{}\r\n", b - a + 1, BODY.len()),
                        &BODY[a..=b],
                    ),
                    None => reply("200 OK", &format!("content-length: {}\r\n", BODY.len()), BODY),
                },
                "/norange" => reply("200 OK", &format!("content-length: {}\r\n", BODY.len()), BODY),
                "/forbidden" => reply("403 Forbidden", "content-length: 0\r\n", b""),
                "/v-count" => {
                    let n = seen.get("/v").copied().unwrap_or(0).to_string();
                    reply("200 OK", &format!("content-length: {}\r\n", n.len()), n.as_bytes())
                }
                // Fails at first, then answers.
                "/busy" if count <= 2 => reply("503 Service Unavailable", "retry-after: 0\r\ncontent-length: 0\r\n", b""),
                "/limited" if count == 1 => reply("429 Too Many Requests", "retry-after: 0\r\ncontent-length: 0\r\n", b""),
                "/dropped" if count == 1 => continue,
                "/cut" if count == 1 => reply("200 OK", &format!("content-length: {}\r\n", BODY.len()), &BODY[..4]),
                "/busy" | "/limited" | "/dropped" | "/cut" => reply("200 OK", &format!("content-length: {}\r\n", BODY.len()), BODY),
                "/down" => reply("500 Internal Server Error", "retry-after: 0\r\ncontent-length: 0\r\n", b""),
                "/teapot" => reply("418 Teapot", "content-length: 0\r\n", b""),
                "/teapot-count" => reply("200 OK", "content-length: 1\r\n", seen["/teapot"].to_string().as_bytes()),
                "/dir" => reply("301 Moved", &format!("location: http://{addr}/dir/\r\ncontent-length: 0\r\n"), b""),
                "/dir/" => reply("200 OK", "content-length: 7\r\n", b"listing"),
                _ => reply("404 Not Found", "content-length: 0\r\n", b""),
            };
            stream.write_all(&out).unwrap();
        }
    });
    format!("http://{addr}/")
}

#[test]
fn reads_like_neuroglancer() {
    // Both clients: HTTP/2's (HTTP/1.1 here, a plain server) and HTTP/1.1's.
    for http1 in [false, true] {
        ng_kvstore::set_http1(http1);
        reads_alike();
        failures_alike();
    }
    ng_kvstore::set_http1(false);
}

fn failures_alike() {
    let base = parse_url(&serve()).unwrap();
    for key in ["busy", "limited", "dropped", "cut"] {
        assert_eq!(block_on(base.read(key, ByteRange::Full)).unwrap().unwrap(), BODY, "{key}");
    }
    assert!(block_on(base.read("teapot", ByteRange::Full)).is_err());
}

fn reads_alike() {
    let base = parse_url(&serve()).unwrap();
    let read = |k: &str, r| block_on(base.read(k, r)).unwrap();
    assert_eq!(read("v", ByteRange::Full).unwrap(), BODY);
    assert_eq!(read("v", ByteRange::Range { offset: 3, length: 4 }).unwrap(), b"3456");
    // Suffix: HEAD for the length, then a plain range request.
    assert_eq!(read("v", ByteRange::Suffix(5)).unwrap(), b"bcdef");
    // A server that ignores Range: sliced locally.
    assert_eq!(read("norange", ByteRange::Range { offset: 10, length: 3 }).unwrap(), b"abc");
    // Not found: 404, 403, and a redirect to a directory listing.
    assert_eq!(read("missing", ByteRange::Full), None);
    assert_eq!(read("forbidden", ByteRange::Full), None);
    assert_eq!(read("dir", ByteRange::Full), None);
}

#[test]
fn failures_for_now_are_asked_again() {
    let base = parse_url(&serve()).unwrap();
    let before = ng_kvstore::retried();
    for key in ["busy", "limited", "dropped", "cut"] {
        assert_eq!(block_on(base.read(key, ByteRange::Full)).unwrap().unwrap(), BODY, "{key}");
    }
    assert!(ng_kvstore::retried() >= before + 5, "each retry is counted, for the download limit");
}

#[test]
fn failures_that_last_are_reported_and_others_are_not_asked_again() {
    let base = parse_url(&serve()).unwrap();
    assert!(block_on(base.read("down", ByteRange::Full)).unwrap_err().to_string().contains("still refused"));
    assert!(block_on(base.read("teapot", ByteRange::Full)).is_err());
    assert_eq!(block_on(base.read("teapot-count", ByteRange::Full)).unwrap().unwrap(), b"1");
}

#[test]
fn ranges_read_together_are_one_request() {
    let base = parse_url(&serve()).unwrap();
    let got = block_on(base.read_many("v", vec![(4, 2), (0, 3), (10, 1)]));
    let got: Vec<Vec<u8>> = got.into_iter().map(|r| r.unwrap().unwrap()).collect();
    assert_eq!(got, [&BODY[4..6], &BODY[0..3], &BODY[10..11]]);
    assert_eq!(block_on(base.read("v-count", ByteRange::Full)).unwrap().unwrap(), b"1");
    // Past the end, as a single read is; a missing value is missing for each.
    let past = block_on(base.read_many("v", vec![(0, 1), (BODY.len() as u64 - 1, 9)]));
    assert_eq!(past[1].as_ref().unwrap().as_deref(), Some(&BODY[BODY.len() - 1..]));
    assert!(block_on(base.read_many("missing", vec![(0, 1), (2, 1)])).iter().all(|r| matches!(r, Ok(None))));
}
