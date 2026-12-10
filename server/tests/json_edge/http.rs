//! A bare HTTP/1.1 client for the JSON edge's tests: one request on one
//! connection, written and read by hand, so the tests see the listener's
//! own bytes and the server's tests need no HTTP client crate.

use std::net::SocketAddr;

use serde_json::Value;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;

pub const JSON: (&str, &str) = ("content-type", "application/json");

#[derive(Debug)]
pub struct Reply {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Reply {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }

    pub fn json(&self) -> Value {
        assert_eq!(self.header("content-type"), Some("application/json"), "{self:?}");
        serde_json::from_slice(&self.body).unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&self.body)))
    }

    /// The error object's `(type, code, message)` of a refusal.
    pub fn error(&self) -> (String, String, String) {
        let v = self.json();
        let e = v["error"].as_object().unwrap_or_else(|| panic!("no error object in {v}"));
        assert_eq!(e.len(), 4, "{v}");
        assert!(e["param"].is_null(), "{v}");
        let text = |k: &str| e[k].as_str().unwrap_or_else(|| panic!("no {k} in {v}")).to_owned();
        (text("type"), text("code"), text("message"))
    }
}

/// The request's head: its line, `Host`, `Connection: close`, the given
/// headers, and a `Content-Length` when it has a body.
pub fn head(method: &str, path: &str, headers: &[(&str, &str)], body: Option<usize>) -> String {
    let mut head = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    for (k, v) in headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    if let Some(len) = body {
        head.push_str(&format!("Content-Length: {len}\r\n"));
    }
    head + "\r\n"
}

/// Sends one request on `stream` and reads the answer to its end.
pub async fn send<S: AsyncRead + AsyncWrite + Unpin>(
    mut stream: S,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&[u8]>,
) -> std::io::Result<Reply> {
    stream.write_all(head(method, path, headers, body.map(<[u8]>::len)).as_bytes()).await?;
    if let Some(body) = body {
        stream.write_all(body).await?;
    }
    stream.flush().await?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await?;
    parse(&raw).ok_or_else(|| std::io::Error::other(format!("not an HTTP answer: {} bytes", raw.len())))
}

fn parse(raw: &[u8]) -> Option<Reply> {
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = std::str::from_utf8(&raw[..split]).ok()?;
    let mut lines = head.split("\r\n");
    let status = lines.next()?.strip_prefix("HTTP/1.1 ")?.get(..3)?.parse().ok()?;
    let headers: Vec<(String, String)> =
        lines.filter_map(|l| l.split_once(':')).map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned())).collect();
    let body = raw[split + 4..].to_vec();
    let reply = Reply { status, headers, body };
    // The edge answers whole bodies, each with its length.
    assert_eq!(reply.header("content-length").and_then(|v| v.parse().ok()), Some(reply.body.len()), "{head}");
    Some(reply)
}

pub async fn call(addr: SocketAddr, method: &str, path: &str, headers: &[(&str, &str)], body: Option<&[u8]>) -> Reply {
    let stream = TcpStream::connect(addr).await.unwrap();
    send(stream, method, path, headers, body).await.unwrap()
}

pub async fn get(addr: SocketAddr, path: &str) -> Reply {
    call(addr, "GET", path, &[], None).await
}

/// `POST` of a JSON body with `headers` beside its content type.
pub async fn post_with(addr: SocketAddr, path: &str, headers: &[(&str, &str)], body: &Value) -> Reply {
    let mut all = vec![JSON];
    all.extend_from_slice(headers);
    call(addr, "POST", path, &all, Some(body.to_string().as_bytes())).await
}

pub async fn post(addr: SocketAddr, path: &str, body: &Value) -> Reply {
    post_with(addr, path, &[], body).await
}
