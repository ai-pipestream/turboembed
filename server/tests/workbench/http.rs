//! A bare HTTP/1.1 client for the workbench's tests: one request on one
//! connection, written and read by hand, with the Connect envelopes built
//! byte by byte. The tests see the listener's own bytes.

use std::net::SocketAddr;

use prost::Message;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

pub const UNARY: &str = "application/proto";
pub const STREAM: &str = "application/connect+proto";

#[derive(Debug)]
pub struct Reply {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    /// The body, with any chunked framing taken off.
    pub body: Vec<u8>,
}

impl Reply {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
}

/// A request that was sent, its answer not yet read.
pub struct Open(TcpStream);

/// Sends one request to `addr` and leaves its answer unread.
pub async fn open(addr: SocketAddr, method: &str, path: &str, headers: &[(&str, &str)], body: &[u8]) -> Open {
    let mut conn = TcpStream::connect(addr).await.unwrap();
    // Called under the listener's own address unless the test names a Host.
    let host = if headers.iter().any(|(k, _)| k.eq_ignore_ascii_case("host")) {
        String::new()
    } else {
        format!("Host: {addr}\r\n")
    };
    let mut head = format!("{method} {path} HTTP/1.1\r\n{host}Connection: close\r\n");
    for (k, v) in headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    let chunked = headers.contains(&("Transfer-Encoding", "chunked"));
    if chunked {
        head.push_str(&format!("\r\n{:x}\r\n", body.len()));
    } else {
        head.push_str(&format!("Content-Length: {}\r\n\r\n", body.len()));
    }
    conn.write_all(head.as_bytes()).await.unwrap();
    conn.write_all(body).await.unwrap();
    if chunked {
        conn.write_all(b"\r\n0\r\n\r\n").await.unwrap();
    }
    conn.flush().await.unwrap();
    Open(conn)
}

impl Open {
    /// Reads the answer to its end; `None` when it is not HTTP/1.1.
    pub async fn try_finish(mut self) -> Option<Reply> {
        let mut raw = Vec::new();
        let _ = self.0.read_to_end(&mut raw).await;
        let split = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
        let head = std::str::from_utf8(&raw[..split]).ok()?;
        let mut lines = head.split("\r\n");
        let status = lines.next()?.strip_prefix("HTTP/1.1 ")?.get(..3)?.parse().ok()?;
        let headers: Vec<(String, String)> =
            lines.filter_map(|l| l.split_once(':')).map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned())).collect();
        let mut reply = Reply { status, headers, body: raw[split + 4..].to_vec() };
        if reply.header("transfer-encoding") == Some("chunked") {
            reply.body = unchunk(&reply.body)?;
        }
        Some(reply)
    }

    pub async fn finish(self) -> Reply {
        self.try_finish().await.expect("an HTTP/1.1 answer")
    }
}

/// The bytes a chunked body carries.
fn unchunk(mut raw: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let line = raw.windows(2).position(|w| w == b"\r\n")?;
        let size = std::str::from_utf8(&raw[..line]).ok()?.split(';').next()?;
        let size = usize::from_str_radix(size.trim(), 16).ok()?;
        if size == 0 {
            return Some(out);
        }
        let chunk = raw.get(line + 2..line + 2 + size)?;
        out.extend_from_slice(chunk);
        raw = raw.get(line + 2 + size + 2..)?;
    }
}

pub async fn call(addr: SocketAddr, method: &str, path: &str, headers: &[(&str, &str)], body: &[u8]) -> Reply {
    open(addr, method, path, headers, body).await.finish().await
}

/// `call`, for a listener that may not speak HTTP/1.1 at all.
pub async fn try_call(
    addr: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> Option<Reply> {
    open(addr, method, path, headers, body).await.try_finish().await
}

/// A unary Connect call with `message` as its request.
pub async fn unary(addr: SocketAddr, path: &str, message: &impl Message) -> Reply {
    call(addr, "POST", path, &[("Content-Type", UNARY)], &message.encode_to_vec()).await
}

/// One message in a Connect envelope.
pub fn envelope(payload: &[u8]) -> Vec<u8> {
    let mut out = vec![0];
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(payload);
    out
}
