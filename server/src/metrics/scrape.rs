//! The HTTP `/metrics` listener and its content negotiation (issue
//! #3240): a scrape whose `Accept` header prefers
//! `application/openmetrics-text` is answered in OpenMetrics, any other
//! in the Prometheus text format 0.0.4.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

use super::expo::Format;
use crate::state::State;

/// The most of a request the listener reads: its line and headers.
const MAX_REQUEST_HEAD: usize = 8192;

/// How long a connection has to send its request head.
const HEAD_TIMEOUT: Duration = Duration::from_secs(10);

const OPENMETRICS: &str = "application/openmetrics-text";
const OPENMETRICS_0_0_1: &str = "application/openmetrics-text; version=0.0.1; charset=utf-8";

/// The format an `Accept` header asks for, and the Content-Type that
/// answers it. OpenMetrics wins only when the header names it with a
/// weight above zero and no lower than what it gives the text format;
/// no header, or one that names neither, is the text format. A scraper
/// that asks for OpenMetrics 0.0.1 alone is told 0.0.1: the two versions
/// read the same for what this server serves.
pub(super) fn negotiate(accept: Option<&str>) -> (Format, &'static str) {
    let (mut open, mut open_old, mut text) = (0.0f32, 0.0f32, 0.0f32);
    for range in accept.unwrap_or_default().split(',') {
        let mut params = range.split(';').map(str::trim);
        let media = params.next().unwrap_or_default().to_ascii_lowercase();
        let (mut q, mut version) = (1.0f32, None);
        for param in params {
            let (key, value) = param.split_once('=').unwrap_or((param, ""));
            match key.trim().to_ascii_lowercase().as_str() {
                "q" => q = value.trim().parse().unwrap_or(0.0),
                "version" => version = Some(value.trim().trim_matches('"').to_owned()),
                _ => {}
            }
        }
        match (media.as_str(), version.as_deref()) {
            (OPENMETRICS, Some("0.0.1")) => open_old = open_old.max(q),
            (OPENMETRICS, _) => open = open.max(q),
            ("text/plain" | "text/*" | "*/*", _) => text = text.max(q),
            _ => {}
        }
    }
    if open > 0.0 && open >= text && open >= open_old {
        (Format::OpenMetrics, Format::OpenMetrics.content_type())
    } else if open_old > 0.0 && open_old >= text {
        (Format::OpenMetrics, OPENMETRICS_0_0_1)
    } else {
        (Format::Text, Format::Text.content_type())
    }
}

/// The value of the first `name` header in a request head.
fn header<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    head.lines().skip(1).find_map(|line| {
        let (key, value) = line.split_once(':')?;
        key.trim().eq_ignore_ascii_case(name).then(|| value.trim())
    })
}

/// Reads a request's line and headers: up to the blank line, the cap, or
/// the end of what the client sends.
async fn read_head(stream: &mut TcpStream) -> String {
    let mut head = Vec::with_capacity(1024);
    let mut buf = [0u8; 1024];
    while head.len() < MAX_REQUEST_HEAD && !head.windows(4).any(|w| w == b"\r\n\r\n") {
        match stream.read(&mut buf).await {
            Ok(n) if n > 0 => head.extend_from_slice(&buf[..n]),
            _ => break,
        }
    }
    String::from_utf8_lossy(&head).into_owned()
}

async fn answer(mut stream: TcpStream, state: Arc<State>) {
    let Ok(head) = tokio::time::timeout(HEAD_TIMEOUT, read_head(&mut stream)).await else { return };
    if head.is_empty() {
        return;
    }
    let mut parts = head.lines().next().unwrap_or("").split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");
    let path_only = path.split('?').next().unwrap_or(path);
    let plain = "text/plain; charset=utf-8";
    let (status, content_type, body) = if method != "GET" && method != "HEAD" {
        ("405 Method Not Allowed", plain, "method not allowed\n".to_owned())
    } else if path_only == "/metrics" {
        let (format, content_type) = negotiate(header(&head, "accept"));
        // The scrape probes each device's memory, a driver call: off
        // the async workers.
        let rendered = tokio::task::spawn_blocking(move || state.metrics.render(&state, format)).await;
        match rendered {
            Ok(body) => ("200 OK", content_type, body),
            Err(_) => ("500 Internal Server Error", plain, "the scrape failed\n".to_owned()),
        }
    } else {
        ("404 Not Found", plain, "not found\n".to_owned())
    };
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(head.as_bytes()).await;
    if method != "HEAD" {
        let _ = stream.write_all(body.as_bytes()).await;
    }
    let _ = stream.shutdown().await;
}

/// Starts the HTTP `/metrics` listener on `listen`, returning the bound address,
/// shutdown sender, and server task handle.
pub(crate) async fn start_http_listener(
    listen: SocketAddr,
    state: Arc<State>,
) -> Result<(SocketAddr, oneshot::Sender<()>, JoinHandle<()>), String> {
    let listener = TcpListener::bind(listen).await.map_err(|e| format!("metrics listen on {listen}: {e}"))?;
    let addr = listener.local_addr().map_err(|e| format!("metrics listen on {listen}: {e}"))?;
    let (stop_tx, mut stop_rx) = oneshot::channel::<()>();
    let handle = tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut stop_rx => break,
                accepted = listener.accept() => {
                    let Ok((stream, _)) = accepted else { continue };
                    tokio::spawn(answer(stream, Arc::clone(&state)));
                }
            }
        }
    });
    Ok((addr, stop_tx, handle))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What Prometheus 3 sends by default: OpenMetrics 1.0.0 first.
    const PROMETHEUS_3: &str = "application/openmetrics-text;version=1.0.0;escaping=allow-utf-8;q=0.6,\
        application/openmetrics-text;version=0.0.1;q=0.5,text/plain;version=1.0.0;escaping=allow-utf-8;q=0.4,\
        text/plain;version=0.0.4;q=0.3,*/*;q=0.2";

    #[test]
    fn openmetrics_is_served_only_when_the_scraper_prefers_it() {
        let text = (Format::Text, "text/plain; version=0.0.4; charset=utf-8");
        let open = (Format::OpenMetrics, "application/openmetrics-text; version=1.0.0; charset=utf-8");
        assert_eq!(negotiate(None), text);
        assert_eq!(negotiate(Some("")), text);
        assert_eq!(negotiate(Some("*/*")), text);
        assert_eq!(negotiate(Some("text/plain;version=0.0.4")), text);
        assert_eq!(negotiate(Some("application/json")), text);
        assert_eq!(negotiate(Some(PROMETHEUS_3)), open);
        assert_eq!(negotiate(Some("Application/OpenMetrics-Text; Version=1.0.0")), open);
        assert_eq!(negotiate(Some("application/openmetrics-text")), open);
        // Named, but refused or ranked under the text format.
        assert_eq!(negotiate(Some("application/openmetrics-text;q=0, text/plain")), text);
        assert_eq!(negotiate(Some("application/openmetrics-text;q=0.2, text/plain;q=0.9")), text);
        assert_eq!(negotiate(Some("application/openmetrics-text;q=junk")), text);
        // The older version alone is answered as that version.
        assert_eq!(
            negotiate(Some("application/openmetrics-text;version=0.0.1,text/plain;q=0.5")),
            (Format::OpenMetrics, OPENMETRICS_0_0_1)
        );
    }

    #[test]
    fn a_header_is_found_whatever_its_case() {
        let head = "GET /metrics HTTP/1.1\r\nHost: x\r\naccept:  text/plain \r\nAccept: other\r\n\r\n";
        assert_eq!(header(head, "Accept"), Some("text/plain"));
        assert_eq!(header(head, "user-agent"), None);
        assert_eq!(header("GET /a:b HTTP/1.1\r\n\r\n", "GET /a"), None);
    }
}
