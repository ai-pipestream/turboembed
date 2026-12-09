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

/// Selects the highest-weight supported format, preferring OpenMetrics on a tie.
pub(super) fn negotiate(accept: Option<&str>) -> (Format, &'static str) {
    let (mut open, mut text, mut wildcard) = (0.0f32, None::<f32>, 0.0f32);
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
        if !(0.0..=1.0).contains(&q) {
            continue;
        }
        match (media.as_str(), version.as_deref()) {
            (OPENMETRICS, None | Some("1.0.0")) => open = open.max(q),
            ("text/plain", None | Some("0.0.4")) => text = Some(text.unwrap_or(0.0).max(q)),
            ("text/*" | "*/*", None) => wildcard = wildcard.max(q),
            _ => {}
        }
    }
    let format = if open > 0.0 && open >= text.unwrap_or(wildcard) { Format::OpenMetrics } else { Format::Text };
    (format, format.content_type())
}

/// The value of the first `name` header in a request head.
fn header<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    head.lines().skip(1).find_map(|line| {
        let (key, value) = line.split_once(':')?;
        key.trim().eq_ignore_ascii_case(name).then(|| value.trim())
    })
}

/// Whether `head` holds the blank line that ends a request head. A line
/// may end in a bare line feed as well as in CR LF (RFC 9112, section
/// 2.2), and a client may mix the two (issue #3604).
fn ended(head: &[u8]) -> bool {
    head.windows(2).any(|w| w == b"\n\n") || head.windows(3).any(|w| w == b"\n\r\n")
}

/// Reads a request's line and headers into `head`: up to the blank
/// line, the cap, or the end of what the client sends. `head` is the
/// caller's, so a read cut off by the head timeout keeps what arrived.
async fn read_head(stream: &mut TcpStream, head: &mut Vec<u8>) {
    let mut buf = [0u8; 1024];
    while head.len() < MAX_REQUEST_HEAD && !ended(head) {
        match stream.read(&mut buf).await {
            Ok(n) if n > 0 => head.extend_from_slice(&buf[..n]),
            _ => break,
        }
    }
}

const PLAIN: &str = "text/plain; charset=utf-8";

/// Writes one response and closes the connection.
async fn reply(mut stream: TcpStream, status: &str, content_type: &str, body: &str, with_body: bool) {
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(head.as_bytes()).await;
    if with_body {
        let _ = stream.write_all(body.as_bytes()).await;
    }
    let _ = stream.shutdown().await;
}

/// Answers one connection. A client that sends nothing within
/// `head_timeout` is closed without a word; one that started a request
/// and never ended its head is told so with a 408, not left to guess
/// from a silent close (issue #3604).
async fn answer(mut stream: TcpStream, state: Arc<State>, head_timeout: Duration) {
    let mut head = Vec::with_capacity(1024);
    let cut_short = tokio::time::timeout(head_timeout, read_head(&mut stream, &mut head)).await.is_err();
    if head.is_empty() {
        return;
    }
    if cut_short {
        return reply(stream, "408 Request Timeout", PLAIN, "the request head did not end in time\n", true).await;
    }
    let head = String::from_utf8_lossy(&head).into_owned();
    let mut parts = head.lines().next().unwrap_or("").split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");
    let (path_only, query) = match path.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (path, None),
    };
    let (status, content_type, body) = if method != "GET" && method != "HEAD" {
        ("405 Method Not Allowed".to_owned(), PLAIN, "method not allowed\n".to_owned())
    } else if let Some(probe) = crate::probes::check(&state, path_only, query) {
        (probe.status_line(), crate::probes::PLAIN, probe.body.to_owned())
    } else if path_only == "/metrics" {
        let (format, content_type) = negotiate(header(&head, "accept"));
        // The scrape probes each device's memory, a driver call: off
        // the async workers.
        let rendered = tokio::task::spawn_blocking(move || state.metrics.render(&state, format)).await;
        match rendered {
            Ok(body) => ("200 OK".to_owned(), content_type, body),
            Err(_) => ("500 Internal Server Error".to_owned(), PLAIN, "the scrape failed\n".to_owned()),
        }
    } else {
        ("404 Not Found".to_owned(), PLAIN, "not found\n".to_owned())
    };
    reply(stream, &status, content_type, &body, method != "HEAD").await;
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
                    tokio::spawn(answer(stream, Arc::clone(&state), HEAD_TIMEOUT));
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
        assert_eq!(negotiate(Some("application/openmetrics-text;version=2.0.0,text/plain;version=0.0.4;q=0.5")), text);
    }

    #[test]
    fn a_header_is_found_whatever_its_case() {
        let head = "GET /metrics HTTP/1.1\r\nHost: x\r\naccept:  text/plain \r\nAccept: other\r\n\r\n";
        assert_eq!(header(head, "Accept"), Some("text/plain"));
        assert_eq!(header(head, "user-agent"), None);
        assert_eq!(header("GET /a:b HTTP/1.1\r\n\r\n", "GET /a"), None);
    }

    #[test]
    fn a_head_ends_at_a_blank_line_whatever_ends_its_lines() {
        assert!(ended(b"GET /metrics HTTP/1.1\r\nHost: x\r\n\r\n"));
        assert!(ended(b"GET /metrics HTTP/1.1\nHost: x\n\n"));
        assert!(ended(b"GET /metrics HTTP/1.1\nHost: x\r\n\r\n"));
        assert!(ended(b"GET /metrics HTTP/1.1\r\nHost: x\n\r\n"));
        assert!(ended(b"GET /metrics HTTP/1.1\r\nHost: x\r\n\n"));
        assert!(!ended(b""));
        assert!(!ended(b"GET /metrics HTTP/1.1\r\nHost: x\r\n"));
        assert!(!ended(b"GET /metrics HTTP/1.1\nHost: x\n"));
        assert!(!ended(b"GET /metrics HTTP/1.1\r\r\n"));
    }

    /// Sends `request` to a listener whose head timeout is
    /// `head_timeout`, keeps the connection open, and returns what the
    /// listener answered before it closed, with how long that took.
    async fn exchange(request: &[u8], head_timeout: Duration) -> (String, Duration) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let state = Arc::new(State::new(Vec::new(), Vec::new()));
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            answer(stream, state, head_timeout).await;
        });
        let started = std::time::Instant::now();
        let mut client = TcpStream::connect(addr).await.unwrap();
        client.write_all(request).await.unwrap();
        let mut answered = Vec::new();
        tokio::time::timeout(Duration::from_secs(30), client.read_to_end(&mut answered))
            .await
            .expect("the listener closes the connection")
            .unwrap();
        let took = started.elapsed();
        server.await.unwrap();
        (String::from_utf8(answered).unwrap(), took)
    }

    /// A head timeout no test below may reach: an answer that takes
    /// this long is the silent close of issue #3604.
    const NEVER: Duration = Duration::from_secs(20);

    #[tokio::test]
    async fn a_head_of_bare_line_feeds_is_answered_while_the_client_stays_open() {
        for request in [
            &b"GET /metrics HTTP/1.1\nHost: x\n\n"[..],
            b"GET /metrics HTTP/1.1\nHost: x\r\n\r\n",
            b"GET /metrics HTTP/1.1\r\nHost: x\r\n\n",
        ] {
            let (answered, took) = exchange(request, NEVER).await;
            assert!(answered.starts_with("HTTP/1.1 200 OK\r\n"), "{answered:?}");
            assert!(answered.contains("turbo_kserve_build_info"), "{answered:?}");
            assert!(took < NEVER / 2, "answered only after {took:?}");
        }
    }

    #[tokio::test]
    async fn a_bare_line_feed_head_still_carries_its_accept_header() {
        let request = b"GET /metrics HTTP/1.1\nAccept: application/openmetrics-text\n\n";
        let (answered, _) = exchange(request, NEVER).await;
        assert!(answered.starts_with("HTTP/1.1 200 OK\r\n"), "{answered:?}");
        assert!(answered.contains("Content-Type: application/openmetrics-text; version=1.0.0"), "{answered:?}");
        assert!(answered.ends_with("# EOF\n"), "{answered:?}");
    }

    #[tokio::test]
    async fn a_head_that_never_ends_is_answered_408_not_closed_in_silence() {
        let timeout = Duration::from_millis(200);
        let (answered, took) = exchange(b"GET /metrics HTTP/1.1\r\nHost: x\r\n", timeout).await;
        assert!(answered.starts_with("HTTP/1.1 408 Request Timeout\r\n"), "{answered:?}");
        assert!(answered.contains("Connection: close\r\n"), "{answered:?}");
        assert!(answered.ends_with("the request head did not end in time\n"), "{answered:?}");
        assert!(took >= timeout, "answered after {took:?}, before the head timeout");
    }

    #[tokio::test]
    async fn a_connection_that_sends_nothing_is_closed_without_an_answer() {
        let (answered, _) = exchange(b"", Duration::from_millis(200)).await;
        assert_eq!(answered, "");
    }
}
