use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::str::FromStr;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use super::{
    CONNECT_TIMEOUT, Http, Mirror, READ_TIMEOUT, Transport, config, config_with_timeouts, default_agent, read,
};
use crate::fetch::Zoo;
use crate::{Acceptances, Index, Policy, Sha256, Sha512, Url, UserId};

const HELLO: &[u8] = b"hello hello hello\n";

/// HELLO as Python's `gzip.compress(..., mtime=0)` writes it.
const HELLO_GZ: [u8; 29] = [
    0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0xff, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x90,
    0x5c, 0x00, 0x3b, 0x7c, 0x8a, 0xdf, 0x12, 0x00, 0x00, 0x00,
];

/// The production agent's settings over plain HTTP to a local server,
/// whatever address the index gives.
struct Local(ureq::Agent, String);

impl Transport for Local {
    fn get(&self, _url: &Url, size: u64) -> Result<Vec<u8>, String> {
        read(&self.0, &self.1, size)
    }
}

#[test]
fn a_file_a_server_gzip_encodes_anyway_is_kept_whether_or_not_the_transport_decodes_it() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = format!("http://{}/hello.txt.gz", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut conn, _) = listener.accept().unwrap();
        let mut head = Vec::new();
        for line in BufReader::new(conn.try_clone().unwrap()).lines() {
            let line = line.unwrap();
            if line.is_empty() {
                break;
            }
            head.push(line.to_ascii_lowercase());
        }
        let reply = format!(
            "HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            HELLO_GZ.len()
        );
        conn.write_all(reply.as_bytes()).unwrap();
        conn.write_all(&HELLO_GZ).unwrap();
        head
    });
    let json = format!(
        r#"{{"zoo_version": 1, "artifacts": [{{"id": "hello", "kind": "KIND_LEXICON", "format": "FORMAT_TEXT",
          "version": "1", "license": "Apache-2.0", "license_terms": "https://example.org/LICENSE",
          "trained_on": [], "class": "CLASS_PERMISSIVE", "attribution": "Example attribution.",
          "files": [{{"path": "hello.txt", "url": "https://example.org/hello.txt.gz", "size": {}, "sha256": "{}",
            "sha512": "{}", "download": {{"compression": "gzip", "download_bytes": {}, "download_sha256": "{}"}}}}]}}]}}"#,
        HELLO.len(),
        Sha256::of(HELLO),
        Sha512::of(HELLO),
        HELLO_GZ.len(),
        Sha256::of(&HELLO_GZ),
    );
    let dir =
        turbo_scratch::Scratch::at(std::env::temp_dir().join(format!("turbo-zoo-encoded-{}", std::process::id())));
    let local = Local(config().build().into(), addr);
    let zoo = Zoo::new(Index::parse(json.as_bytes()).unwrap(), dir.to_path_buf(), Policy::default(), &local);
    let user: UserId = "alice".parse().unwrap();
    let got = zoo.fetch("hello", &user, &Acceptances::default()).map(|f| std::fs::read(&f.files[0]).unwrap());
    let head = server.join().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(got.unwrap(), HELLO);
    assert!(head.contains(&"accept-encoding: identity".to_string()), "{head:?}");
}

#[test]
fn the_http_agent_is_https_only_and_follows_at_most_10_redirects() {
    assert!(default_agent().config().https_only());
    assert_eq!(default_agent().config().max_redirects(), 10);
    assert!(format!("{:?}", default_agent().config().accept_encoding()).contains("identity"));
    assert_eq!(default_agent().config().timeouts().resolve, Some(CONNECT_TIMEOUT));
    assert_eq!(default_agent().config().timeouts().connect, Some(CONNECT_TIMEOUT));
    assert_eq!(default_agent().config().timeout_per_read(), Some(READ_TIMEOUT));
    // No whole transfer limit, so a slow trickle can still complete.
    assert_eq!(default_agent().config().timeouts().global, None);
    assert_eq!(default_agent().config().timeouts().recv_body, None);
}

#[test]
fn a_server_that_sends_nothing_fails_within_the_read_limit_and_leaves_no_file() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = format!("http://{}/hello.txt", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut conn, _) = listener.accept().unwrap();
        let mut buf = [0u8; 1024];
        // Send nothing, and hold the connection until the client gives up.
        while matches!(conn.read(&mut buf), Ok(n) if n > 0) {}
    });
    let json = format!(
        r#"{{"zoo_version": 1, "artifacts": [{{"id": "hello", "kind": "KIND_LEXICON", "format": "FORMAT_TEXT",
          "version": "1", "license": "Apache-2.0", "license_terms": "https://example.org/LICENSE",
          "trained_on": [], "class": "CLASS_PERMISSIVE", "attribution": "Example attribution.",
          "files": [{{"path": "hello.txt", "url": "https://example.org/hello.txt", "size": {}, "sha256": "{}",
            "sha512": "{}"}}]}}]}}"#,
        HELLO.len(),
        Sha256::of(HELLO),
        Sha512::of(HELLO)
    );
    let dir = turbo_scratch::Scratch::at(std::env::temp_dir().join(format!("turbo-zoo-silent-{}", std::process::id())));
    let cache = dir.to_path_buf();
    let at = addr.clone();
    let (tx, rx) = mpsc::channel();
    // The fetch runs on its own thread with a test bound, so a missing
    // read timeout fails this test instead of hanging it.
    std::thread::spawn(move || {
        let agent = config_with_timeouts(Duration::from_secs(5), Duration::from_millis(200)).build().into();
        let local = Local(agent, at);
        let zoo = Zoo::new(Index::parse(json.as_bytes()).unwrap(), cache, Policy::default(), &local);
        let user: UserId = "alice".parse().unwrap();
        let _ = tx.send(zoo.fetch("hello", &user, &Acceptances::default()).map(|_| ()).map_err(|e| e.to_string()));
    });
    let start = Instant::now();
    let got = rx.recv_timeout(Duration::from_secs(10)).expect("the fetch ends within the test bound");
    let took = start.elapsed();
    server.join().unwrap();
    let err = got.unwrap_err();
    assert!(took < Duration::from_secs(5), "took {took:?}: {err}");
    assert!(err.contains("https://example.org/hello.txt"), "{err}");
    assert_eq!(err.matches("https://example.org/hello.txt").count(), 1, "{err}");
    assert!(err.contains("timeout"), "{err}");
    assert!(!dir.join("hello/hello.txt").exists());
    assert_eq!(std::fs::read_dir(dir.join("hello")).unwrap().count(), 0);
}

/// The raw `read()` error is what the zoo wraps as `GET {url}: {message}`, so
/// it must name no address of its own: the wrapper already names the
/// request URL once, and a `read()` that named it as well would double
/// it. The silent server above answers through `Local`, which hands
/// `read()` the loopback address, so only a direct `read()` call sees
/// the same URL string `Http::get` passes.
#[test]
fn a_silent_server_read_error_names_no_address_and_names_the_timeout() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = format!("http://{}/hello.txt", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut conn, _) = listener.accept().unwrap();
        let mut buf = [0u8; 1024];
        // Send nothing, and hold the connection until the client gives up.
        while matches!(conn.read(&mut buf), Ok(n) if n > 0) {}
    });
    let agent = config_with_timeouts(Duration::from_secs(5), Duration::from_millis(200)).build().into();
    let start = Instant::now();
    let err = read(&agent, &addr, HELLO.len() as u64).unwrap_err();
    let took = start.elapsed();
    server.join().unwrap();
    assert!(took < Duration::from_secs(5), "took {took:?}: {err}");
    assert!(err.contains("timeout"), "{err}");
    assert!(!err.contains(&addr), "{err}");
    assert!(!err.contains("127.0.0.1"), "{err}");
}

#[test]
fn a_slow_trickle_longer_than_the_read_limit_still_completes() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = format!("http://{}/hello.txt", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut conn, _) = listener.accept().unwrap();
        for line in BufReader::new(conn.try_clone().unwrap()).lines() {
            if line.unwrap().is_empty() {
                break;
            }
        }
        let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", HELLO.len());
        conn.write_all(head.as_bytes()).unwrap();
        // One byte every 50 ms: each gap is inside the 200 ms read
        // limit, and the whole body takes far longer than it.
        for byte in HELLO {
            conn.write_all(&[*byte]).unwrap();
            std::thread::sleep(Duration::from_millis(50));
        }
    });
    let agent = config_with_timeouts(Duration::from_secs(5), Duration::from_millis(200)).build().into();
    let local = Local(agent, addr);
    let url = Url::from_str("https://example.org/hello.txt").unwrap();
    let start = Instant::now();
    let got = local.get(&url, HELLO.len() as u64).unwrap();
    let took = start.elapsed();
    server.join().unwrap();
    assert_eq!(got, HELLO);
    assert!(took > Duration::from_millis(600), "took {took:?}");
}

#[test]
fn every_http_agent_times_out_connecting_and_reading_and_a_limited_one_each_call() {
    let limited = Http::with_call_limit(std::time::Duration::from_secs(5));
    for agent in [default_agent(), &limited.agent] {
        let c = agent.config();
        assert_eq!((c.timeouts().resolve, c.timeouts().connect), (Some(CONNECT_TIMEOUT), Some(CONNECT_TIMEOUT)));
        assert_eq!(c.timeout_per_read(), Some(READ_TIMEOUT));
        assert!(c.https_only());
    }
    assert_eq!(default_agent().config().timeouts().per_call, None);
    assert_eq!(limited.agent.config().timeouts().per_call, Some(std::time::Duration::from_secs(5)));
}

#[test]
fn the_http_agent_refuses_a_plain_http_address_before_connecting() {
    // The check runs before any connection is made, so the test needs
    // no network.
    match default_agent().get("http://127.0.0.1:9/x").call() {
        Err(ureq::Error::RequireHttpsOnly(_)) => {}
        other => panic!("expected the https-only refusal, got {other:?}"),
    }
}

/// A small self-signed test CA, the shape a private mirror's bundle has.
const TEST_CA_PEM: &[u8] = b"-----BEGIN CERTIFICATE-----\n\
MIIBhDCCASqgAwIBAgIUAVogSpXO+xbeQ4x9o1xRs9pbHo8wCgYIKoZIzj0EAwIw\n\
HzEdMBsGA1UEAwwUdHVyYm8tdGVzdC1zZXJ2ZXItY2EwIBcNMjYxMDI2MDY0NjM3\n\
WhgPMjEyNjEwMDIwNjQ2MzdaMB8xHTAbBgNVBAMMFHR1cmJvLXRlc3Qtc2VydmVy\n\
LWNhMFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAE9sFFiocjmxKXQ0kCtYZ7tmSY\n\
4hYeE1i66YfvRcbSiufRzGTY7h3xjboIymPNxoeEgvgk1231MfGd0vS3Xc7Qk6NC\n\
MEAwHQYDVR0OBBYEFOFpRbGCcyAKmJ0s5z3Ahii6GYDdMA8GA1UdEwEB/wQFMAMB\n\
Af8wDgYDVR0PAQH/BAQDAgEGMAoGCCqGSM49BAMCA0gAMEUCIQCYhj6qYO018b+k\n\
THo9t4rdisRMQVK5qXp1b3TTiqwu0wIgPFW9G8RUUEgj76ET9gx6m2PWA+7QmoHs\n\
czkEzHeFhYU=\n\
-----END CERTIFICATE-----\n";

#[test]
fn root_ca_bundle_parses_certificates_and_refuses_garbage() {
    assert!(Http::with_root_ca_bundle_pem(TEST_CA_PEM).is_ok());
    assert!(Http::with_root_ca_bundle_pem(b"no certificates here").is_err());
    assert!(Http::with_root_ca_bundle_pem(b"").is_err());
    // A bundle of the same CA twice parses both blocks.
    let mut two = TEST_CA_PEM.to_vec();
    two.extend_from_slice(TEST_CA_PEM);
    assert!(Http::with_root_ca_bundle_pem(&two).is_ok());
    // A broken block inside a bundle is an error, not a partial read.
    let mut broken = TEST_CA_PEM.to_vec();
    broken.extend_from_slice(b"-----BEGIN CERTIFICATE-----\n%!#*\n-----END CERTIFICATE-----\n");
    assert!(Http::with_root_ca_bundle_pem(&broken).is_err());
}

struct Record(std::sync::Mutex<Vec<String>>);

impl Transport for Record {
    fn get(&self, url: &Url, _size: u64) -> Result<Vec<u8>, String> {
        self.0.lock().unwrap().push(url.as_str().to_owned());
        Ok(b"bytes".to_vec())
    }
}

#[test]
fn the_mirror_rewrites_urls_under_one_base() {
    let rec = Record(std::sync::Mutex::new(Vec::new()));
    let mirror = Mirror::new("https://mirror.internal/zoo/", rec).unwrap();
    let url = Url::from_str("https://huggingface.co/models/x/weights").unwrap();
    mirror.get(&url, 16).unwrap();
    let seen = mirror.inner.0.lock().unwrap();
    assert_eq!(seen.as_slice(), ["https://mirror.internal/zoo/huggingface.co/models/x/weights"]);
    assert!(Mirror::new("http://mirror.internal", Record(std::sync::Mutex::new(Vec::new()))).is_err());
    assert!(Mirror::new("https://mirror.internal/zoo?tenant=x", super::Offline).is_err());
    assert!(Mirror::new("https://mirror.internal/zoo?", super::Offline).is_err());
    assert!(Mirror::new("https://mirror.internal/zoo#tenant=x", super::Offline).is_err());
    assert!(Mirror::new("https://mirror.internal/zoo#", super::Offline).is_err());
    assert!(Mirror::new("https://mirror.internal/zoo%3Ftenant=x%23part", super::Offline).is_ok());
}

mod every_location;
