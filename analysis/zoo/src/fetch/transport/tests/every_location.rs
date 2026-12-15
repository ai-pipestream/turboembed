//! A file whose every location fails, driven through the plain HTTP read
//! against a local endpoint answering 500: the joined error names each
//! address once, and the zoo wrap names the main one once at the front.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::str::FromStr;

use super::HELLO;
use crate::fetch::Zoo;
use crate::fetch::transport::{Transport, config, read};
use crate::{Acceptances, Index, Policy, Sha256, Sha512, Url, UserId};

/// Answers every request with `status` and no body, on its own thread.
fn serve_status(status: &'static str) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            let Ok(mut conn) = conn else { continue };
            for line in BufReader::new(conn.try_clone().unwrap()).lines() {
                if line.map_or(true, |l| l.is_empty()) {
                    break;
                }
            }
            let _ = conn
                .write_all(format!("HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").as_bytes());
        }
    });
    addr
}

/// The production agent's settings over plain HTTP to the local
/// address paired with each indexed one.
struct Routed(ureq::Agent, Vec<(&'static str, String)>);

impl Transport for Routed {
    fn get(&self, url: &Url, size: u64) -> Result<Vec<u8>, String> {
        read(&self.0, &self.1.iter().find(|(at, _)| *at == url.as_str()).unwrap().1, size)
    }
}

#[test]
fn a_fetch_failing_at_every_location_names_each_address_once() {
    let first = "https://first.example.org/hello.txt";
    let second = "https://second.example.org/copies/hello.txt";
    let base = serve_status("500 Internal Server Error");
    let routed = Routed(config().build().into(), vec![(first, format!("{base}/one")), (second, format!("{base}/two"))]);
    let index = |rest: &str| {
        let json = format!(
            r#"{{"zoo_version": 1, "artifacts": [{{"id": "hello", "kind": "KIND_LEXICON", "format": "FORMAT_TEXT",
              "version": "1", "license": "Apache-2.0", "license_terms": "https://first.example.org/LICENSE",
              "trained_on": [], "class": "CLASS_PERMISSIVE", "attribution": "Example attribution.",
              "files": [{{"path": "hello.txt", "url": "{first}"{rest}, "size": {}, "sha256": "{}", "sha512": "{}"}}]}}]}}"#,
            HELLO.len(),
            Sha256::of(HELLO),
            Sha512::of(HELLO)
        );
        Index::parse(json.as_bytes()).unwrap()
    };
    let user: UserId = "alice".parse().unwrap();
    let fetch = |name: &str, index: Index| {
        let dir =
            turbo_scratch::Scratch::at(std::env::temp_dir().join(format!("turbo-zoo-{name}-{}", std::process::id())));
        let zoo = Zoo::new(index, dir.to_path_buf(), Policy::default(), &routed);
        zoo.fetch("hello", &user, &Acceptances::default()).map(|_| ()).map_err(|e| e.to_string())
    };
    let err = fetch("every-location", index(&format!(r#", "also": ["{second}"]"#))).unwrap_err();
    assert_eq!(err.matches(first).count(), 1, "{err}");
    assert_eq!(err.matches(second).count(), 1, "{err}");
    assert!(err.starts_with(&format!("GET {first}: ")), "{err}");
    assert!(err.contains(&format!("; {second}: ")), "{err}");
    assert_eq!(err.matches("500").count(), 2, "{err}");
    let direct_index = index(&format!(r#", "also": ["{second}"]"#));
    let artifact = direct_index.get("hello").unwrap();
    let direct = routed.get_file(artifact, &artifact.files[0]).unwrap_err();
    assert_eq!(direct, format!("{first}: http status: 500; {second}: http status: 500"));
    let inner = routed.get(&Url::from_str(first).unwrap(), HELLO.len() as u64).unwrap_err();
    let err = fetch("one-location", index("")).unwrap_err();
    assert_eq!(err, format!("GET {first}: {inner}"));
}
