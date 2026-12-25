//! A Google Drive folder as a source (#1736), against a small Drive API
//! stand-in started in-process: `files.list` queries answered from a
//! tree of folders and files, `files.get?alt=media` from their bytes,
//! and the zoo's own checks on whatever the folder serves.
#![cfg(feature = "http")]

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use turbo_scratch::Scratch;

use turbo_zoo::{
    Acceptances, Blobs, DriveAuth, GoogleDrive, Index, Policy, Sha256, Sha512, Sources, Transport, UserId, Zoo,
    ZooError,
};

const TEXT: &[u8] = b"hello hello hello\n";
const SA: &[u8] = b"a share-alike word list\n";
const FOLDER: &str = "application/vnd.google-apps.folder";

/// A permissive artifact `hello` and a share-alike one `sa`.
fn index() -> Index {
    let artifact = |id: &str, licence: &str, class: &str, bytes: &[u8]| {
        format!(
            r#"{{"id": "{id}", "kind": "KIND_LEXICON", "format": "FORMAT_TEXT", "version": "1",
              "license": "{licence}", "license_terms": "https://example.org/{id}/LICENSE", "trained_on": [],
              "class": "{class}", "attribution": "Example attribution for {id}.",
              "files": [{{"path": "lists/{id}.txt", "url": "https://example.org/{id}.txt", "size": {}, "sha256": "{}",
                "sha512": "{}"}}]}}"#,
            bytes.len(),
            Sha256::of(bytes),
            Sha512::of(bytes),
        )
    };
    let json = format!(
        r#"{{"zoo_version": 1, "artifacts": [{}, {}]}}"#,
        artifact("hello", "Apache-2.0", "CLASS_PERMISSIVE", TEXT),
        artifact("sa", "CC-BY-SA-4.0", "CLASS_SHARE_ALIKE", SA),
    );
    Index::parse(json.as_bytes()).unwrap()
}

/// One entry in the stand-in's tree: id, parent id, name, and the bytes
/// of a file (`None` for a folder).
type Entry = (&'static str, &'static str, String, Option<Vec<u8>>);

/// The request lines and headers (names lower-cased) the stand-in saw.
type Seen = Arc<Mutex<Vec<(String, Vec<String>)>>>;

/// Serves `tree` until the test ends, one request per connection.
fn stand_in(tree: Vec<Entry>) -> (String, Seen) {
    serve(move |target| answer(&tree, target))
}

fn serve(reply: impl Fn(&str) -> (&'static str, String, Vec<u8>) + Send + 'static) -> (String, Seen) {
    serve_on("127.0.0.1:0", reply)
}

fn serve_on(bind: &str, reply: impl Fn(&str) -> (&'static str, String, Vec<u8>) + Send + 'static) -> (String, Seen) {
    let listener = TcpListener::bind(bind).unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let seen: Seen = Arc::new(Mutex::new(Vec::new()));
    let log = seen.clone();
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            let mut conn = conn.unwrap();
            let mut reader = BufReader::new(conn.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let target = line.split(' ').nth(1).unwrap_or_default().to_owned();
            let mut headers = Vec::new();
            loop {
                let mut h = String::new();
                reader.read_line(&mut h).unwrap();
                if h.trim_end().is_empty() {
                    break;
                }
                headers.push(h.trim_end().to_ascii_lowercase());
            }
            log.lock().unwrap().push((target.clone(), headers));
            let (status, extra, body) = reply(&target);
            let head =
                format!("HTTP/1.1 {status}\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n", body.len());
            conn.write_all(head.as_bytes()).unwrap();
            conn.write_all(&body).unwrap();
        }
    });
    (endpoint, seen)
}

/// The status, any extra header lines, and the body for one request.
/// A list is sent as an empty page, then one file per page; a file whose
/// id starts `moved-` is redirected by a relative reference to
/// `/media/<the rest>`, which serves that file's bytes to anyone.
fn answer(tree: &[Entry], target: &str) -> (&'static str, String, Vec<u8>) {
    let ok = |body: Vec<u8>| ("200 OK", String::new(), body);
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let bytes_of = |id: &str| tree.iter().find(|(i, ..)| *i == id).and_then(|(.., b)| b.clone());
    if let Some(id) = path.strip_prefix("/media/") {
        return bytes_of(id).map_or(("404 Not Found", String::new(), Vec::new()), ok);
    }
    let params: Vec<(&str, String)> =
        query.split('&').filter_map(|kv| kv.split_once('=')).map(|(k, v)| (k, decode(v))).collect();
    let param = |k: &str| params.iter().find(|(n, _)| *n == k).map(|(_, v)| v.clone());
    if param("supportsAllDrives").as_deref() != Some("true") {
        return ("400 Bad Request", String::new(), b"supportsAllDrives".to_vec());
    }
    if path == "/drive/v3/files" {
        let q = param("q").unwrap_or_default();
        let (name, rest) = quoted(q.strip_prefix("name = '").unwrap());
        let (parent, rest) = quoted(rest.strip_prefix(" and '").unwrap());
        let folder = rest.contains("mimeType = '");
        let files: Vec<String> = tree
            .iter()
            .filter(|(_, p, n, bytes)| *p == parent && *n == name && bytes.is_none() == folder)
            .map(|(id, _, _, bytes)| match bytes {
                Some(b) => format!(r#"{{"id": "{id}", "size": "{}"}}"#, b.len()),
                None => format!(r#"{{"id": "{id}", "mimeType": "{FOLDER}"}}"#),
            })
            .collect();
        // Page 0 is empty, as Drive may send one, and page n holds file n.
        let at: usize = param("pageToken").map_or(0, |t| t.parse().unwrap());
        let more = at < files.len();
        let next = if more { format!(r#", "nextPageToken": "{}""#, at + 1) } else { String::new() };
        let page = at.checked_sub(1).and_then(|i| files.get(i)).cloned().unwrap_or_default();
        return ok(format!(r#"{{"files": [{page}]{next}}}"#).into_bytes());
    }
    let id = path.strip_prefix("/drive/v3/files/").unwrap_or_default();
    if param("alt").as_deref() != Some("media") {
        return ("400 Bad Request", String::new(), b"alt".to_vec());
    }
    if let Some(to) = id.strip_prefix("query-moved-") {
        return ("302 Found", format!("Location: ../../../media/{to}?next=https://example.org/object\r\n"), Vec::new());
    }
    if let Some(to) = id.strip_prefix("moved-") {
        return ("302 Found", format!("Location: ../../../media/{to}\r\n"), Vec::new());
    }
    bytes_of(id).map_or(("404 Not Found", String::new(), Vec::new()), ok)
}

/// The query string literal at the start of `s`, unescaped, and what
/// follows its closing quote.
fn quoted(s: &str) -> (String, &str) {
    let mut out = String::new();
    let mut chars = s.char_indices();
    while let Some((i, c)) = chars.next() {
        match c {
            '\\' => out.push(chars.next().unwrap().1),
            '\'' => return (out, &s[i + 1..]),
            c => out.push(c),
        }
    }
    panic!("unterminated literal in {s}")
}

fn decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            out.push(u8::from_str_radix(std::str::from_utf8(&b[i + 1..i + 3]).unwrap(), 16).unwrap());
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).unwrap()
}

/// A store root `top` with `blobs/sha256/<hex of TEXT>` below it.
fn blob_tree(bytes: &[u8]) -> Vec<Entry> {
    vec![
        ("blobsid", "top", "blobs".into(), None),
        ("shaid", "blobsid", "sha256".into(), None),
        ("fileid", "shaid", Sha256::of(TEXT).to_string(), Some(bytes.to_vec())),
    ]
}

fn cache(name: &str) -> Scratch {
    Scratch::at(std::env::temp_dir().join(format!("turbo-zoo-drive-{name}-{}", std::process::id())))
}

fn alice() -> UserId {
    "alice".parse().unwrap()
}

#[test]
fn a_relative_redirect_keeps_an_absolute_url_inside_its_query() {
    let mut tree = blob_tree(TEXT);
    tree[2].0 = "query-moved-textid";
    tree.push(("textid", "elsewhere", "body".into(), Some(TEXT.to_vec())));
    let (endpoint, seen) = stand_in(tree);
    let drive = GoogleDrive::with("gdrive://top", Some(&endpoint), DriveAuth::Token("tok-1".into())).unwrap();
    let index = index();
    let artifact = index.get("hello").unwrap();
    assert_eq!(drive.get_file(artifact, &artifact.files[0]).unwrap(), TEXT);
    let seen = seen.lock().unwrap();
    let (target, headers) = seen.last().unwrap();
    assert_eq!(target, "/media/textid?next=https://example.org/object");
    assert!(!headers.iter().any(|h| h.starts_with("authorization") || h.starts_with("x-goog-api-key")));
}

#[test]
fn a_file_is_read_from_the_blob_layout_with_the_bearer_token() {
    let (endpoint, seen) = stand_in(blob_tree(TEXT));
    let drive = GoogleDrive::with("gdrive://top", Some(&endpoint), DriveAuth::Token("tok-1".into())).unwrap();
    let dir = cache("blob");
    let zoo = Zoo::new(index(), dir.to_path_buf(), Policy::default(), &drive);
    let got = zoo.fetch("hello", &alice(), &Acceptances::default()).map(|f| std::fs::read(&f.files[0]).unwrap());
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(got.unwrap(), TEXT);
    let seen = seen.lock().unwrap();
    // Two pages each for blobs, sha256 and the file, then its bytes.
    assert_eq!(seen.len(), 7, "{seen:?}");
    for (target, headers) in seen.iter() {
        assert!(headers.contains(&"authorization: bearer tok-1".to_string()), "{target}: {headers:?}");
        assert!(!target.contains("key="), "{target}");
    }
    assert!(seen[6].0.starts_with("/drive/v3/files/fileid?alt=media"), "{}", seen[6].0);
}

#[test]
fn folder_ids_are_remembered_between_files() {
    let (endpoint, seen) = stand_in(blob_tree(TEXT));
    let drive = GoogleDrive::with("gdrive://top", Some(&endpoint), DriveAuth::Token("t".into())).unwrap();
    let index = index();
    let a = index.get("hello").unwrap();
    assert_eq!(drive.get_file(a, &a.files[0]).unwrap(), TEXT);
    assert_eq!(drive.get_file(a, &a.files[0]).unwrap(), TEXT);
    // The second read asks only for the file (two pages) and its bytes.
    assert_eq!(seen.lock().unwrap().len(), 10);
}

#[test]
fn a_file_not_in_the_blob_layout_is_read_at_its_artifact_path_below_named_folders() {
    let tree = vec![
        ("data", "root", "it's data".into(), None),
        ("models", "data", "models".into(), None),
        ("hello", "models", "hello".into(), None),
        ("lists", "hello", "lists".into(), None),
        ("other", "lists", "hello.txt".into(), Some(b"other bytes, same name\n".to_vec())),
        ("moved-textid", "lists", "hello.txt".into(), Some(TEXT.to_vec())),
        ("textid", "elsewhere", "hello.txt".into(), Some(TEXT.to_vec())),
    ];
    let (endpoint, seen) = stand_in(tree);
    let address = "gdrive://root/it's data/models";
    let drive = GoogleDrive::with(address, Some(&endpoint), DriveAuth::ApiKey("key/1".into())).unwrap();
    let index = index();
    let a = index.get("hello").unwrap();
    assert_eq!(drive.get_file(a, &a.files[0]).unwrap(), TEXT);
    let seen = seen.lock().unwrap();
    // The file of the right size comes after an empty page and a page
    // holding one of another size; its bytes are behind a relative
    // redirect, followed unsigned.
    let (last, signed) = seen.split_last().unwrap();
    assert_eq!(last.0, "/media/textid");
    assert!(seen.iter().any(|(t, _)| t.contains("pageToken=2")), "{seen:?}");
    assert!(!seen.iter().any(|(t, _)| t.contains("/drive/v3/files/other")), "{seen:?}");
    for (target, headers) in signed {
        assert!(!target.contains("key"), "{target}");
        assert!(headers.contains(&"x-goog-api-key: key/1".to_string()), "{headers:?}");
        assert!(!headers.iter().any(|h| h.starts_with("authorization")), "{headers:?}");
    }
    assert!(!last.1.iter().any(|h| h.starts_with("x-goog-api-key") || h.starts_with("authorization")), "{last:?}");
}

#[test]
fn what_the_folder_lacks_or_serves_wrong_falls_through_to_the_next_source() {
    let store = cache("store");
    Blobs::new(&store).put(TEXT).unwrap();
    // A file of another size is not downloaded at all.
    let cases = [
        (vec![], "gdrive://top: no blobs/sha256/"),
        (blob_tree(b"short\n"), "gdrive://top: no blobs/sha256/"),
        (blob_tree(b"hello hello hellO\n"), "SHA-256 is"),
    ];
    for (tree, why) in cases {
        let (endpoint, _) = stand_in(tree);
        let drive = || GoogleDrive::with("gdrive://top", Some(&endpoint), DriveAuth::Token("t".into())).unwrap();
        let empty = cache("empty");
        let lacking = Sources::new().then("gdrive://top", drive()).then("empty", Blobs::new(&empty));
        let alone_dir = cache("alone");
        let alone = Zoo::new(index(), alone_dir.to_path_buf(), Policy::default(), &lacking);
        let err = alone.fetch("hello", &alice(), &Acceptances::default()).unwrap_err().to_string();
        assert!(err.contains(why) && err.contains("empty: "), "{err}");
        let sources = Sources::new().then("gdrive://top", drive()).then("store", Blobs::new(&store));
        let dir = cache("through");
        let zoo = Zoo::new(index(), dir.to_path_buf(), Policy::default(), &sources);
        let got = zoo.fetch("hello", &alice(), &Acceptances::default()).map(|f| std::fs::read(&f.files[0]).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(got.unwrap(), TEXT);
    }
    let _ = std::fs::remove_dir_all(&store);
}

#[test]
fn terms_not_accepted_are_refused_before_drive_is_asked() {
    let (endpoint, seen) = stand_in(blob_tree(TEXT));
    let drive = GoogleDrive::with("gdrive://top", Some(&endpoint), DriveAuth::Token("t".into())).unwrap();
    let dir = cache("refused");
    let zoo = Zoo::new(index(), dir.to_path_buf(), Policy::default(), &drive);
    let err = zoo.fetch("sa", &alice(), &Acceptances::default()).unwrap_err();
    assert!(matches!(err, ZooError::NotAccepted { .. }), "{err}");
    assert!(seen.lock().unwrap().is_empty());
}

#[test]
fn bad_addresses_endpoints_and_credentials_are_refused_before_any_request() {
    let token = || DriveAuth::Token("t".into());
    for bad in ["gdrive://", "gdrive://a b", "gdrive://id/../x", "gdrive://id//x", "drive://id"] {
        assert!(GoogleDrive::with(bad, None, token()).is_err(), "{bad}");
    }
    for bad in ["ftp://host", "http://", "http://host/path", "https://user@host"] {
        assert!(GoogleDrive::with("gdrive://id", Some(bad), token()).is_err(), "{bad}");
    }
    assert!(GoogleDrive::with("gdrive://id", None, DriveAuth::Token(String::new())).is_err());
    assert!(GoogleDrive::with("gdrive://id", None, DriveAuth::ApiKey("a key".into())).is_err());
    let none = GoogleDrive::from_vars("gdrive://id", |_| None).err().unwrap();
    assert!(none.contains("GOOGLE_OAUTH_ACCESS_TOKEN"), "{none}");
    let empty = GoogleDrive::from_vars("gdrive://id", |_| Some(String::new()));
    assert!(empty.is_err());
    let key = GoogleDrive::from_vars("gdrive://id", |k| (k == "GOOGLE_API_KEY").then(|| "k".into()));
    assert_eq!(key.unwrap().address(), "gdrive://id");
    let url = "https://example.org/x".parse().unwrap();
    let drive = GoogleDrive::with("gdrive://id", None, token()).unwrap();
    assert!(drive.get(&url, 8).unwrap_err().contains("not its address"));
}

#[test]
fn drive_http_requires_an_explicit_loopback_port() {
    let open = |endpoint| GoogleDrive::with("gdrive://top", Some(endpoint), DriveAuth::ApiKey("fixture".into()));
    for valid in ["http://127.0.0.1:80", "http://localhost:443", "http://[::1]:1234"] {
        assert!(open(valid).is_ok(), "{valid}");
    }
    for invalid in ["http://example.org:80", "http://localhost", "http://localhost:0", "http://user@localhost:80"] {
        assert!(open(invalid).is_err(), "{invalid}");
    }
}

#[test]
fn drive_checks_the_origin_before_each_redirect_request() {
    let (other, other_seen) = serve(|_| ("200 OK", String::new(), b"{}".to_vec()));
    for first in [true, false] {
        let other = other.clone();
        let (endpoint, seen) = serve(move |target| {
            let next = if first || target == "/again" { other.as_str() } else { "/again" };
            ("302 Found", format!("Location: {next}\r\n"), Vec::new())
        });
        let drive = GoogleDrive::with("gdrive://top", Some(&endpoint), DriveAuth::ApiKey("fixture".into())).unwrap();
        let index = index();
        let artifact = index.get("hello").unwrap();
        let error = drive.get_file(artifact, &artifact.files[0]).unwrap_err();
        assert!(other_seen.lock().unwrap().is_empty());
        assert!(error.contains("redirect outside the Drive endpoint"), "{error}");
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), if first { 1 } else { 2 });
        assert!(seen[0].1.contains(&"x-goog-api-key: fixture".into()));
        if !first {
            assert!(!seen[1].1.iter().any(|h| h.starts_with("authorization:") || h.starts_with("x-goog-api-key:")));
        }
    }
}

#[test]
fn a_drive_redirect_loop_stops_after_ten_unsigned_requests() {
    let (endpoint, seen) = serve(|_| ("302 Found", "Location: /again\r\n".into(), Vec::new()));
    let drive = GoogleDrive::with("gdrive://top", Some(&endpoint), DriveAuth::Token("fixture".into())).unwrap();
    let index = index();
    let artifact = index.get("hello").unwrap();
    let error = drive.get_file(artifact, &artifact.files[0]).unwrap_err();
    assert!(error.contains("more than 10 redirects"), "{error}");
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 11);
    assert!(seen[0].1.contains(&"authorization: bearer fixture".into()));
    for (path, headers) in &seen[1..] {
        assert_eq!(path, "/again");
        assert!(!headers.iter().any(|h| h.starts_with("authorization:") || h.starts_with("x-goog-api-key:")));
    }
}

#[test]
fn drive_checks_endpoint_authorities() {
    let open = |endpoint| GoogleDrive::with("gdrive://top", Some(endpoint), DriveAuth::Token("fixture".into()));
    for valid in ["https://example.org", "https://example.org:443", "https://[::1]:9443"] {
        assert!(open(valid).is_ok(), "{valid}");
    }
    for invalid in [
        "https://:443",
        "https://:",
        "https://[]:443",
        "https://example.org:",
        "https://example.org:0",
        "https://example.org:65536",
        "https://example.org:notaport",
        "http://127.0.0.1.example.org:80",
        "http://127.0.0.1:80@example.org",
        "http://[::ffff:127.0.0.1]:80",
        "HTTP://127.0.0.1:80",
    ] {
        assert!(open(invalid).is_err(), "{invalid}");
    }
}

#[test]
fn drive_reads_unsigned_media_from_another_origin() {
    for (bind, status) in [
        ("127.0.0.1:0", "301 Moved Permanently"),
        ("[::1]:0", "302 Found"),
        ("127.0.0.1:0", "303 See Other"),
        ("[::1]:0", "307 Temporary Redirect"),
        ("127.0.0.1:0", "308 Permanent Redirect"),
    ] {
        let (content, downloads) = serve_on(bind, |path| match path {
            "/objects/start" => ("307 Temporary Redirect", "Location: data\r\n".into(), Vec::new()),
            "/objects/data" => ("200 OK", String::new(), TEXT.to_vec()),
            _ => ("404 Not Found", String::new(), Vec::new()),
        });
        let tree = blob_tree(TEXT);
        let (api, requests) = serve(move |path| {
            if path.starts_with("/drive/v3/files/fileid?alt=media") {
                (status, format!("Location: {content}/objects/start\r\n"), Vec::new())
            } else {
                answer(&tree, path)
            }
        });
        let index = index();
        let artifact = index.get("hello").unwrap();
        for (auth, header) in [
            (DriveAuth::ApiKey("fixture".into()), "x-goog-api-key: fixture"),
            (DriveAuth::Token("fixture".into()), "authorization: bearer fixture"),
        ] {
            let drive = GoogleDrive::with("gdrive://top", Some(&api), auth).unwrap();
            assert_eq!(drive.get_file(artifact, &artifact.files[0]).unwrap(), TEXT);
            assert!(requests.lock().unwrap().last().unwrap().1.iter().any(|h| h == header));
        }
        let downloads = downloads.lock().unwrap();
        assert_eq!(downloads.len(), 4);
        for (_, headers) in downloads.iter() {
            assert!(!headers.iter().any(|h| h.starts_with("authorization:") || h.starts_with("x-goog-api-key:")));
        }
    }
}

#[test]
fn drive_reads_revised_artifacts_from_revision_cache_directory_and_keeps_original_distinct() {
    const REVISED: &[u8] = b"fixed fixed fixed\n";
    let json = format!(
        r#"{{"zoo_version": 1, "artifacts": [{{"id": "hello", "kind": "KIND_LEXICON", "format": "FORMAT_TEXT",
          "version": "1", "license": "Apache-2.0", "license_terms": "https://example.org/hello/LICENSE",
          "trained_on": [], "class": "CLASS_PERMISSIVE", "attribution": "Example attribution for hello.",
          "files": [{{"path": "lists/hello.txt", "url": "https://example.org/hello-v1.txt", "size": {},
            "sha256": "{}", "sha512": "{}"}}],
          "revisions": [{{"date": "2026-06-01", "reason": "Fix lexicon typo.",
            "files": [{{"path": "lists/hello.txt", "url": "https://example.org/hello-r1.txt", "size": {},
              "sha256": "{}", "sha512": "{}"}}]}}]}}]}}"#,
        TEXT.len(),
        Sha256::of(TEXT),
        Sha512::of(TEXT),
        REVISED.len(),
        Sha256::of(REVISED),
        Sha512::of(REVISED),
    );
    let idx = Index::parse(json.as_bytes()).unwrap();
    let tree = vec![
        ("orig-dir", "top", "hello".into(), None),
        ("orig-lists", "orig-dir", "lists".into(), None),
        ("orig-file", "orig-lists", "hello.txt".into(), Some(TEXT.to_vec())),
        ("rev-dir", "top", "hello@revision-2026-06-01".into(), None),
        ("rev-lists", "rev-dir", "lists".into(), None),
        ("rev-file", "rev-lists", "hello.txt".into(), Some(REVISED.to_vec())),
    ];
    let (endpoint, _) = stand_in(tree);
    let drive = GoogleDrive::with("gdrive://top", Some(&endpoint), DriveAuth::Token("tok-1".into())).unwrap();
    let sources = Sources::new().then("gdrive://top", drive);
    let scratch = cache("revised");
    let zoo = Zoo::new(idx, scratch.to_path_buf(), Policy::default(), &sources);

    let latest = zoo.fetch("hello@1", &alice(), &Acceptances::default()).unwrap();
    assert_eq!(std::fs::read(&latest.files[0]).unwrap(), REVISED);

    let original = zoo.fetch("hello@1-no-revision", &alice(), &Acceptances::default()).unwrap();
    assert_eq!(std::fs::read(&original.files[0]).unwrap(), TEXT);
}
