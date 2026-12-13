//! A stand-in model served over plain HTTP on loopback, and what the
//! model-by-id tests share: the tiny static bundle's files laid out as a
//! Hugging Face repository and as a zoo bundle, a transport that sends
//! their production addresses to the loopback server, and one inference.

#![allow(dead_code)]

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use serde_json::{Value, json};
use tonic::transport::Channel;
use turbo_kserve::catalog::Catalog;
use turbo_kserve::catalog::by_id::ById;
use turbo_kserve::config::{Args, DEFAULT_MAX_MESSAGE_BYTES};
use turbo_kserve::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use turbo_kserve::proto::model_infer_request::InferInputTensor;
use turbo_kserve::proto::{InferTensorContents, ModelInferRequest};
use turbo_kserve::{Serve, Server};
use turbo_zoo::{Index, Transport, Url, UserId};

/// The stand-in's model id, as the tiny static bundle's manifest gives it.
pub const MODEL: &str = "turbo-testdata/tiny-bert-static-16";
/// The commit its recipe pins.
pub const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
/// Where the recipe says the repository is.
pub const REPOSITORY: &str = "https://huggingface.co/turbo-testdata/tiny-bert-static-16";

pub fn testdata(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata").join(name)
}

pub fn read(path: &Path) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Files served over HTTP/1.1 on loopback by request path, one connection
/// at a time; every GET is counted, served or not.
pub struct Loopback {
    pub base: String,
    pub gets: Arc<AtomicUsize>,
    files: Arc<Mutex<HashMap<String, Vec<u8>>>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Loopback {
    pub fn serve(files: HashMap<String, Vec<u8>>) -> Loopback {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let (gets, stop) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicBool::new(false)));
        let files = Arc::new(Mutex::new(files));
        let (g, s, f) = (gets.clone(), stop.clone(), files.clone());
        let thread = std::thread::spawn(move || {
            for conn in listener.incoming() {
                if s.load(Ordering::SeqCst) {
                    break;
                }
                if let Ok(conn) = conn {
                    answer(conn, &g, &f);
                }
            }
        });
        Loopback { base, gets, files, stop, thread: Some(thread) }
    }

    pub fn gets(&self) -> usize {
        self.gets.load(Ordering::SeqCst)
    }

    /// Replaces the bytes served at `path`.
    pub fn put(&self, path: &str, bytes: Vec<u8>) {
        self.files.lock().unwrap().insert(path.to_owned(), bytes);
    }
}

impl Drop for Loopback {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.base.trim_start_matches("http://"));
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn answer(mut conn: TcpStream, gets: &AtomicUsize, files: &Mutex<HashMap<String, Vec<u8>>>) {
    let mut lines = BufReader::new(conn.try_clone().unwrap()).lines();
    let Some(Ok(request)) = lines.next() else { return };
    for line in lines.by_ref() {
        if line.map_or(true, |l| l.is_empty()) {
            break;
        }
    }
    let path = request.split(' ').nth(1).unwrap_or("").to_owned();
    gets.fetch_add(1, Ordering::SeqCst);
    let body = files.lock().unwrap().get(&path).cloned();
    let (status, body) = match body {
        Some(b) => ("200 OK", b),
        None => ("404 Not Found", Vec::new()),
    };
    let head = format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
    let _ = conn.write_all(head.as_bytes()).and_then(|()| conn.write_all(&body));
}

/// Sends every address under `from` (an https origin) to the loopback
/// server, over plain HTTP with ureq's defaults; anything else is refused.
pub struct ToLoopback {
    pub from: String,
    pub to: String,
    agent: ureq::Agent,
}

impl ToLoopback {
    pub fn new(from: &str, loopback: &Loopback) -> ToLoopback {
        ToLoopback { from: from.into(), to: loopback.base.clone(), agent: ureq::Agent::config_builder().build().into() }
    }
}

impl Transport for ToLoopback {
    fn get(&self, url: &Url, size: u64) -> Result<Vec<u8>, String> {
        let rest = url.as_str().strip_prefix(&self.from).ok_or_else(|| format!("{url} is not under {}", self.from))?;
        let mut resp = self.agent.get(format!("{}{rest}", self.to)).call().map_err(|e| e.to_string())?;
        resp.body_mut().with_config().limit(size.saturating_add(1)).read_to_vec().map_err(|e| e.to_string())
    }
}

/// A transport that must not be asked: every ask is counted and fails.
#[derive(Default)]
pub struct Unreachable(pub AtomicUsize);

impl Transport for Unreachable {
    fn get(&self, url: &Url, _size: u64) -> Result<Vec<u8>, String> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Err(format!("{url}: no network in this test"))
    }
}

/// The tiny static bundle's table and tokenizer as the files of a
/// Model2Vec repository at COMMIT, by request path, and its recipe with
/// `edit` applied: the bundle's manifest without what sealing writes.
pub fn repository(edit: impl FnOnce(&mut Value)) -> (HashMap<String, Vec<u8>>, String) {
    let bundle = testdata("tiny-static-bundle");
    let upstream = [
        ("tokenizer.json", read(&bundle.join("tokenizer.json"))),
        ("model.safetensors", read(&bundle.join("weights/static.safetensors"))),
        ("config.json", br#"{"normalize": true, "max_length": 32}"#.to_vec()),
    ];
    let mut m: Value = serde_json::from_slice(&read(&bundle.join("manifest.json"))).unwrap();
    let o = m.as_object_mut().unwrap();
    o.remove("files");
    let st = o["static_embedding"].as_object_mut().unwrap();
    st.remove("distilled_from");
    st.remove("quality");
    o["artifacts"][0].as_object_mut().unwrap().remove("produced_by");
    o["reference"].as_object_mut().unwrap().remove("produced_by");
    o["model"]["source"] = json!({ "repository": REPOSITORY, "commit": COMMIT });
    let sha = |i: usize| turbo_zoo::Sha256::of(&upstream[i].1).to_string();
    let pins = json!([
        { "path": "tokenizer.json", "to": "tokenizer.json", "sha256": sha(0) },
        { "path": "model.safetensors", "to": "weights/static.safetensors", "sha256": sha(1) },
        { "path": "config.json", "sha256": sha(2) }
    ]);
    let mut recipe = json!({ "manifest": m, "upstream": pins });
    edit(&mut recipe);
    let prefix = REPOSITORY.trim_start_matches("https://huggingface.co");
    let files = upstream.into_iter().map(|(p, b)| (format!("{prefix}/resolve/{COMMIT}/{p}"), b)).collect();
    (files, serde_json::to_string_pretty(&recipe).unwrap())
}

/// A catalog on `home` over `index`, fetching zoo files through `transport`.
pub fn catalog(home: &Path, index: Index, transport: impl Transport + Send + Sync + 'static) -> Catalog {
    Catalog { home: home.to_path_buf(), index: Arc::new(index), transport: Arc::new(transport), data: None }
}

pub fn by<'a>(
    catalog: &'a Catalog,
    recipes: &'a [(&'a str, &'a str)],
    upstream: &'a (dyn Transport + Sync),
    user: Option<&str>,
    accept_terms: bool,
) -> ById<'a> {
    let user = user.map(|u| u.parse::<UserId>().unwrap());
    let upstream_cap = turbo_kserve::catalog::by_id::UPSTREAM_FILE_CAP;
    ById { catalog, recipes, upstream, user, accept_terms, upstream_cap }
}

/// Starts the server the way `turbo-kserve --model id=ID,...` does:
/// parse, resolve through `by`, start and load. Returns the bundle
/// directory served and the raw vector bytes of one text.
pub async fn serve_and_embed(by: &ById<'_>, model: &str) -> (String, Vec<u8>) {
    let flags = ["--listen", "127.0.0.1:0", "--model", &format!("id={model},device=cpu,sessions=1")];
    let mut args = Args::parse_with(flags.map(String::from), |_| None).unwrap();
    let name = args.by_id[0].name.clone();
    by.resolve_all(&mut args.models, &args.by_id).unwrap();
    let bundle = args.models[0].bundle.clone();
    let s = Server::start(args.listen, args.models, DEFAULT_MAX_MESSAGE_BYTES, Serve::default()).await.unwrap();
    s.load().await.unwrap();
    let mut k = GrpcInferenceServiceClient::<Channel>::connect(format!("http://{}", s.local_addr())).await.unwrap();
    let texts = vec![b"The quick brown fox".to_vec()];
    let req = ModelInferRequest {
        model_name: name,
        inputs: vec![InferInputTensor {
            name: "texts".into(),
            datatype: "BYTES".into(),
            shape: vec![1],
            contents: Some(InferTensorContents { bytes_contents: texts, ..Default::default() }),
            ..Default::default()
        }],
        ..Default::default()
    };
    let out = k.model_infer(req).await.unwrap().into_inner();
    s.stop().await;
    (bundle, out.raw_output_contents[0].to_vec())
}

/// The entries of `dir`, by name, or none when it is absent.
pub fn names(dir: &Path) -> Vec<String> {
    let Ok(rd) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut v: Vec<String> = rd.map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    v.sort();
    v
}
