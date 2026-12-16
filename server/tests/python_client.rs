//! The Python client library (clients/python/turboembed, issue #2443),
//! installed from its packaged wheel, against real servers: one in
//! plaintext with a bearer token serving an embedding and a rerank model,
//! one over mutual TLS. clients/python/client_test.py holds each answer to
//! the generated stubs' own call; this side then reads the server's
//! metrics for the priority lane every call asked for.

#![cfg(feature = "full")]

#[allow(dead_code)]
#[path = "pii_release/certs.rs"]
mod certs;
mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::{cpu, make_rerank_bundle, tiny};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::{AuthConfig, Serve, Server, TlsConfig};

const TOKEN: &str = "python-client-token";

fn model(name: &str, bundle: &Path) -> ModelConfig {
    ModelConfig {
        name: Some(name.into()),
        bundle: bundle.to_str().unwrap().into(),
        device: Device::Index(cpu()),
        sessions: 2,
        precision: 0,
        max_batch: 0,
        max_seq: 0,
    }
}

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The certificates the TLS server and the client read, in a fresh directory.
fn cert_dir() -> Dir {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("python-client-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, pem) in [
        ("server.pem", certs::SERVER_CERT_PEM),
        ("server.key", certs::SERVER_KEY_PEM),
        ("client_ca.pem", certs::CLIENT_CA_PEM),
        ("ca.pem", certs::SERVER_CA_PEM),
        ("client.pem", certs::CLIENT_CERT_PEM),
        ("client.key", certs::CLIENT_KEY_PEM),
    ] {
        std::fs::write(dir.join(name), pem).unwrap();
    }
    Dir(dir)
}

/// The value of the sample `name{labels}` in a metrics exposition.
fn sample(metrics: &str, name: &str, labels: &str) -> Option<u64> {
    let key = format!("{name}{{{labels}}} ");
    metrics.lines().find_map(|l| l.strip_prefix(&key)).map(|v| v.parse().unwrap())
}

#[tokio::test]
#[ignore = "run by scripts/package-proto-stubs.sh with the packaged Python wheels"]
async fn python_client_library_against_the_server() {
    let python = std::env::var_os("TURBO_PYTHON_CLIENT").expect("the Python with the packaged wheels installed");
    let rerank = make_rerank_bundle("PAIR_BERT");
    let certs = cert_dir();

    let auth = AuthConfig::from_tokens([TOKEN], Vec::<&str>::new()).unwrap();
    let plain = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![model("embed", &tiny()), model("rerank", &rerank.0)],
        MAX,
        Serve { auth: Some(auth), ..Serve::default() },
    )
    .await
    .unwrap();
    plain.load().await.unwrap();
    let tls = TlsConfig {
        cert: certs.0.join("server.pem"),
        key: certs.0.join("server.key"),
        client_ca: Some(certs.0.join("client_ca.pem")),
    };
    let secure = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![model("embed", &tiny())],
        MAX,
        Serve { tls: Some(tls), ..Serve::default() },
    )
    .await
    .unwrap();
    secure.load().await.unwrap();

    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../clients/python/client_test.py");
    let args = [plain.local_addr().to_string(), TOKEN.into(), secure.local_addr().port().to_string()];
    let work = certs.0.clone();
    let status = tokio::task::spawn_blocking(move || {
        Command::new(python)
            .current_dir(&work)
            .arg("-I")
            .arg(script)
            .args(args)
            .arg(&work)
            .status()
            .expect("start the Python client checks")
    })
    .await
    .unwrap();
    assert!(status.success(), "the Python client checks failed: {status}");

    // Every call went through the client's channel, so every session ask
    // named a lane: none came in without the header, and the batch the
    // checks sent as bulk waited in the bulk lane.
    let m = plain.metrics();
    let asks = "turbo_kserve_model_session_requests_total";
    for name in ["embed", "rerank"] {
        let interactive = sample(&m, asks, &format!("model=\"{name}\",priority=\"interactive\",outcome=\"granted\""));
        assert!(interactive.unwrap_or(0) > 0, "{name}: no interactive asks\n{m}");
        let direct = format!("model=\"{name}\",priority=\"none\"");
        assert!(!m.lines().any(|l| l.starts_with(asks) && l.contains(&direct)), "{name}: an ask without a lane\n{m}");
    }
    let bulk = sample(&m, asks, "model=\"embed\",priority=\"bulk\",outcome=\"granted\"");
    assert_eq!(bulk, Some(3), "the 130 bulk texts go as three batches of at most 64\n{m}");

    secure.stop().await;
    plain.stop().await;
}
