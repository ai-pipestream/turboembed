//! The licence check of every load (docs/kserve.md, Licences at load,
//! #4527): a model under terms that are not permissive loads only after
//! a person's yes, `--accept-terms` at start or `accept_licences` on
//! LoadBundle, with or without a catalog. Restricted terms (the zoo's
//! refused class) and licences the zoo does not know are asked about like
//! accept-first ones; permissive bundles load as before.

use crate::common;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use tonic::Code;
use turbo_kserve::api::TURBO_E_INVALID_STATE;
use turbo_kserve::catalog::Catalog;
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::proto::ModelReadyRequest;
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::{CapabilitiesRequest, LoadBundleRequest};
use turbo_kserve::{Serve, Server};
use turbo_scratch::Scratch;
use turbo_zoo::{Acceptances, Index, Licence, Offline, Requirement};

/// Licences with no text the acceptance file can hold: the zoo's refused
/// class, and one it does not know (with characters a header cannot carry
/// as they are).
const RESTRICTED: [&str; 4] =
    ["LicenseRef-ResearchOnly", "CC-BY-NC-ND-4.0", "LicenseRef-Proprietary", "Our Licence, v2 \u{e9}dition"];

fn scratch(name: &str) -> Scratch {
    Scratch::at(std::env::temp_dir().join(format!("turbo-licence-gate-{name}-{}", std::process::id())))
}

fn copy_of(name: &str, to: &Path) -> PathBuf {
    let mut stack = vec![(Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata").join(name), to.to_path_buf())];
    while let Some((src, dst)) = stack.pop() {
        fs::create_dir_all(&dst).unwrap();
        for e in fs::read_dir(&src).unwrap() {
            let e = e.unwrap();
            if e.file_type().unwrap().is_dir() {
                stack.push((e.path(), dst.join(e.file_name())));
            } else {
                fs::copy(e.path(), dst.join(e.file_name())).unwrap();
            }
        }
    }
    to.to_path_buf()
}

/// The tiny bundle of heads under `dir`, its model under `model` and,
/// with `head`, its `pos` head trained on data under that licence.
fn bundle(dir: &Path, name: &str, model: &str, head: Option<&str>) -> PathBuf {
    let to = copy_of("tiny-bert-heads-bundle", &dir.join(name));
    let path = to.join("manifest.json");
    let mut m: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    m["model"]["license"] = model.into();
    if let Some(spdx) = head {
        m["head_provenance"] = serde_json::json!([{
            "head": "pos", "commit": "0".repeat(40), "encoder_manifest_sha256": "0".repeat(64),
            "corpus_id": "a-treebank", "corpus_name": "A treebank", "license": spdx, "spdx": spdx,
            "terms": "https://example.org/treebank/README", "attribution": "Trained on a treebank.",
            "corpus_sha256": "0".repeat(64), "recorded": "1", "best_epoch": 1, "metric": "accuracy",
            "dev_score": 0.5, "test_score": 0.5, "baseline_score": 0.25
        }]);
    }
    assert_eq!(m["heads"][0]["name"], "pos");
    fs::write(&path, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
    to
}

fn model(name: &str, bundle: &Path) -> ModelConfig {
    ModelConfig {
        name: Some(name.into()),
        bundle: bundle.to_string_lossy().into_owned(),
        device: Device::Index(common::cpu()),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    }
}

/// Starts a server on `bundle` with `serve` and loads it: the error, or
/// None once the model is ready.
async fn start(bundle: &Path, serve: Serve) -> Option<String> {
    let s = Server::start("127.0.0.1:0".parse().unwrap(), vec![model("m", bundle)], MAX, serve).await.unwrap();
    let loaded = s.load().await;
    if loaded.is_ok() {
        let mut k = common::kserve(&s).await;
        let ready = k.model_ready(ModelReadyRequest { name: "m".into(), version: String::new() }).await.unwrap();
        assert!(ready.into_inner().ready);
    }
    s.stop().await;
    loaded.err()
}

fn catalog(home: &Path) -> Catalog {
    Catalog { home: home.to_path_buf(), index: Arc::new(Index::builtin()), transport: Arc::new(Offline), data: None }
}

fn sa() -> Requirement {
    Requirement::of(Licence::CcBySa40).unwrap()
}

#[tokio::test]
async fn restricted_terms_refuse_a_start_until_accept_terms() {
    let dir = scratch("start-restricted");
    for (i, id) in RESTRICTED.iter().enumerate() {
        let b = bundle(&dir, &format!("b{i}"), id, None);
        let e = start(&b, Serve::default()).await.unwrap_or_else(|| panic!("{id} loaded with no yes"));
        assert!(e.contains(&id.to_string()) || e.contains(&format!("{id:?}")), "{id}: {e}");
        assert!(e.contains("--accept-terms") && e.contains("model's own terms"), "{id}: {e}");
        assert_eq!(start(&b, Serve { accept_terms: true, ..Serve::default() }).await, None, "{id}");
    }
    let e = start(&bundle(&dir, "head", "Apache-2.0", Some("LicenseRef-ResearchOnly")), Serve::default()).await;
    let e = e.expect("a head trained on research-only data asks too");
    assert!(e.contains("(training data of head \"pos\"): LicenseRef-ResearchOnly is CLASS_REFUSED"), "{e}");
}

#[tokio::test]
async fn accept_first_terms_without_a_catalog_need_a_yes_too() {
    let dir = scratch("start-sa");
    let b = bundle(&dir, "sa", "CC-BY-SA-4.0", None);
    let e = start(&b, Serve::default()).await.expect("CC BY-SA loaded with no yes and no catalog");
    assert!(e.contains("CC-BY-SA-4.0 is CLASS_SHARE_ALIKE") && e.contains(&sa().text), "{e}");
    assert!(e.contains("--accept-terms") && e.contains("--catalog-dir"), "{e}");
    assert_eq!(start(&b, Serve { accept_terms: true, ..Serve::default() }).await, None);
    let free = bundle(&dir, "free", "Apache-2.0", Some("CC-BY-4.0"));
    assert_eq!(start(&free, Serve::default()).await, None, "permissive parts need nothing");
}

/// A head that records a class needing acceptance with no licence named
/// for it that needs a yes has no terms to accept, so no yes admits it
/// (#4478); a restricted licence named for it is asked like any other.
#[tokio::test]
async fn a_head_class_with_no_licence_to_accept_is_refused_even_with_accept_terms() {
    let dir = scratch("start-class");
    let classed = |name: &str, spdx: Option<&str>| {
        let b = bundle(&dir, name, "Apache-2.0", spdx);
        let path = b.join("manifest.json");
        let mut m: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        m["model"]["license_class"] = "CLASS_PERMISSIVE".into();
        m["heads"][0]["license_class"] = "CLASS_SHARE_ALIKE".into();
        fs::write(&path, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
        b
    };
    for (name, spdx) in [("none", None), ("by", Some("CC-BY-4.0"))] {
        let b = classed(name, spdx);
        for accept_terms in [false, true] {
            let e = start(&b, Serve { accept_terms, ..Serve::default() }).await;
            let e = e.unwrap_or_else(|| panic!("{name} loaded with accept_terms {accept_terms}"));
            assert!(e.contains("head \"pos\" is CLASS_SHARE_ALIKE") && e.contains("names no licence"), "{name}: {e}");
        }
    }
    let research = classed("research", Some("LicenseRef-ResearchOnly"));
    let e = start(&research, Serve::default()).await.expect("research-only data asks for a yes");
    assert!(e.contains("LicenseRef-ResearchOnly is CLASS_REFUSED"), "{e}");
    assert_eq!(start(&research, Serve { accept_terms: true, ..Serve::default() }).await, None);
}

/// Without a catalog the zoo home's acceptance file counts, as for
/// `--model id=`, and `--accept-terms` records into it.
#[tokio::test]
async fn the_zoo_home_holds_acceptances_without_a_catalog() {
    let dir = scratch("home");
    let home = dir.join("zoo-home");
    fs::create_dir_all(&home).unwrap();
    let mut a = Acceptances::default();
    a.accept_terms(&"alice".parse().unwrap(), &sa(), 1_700_000_000).unwrap();
    a.save(&home.join("acceptances.json")).unwrap();
    let b = bundle(&dir, "sa", "Apache-2.0", Some("CC-BY-SA-4.0"));
    let serve = |user: &str, accept_terms| Serve {
        zoo_home: Some(home.clone()),
        catalog_user: Some(user.into()),
        accept_terms,
        ..Serve::default()
    };
    assert_eq!(start(&b, serve("alice", false)).await, None);
    let e = start(&b, serve("bob", false)).await.expect("bob accepted nothing");
    assert!(e.contains("bob has not accepted it"), "{e}");
    assert_eq!(start(&b, serve("bob", true)).await, None);
    let recorded = Acceptances::load(&home.join("acceptances.json")).unwrap();
    assert!(recorded.has(&"bob".parse().unwrap(), &sa()), "--accept-terms records bob's acceptance");
    assert_eq!(start(&b, serve("bob", false)).await, None, "and it holds on the next start");
    let r = bundle(&dir, "r", "LicenseRef-ResearchOnly", None);
    assert_eq!(start(&r, serve("bob", true)).await, None);
    assert!(start(&r, serve("bob", false)).await.is_some(), "restricted terms are admitted per start only");
}

fn load(name: &str, bundle: &Path, accept: &[&str]) -> LoadBundleRequest {
    LoadBundleRequest {
        accept_licences: accept.iter().map(|s| s.to_string()).collect(),
        ..common::load_req(name, bundle.to_str().unwrap(), 1, 0)
    }
}

fn licences(e: &tonic::Status) -> Vec<String> {
    e.metadata().get_all("turbo-licence").iter().map(|v| v.to_str().unwrap().to_owned()).collect()
}

async fn served(c: &mut common::Analysis) -> Vec<String> {
    let caps = c.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    caps.bundles.into_iter().map(|b| b.name).collect()
}

/// LoadBundle names every licence still to accept in one refusal, as
/// `turbo-licence` metadata a page can ask about, and loads once the
/// request accepts each.
#[tokio::test]
async fn load_bundle_names_each_licence_and_loads_once_each_is_accepted() {
    let dir = scratch("load");
    let (s, mut c) = common::serve().await;
    let before = served(&mut c).await;
    let two = bundle(&dir, "two", "LicenseRef-ResearchOnly", Some("CC-BY-SA-4.0"));
    let e = c.load_bundle(load("two", &two, &[])).await.unwrap_err();
    assert_eq!(common::refusal(&e), (Code::FailedPrecondition, TURBO_E_INVALID_STATE), "{e:?}");
    assert_eq!(licences(&e), ["LicenseRef-ResearchOnly", "CC-BY-SA-4.0"]);
    assert!(e.message().contains("accept_licences") && e.message().contains(&sa().text), "{e:?}");
    assert_eq!(served(&mut c).await, before, "a refused load registers nothing");

    let e = c.load_bundle(load("two", &two, &["CC-BY-SA-4.0", "LicenseRef-Proprietary"])).await.unwrap_err();
    assert_eq!(licences(&e), ["LicenseRef-ResearchOnly"], "one accepted, one still to accept");
    c.load_bundle(load("two", &two, &["CC-BY-SA-4.0", "LicenseRef-ResearchOnly"])).await.unwrap();

    let id = RESTRICTED[3];
    let unknown = bundle(&dir, "unknown", id, None);
    let e = c.load_bundle(load("unknown", &unknown, &[])).await.unwrap_err();
    assert_eq!(licences(&e), ["Our%20Licence%2C%20v2%20%C3%A9dition"]);
    assert!(e.message().contains("is not a licence the zoo knows"), "{e:?}");
    c.load_bundle(load("unknown", &unknown, &[id])).await.unwrap();

    let free = bundle(&dir, "free", "MIT", Some("CC-BY-4.0"));
    c.load_bundle(load("free", &free, &[])).await.unwrap();
    s.stop().await;
}

/// On a catalog server a recorded acceptance still counts, and a request's
/// yes holds for its own load without being recorded.
#[tokio::test]
async fn a_requests_yes_is_not_recorded() {
    let dir = scratch("load-catalog");
    let home = dir.join("home");
    let serve = Serve { admin: true, catalog: Some(catalog(&home)), ..Serve::default() };
    let s = Server::start("127.0.0.1:0".parse().unwrap(), vec![], MAX, serve).await.unwrap();
    s.load().await.unwrap();
    let mut c = AnalysisServiceClient::connect(format!("http://{}", s.local_addr())).await.unwrap();
    let b = bundle(&dir, "sa", "CC-BY-SA-4.0", None);
    let as_alice = |accept: &[&str]| LoadBundleRequest { user: "alice".into(), ..load("sa", &b, accept) };
    let e = c.load_bundle(as_alice(&[])).await.unwrap_err();
    assert!(e.message().contains("alice has not accepted it"), "{e:?}");
    assert_eq!(licences(&e), ["CC-BY-SA-4.0"]);
    c.load_bundle(as_alice(&["CC-BY-SA-4.0"])).await.unwrap();
    let recorded = Acceptances::load(&home.join("acceptances.json")).unwrap();
    assert!(!recorded.has(&"alice".parse().unwrap(), &sa()), "a request's yes is for its load only");
    s.stop().await;
}
