//! Licence acceptance gates for GLiREL packages (`CC-BY-NC-SA-4.0`,
//! `CC-BY-ND-4.0`, an unknown licence, and permissive `Apache-2.0`) at `LoadBundle` and at server
//! startup (`Server::start` + `server.load()`).

#![cfg(feature = "full")]

#[path = "common/mod.rs"]
mod common;
#[path = "glirel_progressive/fixture.rs"]
mod fixture;

use std::path::PathBuf;
use std::sync::Arc;

use tonic::Code;
use turbo_kserve::api::TURBO_E_INVALID_STATE;
use turbo_kserve::catalog::Catalog;
use turbo_kserve::config::{self, DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::{CapabilitiesRequest, DeviceBackend, DeviceName, LoadBundleRequest};
use turbo_kserve::proto::training::RecordLicenceAcceptanceRequest;
use turbo_kserve::proto::training::turbo_catalog_service_client::TurboCatalogServiceClient;
use turbo_kserve::proto::{ModelReadyRequest, ServerReadyRequest};
use turbo_kserve::{Serve, Server};
use turbo_scratch::Scratch;
use turbo_zoo::{Acceptances, Index, Licence, Offline};

fn test_catalog(home: PathBuf) -> Catalog {
    Catalog { home, index: Arc::new(Index::builtin()), transport: Arc::new(Offline), data: None }
}

fn load_request(name: &str, bundle: &std::path::Path, user: &str) -> LoadBundleRequest {
    LoadBundleRequest {
        name: name.into(),
        bundle: bundle.to_string_lossy().into_owned(),
        device: 0,
        sessions: 1,
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        select_device: false,
        device_name: Some(DeviceName { backend: DeviceBackend::Cpu as i32, ordinal: 0 }),
        user: user.into(),
        vocabulary: None,
        accept_licences: Vec::new(),
    }
}

#[tokio::test]
async fn load_bundle_gates_non_commercial_glirel_packages_and_allows_accepted_or_permissive() {
    let scratch = Scratch::at(std::env::temp_dir().join(format!("turbo-glirel-licence-rpc-{}", std::process::id())));
    let nc_pkg = scratch.join("nc-glirel");
    fixture::write_sealed(&nc_pkg, "CC-BY-NC-SA-4.0", 128, 512);
    let nd_pkg = scratch.join("nd-glirel");
    fixture::write_unsealed(&nd_pkg, "CC-BY-ND-4.0", 128, 512);

    // 1. Server without a catalog: permissive GLiREL loads, CC-BY-NC-SA-4.0 refuses.
    let no_cat_server =
        Server::start("127.0.0.1:0".parse().unwrap(), Vec::new(), MAX, Serve { admin: true, ..Serve::default() })
            .await
            .unwrap();
    let mut analysis = AnalysisServiceClient::connect(format!("http://{}", no_cat_server.local_addr())).await.unwrap();

    let permissive =
        analysis.load_bundle(load_request("permissive", &fixture::package_with_core(), "")).await.unwrap().into_inner();
    assert_eq!(permissive.capabilities.unwrap().task, "TASK_RELATION");

    let err = analysis.load_bundle(load_request("nc", &nc_pkg, "alice")).await.unwrap_err();
    assert_eq!(common::refusal(&err), (Code::FailedPrecondition, TURBO_E_INVALID_STATE));
    assert!(err.message().contains("CC-BY-NC-SA-4.0") && err.message().contains("--catalog-dir"), "{err:?}");
    let listed = analysis.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    assert_eq!(listed.bundles.len(), 1, "refused CC-BY-NC-SA-4.0 package must not register");
    no_cat_server.stop().await;

    // 2. Server with an isolated catalog: requires user + recorded acceptance.
    let home = scratch.join("zoo-home");
    let catalog = test_catalog(home);
    let server = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        Vec::new(),
        MAX,
        Serve { admin: true, catalog: Some(catalog), ..Serve::default() },
    )
    .await
    .unwrap();
    let addr = format!("http://{}", server.local_addr());
    let mut analysis = AnalysisServiceClient::connect(addr.clone()).await.unwrap();
    let mut cat_client = TurboCatalogServiceClient::connect(addr.clone()).await.unwrap();
    let mut kserve = GrpcInferenceServiceClient::connect(addr).await.unwrap();

    // Missing user refuses on field 12.
    let no_user = analysis.load_bundle(load_request("nc", &nc_pkg, "")).await.unwrap_err();
    assert_eq!(common::refusal(&no_user), (Code::FailedPrecondition, TURBO_E_INVALID_STATE));
    assert_eq!(no_user.metadata().get("turbo-field").unwrap().to_str().unwrap(), "12");

    // Unaccepted user refuses.
    let bob_err = analysis.load_bundle(load_request("nc", &nc_pkg, "bob")).await.unwrap_err();
    assert_eq!(common::refusal(&bob_err), (Code::FailedPrecondition, TURBO_E_INVALID_STATE));
    assert!(bob_err.message().contains("bob has not accepted it"), "{bob_err:?}");

    // Refused class (CC-BY-ND-4.0): the zoo never fetches it, and a path
    // load needs the request's own yes (#4527).
    let nd_err = analysis.load_bundle(load_request("nd", &nd_pkg, "alice")).await.unwrap_err();
    assert_eq!(common::refusal(&nd_err), (Code::FailedPrecondition, TURBO_E_INVALID_STATE));
    assert!(nd_err.message().contains("CLASS_REFUSED"), "{nd_err:?}");
    let nd_yes = LoadBundleRequest { accept_licences: vec!["CC-BY-ND-4.0".into()], ..load_request("nd", &nd_pkg, "") };
    analysis.load_bundle(nd_yes).await.expect("CC-BY-ND-4.0 loads once the request accepts it");

    // Record CC-BY-NC-SA-4.0 acceptance for alice; alice now loads, bob still refuses.
    cat_client
        .record_licence_acceptance(RecordLicenceAcceptanceRequest {
            user: "alice".into(),
            licence: "CC-BY-NC-SA-4.0".into(),
            terms: String::new(),
            artifact_id: String::new(),
            text_sha256: String::new(),
        })
        .await
        .unwrap();

    let loaded = analysis.load_bundle(load_request("nc-alice", &nc_pkg, "alice")).await.unwrap().into_inner();
    assert_eq!(loaded.capabilities.unwrap().task, "TASK_RELATION");
    let ready = kserve
        .model_ready(ModelReadyRequest { name: "nc-alice".into(), version: String::new() })
        .await
        .unwrap()
        .into_inner();
    assert!(ready.ready);

    let still_refused = analysis.load_bundle(load_request("nc-bob", &nc_pkg, "bob")).await.unwrap_err();
    assert_eq!(common::refusal(&still_refused), (Code::FailedPrecondition, TURBO_E_INVALID_STATE));

    // 3. Anti-tamper: rewriting glirel.json to Apache-2.0 while encoder/deberta.json
    // and encoder-bundle/manifest.json carry CC-BY-NC-SA-4.0 still refuses bob,
    // and a licence string the zoo does not know needs a yes of its own (#4527).
    let tampered = scratch.join("tampered-glirel");
    fixture::write_sealed(&tampered, "CC-BY-NC-SA-4.0", 128, 512);
    let mut glirel_meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(tampered.join("glirel.json")).unwrap()).unwrap();
    glirel_meta["license"] = serde_json::json!("Apache-2.0");
    std::fs::write(tampered.join("glirel.json"), serde_json::to_vec(&glirel_meta).unwrap()).unwrap();

    let tamper_err = analysis.load_bundle(load_request("tampered", &tampered, "bob")).await.unwrap_err();
    assert_eq!(common::refusal(&tamper_err), (Code::FailedPrecondition, TURBO_E_INVALID_STATE));

    glirel_meta["license"] = serde_json::json!("Not-An-SPDX-Licence");
    std::fs::write(tampered.join("glirel.json"), serde_json::to_vec(&glirel_meta).unwrap()).unwrap();
    let unknown_lic = analysis.load_bundle(load_request("bad-lic", &tampered, "alice")).await.unwrap_err();
    assert_eq!(common::refusal(&unknown_lic), (Code::FailedPrecondition, TURBO_E_INVALID_STATE));
    assert!(
        unknown_lic.message().contains("\"Not-An-SPDX-Licence\" is not a licence the zoo knows"),
        "{unknown_lic:?}"
    );
    assert_eq!(unknown_lic.metadata().get("turbo-licence").unwrap(), "Not-An-SPDX-Licence");

    server.stop().await;
}

#[tokio::test]
async fn startup_gates_non_commercial_glirel_packages_on_catalog_and_catalog_user() {
    let scratch = Scratch::at(std::env::temp_dir().join(format!("turbo-glirel-licence-start-{}", std::process::id())));
    let nc_pkg = scratch.join("nc-glirel");
    fixture::write_sealed(&nc_pkg, "CC-BY-NC-SA-4.0", 128, 512);

    let cpu_idx = common::cpu();
    let model_cfg = |path: &std::path::Path| ModelConfig {
        name: Some("glirel".into()),
        bundle: path.to_string_lossy().into_owned(),
        device: Device::Index(cpu_idx),
        precision: turbo::TURBO_PRECISION_MODEL,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    };

    // 1. Permissive GLiREL package loads at startup without a catalog.
    let permissive_server = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![model_cfg(&fixture::package_with_core())],
        MAX,
        Serve::default(),
    )
    .await
    .unwrap();
    permissive_server.load().await.expect("Apache-2.0 GLiREL loads without catalog");
    permissive_server.stop().await;

    // 2. CC-BY-NC-SA-4.0 at startup without a catalog fails load.
    let no_cat =
        Server::start("127.0.0.1:0".parse().unwrap(), vec![model_cfg(&nc_pkg)], MAX, Serve::default()).await.unwrap();
    let err = no_cat.load().await.expect_err("CC-BY-NC-SA-4.0 without catalog must refuse startup load");
    assert!(err.contains("CC-BY-NC-SA-4.0") && err.contains("--catalog-dir"), "{err}");
    no_cat.stop().await;

    // 3. With catalog, missing catalog_user fails load naming --catalog-user.
    let home = scratch.join("zoo-home");
    std::fs::create_dir_all(&home).unwrap();
    let mut acceptances = Acceptances::default();
    acceptances.accept(&"alice".parse().unwrap(), Licence::CcByNcSa40, 1_700_000_000).unwrap();
    acceptances.save(&home.join("acceptances.json")).unwrap();

    let no_user = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![model_cfg(&nc_pkg)],
        MAX,
        Serve { catalog: Some(test_catalog(home.clone())), catalog_user: None, ..Serve::default() },
    )
    .await
    .unwrap();
    let err = no_user.load().await.expect_err("missing catalog_user must refuse startup load");
    assert!(err.contains("--catalog-user"), "{err}");
    no_user.stop().await;

    // 4. With catalog, unaccepted catalog_user ("bob") fails load.
    let unaccepted = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![model_cfg(&nc_pkg)],
        MAX,
        Serve { catalog: Some(test_catalog(home.clone())), catalog_user: Some("bob".into()), ..Serve::default() },
    )
    .await
    .unwrap();
    let err = unaccepted.load().await.expect_err("unaccepted catalog_user must refuse startup load");
    assert!(err.contains("bob has not accepted it"), "{err}");
    unaccepted.stop().await;

    // 5. With catalog and accepted catalog_user ("alice"), startup load succeeds and serves.
    let accepted = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![model_cfg(&nc_pkg)],
        MAX,
        Serve { catalog: Some(test_catalog(home)), catalog_user: Some("alice".into()), ..Serve::default() },
    )
    .await
    .unwrap();
    accepted.load().await.expect("accepted catalog_user loads CC-BY-NC-SA-4.0 GLiREL at startup");
    let mut kserve = GrpcInferenceServiceClient::connect(format!("http://{}", accepted.local_addr())).await.unwrap();
    assert!(kserve.server_ready(ServerReadyRequest {}).await.unwrap().into_inner().ready);
    accepted.stop().await;

    // 6. Without a catalog or a zoo home there is no acceptance file.
    let cli_err = config::Args::parse_with(
        ["--listen", "127.0.0.1:0", "--admin", "--catalog-user", "alice"].map(String::from),
        |_| None,
    )
    .unwrap_err();
    assert!(cli_err.contains("--catalog-user needs --catalog-dir or a zoo home"), "{cli_err}");
}

#[tokio::test]
async fn startup_accept_terms_composes_with_catalog_user_for_glirel_and_bundles() {
    let scratch = Scratch::at(std::env::temp_dir().join(format!("turbo-glirel-accept-terms-{}", std::process::id())));
    let nc_pkg = scratch.join("nc-glirel");
    fixture::write_sealed(&nc_pkg, "CC-BY-NC-SA-4.0", 128, 512);
    let nd_pkg = scratch.join("nd-glirel");
    fixture::write_unsealed(&nd_pkg, "CC-BY-ND-4.0", 128, 512);

    // Copy tiny-bert-bundle and mark it CC-BY-SA-4.0 to exercise state/load.rs too.
    let sa_bundle = scratch.join("sa-bundle");
    std::fs::create_dir_all(sa_bundle.join("weights")).unwrap();
    std::fs::create_dir_all(sa_bundle.join("reference")).unwrap();
    let tiny = common::tiny();
    for p in ["tokenizer.json", "weights/model.safetensors", "reference/reference.safetensors"] {
        std::fs::copy(tiny.join(p), sa_bundle.join(p)).unwrap();
    }
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(tiny.join("manifest.json")).unwrap()).unwrap();
    manifest["model"]["license"] = "CC-BY-SA-4.0".into();
    manifest["model"]["license_class"] = "CLASS_SHARE_ALIKE".into();
    std::fs::write(sa_bundle.join("manifest.json"), serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();

    let cpu_idx = common::cpu();
    let model_cfg = |name: &str, path: &std::path::Path| ModelConfig {
        name: Some(name.into()),
        bundle: path.to_string_lossy().into_owned(),
        device: Device::Index(cpu_idx),
        precision: turbo::TURBO_PRECISION_MODEL,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    };

    // 1. Without a catalog or a zoo home, --accept-terms admits an
    //    accept-first GLiREL package for this start only (#4527).
    let no_cat = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![model_cfg("glirel", &nc_pkg)],
        MAX,
        Serve { accept_terms: true, ..Serve::default() },
    )
    .await
    .unwrap();
    no_cat.load().await.expect("--accept-terms admits CC-BY-NC-SA-4.0 for this start");
    no_cat.stop().await;

    // 2. With --catalog-dir, --catalog-user alice, and --accept-terms, both an
    //    accept-first GLiREL package and a CC-BY-SA-4.0 bundle record alice's
    //    acceptances and load; LoadBundle for unaccepted bob still refuses.
    let home = scratch.join("zoo-home");
    std::fs::create_dir_all(&home).unwrap();
    let accepting = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![model_cfg("glirel", &nc_pkg), model_cfg("sa", &sa_bundle)],
        MAX,
        Serve {
            admin: true,
            catalog: Some(test_catalog(home.clone())),
            catalog_user: Some("alice".into()),
            accept_terms: true,
            ..Serve::default()
        },
    )
    .await
    .unwrap();
    accepting.load().await.expect("--accept-terms records acceptances for --catalog-user");
    let acceptances = Acceptances::load(&home.join("acceptances.json")).unwrap();
    let alice = "alice".parse().unwrap();
    assert!(acceptances.has(&alice, &turbo_zoo::Requirement::of(Licence::CcByNcSa40).unwrap()));
    assert!(acceptances.has(&alice, &turbo_zoo::Requirement::of(Licence::CcBySa40).unwrap()));

    let mut analysis = AnalysisServiceClient::connect(format!("http://{}", accepting.local_addr())).await.unwrap();
    let bob_rpc = analysis.load_bundle(load_request("nc-bob-rpc", &nc_pkg, "bob")).await.unwrap_err();
    assert_eq!(common::refusal(&bob_rpc), (Code::FailedPrecondition, TURBO_E_INVALID_STATE));
    assert!(bob_rpc.message().contains("bob has not accepted it"), "{bob_rpc:?}");
    accepting.stop().await;

    // 3. Subsequent startup without --accept-terms succeeds for alice, still refuses bob.
    let next_alice = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![model_cfg("glirel", &nc_pkg), model_cfg("sa", &sa_bundle)],
        MAX,
        Serve { catalog: Some(test_catalog(home.clone())), catalog_user: Some("alice".into()), ..Serve::default() },
    )
    .await
    .unwrap();
    next_alice.load().await.expect("persisted acceptance allows restart without --accept-terms");
    next_alice.stop().await;

    let next_bob = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![model_cfg("sa", &sa_bundle)],
        MAX,
        Serve { catalog: Some(test_catalog(home.clone())), catalog_user: Some("bob".into()), ..Serve::default() },
    )
    .await
    .unwrap();
    let err = next_bob.load().await.expect_err("unaccepted catalog_user must refuse bundle load");
    assert!(err.contains("bob has not accepted it"), "{err}");
    next_bob.stop().await;

    // 4. Refused licences (CC-BY-ND-4.0) are never recorded: --accept-terms
    //    admits them for its own start only, and the next start asks again (#4527).
    let refused = |accept_terms| Serve {
        catalog: Some(test_catalog(home.clone())),
        catalog_user: Some("charlie".into()),
        accept_terms,
        ..Serve::default()
    };
    let admitted = Server::start("127.0.0.1:0".parse().unwrap(), vec![model_cfg("nd", &nd_pkg)], MAX, refused(true))
        .await
        .unwrap();
    admitted.load().await.expect("--accept-terms admits CC-BY-ND-4.0 for this start");
    admitted.stop().await;
    let charlie: turbo_zoo::UserId = "charlie".parse().unwrap();
    let recorded = Acceptances::load(&home.join("acceptances.json")).unwrap();
    assert_eq!(recorded.of_user(&charlie).count(), 0, "nothing is recorded for refused terms");
    let again = Server::start("127.0.0.1:0".parse().unwrap(), vec![model_cfg("nd", &nd_pkg)], MAX, refused(false))
        .await
        .unwrap();
    let err = again.load().await.expect_err("CC-BY-ND-4.0 asks again on the next start");
    assert!(err.contains("CLASS_REFUSED") && err.contains("--accept-terms"), "{err}");
    again.stop().await;

    // 5. CLI flag parsing keeps --accept-terms and --catalog-user together.
    let parsed = config::Args::parse_with(
        [
            "--listen",
            "127.0.0.1:0",
            "--model",
            "id=tiny-bert-static-16,device=cpu,sessions=1",
            "--catalog-dir",
            "/z",
            "--catalog-user",
            "alice",
            "--accept-terms",
        ]
        .map(String::from),
        |_| None,
    )
    .unwrap();
    assert!(parsed.accept_terms);
    assert_eq!(parsed.catalog_user.as_deref(), Some("alice"));
}

/// The binary's start with `args`, `$USER` set to `user` and an isolated
/// zoo home: stderr up to the ready line and whether it got there.
#[cfg(unix)]
fn start_as(user: &str, home: &std::path::Path, args: &[&str]) -> (bool, String) {
    use std::io::{BufRead, BufReader};
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_turbo-kserve"))
        .args(["--listen", "127.0.0.1:0"])
        .args(args)
        .env("USER", user)
        .env("TURBO_ZOO_HOME", home)
        .env_remove("TURBO_KSERVE_CATALOG_DIR")
        .env_remove("USERNAME")
        .env_remove("TURBO_KSERVE_CATALOG_USER")
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut err = BufReader::new(child.stderr.take().unwrap());
    let mut said = String::new();
    let ready = loop {
        let mut line = String::new();
        if err.read_line(&mut line).unwrap() == 0 {
            break false;
        }
        said.push_str(&line);
        if line.trim() == "turbo-kserve: ready" {
            break true;
        }
    };
    let _ = child.kill();
    child.wait().unwrap();
    (ready, said)
}

/// Without `--catalog-user` the start user is `$USER` for the load gate as
/// for a model named by id (`catalog::by_id`): a bundle that `$USER`
/// accepted loads with no `--accept-terms`, and one `$USER` did not accept
/// is refused naming that user.
#[cfg(unix)]
#[test]
fn the_start_user_defaults_to_user_for_the_load_gate_as_for_by_id() {
    let scratch = Scratch::at(std::env::temp_dir().join(format!("turbo-glirel-start-user-{}", std::process::id())));
    let nc_pkg = scratch.join("nc-glirel");
    fixture::write_sealed(&nc_pkg, "CC-BY-NC-SA-4.0", 128, 512);
    let home = scratch.join("zoo-home");
    std::fs::create_dir_all(&home).unwrap();
    let mut acceptances = Acceptances::default();
    acceptances.accept(&"alice".parse().unwrap(), Licence::CcByNcSa40, 1_700_000_000).unwrap();
    acceptances.save(&home.join("acceptances.json")).unwrap();
    let model = format!("bundle={},device=cpu,sessions=1", nc_pkg.display());
    let args = ["--catalog-dir", home.to_str().unwrap(), "--model", &model];

    let (ready, said) = start_as("alice", &home, &args);
    assert!(ready, "alice accepted CC-BY-NC-SA-4.0, so the start serves: {said}");
    let (ready, said) = start_as("bob", &home, &args);
    assert!(!ready, "bob did not accept it: {said}");
    assert!(said.contains("bob has not accepted it"), "{said}");

    // With only the zoo home, the explicit user overrides the process
    // user in both directions. Choosing a user never accepts terms.
    let (ready, said) = start_as("bob", &home, &["--model", &model, "--catalog-user", "alice"]);
    assert!(ready, "the zoo home records alice's acceptance: {said}");
    let (ready, said) = start_as("alice", &home, &["--model", &model, "--catalog-user", "bob"]);
    assert!(!ready && said.contains("bob has not accepted it"), "{said}");
}

/// A licence whose terms have no single address (`LicenseRef-RestrictedPublic`,
/// each host's own) is admitted by startup `--accept-terms` for that start
/// only, as a model named by id with an unrecorded notice is: nothing is
/// written to the acceptance file, and the next start without the flag
/// refuses again.
#[tokio::test]
async fn startup_accept_terms_admits_terms_without_an_address_for_one_start_only() {
    let scratch = Scratch::at(std::env::temp_dir().join(format!("turbo-glirel-restricted-{}", std::process::id())));
    let pkg = scratch.join("restricted-glirel");
    fixture::write_unsealed(&pkg, "LicenseRef-RestrictedPublic", 128, 512);
    let home = scratch.join("zoo-home");
    std::fs::create_dir_all(&home).unwrap();
    let model = || ModelConfig {
        name: Some("restricted".into()),
        bundle: pkg.to_string_lossy().into_owned(),
        device: Device::Index(common::cpu()),
        precision: turbo::TURBO_PRECISION_MODEL,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    };
    let serve = |accept_terms| Serve {
        catalog: Some(test_catalog(home.clone())),
        catalog_user: Some("dana".into()),
        accept_terms,
        ..Serve::default()
    };

    let admitted = Server::start("127.0.0.1:0".parse().unwrap(), vec![model()], MAX, serve(true)).await.unwrap();
    admitted.load().await.expect("--accept-terms admits the restricted package for this start");
    admitted.stop().await;
    let file = home.join("acceptances.json");
    let recorded =
        file.exists() && Acceptances::load(&file).unwrap().of_user(&"dana".parse().unwrap()).next().is_some();
    assert!(!recorded, "no acceptance is recorded for terms without an address");

    let next = Server::start("127.0.0.1:0".parse().unwrap(), vec![model()], MAX, serve(false)).await.unwrap();
    let err = next.load().await.expect_err("the next start without --accept-terms refuses");
    assert!(err.contains("LicenseRef-RestrictedPublic") && err.contains("dana has not accepted it"), "{err}");
    next.stop().await;
}

/// `--accept-terms` covers the start's own loads only: a GLiREL package a
/// config reload adds is gated like `LoadBundle`, so the reload neither
/// admits it nor records an acceptance the next `LoadBundle` would find.
#[tokio::test]
async fn a_config_reload_neither_admits_nor_records_under_startup_accept_terms() {
    let scratch = Scratch::at(std::env::temp_dir().join(format!("turbo-glirel-reload-{}", std::process::id())));
    let pkg = scratch.join("nc-glirel");
    fixture::write_sealed(&pkg, "CC-BY-NC-SA-4.0", 128, 512);
    let home = scratch.join("zoo-home");
    std::fs::create_dir_all(&home).unwrap();
    let file = scratch.join("models.json");
    let esc = |p: &std::path::Path| p.to_str().unwrap().replace('\\', "\\\\").replace('"', "\\\"");
    let entry = |name: &str, p: &std::path::Path| {
        format!(r#"{{"name":"{name}","bundle":"{}","device":"cpu","sessions":1}}"#, esc(p))
    };
    let tiny = common::tiny();
    std::fs::write(&file, format!(r#"{{"models":[{}]}}"#, entry("m", &tiny))).unwrap();

    let argv = ["--listen", "127.0.0.1:0", "--config", file.to_str().unwrap(), "--accept-terms"];
    let args = config::Args::parse_with(argv.into_iter().map(String::from), |_| None).unwrap();
    let serve = Serve {
        admin: true,
        reload: args.reload,
        catalog: Some(test_catalog(home.clone())),
        catalog_user: Some("alice".into()),
        accept_terms: args.accept_terms,
        ..Serve::default()
    };
    let s = Server::start(args.listen, args.models, args.max_message_bytes, serve).await.unwrap();
    s.load().await.expect("the start loads the permissive model");

    let models = [entry("m", &tiny), entry("glirel", &pkg)].join(",");
    std::fs::write(&file, format!(r#"{{"models":[{models}]}}"#)).unwrap();
    let err = s.reload_config().await.expect_err("the reload refuses the unaccepted package");
    assert!(format!("{err:?}").contains("alice has not accepted it"), "{err:?}");
    let acceptances = home.join("acceptances.json");
    let recorded = acceptances.exists()
        && Acceptances::load(&acceptances).unwrap().of_user(&"alice".parse().unwrap()).next().is_some();
    assert!(!recorded, "a reload records no acceptance");

    let mut analysis = AnalysisServiceClient::connect(format!("http://{}", s.local_addr())).await.unwrap();
    let refused = analysis.load_bundle(load_request("nc-alice", &pkg, "alice")).await.unwrap_err();
    assert!(refused.message().contains("alice has not accepted it"), "{refused:?}");
    s.stop().await;
}
