use turbo::{TURBO_PLACE_HOST, TURBO_PLACE_PINNED};

use super::load::token_input_placement;
use super::*;
use crate::config::Device;
use crate::status::SESSION_DESC;

fn config(name: &str) -> ModelConfig {
    ModelConfig {
        bundle: format!("b/{name}"),
        name: Some(name.into()),
        device: Device::Index(0),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    }
}

/// The error of a refused registration.
fn refused(r: api::Result<Arc<Served>>) -> Failure {
    match r {
        Err(e) => e,
        Ok(_) => panic!("a capped registration was accepted"),
    }
}

#[test]
fn registration_is_capped_with_the_limit_named() {
    let state = State::new(vec!["base".into()], vec![config("base")]);
    for k in 0..MAX_LOADED_MODELS - 1 {
        state.add(format!("m{k}"), config(&format!("m{k}"))).unwrap();
    }
    let e = refused(state.add("one-more".into(), config("one-more")));
    assert_eq!(e.code, TURBO_E_CAPACITY);
    assert!(e.message.contains("max_loaded_models"), "{e:?}");
    // The base model still serves.
    assert!(state.peek("base").is_ok());
}

#[test]
fn rollback_removes_only_the_exact_registration() {
    let state = State::new(Vec::new(), Vec::new());
    let a = state.add("x".into(), config("x")).unwrap();
    // A same-named registration is a different identity: rolling
    // back against it must not remove the live one.
    state.remove("x").unwrap();
    let b = state.add("x".into(), config("x")).unwrap();
    assert!(!Arc::ptr_eq(&a, &b));
    state.remove_if(&a).unwrap();
    assert!(state.peek("x").is_ok(), "the replacement registration stands");
    assert!(Arc::ptr_eq(&state.peek("x").unwrap().0, &b));
    // Rolling back the live one removes it.
    state.remove_if(&b).unwrap();
    assert!(state.peek("x").is_err());
    // Rolling back what is already gone is not an error.
    state.remove_if(&b).unwrap();
}

#[test]
fn peek_returns_the_registration_without_cloning_the_name() {
    let state = State::new(vec!["x".into()], vec![config("x")]);
    let (m, loaded) = state.peek("x").unwrap();
    assert_eq!(m.name, "x");
    assert!(loaded.is_none(), "nothing is loaded yet; ready() reports that on the same path");
    assert!(state.ready("x", "").is_err());
}

#[test]
fn load_error_preserves_status() {
    let err = LoadError {
        model: "m".into(),
        call: "turbo_session_create",
        failure: Failure::new(TURBO_E_UNSUPPORTED_OPTION, 2, "over max_seq"),
        fields: &SESSION_DESC,
    };
    let status = err.to_status();
    assert_eq!(status.code(), tonic::Code::Unimplemented);
    assert_eq!(status.metadata().get("turbo-code").unwrap(), "513");
    assert_eq!(status.metadata().get("turbo-field").unwrap(), "2");
    assert!(status.message().contains("field 2 (max_seq)"), "{}", status.message());
}

#[test]
fn token_inputs_use_host_memory_on_npu_and_hailo() {
    for backend in ["npu", "hailo"] {
        assert_eq!(token_input_placement(backend), TURBO_PLACE_HOST, "{backend}");
    }
    for backend in ["cpu", "cuda", "levelzero", "metal"] {
        assert_eq!(token_input_placement(backend), TURBO_PLACE_PINNED, "{backend}");
    }
}

#[test]
fn a_load_finishing_after_unload_cannot_publish_metrics() {
    let state = State::new(Vec::new(), Vec::new());
    let mut model = config("x");
    model.bundle = concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/tiny-bert-bundle").into();
    let runtime = state.runtime().unwrap();
    model.device = Device::Index(
        (0..16)
            .find(|&index| runtime.device_info(index).is_ok_and(|info| info.kind == turbo::TURBO_DEVICE_CPU))
            .unwrap(),
    );

    let removed = state.add("x".into(), model.clone()).unwrap();
    state.remove("x").unwrap();
    state.load_one(&removed).unwrap();
    removed.loaded.get().unwrap().series.ran(1, std::time::Duration::ZERO, false);
    let scrape = || state.metrics.render(&state, crate::metrics::Format::Text);
    assert!(!scrape().contains("model=\"x\""));

    let live = state.add("x".into(), model).unwrap();
    state.load_one(&live).unwrap();
    removed.loaded.get().unwrap().series.ran(1, std::time::Duration::ZERO, false);
    assert!(scrape().lines().any(|line| line == "turbo_kserve_model_run_failures_total{model=\"x\"} 0"));
}

#[test]
fn startup_catalog_user_composes_catalog_user_and_accept_terms() {
    let env = |user: Option<&str>, username: Option<&str>| {
        let (user, username) = (user.map(str::to_owned), username.map(str::to_owned));
        move |k: &str| match k {
            "USER" => user.clone(),
            "USERNAME" => username.clone(),
            _ => None,
        }
    };
    // Explicit `--catalog-user` always wins, with or without `--accept-terms`.
    assert_eq!(State::startup_catalog_user_with(Some("bob"), false, env(Some("alice"), None)).as_deref(), Some("bob"));
    assert_eq!(State::startup_catalog_user_with(Some("bob"), true, env(Some("alice"), None)).as_deref(), Some("bob"));
    // Without `--catalog-user`, `$USER` / `$USERNAME` applies only when `--accept-terms` is set.
    assert_eq!(State::startup_catalog_user_with(None, false, env(Some("alice"), None)), None);
    assert_eq!(State::startup_catalog_user_with(None, true, env(Some("alice"), None)).as_deref(), Some("alice"));
    assert_eq!(State::startup_catalog_user_with(None, true, env(Some(""), Some("win"))).as_deref(), Some("win"));
    assert_eq!(State::startup_catalog_user_with(None, true, env(None, None)), None);
}
