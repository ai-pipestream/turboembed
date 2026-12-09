use std::path::PathBuf;

use super::*;
use crate::config::Args;
use turbo::TURBO_PRECISION_EXACT;

fn temp_file(tag: &str, contents: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("turbo-kserve-config-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("models.json");
    std::fs::write(&path, contents).unwrap();
    path
}

#[test]
fn parses_models_and_batching_matching_cli_flags() {
    let json = r#"{
        "batching": {
            "max_queue_delay_us": 500,
            "preferred_batch_sizes": [16, 4, 8, 4],
            "max_queued_rows": 128
        },
        "models": [
            {
                "bundle": "/bundles/e5-small",
                "name": "e5",
                "device": "cpu",
                "precision": "PRECISION_EXACT",
                "max_batch": 16,
                "max_seq": 256,
                "sessions": 2,
                "batching": {
                    "max_queue_delay_us": 2000,
                    "preferred_batch_sizes": [8, 2],
                    "max_queued_rows": 64
                }
            },
            {
                "bundle": "/bundles/bge-base",
                "device": "select",
                "sessions": 1
            }
        ]
    }"#;
    let path = temp_file("parity", json);
    let from_file = Args::parse_with(
        ["--listen", "127.0.0.1:0", "--config", path.to_str().unwrap()].into_iter().map(String::from),
        |_| None,
    )
    .unwrap();
    let from_flags = Args::parse_with(
        [
            "--listen",
            "127.0.0.1:0",
            "--model",
            "bundle=/bundles/e5-small,name=e5,device=cpu,precision=PRECISION_EXACT,max_batch=16,max_seq=256,sessions=2",
            "--model",
            "bundle=/bundles/bge-base,device=select,sessions=1",
            "--batching",
            "max_queue_delay_us=500,preferred_batch_sizes=16:4:8:4,max_queued_rows=128",
            "--batching",
            "model=e5,max_queue_delay_us=2000,preferred_batch_sizes=8:2,max_queued_rows=64",
        ]
        .into_iter()
        .map(String::from),
        |_| None,
    )
    .unwrap();
    assert_eq!(from_file.models, from_flags.models);
    assert_eq!(from_file.batching, from_flags.batching);
    assert_eq!(from_file.models[0].precision, TURBO_PRECISION_EXACT);
    assert_eq!(from_file.config_file.as_deref(), Some(path.as_path()));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn env_var_loads_config_and_flag_overrides_it() {
    let path = temp_file("env", r#"{"models":[{"bundle":"/b/one","device":"cpu","sessions":1}]}"#);
    let a = Args::parse_with(["--listen", "127.0.0.1:0"].into_iter().map(String::from), |k| {
        (k == ENV_CONFIG).then(|| path.to_string_lossy().into_owned())
    })
    .unwrap();
    assert_eq!(a.models.len(), 1);
    assert_eq!(a.models[0].name(), Some("one"));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn refuses_unknown_keys_duplicates_and_invalid_values() {
    for (json, expected) in [
        (r#"{"models":[],"extra":1}"#, "unknown key `extra`"),
        (r#"{"batching":{"max_queue_delay_us":1}}"#, "`models` is required"),
        (r#"{"models":[{"bundle":"/a","device":"cpu","sessions":1,"bogus":true}]}"#, "unknown model key `bogus`"),
        (
            r#"{"models":[{"bundle":"/a","device":"cpu","sessions":1,"batching":{"max_queue_delay_us":1,"window":5}}]}"#,
            "unknown batching key `window`",
        ),
        (r#"{"models":[{"bundle":"/a","device":"cpu","sessions":0}]}"#, "`sessions` must be at least 1"),
        (r#"{"models":[{"bundle":"","device":"cpu","sessions":1}]}"#, "`bundle` must not be empty"),
        (r#"{"models":[{"bundle":"/a","name":"","device":"cpu","sessions":1}]}"#, "`name` must not be empty"),
        (r#"{"models":[{"bundle":"/a","device":"cpu","sessions":1,"max_batch":-1}]}"#, "from 0 to"),
        (r#"{"models":[{"bundle":"/a","device":"cpu","sessions":1,"precision":"FAST"}]}"#, "PRECISION_MODEL"),
        (r#"{"models":[{"bundle":"/a","device":"bogus","sessions":1}]}"#, "`device`"),
        (r#"{"models":[{"bundle":"/a","device":"cpu"}]}"#, "model `sessions` is required"),
        (
            r#"{"models":[{"bundle":"/a","device":"cpu","sessions":1},{"bundle":"/b/a","device":"cpu","sessions":1}]}"#,
            "duplicate model `a`",
        ),
        (
            r#"{"models":[{"bundle":"/a","device":"cpu","sessions":1,"batching":{"max_queue_delay_us":1,"preferred_batch_sizes":[4,0]}}]}"#,
            "at least 1",
        ),
        (r#"{"models":[{"bundle":"/a","device":"cpu","sessions":1}],"models":[]}"#, "given twice"),
        (r#"{"models":[]} trailing"#, "text after the JSON value"),
    ] {
        let err = parse(json.as_bytes()).unwrap_err();
        assert!(err.contains(expected), "{json} -> {err:?}, expected {expected:?}");
    }
}

#[test]
fn refuses_conflicting_models_and_batching_with_cli_flags() {
    let path = temp_file(
        "conflict",
        r#"{
            "batching": {"max_queue_delay_us": 500},
            "models": [
                {"bundle": "/b/alpha", "device": "cpu", "sessions": 1, "batching": {"max_queue_delay_us": 1000}}
            ]
        }"#,
    );
    let p = path.to_str().unwrap();

    let model_conflict = Args::parse_with(
        ["--listen", "127.0.0.1:0", "--config", p, "--model", "bundle=/other/alpha,device=cpu,sessions=1"]
            .into_iter()
            .map(String::from),
        |_| None,
    )
    .unwrap_err();
    assert!(model_conflict.contains("model `alpha` is also given by --model"), "{model_conflict}");

    let batch_conflict = Args::parse_with(
        [
            "--listen",
            "127.0.0.1:0",
            "--config",
            p,
            "--model",
            "bundle=/other/beta,device=cpu,sessions=1",
            "--batching",
            "model=alpha,max_queue_delay_us=200",
        ]
        .into_iter()
        .map(String::from),
        |_| None,
    )
    .unwrap_err();
    assert!(batch_conflict.contains("batching for model `alpha` is also given by --batching"), "{batch_conflict}");

    let default_batch_conflict = Args::parse_with(
        ["--listen", "127.0.0.1:0", "--config", p, "--batching", "max_queue_delay_us=200"]
            .into_iter()
            .map(String::from),
        |_| None,
    )
    .unwrap_err();
    assert!(
        default_batch_conflict.contains("default batching is also given by --batching"),
        "{default_batch_conflict}"
    );

    // Disjoint CLI + file models compose cleanly.
    let composed = Args::parse_with(
        ["--listen", "127.0.0.1:0", "--config", p, "--model", "bundle=/other/beta,device=cpu,sessions=1"]
            .into_iter()
            .map(String::from),
        |_| None,
    )
    .unwrap();
    let names: Vec<_> = composed.models.iter().filter_map(|m| m.name()).collect();
    assert_eq!(names, ["beta", "alpha"]);

    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn empty_config_models_allowed_with_admin_and_refused_without() {
    let path = temp_file("empty", r#"{"models":[]}"#);
    let p = path.to_str().unwrap();
    let err = Args::parse_with(["--listen", "127.0.0.1:0", "--config", p].into_iter().map(String::from), |_| None)
        .unwrap_err();
    assert!(err.contains("at least one --model is required"), "{err}");

    let ok =
        Args::parse_with(["--listen", "127.0.0.1:0", "--admin", "--config", p].into_iter().map(String::from), |_| None)
            .unwrap();
    assert!(ok.models.is_empty());
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}
