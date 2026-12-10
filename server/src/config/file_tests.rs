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
        (r#"{"models":[{"bundle":"/a","bundle":"/b","device":"cpu","sessions":1}]}"#, "given twice"),
        (r#"{"batching":{"max_queue_delay_us":1},"batching":{"max_queue_delay_us":2},"models":[]}"#, "given twice"),
        (
            r#"{"models":[{"bundle":"/a","device":"cpu","sessions":1,"batching":{"max_queue_delay_us":1,"max_queue_delay_us":2}}]}"#,
            "given twice",
        ),
        (r#"{"models":[{"device":"cpu","sessions":1}]}"#, "model `bundle` is required"),
        (r#"{"models":[{"bundle":"/a","sessions":1}]}"#, "model `device` is required"),
        (r#"{"models":[{"bundle":"/a","device":"cpu","sessions":-1}]}"#, "from 0 to"),
        (r#"{"models":"nope"}"#, "expected an array"),
        (r#"not json"#, "expected an object"),
        (r#"{"models":[{"bundle":""#, "does not end"),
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

#[test]
fn preferred_batch_sizes_match_the_cli_when_unsorted_empty_or_above_max_batch() {
    // The batcher treats the last preferred size as the largest and drops
    // any size above the session limit, so the file stores the same sorted
    // list `--batching` stores. Empty is any size up to max_batch.
    let unsorted = parse(
        br#"{"models":[{"bundle":"/b/m","device":"cpu","sessions":1,"max_batch":8,"batching":{"max_queue_delay_us":100,"preferred_batch_sizes":[32,2,8,2]}}]}"#,
    )
    .unwrap();
    let from_cli =
        crate::config::BatchingConfig::parse("model=m,max_queue_delay_us=100,preferred_batch_sizes=32:2:8:2").unwrap();
    assert_eq!(unsorted.batching[0], from_cli);
    assert_eq!(unsorted.batching[0].preferred_batch_sizes, vec![2, 8, 32]);
    assert!(unsorted.models[0].max_batch < unsorted.batching[0].preferred_batch_sizes[2]);

    let empty = parse(
        br#"{"models":[{"bundle":"/b/m","device":"cpu","sessions":1,"max_batch":8,"batching":{"max_queue_delay_us":100,"preferred_batch_sizes":[]}}]}"#,
    )
    .unwrap();
    let omitted =
        parse(br#"{"models":[{"bundle":"/b/m","device":"cpu","sessions":1,"batching":{"max_queue_delay_us":100}}]}"#)
            .unwrap();
    assert!(empty.batching[0].preferred_batch_sizes.is_empty());
    assert_eq!(empty.batching[0].preferred_batch_sizes, omitted.batching[0].preferred_batch_sizes);
}

#[test]
fn flag_replaces_the_env_path_and_an_absent_flag_keeps_file_values() {
    let flag_path = temp_file(
        "flag-wins",
        r#"{
            "batching": {"max_queue_delay_us": 500, "preferred_batch_sizes": [8, 4], "max_queued_rows": 32},
            "models": [{
                "bundle": "/bundles/e5-small",
                "name": "e5",
                "device": "cpu",
                "precision": "PRECISION_EXACT",
                "max_batch": 16,
                "max_seq": 256,
                "sessions": 2,
                "batching": {"max_queue_delay_us": 2000, "preferred_batch_sizes": [8, 2], "max_queued_rows": 64}
            }]
        }"#,
    );
    let env_path = temp_file("env-other", r#"{"models":[{"bundle":"/b/from-env","device":"cpu","sessions":1}]}"#);
    let flag = flag_path.to_str().unwrap();
    let env_of = |path: &std::path::Path| {
        let owned = path.to_string_lossy().into_owned();
        move |k: &str| (k == ENV_CONFIG).then(|| owned.clone())
    };

    let same = Args::parse_with(
        ["--listen", "127.0.0.1:0", "--config", flag].into_iter().map(String::from),
        env_of(&flag_path),
    )
    .unwrap();
    assert_eq!(same.models.len(), 1);
    assert_eq!(same.models[0].name(), Some("e5"));
    assert_eq!(same.config_file.as_deref(), Some(flag_path.as_path()));

    let won = Args::parse_with(
        ["--listen", "127.0.0.1:0", "--config", flag].into_iter().map(String::from),
        env_of(&env_path),
    )
    .unwrap();
    assert_eq!(won.models[0].name(), Some("e5"));
    assert_eq!(won.config_file.as_deref(), Some(flag_path.as_path()));

    let kept = Args::parse_with(
        [
            "--listen",
            "127.0.0.1:0",
            "--max-message-bytes",
            "1048576",
            "--config",
            flag,
            "--model",
            "bundle=/other/beta,device=cpu,sessions=1",
            "--batching",
            "model=beta,max_queue_delay_us=9",
        ]
        .into_iter()
        .map(String::from),
        |_| None,
    )
    .unwrap();
    let e5 = kept.models.iter().find(|m| m.name() == Some("e5")).unwrap();
    assert_eq!(e5.precision, TURBO_PRECISION_EXACT);
    assert_eq!((e5.max_batch, e5.max_seq, e5.sessions), (16, 256, 2));
    let e5_batch = kept.batching.iter().find(|b| b.model.as_deref() == Some("e5")).unwrap();
    assert_eq!(e5_batch.max_queue_delay_us, 2000);
    assert_eq!(e5_batch.preferred_batch_sizes, vec![2, 8]);
    assert_eq!(e5_batch.max_queued_rows, 64);
    let default_batch = kept.batching.iter().find(|b| b.model.is_none()).unwrap();
    assert_eq!(default_batch.max_queue_delay_us, 500);
    assert_eq!(default_batch.preferred_batch_sizes, vec![4, 8]);
    assert_eq!(default_batch.max_queued_rows, 32);
    assert_eq!(kept.models.iter().find(|m| m.name() == Some("beta")).unwrap().sessions, 1);
    assert_eq!(kept.batching.iter().find(|b| b.model.as_deref() == Some("beta")).unwrap().max_queue_delay_us, 9);

    let missing = flag_path.parent().unwrap().join("absent.json");
    let missing_err = Args::parse_with(
        ["--listen", "127.0.0.1:0", "--config", missing.to_str().unwrap()].into_iter().map(String::from),
        env_of(&env_path),
    )
    .unwrap_err();
    assert!(missing_err.contains("absent.json"), "{missing_err}");
    assert!(missing_err.contains("No such file") || missing_err.contains("os error 2"), "{missing_err}");

    let _ = std::fs::remove_dir_all(flag_path.parent().unwrap());
    let _ = std::fs::remove_dir_all(env_path.parent().unwrap());
}

#[test]
fn a_bad_config_file_is_refused_before_the_server_starts() {
    let json = r#"{"models":[{"bundle":"/b/one","device":"cpu","sessions":1}]}"#;
    assert!(json.len() > 16);
    let path = temp_file("bounds", json);
    let p = path.to_str().unwrap();
    let dir = path.parent().unwrap();

    let over = Args::parse_with(
        ["--listen", "127.0.0.1:0", "--max-message-bytes", "16", "--config", p].into_iter().map(String::from),
        |_| None,
    )
    .unwrap_err();
    assert!(over.contains("over the limit of 16 bytes"), "{over}");

    let under = Args::parse_with(
        ["--listen", "127.0.0.1:0", "--max-message-bytes", "1048576", "--config", p].into_iter().map(String::from),
        |_| None,
    )
    .unwrap();
    assert_eq!(under.models[0].name(), Some("one"));

    let not_json = temp_file("not-json", "this is not json");
    let not_json_err = Args::parse_with(
        ["--listen", "127.0.0.1:0", "--config", not_json.to_str().unwrap()].into_iter().map(String::from),
        |_| None,
    )
    .unwrap_err();
    assert!(not_json_err.contains("expected an object"), "{not_json_err}");

    let truncated = temp_file("truncated", r#"{"models":[{"bundle":"/b/one""#);
    let truncated_err = Args::parse_with(
        ["--listen", "127.0.0.1:0", "--config", truncated.to_str().unwrap()].into_iter().map(String::from),
        |_| None,
    )
    .unwrap_err();
    assert!(truncated_err.contains("does not end") || truncated_err.contains("expected"), "{truncated_err}");

    let dir_err = Args::parse_with(
        ["--listen", "127.0.0.1:0", "--config", dir.to_str().unwrap()].into_iter().map(String::from),
        |_| None,
    )
    .unwrap_err();
    assert!(dir_err.contains("not a regular file"), "{dir_err}");

    let missing = dir.join("no-such.json");
    let missing_err = Args::parse_with(
        ["--listen", "127.0.0.1:0", "--config", missing.to_str().unwrap()].into_iter().map(String::from),
        |_| None,
    )
    .unwrap_err();
    assert!(missing_err.contains("no-such.json"), "{missing_err}");

    let _ = std::fs::remove_dir_all(dir);
    let _ = std::fs::remove_dir_all(not_json.parent().unwrap());
    let _ = std::fs::remove_dir_all(truncated.parent().unwrap());
}
