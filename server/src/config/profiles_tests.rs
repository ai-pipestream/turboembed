use super::*;
use crate::config::Args;
use crate::config::file::parse;

fn step(id: &str) -> ProfileStep {
    ProfileStep { step: id.into(), model: None, policy: None }
}

/// What `parse` refuses `json` with.
fn refused(json: &str) -> String {
    parse(json.as_bytes()).expect_err(json)
}

#[test]
fn reads_profiles_with_plain_and_object_steps() {
    let json = r#"{
        "models": [{"bundle": "/bundles/e5-small", "name": "e5", "device": "cpu", "sessions": 1}],
        "profiles": [
            {
                "name": "support-tickets-v1",
                "version": "1",
                "steps": [
                    "turbo:normalize",
                    {"step": "turbo-pii:redact", "policy": "tickets"},
                    "turbo-tokenize:uax29-untyped",
                    {"step": "turbo:chunk-vectors", "model": "e5"},
                    {"step": "turbo:zero-shot-relations", "model": "rel"}
                ],
                "required_bundles": ["TASK_EMBED", "head.pos"]
            },
            {"name": "plain", "version": "2026-12", "steps": ["turbo:tokens"]},
            {
                "name": "ask",
                "version": "1",
                "steps": ["turbo:rerank", "turbo:extractive-qa"],
                "required_bundles": ["TASK_RERANK", "TASK_EXTRACTIVE_QA"]
            }
        ]
    }"#;
    let file = parse(json.as_bytes()).unwrap();
    assert_eq!(file.models.len(), 1);
    let support = &file.profiles[0];
    assert_eq!(
        *support,
        ProfileConfig {
            name: "support-tickets-v1".into(),
            version: "1".into(),
            steps: vec![
                step("turbo:normalize"),
                ProfileStep { policy: Some("tickets".into()), ..step("turbo-pii:redact") },
                step("turbo-tokenize:uax29-untyped"),
                ProfileStep { model: Some("e5".into()), ..step("turbo:chunk-vectors") },
                ProfileStep { model: Some("rel".into()), ..step("turbo:zero-shot-relations") },
            ],
            required_bundles: vec!["TASK_EMBED".into(), "head.pos".into()],
        }
    );
    assert_eq!(support.model(ModelSlot::Model), Some("e5"));
    assert_eq!(support.model(ModelSlot::Relation), Some("rel"));
    assert_eq!(support.policy(), Some("tickets"));
    let plain = &file.profiles[1];
    assert_eq!((plain.name.as_str(), plain.version.as_str()), ("plain", "2026-12"));
    assert_eq!((plain.model(ModelSlot::Model), plain.policy()), (None, None));
    assert!(plain.required_bundles.is_empty());
    assert_eq!(file.profiles[2].required_bundles, ["TASK_RERANK", "TASK_EXTRACTIVE_QA"]);
}

#[test]
fn a_file_of_profiles_alone_serves_the_models_the_flags_name() {
    let file = parse(br#"{"profiles":[{"name":"p","version":"1","steps":["turbo:tokens"]}]}"#).unwrap();
    assert!(file.models.is_empty() && file.batching.is_empty());
    assert_eq!(file.profiles.len(), 1);
    let e = refused(r#"{}"#);
    assert!(e.contains("`models` is required"), "{e}");
}

#[test]
fn args_carry_the_config_files_profiles() {
    let dir = std::env::temp_dir().join(format!("turbo-kserve-profiles-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("config.json");
    std::fs::write(&path, r#"{"profiles":[{"name":"p","version":"1","steps":["turbo:tokens"]}]}"#).unwrap();
    let a = Args::parse_with(
        [
            "--listen",
            "127.0.0.1:0",
            "--model",
            "bundle=/b/one,device=cpu,sessions=1",
            "--config",
            path.to_str().unwrap(),
        ]
        .into_iter()
        .map(String::from),
        |_| None,
    )
    .unwrap();
    assert_eq!(a.models.len(), 1);
    assert_eq!(a.profiles.len(), 1);
    assert_eq!(a.profiles[0].steps, [step("turbo:tokens")]);
    let none = Args::parse_with(
        ["--listen", "127.0.0.1:0", "--model", "bundle=/b/one,device=cpu,sessions=1"].into_iter().map(String::from),
        |_| None,
    )
    .unwrap();
    assert!(none.profiles.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn every_refusal_names_the_profile_entry_and_field() {
    let p = |body: &str| format!(r#"{{"profiles":[{{"name":"ok","version":"1","steps":["turbo:tokens"]}},{body}]}}"#);
    let cases = [
        (p(r#"{"name":"x","version":"1","steps":["a"],"labels":[]}"#), "unknown profile key `labels`"),
        (p(r#"{"version":"1","steps":["a"]}"#), "profiles[1]: `name` is required"),
        (p(r#"{"name":"x","steps":["a"]}"#), "profiles[1]: `version` is required"),
        (p(r#"{"name":"x","version":"1"}"#), "profiles[1]: `steps` is required"),
        (p(r#"{"name":"x","version":"1","steps":[]}"#), "profiles[1].steps: list at least one step"),
        (p(r#"{"name":"","version":"1","steps":["a"]}"#), "profiles[1].name: must be non-empty"),
        (p(r#"{"name":"a b","version":"1","steps":["a"]}"#), "profiles[1].name: must be non-empty"),
        (p(r#"{"name":"x","version":" 1","steps":["a"]}"#), "profiles[1].version: must be non-empty"),
        (p(r#"{"name":"default-v1","version":"1","steps":["a"]}"#), "profiles[1].name: `default-v1` is a built-in"),
        (p(r#"{"name":"annotate-v1","version":"9","steps":["a"]}"#), "`annotate-v1` is a built-in"),
        (p(r#"{"name":"chunking","version":"1","steps":["a"]}"#), "`chunking` is a built-in"),
        (p(r#"{"name":"ok","version":"2","steps":["a"]}"#), "profiles[1].name: duplicate profile `ok`"),
        (p(r#"{"name":"x","version":"1","steps":[""]}"#), "profiles[1].steps[0]: the step id must not be empty"),
        (p(r#"{"name":"x","version":"1","steps":["a",{"model":"m"}]}"#), "steps[1]: `step` is required"),
        (p(r#"{"name":"x","version":"1","steps":[{"step":"a","labels":1}]}"#), "unknown step key `labels`"),
        (p(r#"{"name":"x","version":"1","steps":[3]}"#), "steps[0]: byte"),
        (p(r#"{"name":"x","version":"1","steps":[{"step":"a","model":""}]}"#), ".steps[0].model: must be non-empty"),
        (p(r#"{"name":"x","version":"1","steps":["turbo-pii:redact"]}"#), ".steps[0].policy: `turbo-pii:redact` needs"),
        (
            p(r#"{"name":"x","version":"1","steps":[{"step":"turbo:tokens","policy":"t"}]}"#),
            ".steps[0].policy: `policy` is for turbo-pii:redact, not `turbo:tokens`",
        ),
        (
            p(
                r#"{"name":"x","version":"1","steps":[{"step":"turbo:subwords","model":"a"},{"step":"turbo:chunk-vectors","model":"b"}]}"#,
            ),
            "profiles[1].steps[1].model: `b` differs from `a`; the steps that read the request's `model`",
        ),
        (
            p(r#"{"name":"x","version":"1","steps":["a"],"required_bundles":["TASK_EMBEDDING"]}"#),
            "profiles[1].required_bundles[0]: unknown capability `TASK_EMBEDDING` (expected TASK_EMBED, TASK_RERANK,",
        ),
        (
            p(r#"{"name":"x","version":"1","steps":["a"],"required_bundles":["TASK_EMBED","TASK_EMBED"]}"#),
            "profiles[1].required_bundles[1]: `TASK_EMBED` is listed twice",
        ),
        (
            p(r#"{"name":"x","version":"1","steps":["a"],"required_bundles":["TASK_RERANK","TASK_RERANK"]}"#),
            "profiles[1].required_bundles[1]: `TASK_RERANK` is listed twice",
        ),
        (r#"{"profiles":{}}"#.to_string(), "expected an array"),
        (r#"{"profiles":[],"pipelines":[]}"#.to_string(), "expected `models`, `batching` or `profiles`"),
    ];
    for (json, want) in cases {
        let e = refused(&json);
        assert!(e.contains(want), "{json}\n  refused with: {e}\n  expected: {want}");
    }
}

#[test]
fn a_relation_model_and_an_embed_model_fill_different_fields() {
    let json = r#"{"profiles":[{"name":"x","version":"1","steps":[
        {"step":"turbo:chunk-vectors","model":"e5"},
        {"step":"turbo:zero-shot-relations","model":"rel"},
        {"step":"turbo:subwords","model":"e5"}
    ]}]}"#;
    let file = parse(json.as_bytes()).unwrap();
    assert_eq!(file.profiles[0].model(ModelSlot::Model), Some("e5"));
    assert_eq!(file.profiles[0].model(ModelSlot::Relation), Some("rel"));
}

#[test]
fn the_rerank_and_qa_models_fill_the_querys_fields() {
    let json = r#"{"profiles":[{"name":"x","version":"1","steps":[
        {"step":"turbo:chunk-vectors","model":"e5"},
        {"step":"turbo:rerank","model":"ms-marco"},
        {"step":"turbo:extractive-qa","model":"squad"}
    ]}]}"#;
    let file = parse(json.as_bytes()).unwrap();
    let p = &file.profiles[0];
    assert_eq!(
        [ModelSlot::Model, ModelSlot::Rerank, ModelSlot::Qa].map(|s| p.model(s)),
        [Some("e5"), Some("ms-marco"), Some("squad")]
    );
    assert_eq!([ModelSlot::Rerank.field(), ModelSlot::Qa.field()], ["query.rerank_model", "query.qa_model"]);
    let two = r#"{"profiles":[{"name":"x","version":"1","steps":[
        {"step":"turbo:rerank","model":"ms-marco"},{"step":"turbo:extractive-qa","model":"squad"},
        {"step":"turbo:rerank","model":"bge"}]}]}"#;
    let msg = refused(two);
    assert!(msg.contains("profiles[0].steps[2].model: `bge` differs from `ms-marco`"), "{msg}");
    assert!(msg.contains("`query.rerank_model`"), "{msg}");
}

#[test]
fn check_list_refuses_what_the_reader_refuses() {
    let good = ProfileConfig {
        name: "p".into(),
        version: "1".into(),
        steps: vec![step("turbo:tokens")],
        required_bundles: vec![],
    };
    assert_eq!(check_list(std::slice::from_ref(&good)), Ok(()));
    let twice = [good.clone(), good.clone()];
    assert!(check_list(&twice).unwrap_err().contains("profiles[1].name: duplicate profile `p`"));
    let builtin = ProfileConfig { name: "minimal-v1".into(), ..good.clone() };
    assert!(check_list(&[builtin]).unwrap_err().contains("built-in profile name"));
    let unpinned = ProfileConfig { steps: vec![step("turbo-pii:redact")], ..good.clone() };
    assert!(check_list(&[unpinned]).unwrap_err().contains("profiles[0].steps[0].policy"));
    let padded = ProfileConfig { steps: vec![step(" turbo:tokens ")], ..good.clone() };
    assert!(
        check_list(&[padded]).unwrap_err().contains("profiles[0].steps[0]: the step id must not contain white space")
    );
    let redact =
        |policy: &str| ProfileStep { step: "turbo-pii:redact".into(), model: None, policy: Some(policy.into()) };
    let split = ProfileConfig { steps: vec![redact("a"), redact("b")], ..good };
    assert!(check_list(&[split]).unwrap_err().contains("profiles[0].steps[1].policy"));
}

/// `--max-message-bytes` still bounds a profiles file, a CLI `--model`
/// still wins a name clash with the file, and the profiles `parse` stored
/// do not follow a later edit of the file. A request serves that snapshot.
#[test]
fn flags_still_win_and_parsed_profiles_do_not_follow_a_later_edit() {
    let dir = std::env::temp_dir().join(format!("turbo-kserve-profiles-flags-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("config.json");
    let body = concat!(
        r#"{"models":[{"bundle":"/b/from-file","device":"cpu","sessions":1}],"#,
        r#""profiles":[{"name":"p","version":"1","steps":["turbo:tokens"],"required_bundles":["TASK_EMBED"]}]}"#,
    );
    assert!(body.len() > 32, "the file has to exceed the byte cap");
    std::fs::write(&path, body).unwrap();
    let p = path.to_str().unwrap();
    let args = |extra: &[&str]| {
        let mut v = vec!["--listen".to_string(), "127.0.0.1:0".to_string()];
        v.extend(extra.iter().map(|s| s.to_string()));
        v.push("--config".into());
        v.push(p.to_string());
        Args::parse_with(v, |_| None)
    };

    let over = args(&["--max-message-bytes", "32"]).unwrap_err();
    assert!(over.contains("over the limit of 32 bytes"), "{over}");

    let clash =
        args(&["--model", "bundle=/b/from-file,device=cpu,sessions=1", "--max-message-bytes", "1048576"]).unwrap_err();
    assert!(clash.contains("also given by --model"), "{clash}");

    let kept =
        args(&["--max-message-bytes", "1048576", "--model", "bundle=/b/from-flag,device=cpu,sessions=1"]).unwrap();
    let names: Vec<_> = kept.models.iter().filter_map(|m| m.name()).collect();
    assert_eq!(names, ["from-flag", "from-file"]);
    assert_eq!(kept.profiles[0].name, "p");
    assert_eq!(kept.profiles[0].steps[0].step, "turbo:tokens");
    assert_eq!(kept.profiles[0].required_bundles, ["TASK_EMBED"]);

    std::fs::write(&path, r#"{"profiles":[{"name":"replaced","version":"9","steps":["turbo:sentences"]}]}"#).unwrap();
    assert_eq!(kept.profiles[0].name, "p", "a later edit of the file does not reload into the parsed profiles");
    assert_eq!(kept.profiles[0].steps[0].step, "turbo:tokens");
    let _ = std::fs::remove_dir_all(&dir);
}
