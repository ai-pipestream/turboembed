//! `--model id=ID`: a model named by id, its served name, and how it is
//! told apart from a bundle path (catalog::by_id resolves it at start).

use super::{ModelById, ModelConfig};
use crate::config::{Args, ENV_MODELS};

fn parse(args: &str, env: &[(&str, &str)]) -> Result<Args, String> {
    let env = |k: &str| env.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string());
    Args::parse_with(args.split_whitespace().map(String::from), env)
}

fn by_id(name: &str, id: &str) -> ModelById {
    ModelById { name: name.into(), id: id.into() }
}

#[test]
fn a_model_named_by_id_is_served_under_the_ids_last_component_unless_named() {
    let a = parse(
        "--listen 127.0.0.1:0 --model id=BAAI/bge-small-en-v1.5,device=cpu,sessions=2 \
         --model id=potion-base-8M,name=potion,device=0,sessions=1 --model bundle=/b/tiny,device=cpu,sessions=1",
        &[],
    )
    .unwrap();
    let names: Vec<_> = a.models.iter().map(|m| m.name().unwrap()).collect();
    assert_eq!(names, ["bge-small-en-v1.5", "potion", "tiny"]);
    // Until the start resolves it, the entry's bundle is the id.
    assert_eq!(a.models[0].bundle, "BAAI/bge-small-en-v1.5");
    assert_eq!(a.models[0].sessions, 2);
    assert_eq!(a.by_id, [by_id("bge-small-en-v1.5", "BAAI/bge-small-en-v1.5"), by_id("potion", "potion-base-8M")]);
    assert!(!a.accept_terms);
}

#[test]
fn the_variable_and_the_config_file_name_models_by_id_too() {
    let a =
        parse("--listen 127.0.0.1:0", &[(ENV_MODELS, "id=minishlab/potion-base-2M,device=cpu,sessions=1")]).unwrap();
    assert_eq!(a.by_id, [by_id("potion-base-2M", "minishlab/potion-base-2M")]);
    let dir = std::env::temp_dir().join(format!("turbo-kserve-config-by-id-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("models.json");
    std::fs::write(&file, r#"{"models":[{"id":"BAAI/bge-m3","device":"cpu","sessions":1}]}"#).unwrap();
    let a = parse(&format!("--listen 127.0.0.1:0 --config {}", file.display()), &[]).unwrap();
    assert_eq!(a.by_id, [by_id("bge-m3", "BAAI/bge-m3")]);
    assert_eq!(a.models[0].name(), Some("bge-m3"));
    std::fs::write(&file, r#"{"models":[{"id":"a/b","bundle":"/b","device":"cpu","sessions":1}]}"#).unwrap();
    let e = parse(&format!("--listen 127.0.0.1:0 --config {}", file.display()), &[]).unwrap_err();
    assert!(e.contains("`bundle` and `id` each name the model"), "{e}");
    std::fs::write(&file, r#"{"models":[{"id":"a/../b","device":"cpu","sessions":1}]}"#).unwrap();
    let e = parse(&format!("--listen 127.0.0.1:0 --config {}", file.display()), &[]).unwrap_err();
    assert!(e.contains("`id`: the value (6 bytes, not shown) is not a model id"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn bundle_and_id_are_one_model_each_and_an_id_is_held_to_its_alphabet() {
    let e = parse("--listen 127.0.0.1:0 --model bundle=/b/a,id=a/b,device=cpu,sessions=1", &[]).unwrap_err();
    assert_eq!(e, "--model: bundle and id each name the model; give one");
    let e = parse("--listen 127.0.0.1:0 --model id=a,id=b,device=cpu,sessions=1", &[]).unwrap_err();
    assert_eq!(e, "--model: id given twice");
    let e = parse("--listen 127.0.0.1:0 --model device=cpu,sessions=1", &[]).unwrap_err();
    assert_eq!(e, "--model: bundle is required (or id)");
    // An id still needs its device and sessions, as a bundle does.
    let e = parse("--listen 127.0.0.1:0 --model id=a/b,sessions=1", &[]).unwrap_err();
    assert_eq!(e, "--model: device is required");
    for bad in ["", "/a", "a/", "a//b", "a/../b", "./a", "a\\b", "a:b", "q8ZrVx3T0bWmJ2kYp7Ld+N9fHcE4sGuA6oRiK1tX"] {
        let e = parse(&format!("--listen 127.0.0.1:0 --model id={bad},device=cpu,sessions=1"), &[]).unwrap_err();
        assert!(e.starts_with("--model id: the value (") && e.contains("not shown"), "{bad:?}: {e}");
        if bad.len() >= 8 {
            assert!(!e.contains(&bad[..8]), "{bad:?}: {e} repeats the value");
        }
    }
    let e = parse(&format!("--listen 127.0.0.1:0 --model id={},device=cpu,sessions=1", "a".repeat(257)), &[]);
    assert!(e.unwrap_err().contains("257 bytes, not shown"));
}

#[test]
fn two_models_of_one_served_name_are_refused_whichever_names_them() {
    let e = parse(
        "--listen 127.0.0.1:0 --model id=BAAI/bge-m3,device=cpu,sessions=1 --model id=other/bge-m3,device=cpu,sessions=1",
        &[],
    )
    .unwrap_err();
    assert!(e.contains("a model named bge-m3 is already served"), "{e}");
    let e = parse(
        "--listen 127.0.0.1:0 --model bundle=/b/bge-m3,device=cpu,sessions=1 --model id=BAAI/bge-m3,device=cpu,sessions=1",
        &[],
    )
    .unwrap_err();
    assert!(e.contains("a model named bge-m3 is already served"), "{e}");
}

#[test]
fn a_library_caller_parsing_one_model_value_gets_a_bundle_path_only() {
    let e = ModelConfig::parse("id=BAAI/bge-m3,device=cpu,sessions=1").unwrap_err();
    assert!(e.contains("give bundle=PATH"), "{e}");
    let (m, id) = ModelConfig::parse_any("id=BAAI/bge-m3,device=cpu,sessions=1,name=m3").unwrap();
    assert_eq!((m.name(), id.as_deref()), (Some("m3"), Some("BAAI/bge-m3")));
}

#[test]
fn accept_terms_is_a_switch_given_once_with_no_value() {
    let base = "--listen 127.0.0.1:0 --model id=a/b,device=cpu,sessions=1";
    assert!(parse(&format!("{base} --accept-terms"), &[]).unwrap().accept_terms);
    for bad in ["--accept-terms --accept-terms", "--accept-terms=yes"] {
        let e = parse(&format!("{base} {bad}"), &[]).unwrap_err();
        assert_eq!(e, "--accept-terms takes no value and may be given once");
    }
}

#[test]
fn zoo_revision_references_are_accepted_as_model_ids_and_keep_base_served_name() {
    for reference in [
        "minishlab-potion-base-8m@1",
        "minishlab-potion-base-8m@1-no-revision",
        "minishlab-potion-base-8m@1-revision-2026-05-01",
    ] {
        let a = parse(&format!("--listen 127.0.0.1:0 --model id={reference},device=cpu,sessions=1"), &[]).unwrap();
        assert_eq!(a.models[0].name(), Some("minishlab-potion-base-8m"), "{reference}");
        assert_eq!(a.by_id, [by_id("minishlab-potion-base-8m", reference)]);
    }

    for bad in
        ["tiny@", "@1", "tiny@1@2", "tiny@-no-revision", "tiny@1-revision-2026-02-29", "SecretUser@db.internal.example"]
    {
        let e = parse(&format!("--listen 127.0.0.1:0 --model id={bad},device=cpu,sessions=1"), &[]).unwrap_err();
        assert!(e.starts_with("--model id: the value (") && e.contains("not shown"), "{bad:?}: {e}");
        if bad.len() >= 8 {
            assert!(!e.contains(&bad[..8]), "{bad:?}: {e} repeats the value");
        }
    }
}
