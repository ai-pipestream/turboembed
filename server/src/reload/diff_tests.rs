//! Every case of what a reload does with one of the file's models.

use std::sync::{Arc, Weak};

use super::*;
use crate::config::{BatchingConfig, Device, ModelConfig};
use crate::state::swap::Staged;

fn config(name: &str, sessions: u32) -> ModelConfig {
    ModelConfig {
        bundle: format!("b/{name}"),
        name: Some(name.into()),
        device: Device::Index(0),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions,
    }
}

fn settings(name: &str, sessions: u32) -> Settings {
    Settings { config: config(name, sessions), id: None, batching: None, resolved: None }
}

fn served(name: &str) -> Arc<Served> {
    Served::staged(name.into(), config(name, 1), Staged::default())
}

fn entry(name: &str, settings: Settings, served: &Arc<Served>) -> Entry {
    Entry { name: name.into(), settings, served: Arc::downgrade(served) }
}

fn wanted(list: &[(&str, Settings)]) -> Vec<(String, Settings)> {
    list.iter().map(|(n, s)| (n.to_string(), s.clone())).collect()
}

/// The decided change of the one model `decide` gave.
fn only(d: &Decided) -> &Change {
    assert_eq!(d.models.len(), 1);
    &d.models[0].change
}

#[test]
fn the_same_settings_on_the_same_registration_keep_it() {
    let a = served("a");
    let d = decide(&[entry("a", settings("a", 1), &a)], std::slice::from_ref(&a), wanted(&[("a", settings("a", 1))]))
        .unwrap();
    assert!(matches!(only(&d), Change::Keep(m) if Arc::ptr_eq(m, &a)));
    assert!(d.removed.is_empty());
}

#[test]
fn any_changed_setting_replaces_the_registration() {
    let a = served("a");
    let applied = [entry("a", settings("a", 1), &a)];
    let listing = [a.clone()];
    let mut moved = settings("a", 1);
    moved.resolved = Some("bundles/a-v2".into());
    let mut batched = settings("a", 1);
    batched.batching = Some(BatchingConfig {
        model: None,
        max_queue_delay_us: 100,
        preferred_batch_sizes: Vec::new(),
        max_queued_rows: 0,
    });
    let mut by_id = settings("a", 1);
    by_id.id = Some("org/a".into());
    for changed in [settings("a", 2), moved, batched, by_id] {
        let d = decide(&applied, &listing, wanted(&[("a", changed)])).unwrap();
        assert!(matches!(only(&d), Change::Replace(m) if Arc::ptr_eq(m, &a)));
    }
}

#[test]
fn a_name_nothing_serves_is_added() {
    let d = decide(&[], &[], wanted(&[("new", settings("new", 1))])).unwrap();
    assert!(matches!(only(&d), Change::Add));
}

#[test]
fn a_file_model_an_unload_dropped_is_added_again() {
    let a = served("a");
    let d = decide(&[entry("a", settings("a", 1), &a)], &[], wanted(&[("a", settings("a", 1))])).unwrap();
    assert!(matches!(only(&d), Change::Add));
}

#[test]
fn a_model_the_file_no_longer_lists_is_removed() {
    let (a, b) = (served("a"), served("b"));
    let applied = [entry("a", settings("a", 1), &a), entry("b", settings("b", 1), &b)];
    let d = decide(&applied, &[a.clone(), b.clone()], wanted(&[("a", settings("a", 1))])).unwrap();
    assert_eq!(d.removed.len(), 1);
    assert!(Arc::ptr_eq(&d.removed[0], &b));
}

#[test]
fn a_dropped_name_another_call_now_serves_is_left_alone() {
    let (b_old, b_new) = (served("b"), served("b"));
    let d = decide(&[entry("b", settings("b", 1), &b_old)], &[b_new], Vec::new()).unwrap();
    assert!(d.removed.is_empty(), "a LoadBundle registration under the name is not the file's to remove");
}

#[test]
fn a_name_served_from_elsewhere_is_refused() {
    let flag = served("flag");
    let e = decide(&[], &[flag], wanted(&[("flag", settings("flag", 1))])).err().unwrap();
    assert!(e.contains("model `flag` is served from --model, --bundle-dir or LoadBundle"), "{e}");
}

#[test]
fn a_file_name_a_load_bundle_took_over_is_refused() {
    let (old, taken) = (served("a"), served("a"));
    let e = decide(&[entry("a", settings("a", 1), &old)], &[taken], wanted(&[("a", settings("a", 1))])).err().unwrap();
    assert!(e.contains("model `a` is served by a LoadBundle call now"), "{e}");
}

#[test]
fn an_entry_with_no_registration_never_matches_one() {
    let a = served("a");
    let lost = Entry { name: "a".into(), settings: settings("a", 1), served: Weak::new() };
    let e = decide(&[lost], &[a], wanted(&[("a", settings("a", 1))])).err().unwrap();
    assert!(e.contains("LoadBundle"), "{e}");
}
