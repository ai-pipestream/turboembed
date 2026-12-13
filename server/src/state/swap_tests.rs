//! The swap's list arithmetic: replacements in place by identity,
//! removals, additions after the rest, and a plan the list moved under
//! or the server's stop overtook.

use super::*;
use crate::api::{TURBO_E_CAPACITY, TURBO_E_INVALID_STATE};
use crate::config::Device;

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

fn staged(name: &str) -> Arc<Served> {
    Served::staged(name.into(), config(name), Staged::default())
}

fn names(list: &[Arc<Served>]) -> Vec<&str> {
    list.iter().map(|m| m.name.as_str()).collect()
}

#[test]
fn a_plan_replaces_in_place_removes_and_appends_in_one_write() {
    let state = State::new(vec!["a".into(), "b".into(), "c".into()], vec![config("a"), config("b"), config("c")]);
    let (a, b) = (state.peek("a").unwrap().0, state.peek("b").unwrap().0);
    let (a2, d) = (staged("a"), staged("d"));
    let plan = Plan { replace: vec![(a, a2.clone())], add: vec![d.clone()], remove: vec![b] };
    let expect = state.planned(&plan).unwrap();
    state.apply(&plan, &expect, Vec::new()).unwrap();
    let now = state.listing();
    assert_eq!(names(&now), ["a", "c", "d"]);
    assert!(Arc::ptr_eq(&now[0], &a2), "the replacement keeps its predecessor's place");
    assert!(Arc::ptr_eq(&now[2], &d));
}

#[test]
fn a_plan_whose_replaced_registration_is_gone_changes_nothing() {
    let state = State::new(vec!["a".into(), "b".into()], vec![config("a"), config("b")]);
    let a = state.peek("a").unwrap().0;
    let b = state.peek("b").unwrap().0;
    let plan = Plan { replace: vec![(a, staged("a"))], remove: vec![b.clone()], ..Plan::default() };
    let expect = state.planned(&plan).unwrap();
    // An UnloadBundle and LoadBundle of the same name while the reload loaded.
    state.remove("a").unwrap();
    state.add("a".into(), config("a")).unwrap();
    let e = state.apply(&plan, &expect, Vec::new()).unwrap_err();
    assert_eq!(e.code, TURBO_E_INVALID_STATE);
    assert!(e.message.contains("model a was loaded or unloaded by another call"), "{e:?}");
    assert!(Arc::ptr_eq(&state.peek("b").unwrap().0, &b), "the refused plan removed nothing");
}

#[test]
fn a_plan_adding_a_name_listed_since_changes_nothing() {
    let state = State::new(vec!["a".into()], vec![config("a")]);
    let plan = Plan { add: vec![staged("new")], ..Plan::default() };
    let expect = state.planned(&plan).unwrap();
    state.add("new".into(), config("new")).unwrap();
    let e = state.apply(&plan, &expect, Vec::new()).unwrap_err();
    assert_eq!(e.code, TURBO_E_INVALID_STATE);
    assert_eq!(names(&state.listing()), ["a", "new"]);
}

#[test]
fn removing_what_is_already_gone_is_not_a_refusal() {
    let state = State::new(vec!["a".into(), "b".into()], vec![config("a"), config("b")]);
    let b = state.peek("b").unwrap().0;
    state.remove("b").unwrap();
    let plan = Plan { remove: vec![b], ..Plan::default() };
    let expect = state.planned(&plan).unwrap();
    state.apply(&plan, &expect, Vec::new()).unwrap();
    assert_eq!(names(&state.listing()), ["a"]);
}

#[test]
fn a_plan_is_held_to_the_served_models_cap() {
    let state = State::new(Vec::new(), Vec::new());
    let add = (0..=MAX_LOADED_MODELS).map(|k| staged(&format!("m{k}"))).collect();
    let e = state.apply(&Plan { add, ..Plan::default() }, &[], Vec::new()).unwrap_err();
    assert_eq!(e.code, TURBO_E_CAPACITY);
    assert!(e.message.contains("max_loaded_models"), "{e:?}");
    assert!(state.listing().is_empty());
}

#[test]
fn applying_a_plan_sets_the_batching_later_loads_read() {
    let state = State::new(Vec::new(), Vec::new());
    let b =
        BatchingConfig { model: None, max_queue_delay_us: 500, preferred_batch_sizes: Vec::new(), max_queued_rows: 0 };
    state.apply(&Plan::default(), &[], vec![b.clone()]).unwrap();
    assert_eq!(*state.batching.read().unwrap(), vec![b]);
}

#[test]
fn a_list_another_call_moved_since_the_check_changes_nothing() {
    let state = State::new(vec!["a".into(), "b".into()], vec![config("a"), config("b")]);
    let a = state.peek("a").unwrap().0;
    let plan = Plan { replace: vec![(a.clone(), staged("a"))], ..Plan::default() };
    // The reload's profiles were checked against this list.
    let expect = state.planned(&plan).unwrap();
    // An UnloadBundle of a model the plan does not touch, while it loaded.
    state.remove("b").unwrap();
    let e = state.apply(&plan, &expect, Vec::new()).unwrap_err();
    assert_eq!(e.code, TURBO_E_INVALID_STATE);
    assert!(e.message.contains("the served models changed while the reload loaded"), "{e:?}");
    let now = state.listing();
    assert_eq!(names(&now), ["a"]);
    assert!(Arc::ptr_eq(&now[0], &a), "the refused plan replaced nothing");
}

#[test]
fn a_plan_landing_after_the_server_began_to_stop_changes_nothing() {
    let state = State::new(vec!["a".into()], vec![config("a")]);
    let a = state.peek("a").unwrap().0;
    let plan = Plan { replace: vec![(a.clone(), staged("a"))], ..Plan::default() };
    let expect = state.planned(&plan).unwrap();
    state.drain();
    let e = state.apply(&plan, &expect, Vec::new()).unwrap_err();
    assert_eq!((e.code, e.message.as_str()), (TURBO_E_INVALID_STATE, STOPPING));
    assert!(Arc::ptr_eq(&state.listing()[0], &a));
}
