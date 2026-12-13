//! The start-up profile check against a reload that lands while it runs
//! (#3782 item 1), and the split check and install a config reload uses.

use super::*;
use crate::config::ProfileStep;

/// A profile of one rule step, which needs no model.
fn profile(name: &str, version: &str) -> ProfileConfig {
    let step = ProfileStep { step: "turbo-sentdetect:rules".into(), model: None, policy: None };
    ProfileConfig { name: name.into(), version: version.into(), steps: vec![step], required_bundles: Vec::new() }
}

#[test]
fn a_reload_landing_during_the_start_up_check_is_kept() {
    let state = State::new(Vec::new(), Vec::new());
    state.profiles.set_pending(vec![profile("at-start", "1")]);
    let reload = || state.profiles.reload(&state, &[profile("reloaded", "1")]).unwrap();
    state.profiles.check_pending_with(&state, reload).unwrap();
    // The reload committed after the start-up list was cloned and checked:
    // the older list must not replace what the reload served.
    assert_eq!(state.profiles.names(), ["reloaded"]);
    assert!(state.profiles.find("at-start").unwrap().is_none());
}

#[test]
fn the_start_up_check_serves_its_list_when_nothing_landed() {
    let state = State::new(Vec::new(), Vec::new());
    state.profiles.set_pending(vec![profile("at-start", "1")]);
    state.profiles.check_pending(&state).unwrap();
    assert_eq!(state.profiles.names(), ["at-start"]);
}

#[test]
fn a_prepared_set_serves_only_once_installed() {
    let state = State::new(Vec::new(), Vec::new());
    state.profiles.reload(&state, &[profile("first", "1")]).unwrap();
    let checked = {
        let _one = state.profiles.serial();
        state.profiles.prepare(&state, &[profile("second", "1")]).unwrap()
    };
    assert_eq!(state.profiles.names(), ["first"], "a prepared set is not served yet");
    assert_eq!(state.profiles.install(checked), ["second"]);
    assert_eq!(state.profiles.names(), ["second"]);
}

#[test]
fn prepare_refuses_a_changed_definition_under_a_served_version() {
    let state = State::new(Vec::new(), Vec::new());
    state.profiles.reload(&state, &[profile("p", "1")]).unwrap();
    let mut changed = profile("p", "1");
    changed.steps[0].step = "turbo-structure:blocks".into();
    let e = state.profiles.prepare(&state, &[changed]).err().unwrap();
    assert!(e.contains("a changed profile needs a new version"), "{e}");
    assert_eq!(state.profiles.names(), ["p"]);
}
