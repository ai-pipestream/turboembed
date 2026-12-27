//! Reloads of a real config file over the tiny bundle: a swap while a
//! session is held, a failed load, additions, removals, batching, a reload
//! before the start load finished, two reloads at once, the cap and a stop.

#[cfg(unix)]
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;

use super::*;
use crate::api::{TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_CAPACITY, TURBO_E_INVALID_ARGUMENT, TURBO_E_INVALID_STATE};
use crate::config::Args;
use crate::state::Loaded;

const TINY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/tiny-bert-bundle");

#[cfg(feature = "full")]
#[path = "package_tests.rs"]
mod packages;

/// A config file the test rewrites, in its own scratch directory.
struct File {
    dir: turbo_scratch::Scratch,
}

impl File {
    fn new(name: &str) -> File {
        let dir = turbo_scratch::Scratch::at(
            std::env::temp_dir().join(format!("turbo-reload-{name}-{}", std::process::id())),
        );
        std::fs::create_dir_all(dir.path()).unwrap();
        File { dir }
    }

    fn path(&self) -> PathBuf {
        self.dir.path().join("models.json")
    }

    /// Writes `models`, each `(name, bundle, sessions, extra keys)`.
    fn write(&self, models: &[(&str, &str, u32, &str)]) {
        let esc = |p: &str| p.replace('\\', "\\\\").replace('"', "\\\"");
        let list: Vec<String> = models
            .iter()
            .map(|(name, bundle, sessions, extra)| {
                format!(r#"{{"name":"{name}","bundle":"{}","device":"cpu","sessions":{sessions}{extra}}}"#, esc(bundle))
            })
            .collect();
        std::fs::write(self.path(), format!(r#"{{"models":[{}]}}"#, list.join(","))).unwrap();
    }

    /// A state serving the file as a start would, loaded and started.
    fn start(&self, flags: &[&str]) -> State {
        let path = self.path();
        let mut argv = vec!["--listen", "127.0.0.1:0", "--config", path.to_str().unwrap()];
        argv.extend_from_slice(flags);
        let args = Args::parse_with(argv.into_iter().map(String::from), |_| None).unwrap();
        let names = crate::config::names_with(&args.models, args.admin).unwrap();
        let state = State::new(names, args.models).with_batching(args.batching).with_reload(args.reload, None);
        state.load().unwrap();
        state.mark_started();
        state
    }
}

fn loaded(state: &State, name: &str) -> Arc<Loaded> {
    state.ready(name, "").unwrap().1
}

fn load_error(r: Result<Reloaded, Refusal>) -> LoadError {
    match r {
        Err(Refusal::Load(e)) => e,
        other => panic!("not a load failure: {other:?}"),
    }
}

fn refusal(r: Result<Reloaded, Refusal>) -> Failure {
    match r {
        Err(Refusal::Refused(f)) => f,
        other => panic!("not a refusal: {other:?}"),
    }
}

#[test]
fn a_changed_model_swaps_while_a_held_session_finishes_on_the_old_load() {
    let file = File::new("swap");
    file.write(&[("m", TINY, 1, "")]);
    let state = file.start(&[]);
    let old = loaded(&state, "m");
    let held = old.take().unwrap();
    let (gone, series) = (Arc::downgrade(&old), Arc::clone(&old.series));
    drop(old);
    // The one session is held: nothing more can be taken from this load.
    assert!(loaded(&state, "m").take().is_err());

    file.write(&[("m", TINY, 2, "")]);
    let passes = crate::state::warm::PASSES.with(|p| p.get());
    let r = state.reloader.as_ref().unwrap().reload(&state).unwrap();
    assert_eq!((r.replaced.as_slice(), r.added.len(), r.removed.len()), (&["m".to_owned()][..], 0, 0));
    let new = loaded(&state, "m");
    assert_eq!(new.slots.len(), 2);
    let warmed = crate::state::warm::PASSES.with(|p| p.get()) - passes;
    assert_eq!(warmed, 2, "each new session ran once before the swap");
    assert!(new.series.shares_series_with(&series), "the replacement keeps the model's series");
    // Work on either side of the swap still counts under the same name.
    series.ran(1, std::time::Duration::ZERO, false);
    new.series.ran(1, std::time::Duration::ZERO, false);
    let scrape = state.metrics.render(&state, crate::metrics::Format::Text);
    assert!(scrape.lines().any(|line| line == r#"turbo_kserve_model_run_failures_total{model="m"} 2"#));
    // New calls get the new load at once, while the held one runs on.
    let fresh = new.take().unwrap();
    assert!(gone.upgrade().is_some(), "the old load lives while its session is held");
    assert!(state.is_ready(), "a swap never lists an unloaded model");
    drop((held, fresh));
    assert!(gone.upgrade().is_none(), "the old load and its sessions go with its last holder");
}

#[test]
fn a_failed_load_keeps_the_old_load_and_the_applied_file() {
    let file = File::new("fail");
    file.write(&[("m", TINY, 1, "")]);
    let state = file.start(&[]);
    let before = state.peek("m").unwrap().0;
    let missing = file.dir.path().join("no-such-bundle");
    file.write(&[("m", missing.to_str().unwrap(), 1, "")]);
    let e = load_error(state.reloader.as_ref().unwrap().reload(&state));
    assert_eq!((e.model.as_str(), e.failure.code), ("m", TURBO_E_BUNDLE_NOT_FOUND), "{e}");
    assert!(Arc::ptr_eq(&state.peek("m").unwrap().0, &before), "the old registration serves on");
    // The file as last applied still stands: the same file again changes nothing.
    file.write(&[("m", TINY, 1, "")]);
    let r = state.reloader.as_ref().unwrap().reload(&state).unwrap();
    assert_eq!(r.unchanged, ["m"]);
    assert!(Arc::ptr_eq(&state.peek("m").unwrap().0, &before));
}

#[test]
fn an_added_model_lists_loaded_and_an_unchanged_one_is_untouched() {
    let file = File::new("add");
    file.write(&[("m", TINY, 1, "")]);
    let state = file.start(&[]);
    let m = state.peek("m").unwrap().0;
    file.write(&[("m", TINY, 1, ""), ("n", TINY, 1, "")]);
    let r = state.reloader.as_ref().unwrap().reload(&state).unwrap();
    assert_eq!((r.added, r.unchanged), (vec!["n".to_owned()], vec!["m".to_owned()]));
    assert!(Arc::ptr_eq(&state.peek("m").unwrap().0, &m));
    assert!(state.peek("n").unwrap().1.is_some(), "an added model is listed loaded");
}

#[test]
fn a_dropped_model_stops_serving_and_no_model_at_all_needs_admin() {
    let file = File::new("drop");
    file.write(&[("m", TINY, 1, ""), ("n", TINY, 1, "")]);
    let state = file.start(&[]);
    file.write(&[("n", TINY, 1, "")]);
    let r = state.reloader.as_ref().unwrap().reload(&state).unwrap();
    assert_eq!(r.removed, ["m"]);
    assert!(state.peek("m").is_err());
    std::fs::write(file.path(), r#"{"models":[]}"#).unwrap();
    let f = refusal(state.reloader.as_ref().unwrap().reload(&state));
    assert_eq!(f.code, TURBO_E_INVALID_ARGUMENT);
    assert!(f.message.contains("no model"), "{f:?}");
    assert!(state.peek("n").is_ok());

    let admin_file = File::new("drop-admin");
    admin_file.write(&[("m", TINY, 1, "")]);
    let admin = admin_file.start(&["--admin"]);
    std::fs::write(admin_file.path(), r#"{"models":[]}"#).unwrap();
    let r = admin.reloader.as_ref().unwrap().reload(&admin).unwrap();
    assert_eq!(r.removed, ["m"]);
    assert!(admin.listing().is_empty());
}

#[test]
fn a_batching_change_replaces_the_model_with_its_new_batcher() {
    let file = File::new("batching");
    file.write(&[("m", TINY, 1, "")]);
    let state = file.start(&[]);
    assert!(loaded(&state, "m").batcher.is_none());
    file.write(&[("m", TINY, 1, r#","batching":{"max_queue_delay_us":500}"#)]);
    let r = state.reloader.as_ref().unwrap().reload(&state).unwrap();
    assert_eq!(r.replaced, ["m"]);
    assert!(loaded(&state, "m").batcher.is_some());
}

#[test]
fn a_model_the_flags_serve_may_not_be_named_by_a_reload() {
    let file = File::new("flags");
    file.write(&[("m", TINY, 1, "")]);
    let state = file.start(&["--model", &format!("bundle={TINY},name=flag,device=cpu,sessions=1")]);
    file.write(&[("m", TINY, 1, ""), ("flag", TINY, 1, "")]);
    let f = refusal(state.reloader.as_ref().unwrap().reload(&state));
    assert_eq!(f.code, TURBO_E_INVALID_ARGUMENT);
    assert!(f.message.contains("model `flag` is served from --model"), "{f:?}");
}

#[test]
fn a_bad_file_changes_nothing() {
    let file = File::new("bad");
    file.write(&[("m", TINY, 1, "")]);
    let state = file.start(&[]);
    std::fs::write(file.path(), "not json").unwrap();
    let f = refusal(state.reloader.as_ref().unwrap().reload(&state));
    assert_eq!(f.code, TURBO_E_INVALID_ARGUMENT);
    assert!(f.message.contains("--config"), "{f:?}");
    assert!(state.peek("m").unwrap().1.is_some());
}

#[test]
fn a_reload_before_the_start_load_finished_is_refused() {
    let file = File::new("early");
    file.write(&[("m", TINY, 1, "")]);
    let args = Args::parse_with(
        ["--listen", "127.0.0.1:0", "--config", file.path().to_str().unwrap()].map(String::from),
        |_| None,
    )
    .unwrap();
    let names = crate::config::names(&args.models).unwrap();
    let state = State::new(names, args.models).with_reload(args.reload, None);
    let f = refusal(state.reloader.as_ref().unwrap().reload(&state));
    assert_eq!(f.code, TURBO_E_INVALID_STATE);
    assert!(state.peek("m").unwrap().1.is_none(), "the refused reload loaded nothing");
}

#[cfg(unix)]
#[test]
fn a_link_pointed_at_another_bundle_is_a_change() {
    let file = File::new("link");
    let copy = file.dir.path().join("tiny-copy");
    copy_dir(Path::new(TINY), &copy);
    let link = file.dir.path().join("current");
    std::os::unix::fs::symlink(TINY, &link).unwrap();
    file.write(&[("m", link.to_str().unwrap(), 1, "")]);
    let state = file.start(&[]);
    let r = state.reloader.as_ref().unwrap().reload(&state).unwrap();
    assert_eq!(r.unchanged, ["m"], "the same file and link change nothing");
    std::fs::remove_file(&link).unwrap();
    std::os::unix::fs::symlink(&copy, &link).unwrap();
    let r = state.reloader.as_ref().unwrap().reload(&state).unwrap();
    assert_eq!(r.replaced, ["m"]);
}

#[cfg(unix)]
fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

#[test]
fn two_reloads_at_once_apply_the_file_once() {
    let file = File::new("twice");
    file.write(&[("m", TINY, 1, "")]);
    let state = Arc::new(file.start(&[]));
    file.write(&[("m", TINY, 2, "")]);
    let gate = Arc::new(std::sync::Barrier::new(2));
    let runs: Vec<_> = (0..2)
        .map(|_| {
            let (state, gate) = (Arc::clone(&state), Arc::clone(&gate));
            std::thread::spawn(move || {
                gate.wait();
                state.reloader.as_ref().unwrap().reload(&state)
            })
        })
        .collect();
    let mut got: Vec<Reloaded> = runs.into_iter().map(|t| t.join().unwrap().expect("both reloads serve")).collect();
    got.sort_by_key(|r| r.replaced.is_empty());
    assert_eq!(
        (got[0].replaced.as_slice(), got[1].unchanged.as_slice()),
        (["m".to_owned()].as_slice(), ["m".to_owned()].as_slice())
    );
    assert_eq!(loaded(&state, "m").slots.len(), 2);
}

#[test]
fn an_added_model_beside_a_failed_replacement_is_never_listed() {
    let file = File::new("beside");
    file.write(&[("m", TINY, 1, "")]);
    let state = file.start(&[]);
    let m = state.peek("m").unwrap().0;
    let missing = file.dir.path().join("no-such-bundle");
    // n loads first, then m's replacement fails.
    file.write(&[("n", TINY, 1, ""), ("m", missing.to_str().unwrap(), 1, "")]);
    let e = load_error(state.reloader.as_ref().unwrap().reload(&state));
    assert_eq!((e.model.as_str(), e.failure.code), ("m", TURBO_E_BUNDLE_NOT_FOUND), "{e}");
    let now = state.listing();
    assert_eq!(now.len(), 1, "n is not listed");
    assert!(Arc::ptr_eq(&now[0], &m), "m keeps its registration");
}

#[test]
fn a_file_over_the_served_models_cap_is_refused_before_anything_loads() {
    let file = File::new("cap");
    file.write(&[("m", TINY, 1, "")]);
    let state = file.start(&[]);
    let missing = file.dir.path().join("no-such-bundle");
    let names: Vec<String> = (0..crate::state::MAX_LOADED_MODELS).map(|k| format!("x{k}")).collect();
    let mut models = vec![("m", TINY, 1, "")];
    models.extend(names.iter().map(|n| (n.as_str(), missing.to_str().unwrap(), 1, "")));
    file.write(&models);
    // A load would fail on the missing bundle; the count refuses first.
    let f = refusal(state.reloader.as_ref().unwrap().reload(&state));
    assert_eq!(f.code, TURBO_E_CAPACITY, "{f:?}");
    assert!(f.message.contains("max_loaded_models"), "{f:?}");
    assert_eq!(state.listing().len(), 1);
}

#[test]
fn a_reload_after_the_server_began_to_stop_loads_nothing() {
    let file = File::new("stop");
    file.write(&[("m", TINY, 1, "")]);
    let state = file.start(&[]);
    let m = state.peek("m").unwrap().0;
    file.write(&[("m", TINY, 2, "")]);
    state.drain();
    let passes = crate::state::warm::PASSES.with(|p| p.get());
    let f = refusal(state.reloader.as_ref().unwrap().reload(&state));
    assert_eq!((f.code, f.message.as_str()), (TURBO_E_INVALID_STATE, crate::state::swap::STOPPING));
    assert_eq!(crate::state::warm::PASSES.with(|p| p.get()), passes, "nothing was loaded or warmed");
    assert!(Arc::ptr_eq(&state.peek("m").unwrap().0, &m));
}

#[test]
fn a_short_token_session_warms_on_reload() {
    let file = File::new("short-token");
    file.write(&[("m", TINY, 1, "")]);
    let state = file.start(&[]);
    file.write(&[("m", TINY, 2, r#","max_seq":1"#)]);
    let passes = crate::state::warm::PASSES.with(|p| p.get());
    state.reloader.as_ref().unwrap().reload(&state).unwrap();
    assert_eq!(crate::state::warm::PASSES.with(|p| p.get()) - passes, 2);
    assert_eq!(loaded(&state, "m").slots[0].info.max_seq, 1);
}

#[test]
fn a_delayed_probe_of_the_old_load_cannot_settle_a_new_failure() {
    let file = File::new("delayed-probe");
    file.write(&[("m", TINY, 1, "")]);
    let state = file.start(&[]);
    let old = state.peek("m").unwrap().0;
    let earlier = old.series().unwrap();
    earlier.encoder_ran(false);
    // A round has selected this load, but its worker has yet to start.
    file.write(&[("m", TINY, 2, "")]);
    state.reloader.as_ref().unwrap().reload(&state).unwrap();
    let current = loaded(&state, "m");
    assert_eq!(current.series.last_pass(), None);
    // An old pass cannot supply the end time for a session on the new
    // load given back without running.
    let granted = std::time::Instant::now();
    earlier.encoder_ran(true);
    current.series.released(granted);
    assert_eq!(current.series.last_pass(), Some(false));
    state.ask(&old);
    assert_eq!(current.series.last_pass(), Some(false));
    earlier.encoder_ran(true);
    assert_eq!(current.series.last_pass(), Some(false));
    current.series.encoder_ran(true);
    earlier.encoder_ran(false);
    assert_eq!(current.series.last_pass(), Some(true));
}
