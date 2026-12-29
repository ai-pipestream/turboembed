//! Reloads that swap in GLiNER, GLiNER2 and GLiREL packages: a new package runs
//! its pass (the encoder once on each session, the heads over its states)
//! before the swap, and one that loads but cannot run refuses the reload
//! while the old registration keeps serving. The new package counts on in
//! the series of the one it replaces (#4751).

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::channel;
use std::time::Duration;

use super::{File, load_error};
use crate::api::TURBO_E_CAPACITY;
use crate::config::{Device, ModelConfig};
use crate::metrics::package_tests::{gliner, gliner2, glirel};
use crate::state::{Served, warm::PASSES};

fn passes() -> usize {
    PASSES.with(|p| p.get())
}

/// Each package kind: its served name, the package, the call that names
/// its pass, and the status of a pass over too short a session.
fn kinds() -> [(&'static str, PathBuf, &'static str, i32); 3] {
    [
        ("gliner", gliner::package_with_core(), "gliner_warm", TURBO_E_CAPACITY),
        ("gliner2", gliner2::package_with_core(), "gliner2_warm", TURBO_E_CAPACITY),
        ("glirel", glirel::package_with_core(), "glirel_warm", TURBO_E_CAPACITY),
    ]
}

/// The package's own pass, on the registration's model.
fn run(m: &Served) -> Result<(), turbo::status::Error> {
    match (m.gliner.get(), m.relations.get()) {
        (Some(model), None) => model.warm(),
        (None, Some(model)) => model.warm(),
        _ => panic!("{}: not one loaded package", m.name),
    }
}

#[test]
fn a_replaced_package_runs_its_pass_before_the_swap() {
    for (name, bundle, _, _) in kinds() {
        let file = File::new(&format!("package-{name}"));
        let bundle = bundle.to_str().unwrap();
        file.write(&[(name, bundle, 1, "")]);
        let state = file.start(&[]);
        let before = state.peek(name).unwrap().0;
        file.write(&[(name, bundle, 2, "")]);
        let at = passes();
        let r = state.reloader.as_ref().unwrap().reload(&state).unwrap();
        assert_eq!(r.replaced, [name]);
        assert_eq!(passes() - at, 1, "{name}: the new package ran its pass before the swap");
        let after = state.peek(name).unwrap().0;
        assert!(!Arc::ptr_eq(&before, &after), "{name}: the new registration serves");
        let statuses = match (after.gliner.get(), after.relations.get()) {
            (Some(model), _) => model.encoder_session_statuses(),
            (_, Some(model)) => model.encoder_session_statuses(),
            _ => panic!("{name}: not a package"),
        };
        assert_eq!(statuses.len(), 2, "{name}: both encoder sessions are there");
        assert!(statuses.iter().all(|s| !s.active && !s.poisoned), "{name}: {statuses:?}");
    }
}

#[test]
fn a_package_that_loads_but_cannot_run_refuses_the_reload_and_the_old_one_serves() {
    for (name, bundle, call, code) in kinds() {
        let file = File::new(&format!("package-short-{name}"));
        let path = bundle.to_str().unwrap();
        file.write(&[(name, path, 1, "")]);
        let state = file.start(&[]);
        let before = state.peek(name).unwrap().0;
        // A session of four tokens loads, but no input fits in it.
        let short = ModelConfig {
            name: Some(format!("{name}-probe")),
            bundle: path.to_owned(),
            device: Device::Named(crate::device::Named { backend: "cpu", ordinal: 0 }),
            precision: turbo::TURBO_PRECISION_MODEL,
            max_batch: 0,
            max_seq: 4,
            sessions: 1,
        };
        let probe = state.add(format!("{name}-probe"), short).unwrap();
        state.load_one(&probe).unwrap_or_else(|e| panic!("{name}: the short session loads: {e}"));
        let refused = run(&probe).unwrap_err();
        assert_eq!(refused.code, code, "{name}: {refused:?}");
        state.remove_if(&probe).unwrap();

        file.write(&[(name, path, 1, r#","max_seq":4"#)]);
        let at = passes();
        let e = load_error(state.reloader.as_ref().unwrap().reload(&state));
        assert_eq!((e.model.as_str(), e.call, e.failure.code), (name, call, code), "{e}");
        assert!(e.to_string().contains(call), "{e}");
        assert_eq!(passes(), at, "{name}: no pass completed");
        let now = state.listing();
        assert_eq!(now.len(), 1, "{name}: nothing else is listed");
        assert!(Arc::ptr_eq(&now[0], &before), "{name}: the old registration serves on");
        run(&before).unwrap_or_else(|e| panic!("{name}: the old package still runs: {e:?}"));
        // The file as last applied still stands.
        file.write(&[(name, path, 1, "")]);
        let r = state.reloader.as_ref().unwrap().reload(&state).unwrap();
        assert_eq!(r.unchanged, [name]);
    }
}

/// A package's pass takes every encoder session: with one of two held, the
/// pass waits for it, where a call would take the idle one and finish.
#[test]
fn a_package_pass_takes_every_encoder_session() {
    for (name, bundle, _, _) in kinds() {
        let file = File::new(&format!("package-sessions-{name}"));
        file.write(&[(name, bundle.to_str().unwrap(), 2, "")]);
        let state = file.start(&[]);
        let m = state.peek(name).unwrap().0;
        let hold = |execute: &mut dyn FnMut()| match (m.gliner.get(), m.relations.get()) {
            (Some(model), None) => model.with_encoder_run_for_test(execute),
            (None, Some(model)) => model.with_encoder_run_for_test(execute),
            _ => panic!("{name}: not one loaded package"),
        };
        std::thread::scope(|scope| {
            let (entered, inside) = channel();
            let (release, released) = channel::<()>();
            scope.spawn(move || {
                hold(&mut || {
                    entered.send(()).unwrap();
                    let _ = released.recv_timeout(Duration::from_secs(120));
                })
            });
            inside.recv_timeout(Duration::from_secs(120)).expect("one session held");
            let (done, finished) = channel();
            let m = &m;
            scope.spawn(move || done.send(run(m)).unwrap());
            let early = finished.recv_timeout(Duration::from_millis(500));
            assert!(early.is_err(), "{name}: the pass finished beside a held session: {early:?}");
            release.send(()).unwrap();
            let pass = finished.recv_timeout(Duration::from_secs(120)).expect("the pass finishes once released");
            pass.unwrap_or_else(|e| panic!("{name}: {e:?}"));
        });
    }
}

/// One encoder run on the registration's model, asked for and given back
/// as a call's is.
fn encoder_run(m: &Served) {
    match (m.gliner.get(), m.relations.get()) {
        (Some(model), None) => model.with_encoder_run_for_test(|| {}),
        (None, Some(model)) => model.with_encoder_run_for_test(|| {}),
        _ => panic!("{}: not one loaded package", m.name),
    }
}

/// A package loaded again under its name counts on from where the load
/// it replaces stood: the scrape's per-model counts are not reset by the
/// swap, a run on the new load adds to them, and so does a run still
/// made on the replaced load. The new load has lanes of its own.
#[test]
fn a_replaced_package_counts_on_in_the_series_of_the_one_it_replaces() {
    for (name, bundle, _, _) in kinds() {
        let file = File::new(&format!("package-series-{name}"));
        let bundle = bundle.to_str().unwrap();
        file.write(&[(name, bundle, 1, "")]);
        let state = file.start(&[]);
        let counts = || {
            let rendered = state.metrics.render(&state, crate::metrics::Format::Text);
            let sample = |series: String| {
                let line = rendered.lines().find_map(|line| line.strip_prefix(&series)?.strip_prefix(' '));
                line.unwrap_or_else(|| panic!("{name}: no {series} in {rendered}")).parse::<f64>().unwrap()
            };
            let lane = |family: &str, more: &str| {
                format!("turbo_kserve_model_{family}{{model=\"{name}\",priority=\"interactive\"{more}}}")
            };
            (
                sample(lane("session_requests_total", ",outcome=\"granted\"")),
                sample(format!("turbo_kserve_model_session_hold_seconds_count{{model=\"{name}\"}}")),
                sample(lane("queue_depth", "")),
            )
        };
        let before = state.peek(name).unwrap().0;
        encoder_run(&before);
        assert_eq!(counts(), (1.0, 1.0, 0.0), "{name}: one run before the swap");

        file.write(&[(name, bundle, 2, "")]);
        let r = state.reloader.as_ref().unwrap().reload(&state).unwrap();
        assert_eq!(r.replaced, [name]);
        let after = state.peek(name).unwrap().0;
        let (old, new) = (before.series().unwrap(), after.series().unwrap());
        assert!(old.shares_series_with(&new), "{name}: one series");
        new.encoder_ran(false);
        state.ask(&before);
        assert_eq!(new.last_pass(), Some(false), "{name}: only the old load was probed");
        let lanes = |m: &Served| Arc::clone(m.package_lanes.get().expect("a package's lanes"));
        assert!(!Arc::ptr_eq(&lanes(&before), &lanes(&after)), "{name}: the new sessions have their own lanes");
        assert_eq!(counts(), (1.0, 1.0, 0.0), "{name}: the swap reset nothing");

        encoder_run(&after);
        assert_eq!(counts(), (2.0, 2.0, 0.0), "{name}: a run on the new load counts on");
        encoder_run(&before);
        assert_eq!(counts(), (3.0, 3.0, 0.0), "{name}: a run still on the replaced load counts there too");
    }
}
