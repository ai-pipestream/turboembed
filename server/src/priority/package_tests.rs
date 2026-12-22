//! A package's lanes on their own, with threads in place of steps: an
//! ask past the sessions waits in its call's lane, a full queue refuses
//! the next ask at once, a wait ends when its call is cancelled, and a
//! session given back goes to the interactive lane first.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use turbo_analysis_embed::encoder::RunGate;

use super::PackageLanes;
use crate::api::{TURBO_E_BUSY, TURBO_E_INVALID_STATE};
use crate::metrics::Metrics;
use crate::priority::{MAX_QUEUE_DEPTH, Priority};
use crate::progressive::cache::CallScope;

/// How long a test waits for something that must happen.
const PATIENCE: Duration = Duration::from_secs(120);

fn lanes(sessions: usize) -> (Arc<PackageLanes>, Arc<Metrics>) {
    let metrics = Metrics::new();
    (PackageLanes::new(sessions, Arc::default(), Arc::clone(&metrics)), metrics)
}

/// Returns once `lanes` has `depths` asks waiting, interactive then bulk.
fn wait_for_depths(lanes: &PackageLanes, depths: (usize, usize)) {
    let until = Instant::now() + PATIENCE;
    while lanes.queue_depths() != depths {
        assert!(Instant::now() < until, "{:?} waiting, for {depths:?}", lanes.queue_depths());
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// With the one session held, each ask of the calls that follow waits in
/// its lane until the queue is full; the ask after that is refused at
/// once with `TURBO_E_BUSY`; and cancelling the waiting calls ends every
/// wait, takes no session, and counts each as ended before a session.
#[test]
fn a_full_queue_refuses_the_next_ask_and_a_cancelled_call_stops_waiting() {
    let (lanes, metrics) = lanes(1);
    let held = lanes.admit().map_err(|e| e.message).expect("the idle session");
    let cancel = Arc::new(AtomicBool::new(false));
    let (done, ended) = mpsc::channel();
    std::thread::scope(|scope| {
        for _ in 0..MAX_QUEUE_DEPTH {
            let (lanes, cancel, done) = (&lanes, Arc::clone(&cancel), done.clone());
            scope.spawn(move || {
                let _call = CallScope::new(Priority::Bulk, cancel).enter();
                done.send(lanes.admit().map(drop).map_err(|e| e.code)).unwrap();
            });
        }
        wait_for_depths(&lanes, (0, MAX_QUEUE_DEPTH));

        let asked = Instant::now();
        let refused = lanes.admit().map(drop).expect_err("the queue is full");
        assert_eq!(refused.code, TURBO_E_BUSY, "{}", refused.message);
        assert!(asked.elapsed() < Duration::from_secs(5), "a full queue refuses at once, not after a wait");
        assert!(ended.try_recv().is_err(), "the queued asks still wait");
        assert_eq!(lanes.queue_depths(), (0, MAX_QUEUE_DEPTH), "a refused ask leaves the queue as it was");

        cancel.store(true, Ordering::Relaxed);
        for _ in 0..MAX_QUEUE_DEPTH {
            assert_eq!(ended.recv_timeout(PATIENCE), Ok(Err(TURBO_E_INVALID_STATE)), "a cancelled wait ends");
        }
    });
    assert_eq!(lanes.queue_depths(), (0, 0));
    assert_eq!(metrics.cancelled_before_exec(), MAX_QUEUE_DEPTH as u64);

    // A call that is cancelled before it asks takes nothing either.
    let call = CallScope::new(Priority::Interactive, Arc::clone(&cancel)).enter();
    assert_eq!(lanes.admit().map(drop).map_err(|e| e.code), Err(TURBO_E_INVALID_STATE));
    drop(call);
    drop(held);
    // The session no cancelled wait took is there for the next ask.
    assert!(lanes.admit().is_ok());
}

/// A waiting ask goes on once a session is given back, and an
/// interactive ask is served before a bulk one that asked earlier.
#[test]
fn a_session_given_back_serves_the_waiting_asks_interactive_first() {
    let (lanes, _) = lanes(1);
    let held = lanes.admit().map_err(|e| e.message).expect("the idle session");
    let (served, order) = mpsc::channel();
    std::thread::scope(|scope| {
        let ask = |priority: Priority, name: &'static str| {
            let (lanes, served) = (&lanes, served.clone());
            scope.spawn(move || {
                let _call = CallScope::new(priority, Arc::default()).enter();
                let leave = lanes.admit().map_err(|e| e.message).expect("a session once one is given back");
                // Sent while the one session is held: the order of the
                // sends is the order of the grants.
                served.send(name).unwrap();
                drop(leave);
            });
        };
        ask(Priority::Bulk, "bulk");
        wait_for_depths(&lanes, (0, 1));
        ask(Priority::Interactive, "interactive");
        wait_for_depths(&lanes, (1, 1));
        assert!(order.recv_timeout(Duration::from_millis(200)).is_err(), "nothing is served while the session is held");
        drop(held);
        let first = order.recv_timeout(PATIENCE).unwrap();
        assert_eq!([first, order.recv_timeout(PATIENCE).unwrap()], ["interactive", "bulk"]);
    });
    assert_eq!(lanes.queue_depths(), (0, 0));
}
