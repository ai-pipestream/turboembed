//! The server's own pass and its session: straight from the call that has
//! it, ahead of the calls that wait, and back to them after.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use super::*;
use crate::metrics::{Metrics, ModelMetrics};
use crate::priority::{Priority, held::Tally};

/// How long a test waits for something that must happen.
const PATIENCE: Duration = Duration::from_secs(120);

/// Ends what still waits for a session of the pool, so that a test that
/// failed is over.
struct Over<'a>(&'a SessionPool, &'a AtomicBool);

impl Drop for Over<'_> {
    fn drop(&mut self) {
        self.1.store(true, Ordering::Relaxed);
        self.0.inner.lock().unwrap_or_else(|e| e.into_inner()).own = None;
    }
}

/// With both sessions held and an interactive ask waiting, an own pass
/// that asks for one of them does not get the other when that is given
/// back; it gets its own at once when that is, though another ask waits
/// for it; and that ask gets it after the pass.
#[test]
fn an_own_pass_gets_its_session_ahead_of_the_waiting_calls() {
    let pool = SessionPool::new(2);
    let (series, metrics, over) = (ModelMetrics::default(), Metrics::new(), AtomicBool::new(false));
    let ask = || {
        let tally = Tally { series: &series, metrics: &metrics };
        pool.acquire_blocking(tally, Priority::Interactive, Some(&over)).unwrap().0
    };
    let held = [ask(), ask()];
    assert_ne!(held[0], held[1]);
    let (told, events) = mpsc::channel();
    let next = |patience| events.recv_timeout(patience);
    std::thread::scope(|scope| {
        let (go, wait) = mpsc::channel::<()>();
        let (own_told, pool) = (told.clone(), &pool);
        let _over = Over(pool, &over);
        scope.spawn(move || {
            let own = pool.own(held[0]);
            own_told.send(("own", own.index)).unwrap();
            wait.recv().unwrap();
        });
        let until = Instant::now() + PATIENCE;
        while pool.inner.lock().unwrap().own.is_none() {
            assert!(Instant::now() < until, "the own pass never asked");
            std::thread::sleep(Duration::from_millis(1));
        }
        for (depth, name) in [(1, "first call"), (2, "second call")] {
            let (call_told, ask) = (told.clone(), &ask);
            scope.spawn(move || call_told.send((name, ask())).unwrap());
            while pool.queue_depths().0 != depth {
                assert!(Instant::now() < until, "{name} never waited");
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        pool.release(held[1]);
        assert_eq!(next(PATIENCE), Ok(("first call", held[1])), "the other session is the calls'");
        pool.release(held[0]);
        assert_eq!(next(PATIENCE), Ok(("own", held[0])));
        assert!(next(Duration::from_millis(100)).is_err(), "the second call waits for the pass");
        go.send(()).unwrap();
        assert_eq!(next(PATIENCE), Ok(("second call", held[0])));
    });
    assert_eq!(pool.idle_len(), 0, "both sessions are the calls'");
}

/// An idle session is taken at once, and no other.
#[test]
fn an_own_pass_takes_the_idle_session_it_asks_for() {
    let pool = SessionPool::new(3);
    let own = pool.own(1);
    assert_eq!((own.index, pool.idle_len()), (1, 2));
    assert!(!pool.inner.lock().unwrap().idle.contains(&1));
    drop(own);
    assert_eq!(pool.idle_len(), 3);
}
