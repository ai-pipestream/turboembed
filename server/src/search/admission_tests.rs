//! A reader that arrives while a publication polls for the registry's
//! writers waits behind it instead of overtaking it.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::deadline::Deadline;
use crate::search::registry::{HybridIndex, SearchRegistry};
use crate::search::retry::{ReindexCall, publish_or_retry};
use crate::search::retry_tests::spec;
use crate::state::State;

fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
    let until = Instant::now() + Duration::from_secs(5);
    while !done() {
        assert!(Instant::now() < until, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Holds the index map's read guard as an in-flight reader, starts
/// `publish` (which publishes `new`), and resolves `new` from a reader that
/// arrives while the publication polls. That reader must wait for the
/// publication, so it resolves `new` once the in-flight reader leaves.
fn late_reader_waits_for(publish: impl FnOnce(&SearchRegistry) + Send + 'static) {
    let registry = Arc::new(SearchRegistry::new());
    let in_flight = registry.indexes.read().unwrap();
    let publisher = {
        let registry = Arc::clone(&registry);
        std::thread::spawn(move || publish(&registry))
    };
    wait_for("the publication to poll", || !registry.admission.open());
    let late = {
        let registry = Arc::clone(&registry);
        std::thread::spawn(move || registry.resolve_index("new").map(|(name, _)| name))
    };
    // The late reader cannot finish while the in-flight reader stays; one
    // that overtook the publication finishes at once with NOT_FOUND.
    let overtaken = Instant::now() + Duration::from_millis(200);
    while !late.is_finished() && Instant::now() < overtaken {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(!late.is_finished(), "a reader that arrived while the publication polled overtook it");
    drop(in_flight);
    publisher.join().unwrap();
    assert_eq!(late.join().unwrap().unwrap(), "new");
}

#[test]
fn a_reader_that_arrives_while_create_index_polls_waits_for_it() {
    late_reader_waits_for(|registry| {
        let state = State::new(vec![], vec![]);
        let index = HybridIndex::empty(&state, spec("new", 64)).unwrap();
        registry.publish_new(index, &Deadline::none()).unwrap();
    });
}

#[test]
fn a_reader_that_arrives_while_a_reindex_publication_polls_waits_for_it() {
    late_reader_waits_for(|registry| {
        let state = State::new(vec![], vec![]);
        let spec = spec("new", 64);
        let built = HybridIndex::empty(&state, spec.clone()).unwrap();
        let deadline = Deadline::none();
        let call = ReindexCall { source_index: "source", spec: &spec, swap_alias: "", deadline: &deadline };
        publish_or_retry(registry, built, call).unwrap();
    });
}
