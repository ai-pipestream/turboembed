//! A reader that arrives while a publication waits for the registry's
//! writers waits behind it instead of overtaking it, whether the publication
//! waits for a reader or for a writer.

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

/// Holds the index map as an in-flight reader, or as an in-flight writer
/// when `writer` is set, with a pass as the registry's own callers do.
/// Starts `publish` (which publishes `new`) and resolves `new` from a reader
/// that arrives while the publication waits. That reader must wait for the
/// publication, so it resolves `new` once the in-flight caller leaves.
fn late_reader_waits_for(writer: bool, publish: impl FnOnce(&SearchRegistry) + Send + 'static) {
    let registry = Arc::new(SearchRegistry::new());
    let pass = registry.admission.enter();
    let read = (!writer).then(|| registry.indexes.read().unwrap());
    let write = writer.then(|| registry.indexes.write().unwrap());
    let publisher = {
        let registry = Arc::clone(&registry);
        std::thread::spawn(move || publish(&registry))
    };
    wait_for("the publication to take its turn", || registry.admission.try_enter().is_none());
    let late = {
        let registry = Arc::clone(&registry);
        std::thread::spawn(move || registry.resolve_index("new").map(|(name, _)| name))
    };
    // The late reader cannot finish while the in-flight caller stays; one
    // that overtook the publication finishes at once with NOT_FOUND.
    let overtaken = Instant::now() + Duration::from_millis(200);
    while !late.is_finished() && Instant::now() < overtaken {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(!late.is_finished(), "a reader that arrived while the publication waited overtook it");
    drop((read, write, pass));
    publisher.join().unwrap();
    // A held-back reader sleeps with no timeout, so a missing wake-up would
    // hang `join` instead of failing the test.
    wait_for("the held-back reader to be let in", || late.is_finished());
    assert_eq!(late.join().unwrap().unwrap(), "new");
}

pub(super) fn create_new(registry: &SearchRegistry) {
    let state = State::new(vec![], vec![]);
    let index = HybridIndex::empty(&state, spec("new", 64)).unwrap();
    registry.publish_new(index, &Deadline::none()).unwrap();
}

#[test]
fn a_reader_that_arrives_while_create_index_waits_for_a_reader_waits_for_it() {
    late_reader_waits_for(false, create_new);
}

#[test]
fn a_reader_that_arrives_while_create_index_waits_for_a_writer_waits_for_it() {
    late_reader_waits_for(true, create_new);
}

#[test]
fn a_reader_that_arrives_while_a_reindex_publication_waits_waits_for_it() {
    late_reader_waits_for(false, |registry| {
        let state = State::new(vec![], vec![]);
        let spec = spec("new", 64);
        let built = HybridIndex::empty(&state, spec.clone()).unwrap();
        let deadline = Deadline::none();
        let call = ReindexCall { source_index: "source", spec: &spec, swap_alias: "", deadline: &deadline };
        publish_or_retry(registry, built, call).unwrap();
    });
}

/// A publication that gives up while another one has the turn leaves that
/// turn in place: readers that arrive after it are still held back.
#[test]
fn a_publication_that_times_out_waiting_for_the_turn_leaves_the_turn_to_its_holder() {
    let registry = Arc::new(SearchRegistry::new());
    let pass = registry.admission.enter();
    let read = registry.indexes.read().unwrap();
    let holder = {
        let registry = Arc::clone(&registry);
        std::thread::spawn(move || create_new(&registry))
    };
    wait_for("the first publication to take its turn", || registry.admission.try_enter().is_none());
    let state = State::new(vec![], vec![]);
    let index = HybridIndex::empty(&state, spec("other", 64)).unwrap();
    let late = registry.publish_new(index, &Deadline::with_timeout(Duration::from_millis(20)));
    assert!(late.is_err(), "a publication published while another one had the turn");
    assert!(registry.admission.try_enter().is_none(), "the turn ended while its publication still waited");
    drop((read, pass));
    holder.join().unwrap();
    assert_eq!(registry.resolve_index("new").unwrap().0, "new");
}
