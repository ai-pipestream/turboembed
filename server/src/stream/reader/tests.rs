//! What the reader hands the engine at each end of the input.

use tonic::Code;

use super::*;
use crate::stream::METHOD_PATH;
use crate::stream::testing::{QUEUED, REFUSED, input, read};

/// What the reader left for the engine, and the count of cancelled
/// streams, for a stream of two documents whose body ends in `end`.
/// The two documents come first, however the input ends.
async fn handed_over(end: Option<Status>) -> (Envelope, u64) {
    let (shared, mut queued) = read(end).await;
    let mut envelopes = Vec::new();
    while let Some(envelope) = queued.recv().await {
        envelopes.push(envelope);
    }
    assert_eq!(envelopes.len(), 3);
    let last = envelopes.pop().unwrap();
    assert!(matches!(&envelopes[0], Envelope::Doc(d) if d.id == "a"));
    assert!(matches!(&envelopes[1], Envelope::Failed { id, room: Some(_), .. } if id == "b"));
    (last, shared.stats().cancelled)
}

#[test]
fn the_marked_path_is_a_method_of_the_analysis_service() {
    let service = crate::proto::result::analysis_service_server::SERVICE_NAME;
    assert_eq!(METHOD_PATH, format!("/{service}/AnalyzeStream"));
}

#[tokio::test]
async fn a_cancel_aborts_the_stream_with_what_is_queued() {
    let (last, cancelled) = handed_over(Some(Status::cancelled("reset"))).await;
    assert!(matches!(&last, Envelope::Abort(status) if status.code() == Code::Cancelled));
    assert_eq!(cancelled, 1);
}

#[tokio::test]
async fn a_half_close_ends_the_input_and_what_is_queued_still_answers() {
    let (last, cancelled) = handed_over(None).await;
    assert!(matches!(&last, Envelope::End));
    assert_eq!(cancelled, 0);
}

#[tokio::test]
async fn any_other_failed_input_aborts_with_its_own_status_and_is_no_cancel() {
    let (last, cancelled) = handed_over(Some(Status::unavailable("gone"))).await;
    assert!(matches!(&last, Envelope::Abort(status) if status.code() == Code::Unavailable));
    assert_eq!(cancelled, 0);
}

/// The client keeps its request open and sends nothing. The reader is
/// waiting for the next message when the stream dies: it ends then, and
/// hands the engine nothing more.
#[tokio::test(start_paused = true)]
async fn a_reader_waiting_on_an_open_request_ends_when_the_stream_dies() {
    let read = crate::stream::testing::read_open(|dead| async move {
        tokio::task::yield_now().await;
        dead.set();
    });
    let mut queued = tokio::time::timeout(std::time::Duration::from_secs(60), read).await.expect("the reader ends");
    assert!(queued.recv().await.is_none());
}

/// The client's cancel and the stream's death come together while the
/// reader waits. The cancel is there to be read, so it is read: it
/// counts, and the engine is handed it. Each round is a new stream, so
/// a cancel lost on one order of the two shows within the rounds.
#[tokio::test]
async fn a_cancel_that_comes_with_the_streams_death_is_still_read() {
    for round in 0..100 {
        let (shared, mut queued) = crate::stream::testing::read_dying(Status::cancelled("reset")).await;
        let last = queued.recv().await;
        assert!(matches!(&last, Some(Envelope::Abort(status)) if status.code() == Code::Cancelled), "round {round}");
        assert_eq!(shared.stats().cancelled, 1, "round {round}");
        assert!(queued.recv().await.is_none(), "round {round}");
    }
}

/// The engine is gone before the reader runs: the work channel's
/// receiver is dropped, so every handover fails. A valid document
/// counts once as cancelled before execution; a refusal does not
/// count. The room the failed handover held comes back with the
/// returned envelope's drop.
#[tokio::test]
async fn a_handover_the_engine_is_gone_for_counts_a_document_once_and_a_refusal_never() {
    use crate::state::State;
    use crate::stream::{MAX_QUEUED_BYTES_PER_STREAM, MAX_QUEUED_BYTES_SERVER, MAX_QUEUED_ITEMS_SERVER};

    for (document, count) in [(QUEUED, 1), (REFUSED, 0)] {
        let state = Arc::new(State::new(Vec::new(), Vec::new()));
        let shared = state.stream.clone();
        let stream_items = Arc::new(Semaphore::new(1));
        let stream_bytes = Arc::new(Semaphore::new(MAX_QUEUED_BYTES_PER_STREAM));
        let (sender, work) = mpsc::channel(8);
        drop(work);
        let reader =
            Reader { state, shared: shared.clone(), stream_items, stream_bytes, work: sender, dead: Dead::new() };
        let (inbound, mark) = input(&[document], None);
        reader.run(inbound, mark).await;
        assert_eq!(shared.metrics.cancelled_before_exec(), count, "{document:?}");
        let stats = shared.stats();
        assert_eq!((stats.dispatched, stats.queued_items, stats.queued_bytes), (0, 0, 0));
        assert_eq!(
            (shared.queued_items.available_permits(), shared.queued_bytes.available_permits()),
            (MAX_QUEUED_ITEMS_SERVER, MAX_QUEUED_BYTES_SERVER)
        );
    }
}
