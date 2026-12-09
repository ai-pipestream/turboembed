//! What the engine does with the queue a reader left it, at each end
//! of the input and with the client gone.

use std::future::{Future, poll_fn};
use std::task::Poll;

use tonic::{Code, Status};

use super::*;
use crate::proto::result::AnalyzeOutput;
use crate::proto::result::analyze_stream_response::Outcome as Answer;
use crate::stream::testing::{QUEUED, REFUSED, read_of};
use crate::stream::{MAX_BATCH_LINGER, MAX_INFLIGHT_ITEMS_PER_STREAM};

type Answered = mpsc::Receiver<std::result::Result<AnalyzeStreamResponse, Status>>;

/// The header of the streams here. The linger is one no test outlasts:
/// what the engine dispatches it dispatches for the end of the input,
/// never for a linger that ran out on a slow machine.
fn config(deadline: Deadline) -> Config {
    Config { order: AnalyzeOrder::Input, window: MAX_INFLIGHT_ITEMS_PER_STREAM, linger: MAX_BATCH_LINGER, deadline }
}

/// [`run_of`] two documents, one queued and then one refused.
async fn run(
    end: Option<Status>,
    client: impl FnOnce(Answered) -> Option<Answered>,
) -> (Arc<Shared>, Option<Answered>) {
    run_of(&[QUEUED, REFUSED], end, client).await
}

/// The engine run to its end over the queue the reader left for a
/// stream of `documents` whose body ends in `end`. `client` is given
/// the answers' receiving end before the engine starts, to keep or to
/// drop. Returns the server's counts, and what the client kept.
async fn run_of(
    documents: &[(&str, AnalyzeOutput)],
    end: Option<Status>,
    client: impl FnOnce(Answered) -> Option<Answered>,
) -> (Arc<Shared>, Option<Answered>) {
    let (shared, work) = read_of(documents, end).await;
    let (answers, answered) = mpsc::channel(8);
    let answered = client(answered);
    let dead = Dead::new();
    Engine::new(shared.clone(), config(Deadline::none())).run(work, answers, dead.clone()).await;
    assert!(dead.is_set());
    (shared, answered)
}

/// The client gone before the engine starts.
fn gone(answered: Answered) -> Option<Answered> {
    drop(answered);
    None
}

#[tokio::test]
async fn a_cancelled_input_ends_the_stream_cancelled_and_nothing_is_dispatched() {
    let (shared, answered) = run(Some(Status::cancelled("reset")), Some).await;
    let mut answered = answered.unwrap();
    assert_eq!(answered.recv().await.unwrap().unwrap_err().code(), Code::Cancelled);
    assert!(answered.recv().await.is_none());
    assert_eq!(shared.stats().dispatched, 0);
}

#[tokio::test]
async fn a_half_closed_input_is_dispatched_once_and_both_documents_answer() {
    let (shared, answered) = run(None, Some).await;
    let mut answered = answered.unwrap();
    let a = answered.recv().await.unwrap().unwrap();
    assert_eq!(a.id, "a");
    assert!(!matches!(a.outcome, None | Some(Answer::Failure(_))), "{a:?}");
    let b = answered.recv().await.unwrap().unwrap();
    assert_eq!(b.id, "b");
    assert!(matches!(b.outcome, Some(Answer::Failure(_))), "{b:?}");
    assert!(answered.recv().await.is_none());
    let stats = shared.stats();
    assert_eq!((stats.dispatched, stats.cancelled), (1, 0));
}

/// A client that half-closed and then went away: the end of the input
/// and the closed answers are ready together, and the engine may take
/// either first. Whichever it takes, nothing is dispatched. Each round
/// is a new stream, so a dispatch that happens on one branch order
/// alone shows within the rounds.
#[tokio::test]
async fn nothing_is_dispatched_once_the_answers_are_closed() {
    for round in 0..300 {
        let (shared, _) = run(None, gone).await;
        assert_eq!(shared.stats().dispatched, 0, "round {round}");
    }
}

/// A deadline that runs out while the reader waits for the client. The
/// reader ends with the stream and closes the queue, so the deadline
/// and the queue's end are ready together and the engine may take
/// either first. Whichever it takes, the stream ends by its deadline
/// and never with a clean end. Each round is a new stream, so an end
/// that one branch order alone gives shows within the rounds.
#[tokio::test(start_paused = true)]
async fn a_deadline_that_closes_the_queue_ends_the_stream_by_its_deadline() {
    for round in 0..300 {
        let (open, work) = mpsc::channel::<Envelope>(8);
        let (answers, mut answered) = mpsc::channel(8);
        let dead = Dead::new();
        let deadline = Deadline::with_timeout(Duration::from_secs(1));
        let shared = Shared::with_metrics(crate::metrics::Metrics::new());
        let mut engine = std::pin::pin!(Engine::new(shared, config(deadline)).run(work, answers, dead.clone()));
        // The engine waits on an empty queue. It is not polled again
        // until the deadline has marked the stream dead and the reader,
        // ending with the stream, has let go of the queue.
        assert!(poll_fn(|cx| Poll::Ready(engine.as_mut().poll(cx).is_pending())).await, "round {round}");
        dead.wait().await;
        drop(open);
        engine.await;
        let end = answered.recv().await.unwrap_or_else(|| panic!("round {round}: a clean end"));
        assert_eq!(end.unwrap_err().code(), Code::DeadlineExceeded, "round {round}");
        assert!(answered.recv().await.is_none(), "round {round}");
    }
}

/// A stream that ends with a document no session was given counts once
/// as cancelled before execution, whatever ended it: the client's
/// cancel, any other failed input, or the client gone, where the
/// document may still be on its way from the reader when the engine
/// stops (#2722).
#[tokio::test]
async fn a_stream_that_ends_with_a_document_queued_counts_once_as_cancelled_before_execution() {
    for end in [Status::cancelled("reset"), Status::unavailable("gone")] {
        let (shared, _) = run(Some(end.clone()), Some).await;
        assert_eq!(shared.metrics.cancelled_before_exec(), 1, "{end:?}");
    }
    for round in 0..300 {
        let (shared, _) = run(None, gone).await;
        assert_eq!(shared.metrics.cancelled_before_exec(), 1, "round {round}");
    }
}

/// A stream that dropped no document does not count: one whose every
/// document ran or was refused, however it then ended.
#[tokio::test]
async fn a_stream_that_drops_no_document_is_not_counted() {
    let (shared, _) = run(None, Some).await;
    assert_eq!(shared.metrics.cancelled_before_exec(), 0, "a half-close with every document answered");
    for end in [Some(Status::cancelled("reset")), Some(Status::unavailable("gone")), None] {
        let (shared, _) = run_of(&[REFUSED], end.clone(), Some).await;
        assert_eq!(shared.metrics.cancelled_before_exec(), 0, "one refused document, then {end:?}");
        // With the client gone the engine may stop before it takes
        // the refusal from the reader, or after: neither counts.
        for round in 0..100 {
            let (shared, _) = run_of(&[REFUSED], end.clone(), gone).await;
            assert_eq!(shared.metrics.cancelled_before_exec(), 0, "{end:?}, the client gone, round {round}");
        }
    }
}

/// A reader that is lost with a document queued counts the stream
/// once: the input closes with no end of its own, which is the
/// server's failure and neither a cancel nor a deadline.
#[tokio::test]
async fn a_reader_lost_with_a_document_queued_counts_the_stream_once() {
    let (shared, mut left) = read_of(&[QUEUED], None).await;
    let (lost, work) = mpsc::channel(8);
    assert!(lost.send(left.recv().await.expect("the queued document")).await.is_ok());
    drop(lost);
    let (answers, mut answered) = mpsc::channel(8);
    Engine::new(shared.clone(), config(Deadline::none())).run(work, answers, Dead::new()).await;
    assert_eq!(answered.recv().await.unwrap().unwrap_err().code(), Code::Internal);
    assert_eq!(shared.metrics.cancelled_before_exec(), 1);
    assert_eq!(shared.stats().dispatched, 0);
}

/// A deadline that runs out on a queued document counts the stream
/// once. The input stays open and the linger is far, so the document
/// is still queued when the deadline, on a paused clock, comes.
#[tokio::test(start_paused = true)]
async fn a_deadline_that_runs_out_on_a_queued_document_counts_the_stream_once() {
    let (shared, mut left) = read_of(&[QUEUED], None).await;
    let (open, work) = mpsc::channel(8);
    assert!(open.send(left.recv().await.expect("the queued document")).await.is_ok());
    let (answers, mut answered) = mpsc::channel(8);
    let deadline = Deadline::with_timeout(Duration::from_secs(1));
    Engine::new(shared.clone(), config(deadline)).run(work, answers, Dead::new()).await;
    assert_eq!(answered.recv().await.unwrap().unwrap_err().code(), Code::DeadlineExceeded);
    assert_eq!(shared.metrics.cancelled_before_exec(), 1);
    assert_eq!(shared.stats().dispatched, 0);
    drop(open);
}

/// A document the reader is handing over as the stream ends still
/// counts. The reader takes its place in the queue before it puts the
/// document there, and a queue closed between the two looks empty, so
/// the engine reads the closed queue until every place taken before
/// the close is used. Here the client is gone and two places are held
/// through the engine's end: a refusal goes into the first and the
/// stream's only queued document into the second, so the document is
/// counted only by an engine that reads past the refusal to the end.
#[tokio::test]
async fn a_document_handed_over_as_the_stream_ends_counts_the_stream_once() {
    let (shared, mut left) = read_of(&[REFUSED, QUEUED], None).await;
    let refused = left.recv().await.expect("the refusal");
    let document = left.recv().await.expect("the queued document");
    assert!(matches!((&refused, &document), (Envelope::Failed { .. }, Envelope::Doc(_))));
    let (reader, work) = mpsc::channel(8);
    let first = reader.clone().reserve_owned().await.expect("a place in the queue");
    let second = reader.reserve_owned().await.expect("a second place");
    let (answers, answered) = mpsc::channel(8);
    drop(answered);
    let dead = Dead::new();
    let hand_over = async {
        while !dead.is_set() {
            tokio::task::yield_now().await;
        }
        drop(first.send(refused));
        drop(second.send(document));
    };
    tokio::join!(Engine::new(shared.clone(), config(Deadline::none())).run(work, answers, dead.clone()), hand_over);
    assert_eq!(shared.metrics.cancelled_before_exec(), 1);
    let stats = shared.stats();
    assert_eq!((stats.dispatched, stats.queued_items, stats.queued_bytes), (0, 0, 0));
}

enum HalfClose {
    Healthy,
    ExpiresDuringDrain,
    AfterExpiry,
}

/// Poll the production scheduler up to its wait for input, then control when it next sees End.
async fn assert_half_close_status(timing: HalfClose) {
    let (open, work) = mpsc::channel(1);
    let (answers, mut answered) = mpsc::channel(1);
    let dead = Dead::new();
    let deadline = Deadline::with_timeout(Duration::from_secs(1));
    let shared = Shared::with_metrics(crate::metrics::Metrics::new());
    let mut engine = std::pin::pin!(Engine::new(shared.clone(), config(deadline)).run(work, answers, dead.clone()));
    assert!(poll_fn(|cx| Poll::Ready(engine.as_mut().poll(cx).is_pending())).await);

    match timing {
        HalfClose::AfterExpiry => {
            dead.wait().await;
            open.send(Envelope::End).await.unwrap();
        }
        HalfClose::Healthy | HalfClose::ExpiresDuringDrain => {
            // Only End is ready. The scheduler consumes it and yields before finishing the drain.
            open.send(Envelope::End).await.unwrap();
            assert!(poll_fn(|cx| Poll::Ready(engine.as_mut().poll(cx).is_pending())).await);
            assert_eq!(open.capacity(), 1);
            if matches!(timing, HalfClose::ExpiresDuringDrain) {
                dead.wait().await;
            }
        }
    }
    engine.await;
    if !matches!(timing, HalfClose::Healthy) {
        let status = answered.recv().await.expect("an expired stream ended cleanly").unwrap_err();
        assert_eq!(status.code(), Code::DeadlineExceeded);
    }
    assert!(answered.recv().await.is_none());
    assert_eq!(shared.metrics.cancelled_before_exec(), 0);
}

#[tokio::test(start_paused = true)]
async fn a_half_close_that_is_draining_ends_by_its_deadline_only_if_it_expires() {
    assert_half_close_status(HalfClose::Healthy).await;
    assert_half_close_status(HalfClose::ExpiresDuringDrain).await;
}

#[tokio::test(start_paused = true)]
async fn a_half_close_after_expiry_ends_by_its_deadline() {
    // End and the timer are both ready on the next poll. Exercise either select order.
    for _ in 0..64 {
        assert_half_close_status(HalfClose::AfterExpiry).await;
    }
}

/// A grpc-timeout that expires while an open stream's reader waits for
/// the client: the reader and the engine run live beside each other on a
/// multi-threaded runtime, so the deadline's wake of the reader races the
/// engine's own timer branch. Every round ends DEADLINE_EXCEEDED, never
/// a clean end, whichever side the race takes. Each round is a new
/// stream, so a clean end that one order alone gives shows within the
/// rounds (#2859).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_open_streams_deadline_ends_it_deadline_exceeded_with_the_reader_live() {
    use tokio::sync::Semaphore;

    use crate::state::State;
    use crate::stream::reader::Reader;
    use crate::stream::testing::open_input;
    use crate::stream::{MAX_QUEUED_BYTES_PER_STREAM, MAX_QUEUED_ITEMS_PER_STREAM};

    for round in 0..100 {
        let state = Arc::new(State::new(Vec::new(), Vec::new()));
        let shared = state.stream.clone();
        let stream_items = Arc::new(Semaphore::new(MAX_QUEUED_ITEMS_PER_STREAM));
        let stream_bytes = Arc::new(Semaphore::new(MAX_QUEUED_BYTES_PER_STREAM));
        let (work, queued) = mpsc::channel(MAX_QUEUED_ITEMS_PER_STREAM);
        let (answers, mut answered) = mpsc::channel(8);
        let dead = Dead::new();
        let reader = Reader { state, shared: shared.clone(), stream_items, stream_bytes, work, dead: dead.clone() };
        let (inbound, mark) = open_input();
        let engine = tokio::spawn(
            Engine::new(shared.clone(), config(Deadline::with_timeout(Duration::from_millis(2))))
                .run(queued, answers, dead),
        );
        let reading = tokio::spawn(reader.run(inbound, mark));
        let end = answered.recv().await.unwrap_or_else(|| panic!("round {round}: a clean end"));
        assert_eq!(end.unwrap_err().code(), Code::DeadlineExceeded, "round {round}");
        assert!(answered.recv().await.is_none(), "round {round}");
        engine.await.expect("the engine");
        reading.await.expect("the reader");
        let stats = shared.stats();
        assert_eq!((stats.dispatched, stats.cancelled), (0, 0), "round {round}");
        assert_eq!(shared.metrics.cancelled_before_exec(), 0, "round {round}");
    }
}

/// A document the engine dropped and one the reader could not hand over
/// count once between them. The queue holds one place: the reader fills
/// it and its next handover waits; the engine takes what the queue held,
/// and the client gone, ends the stream and counts it; the reader's
/// waiting handover then fails on the closed queue and finds the count
/// already taken. The once-gate settles the two counts however the
/// engine's own select ordered them.
#[tokio::test]
async fn an_engine_dropped_document_and_a_failed_handover_count_once_between_them() {
    use tokio::sync::Semaphore;

    use crate::state::State;
    use crate::stream::reader::Reader;
    use crate::stream::testing::input;
    use crate::stream::{MAX_QUEUED_BYTES_PER_STREAM, MAX_QUEUED_ITEMS_PER_STREAM};

    let state = Arc::new(State::new(Vec::new(), Vec::new()));
    let shared = state.stream.clone();
    let stream_items = Arc::new(Semaphore::new(MAX_QUEUED_ITEMS_PER_STREAM));
    let stream_bytes = Arc::new(Semaphore::new(MAX_QUEUED_BYTES_PER_STREAM));
    let (sender, work) = mpsc::channel(1);
    let (answers, answered) = mpsc::channel(8);
    drop(answered);
    let dead = Dead::new();
    let reader = Reader { state, shared: shared.clone(), stream_items, stream_bytes, work: sender, dead: dead.clone() };
    let (inbound, mark) = input(&[QUEUED, QUEUED], None);
    // Window zero keeps what the engine takes queued, so the engine
    // drops it instead of running it.
    let stalled =
        Config { order: AnalyzeOrder::Input, window: 0, linger: MAX_BATCH_LINGER, deadline: Deadline::none() };
    let engine = Engine::new(shared.clone(), stalled).run(work, answers, dead.clone());
    // The biased join runs the reader first: its first handover fills
    // the one-place queue, and its second waits on it.
    tokio::join! { biased; reader.run(inbound, mark), engine };
    assert!(dead.is_set());
    assert_eq!(shared.metrics.cancelled_before_exec(), 1);
    let stats = shared.stats();
    assert_eq!((stats.dispatched, stats.queued_items, stats.queued_bytes), (0, 0, 0));
}

#[tokio::test]
async fn cancellation_while_waiting_for_admission_counts_valid_work_once() {
    use std::future::{Future, poll_fn};
    use std::task::Poll;
    use tokio::sync::Semaphore;

    use crate::state::State;
    use crate::stream::MAX_QUEUED_BYTES_PER_STREAM;
    use crate::stream::reader::Reader;
    use crate::stream::testing::input;

    for (message, queued, count) in [(QUEUED, false, 1), (QUEUED, true, 1), (REFUSED, false, 0)] {
        let state = Arc::new(State::new(Vec::new(), Vec::new()));
        let shared = state.stream.clone();
        let capacity = (shared.queued_items.available_permits(), shared.queued_bytes.available_permits());
        let stream_items = Arc::new(Semaphore::new(1));
        let stream_bytes = Arc::new(Semaphore::new(MAX_QUEUED_BYTES_PER_STREAM));
        let held = (!queued).then(|| stream_items.clone().try_acquire_owned().unwrap());
        let (sender, work) = mpsc::channel(8);
        let dead = Dead::new();
        let reader = Reader {
            state,
            shared: shared.clone(),
            stream_items: stream_items.clone(),
            stream_bytes: stream_bytes.clone(),
            work: sender,
            dead: dead.clone(),
        };
        let messages = [QUEUED, message];
        let (inbound, mark) = input(&messages[usize::from(!queued)..], None);
        let mut reading = std::pin::pin!(reader.run(inbound, mark));
        poll_fn(|cx| {
            assert!(reading.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        assert_eq!(work.len(), usize::from(queued));
        assert_eq!(shared.queued_items.available_permits(), capacity.0 - work.len() - 1);
        let (answers, answered) = mpsc::channel(8);
        drop(answered);
        tokio::join!(Engine::new(shared.clone(), config(Deadline::none())).run(work, answers, dead), reading);
        assert_eq!(shared.metrics.cancelled_before_exec(), count, "{message:?}, queued={queued}");
        let stats = shared.stats();
        assert_eq!((stats.dispatched, stats.queued_items, stats.queued_bytes), (0, 0, 0));
        assert_eq!((shared.queued_items.available_permits(), shared.queued_bytes.available_permits()), capacity);
        assert_eq!(stream_bytes.available_permits(), MAX_QUEUED_BYTES_PER_STREAM);
        drop(held);
        assert_eq!(stream_items.available_permits(), 1);
    }
}

#[tokio::test(start_paused = true)]
async fn expiry_between_batch_completion_and_retry_reports_deadline() {
    let (shared, mut work) = read_of(&[QUEUED, QUEUED], None).await;
    let deadline = Deadline::with_timeout(Duration::from_secs(1));
    let mut engine = Engine::new(shared.clone(), config(deadline.clone()));
    let dead = Dead::new();
    let (answers, mut answered) = mpsc::channel(2);
    let mut docs = Vec::new();
    let mut permits = Vec::new();
    for _ in 0..2 {
        let Some(Envelope::Doc(doc)) = work.recv().await else { panic!("expected queued document") };
        docs.push(doc);
        permits.push(engine.window_sem.clone().try_acquire_owned().unwrap());
    }
    let outcome = Outcome {
        model: String::new(),
        version: String::new(),
        dim: 0,
        quantization: 0,
        rows: Err(Whole { failure: Failure::new(crate::api::TURBO_E_INTERNAL, 0, "batch failed"), docs, permits }),
    };

    // Expire after the completion check, before deliver checks whether it can retry.
    assert!(!deadline.is_expired());
    deadline.bind_stream_dead(dead.clone());
    dead.wait().await;
    assert!(engine.deliver(outcome, &answers, &dead).await.is_err());
    drop(answers);

    assert_eq!(answered.recv().await.unwrap().unwrap_err().code(), Code::DeadlineExceeded);
    assert!(answered.recv().await.is_none());
    let stats = shared.stats();
    assert_eq!((stats.dispatched, stats.queued_items, stats.queued_bytes), (0, 0, 0));
    assert_eq!(engine.window_sem.available_permits(), MAX_INFLIGHT_ITEMS_PER_STREAM);
    assert_eq!(shared.metrics.cancelled_before_exec(), 0);
}

#[tokio::test]
async fn a_failed_batch_on_a_stream_dead_before_its_deadline_sends_no_status() {
    let (shared, mut work) = read_of(&[QUEUED, QUEUED], None).await;
    let deadline = Deadline::with_timeout(Duration::from_secs(60));
    let mut engine = Engine::new(shared.clone(), config(deadline.clone()));
    let dead = Dead::new();
    let (answers, mut answered) = mpsc::channel(2);
    let mut docs = Vec::new();
    let mut permits = Vec::new();
    for _ in 0..2 {
        let Some(Envelope::Doc(doc)) = work.recv().await else { panic!("expected queued document") };
        docs.push(doc);
        permits.push(engine.window_sem.clone().try_acquire_owned().unwrap());
    }
    let outcome = Outcome {
        model: String::new(),
        version: String::new(),
        dim: 0,
        quantization: 0,
        rows: Err(Whole { failure: Failure::new(crate::api::TURBO_E_INTERNAL, 0, "batch failed"), docs, permits }),
    };

    // Dead for another reason, a cancel or a failed input, with time left.
    dead.set();
    assert!(engine.deliver(outcome, &answers, &dead).await.is_err());
    drop(answers);

    assert!(answered.recv().await.is_none());
    assert!(!deadline.is_expired());
    assert_eq!(engine.window_sem.available_permits(), MAX_INFLIGHT_ITEMS_PER_STREAM);
}

#[tokio::test(start_paused = true)]
async fn failed_batch_retries_count_only_their_own_queue_wait() {
    use crate::config::{Device, ModelConfig};
    use crate::state::State;

    let state = State::new(Vec::new(), Vec::new());
    let runtime = state.runtime().unwrap();
    let cpu = (0..16)
        .find(|&index| runtime.device_info(index).is_ok_and(|info| info.kind == turbo::TURBO_DEVICE_CPU))
        .unwrap();
    let model = ModelConfig {
        bundle: concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/tiny-bert-bundle").into(),
        name: Some("test".into()),
        device: Device::Index(cpu),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    };
    let served = state.add("test".into(), model).unwrap();
    state.load_one(&served).unwrap();
    let loaded = served.loaded.get().unwrap();
    let held = loaded.take().unwrap();

    let (_, mut work) = read_of(&[QUEUED, QUEUED], None).await;
    let mut engine = Engine::new(state.stream.clone(), config(Deadline::none()));
    let mut docs = Vec::new();
    let mut permits = Vec::new();
    for _ in 0..2 {
        let Some(Envelope::Doc(mut doc)) = work.recv().await else { panic!("expected queued document") };
        doc.output = AnalyzeOutput::Vectors;
        doc.loaded = Some(loaded.clone());
        docs.push(doc);
        permits.push(engine.window_sem.clone().try_acquire_owned().unwrap());
    }
    let failed = Outcome {
        model: served.name.clone(),
        version: loaded.revision.clone(),
        dim: 0,
        quantization: 0,
        rows: Err(Whole { failure: Failure::new(crate::api::TURBO_E_INTERNAL, 0, "batch failed"), docs, permits }),
    };
    // The first attempt is over; its duration is not a wait for the retries.
    tokio::time::advance(Duration::from_secs(30)).await;
    let (answers, _answered) = mpsc::channel(2);
    let dead = Dead::new();
    engine.deliver(failed, &answers, &dead).await.unwrap();
    assert_eq!(engine.stalled.len(), 2);

    // A failed poll must not reset either retry's queue timer.
    tokio::time::advance(Duration::from_millis(50)).await;
    engine.retry_stalled(&dead).await;
    assert_eq!(engine.stalled.len(), 2);
    tokio::time::advance(Duration::from_millis(200)).await;
    drop(held);
    for _ in 0..2 {
        engine.retry_stalled(&dead).await;
        let finished = engine.inflight.join_next().await.unwrap().unwrap();
        assert!(finished.rows.is_ok());
    }
    assert!(engine.stalled.is_empty());

    let scrape = state.metrics.render(&state, crate::metrics::Format::Text);
    let bulk = r#"{model="test",priority="bulk"}"#;
    assert!(scrape.lines().any(|l| l == format!("turbo_kserve_model_queue_wait_seconds_count{bulk} 2")));
    assert!(
        scrape.lines().any(|l| l == format!("turbo_kserve_model_queue_wait_seconds_sum{bulk} 0.500000")),
        "{scrape}"
    );
}
