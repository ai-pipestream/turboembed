//! The streaming bulk document analysis call (issue #722) over a real
//! gRPC client with the server in-process on the CPU: byte-for-byte
//! parity with the single-document call in both ordering modes,
//! micro-batching that leaves every result unchanged, backpressure that
//! holds a non-reading client to the advertised caps, cancellation that
//! drops queued work counted in dispatched batches and model executions,
//! and per-document failures the stream continues past. Nothing is
//! mocked.

#![cfg(feature = "full")]

use crate::common;

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use tokio_stream::wrappers::ReceiverStream;
use tonic::Request;
use turbo_kserve::proto::result::analyze_stream_response::Outcome;
use turbo_kserve::proto::result::{AnalyzeOptions, AnalyzeStreamRequest, CapabilitiesRequest};
use turbo_kserve::stream;

use common::*;

/// The single-document call's vector row for one text, what the stream
/// must answer byte for byte.
async fn unary(k: &mut Kserve, text: &str) -> Vec<u8> {
    let out = k.model_infer(texts_req(NAME, &[text.as_bytes()])).await.unwrap().into_inner();
    assert_eq!(out.outputs[0].shape, [1, 32]);
    out.raw_output_contents[0].to_vec()
}

async fn unary_each(k: &mut Kserve, texts: &[String]) -> Vec<Vec<u8>> {
    let mut v = Vec::new();
    for t in texts {
        v.push(unary(k, t).await);
    }
    v
}

#[tokio::test]
async fn stream_results_match_single_document_calls_byte_for_byte_in_both_orders() {
    let (s, mut c) = serve().await;
    let mut k = kserve(&s).await;
    let texts = harness_texts();
    let want = unary_each(&mut k, &texts).await;

    for (order, name) in [(0, "input order"), (1, "completion order")] {
        let mut stream = open_stream(&mut c, order, 0, 0).await;
        for (i, text) in texts.iter().enumerate() {
            stream.send(&format!("doc-{i}"), NAME, text, None).await;
        }
        let stream = stream.half_close();
        let answers = stream.collect().await;
        let got: HashMap<_, _> = answers.iter().cloned().collect();
        for (i, want_row) in want.iter().enumerate() {
            let id = format!("doc-{i}");
            match got.get(&id).unwrap_or_else(|| panic!("{name}: {id} is answered")) {
                Outcome::Vectors(v) => {
                    assert_eq!(&v.data, want_row, "{name}: {id} differs from the single-document call");
                    assert_eq!(v.model, NAME);
                }
                Outcome::Failure(f) => panic!("{name}: {id} failed: {f:?}"),
                other => panic!("{name}: {id} unexpected outcome: {other:?}"),
            }
        }
        if order == 0 {
            let in_order: Vec<String> = answers.iter().map(|(id, _)| id.clone()).collect();
            assert_eq!(in_order, stream_ids(&texts), "input order answers as sent");
        }
    }
}

fn stream_ids(texts: &[String]) -> Vec<String> {
    (0..texts.len()).map(|i| format!("doc-{i}")).collect()
}

#[tokio::test]
async fn documents_waiting_on_one_model_run_as_one_batch_with_the_same_results() {
    let (s, mut c) = serve().await;
    let mut k = kserve(&s).await;
    let texts: Vec<String> = harness_texts().iter().take(8).cloned().collect();
    let want = unary_each(&mut k, &texts).await;
    let before = s.stream_stats().runs;
    let dispatched = s.stream_stats().dispatched;

    let mut stream = open_stream(&mut c, 1, 0, 1000).await;
    for (i, text) in texts.iter().enumerate() {
        stream.send(&format!("b-{i}"), NAME, text, None).await;
    }
    let got = by_id(stream.half_close()).await;
    for (i, want_row) in want.iter().enumerate() {
        match got.get(&format!("b-{i}")).unwrap() {
            Outcome::Vectors(v) => assert_eq!(&v.data, want_row, "b-{i} differs run batched"),
            Outcome::Failure(f) => panic!("b-{i} failed: {f:?}"),
            other => panic!("b-{i} unexpected outcome: {other:?}"),
        }
    }
    // Eight documents of one model and one options ran as one model
    // execution, not eight: the batch gathered them.
    assert_eq!(s.stream_stats().runs - before, 1, "8 same-key documents, 1 model execution");
    assert_eq!(s.stream_stats().dispatched - dispatched, 1, "8 same-key documents, 1 batch dispatched");
    // The end of this input was the client's half-close, and was read
    // as one: every document answered, and no cancel is counted.
    assert_eq!(s.stream_stats().cancelled, 0, "a half-close read as a cancel");
}

#[tokio::test]
async fn a_client_that_sends_without_reading_is_held_to_the_advertised_caps() {
    let (s, mut c) = serve().await;
    let list = c.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    let caps = list.server.unwrap().stream.unwrap();
    let item_cap = caps.max_queued_items_per_stream as usize;
    let byte_cap = caps.max_queued_bytes_per_stream as usize;

    let stream = open_stream(&mut c, 1, 0, 0).await;
    let n = item_cap * 3;
    let sent = Arc::new(AtomicUsize::new(0));
    let sender = tokio::spawn({
        let (tx, sent) = (stream.tx.clone(), sent.clone());
        async move {
            for i in 0..n {
                tx.send(stream_doc(&format!("flood-{i}"), NAME, &"held by backpressure ".repeat(64), None))
                    .await
                    .unwrap();
                sent.fetch_add(1, Ordering::Relaxed);
            }
        }
    });
    // While the client never reads, the server's queue never passes
    // the caps the capability listing advertises, however the buffers
    // underneath absorb.
    // The sampling window is running time: a pause of the process ends
    // no sample early (#2173).
    let mut budget = Budget::new(Duration::from_millis(500));
    while !sender.is_finished() && budget.has_left() {
        let stats = s.stream_stats();
        assert!(stats.queued_items <= item_cap, "queued_items over the advertised cap");
        assert!(stats.queued_bytes <= byte_cap, "queued_bytes over the advertised cap");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let finished_on_its_own = sender.is_finished();
    sender.abort();
    let sent_n = sent.load(Ordering::Relaxed);
    assert!(finished_on_its_own || sent_n > item_cap, "the client sent {} past its first cap", sent_n);

    // The stream is healthy past the flood: every sent document
    // answers, and the queue is empty again.
    let mut stream = stream.half_close();
    let mut answered = 0;
    while stream.responses.message().await.unwrap().is_some() {
        answered += 1;
    }
    assert_eq!(answered, sent_n);
    assert_eq!(s.stream_stats().queued_items, 0);
}

/// The linger of the cancellation streams, and a stall longer than it.
const CANCEL_LINGER: Duration = Duration::from_millis(200);
const CANCEL_STALL: Duration = Duration::from_millis(300);

/// The first document waits out its linger on the running clock, the
/// timer the server really keeps. From its answer on the clock stands
/// still, so the linger of the seven queued behind it never runs out
/// before the cancel, however slow the machine (#2693).
#[tokio::test]
async fn cancelling_a_stream_drops_the_work_queued_for_it() {
    cancel_with_work_queued(None).await;
}

/// The same cancellation with the clock jumped past every wait the test
/// once timed, while the first document lingers and after the stream is
/// gone: what a VM snapshot pausing the process did to it (#2173). Waits
/// on events pass however far the clock moves.
#[tokio::test(start_paused = true)]
async fn cancelling_a_stream_drops_its_queued_work_across_clock_jumps() {
    cancel_with_work_queued(Some(Duration::from_secs(11))).await;
}

/// One document runs alone (window 1, a linger of [`CANCEL_LINGER`]),
/// seven more are admitted behind it, and the client cancels. Every step
/// waits on what the server reports, never on elapsed time, and the
/// clock is stopped while the seven wait: only the cancel can end their
/// linger. The thread then stalls for longer than the linger before it
/// cancels, as a loaded machine stalls it. The server must read the
/// reset as a cancel, never as the end of the input, which would
/// dispatch the seven past their linger (#2711): the count of cancelled
/// streams says how it was read, and the count of dispatched batches,
/// which includes a batch stopped before its session ran, says nothing
/// was dispatched after it. `jump` advances the paused clock while the
/// first document lingers and once the stream is torn down.
async fn cancel_with_work_queued(jump: Option<Duration>) {
    let (s, mut c) = serve().await;
    let before = s.stream_stats().runs;
    assert_eq!(s.stream_stats().dispatched, 0);
    let common::Stream { tx, mut responses, .. } = open_stream(&mut c, 1, 1, CANCEL_LINGER.as_millis() as u32).await;
    tx.send(stream_doc("a", NAME, "first", None)).await.unwrap();
    if let Some(d) = jump {
        tokio::time::advance(d).await;
    }
    // The first answer is the proof the first document ran: no deadline
    // races the run.
    let first = within("the first document's answer", Duration::from_secs(10), responses.message())
        .await
        .unwrap()
        .expect("the stream answers the first document");
    assert_eq!(first.id, "a");
    assert!(matches!(first.outcome, Some(Outcome::Vectors(_))), "{:?}", first.outcome);
    assert_eq!(s.stream_stats().runs, before + 1, "the first document ran once");
    // Nothing is queued, so no linger is running: the clock stops here
    // and the seven wait on a timer that cannot fire behind the test.
    if jump.is_none() {
        tokio::time::pause();
    }
    for i in 0..7 {
        tx.send(stream_doc(&format!("q-{i}"), NAME, "queued then dropped", None)).await.unwrap();
    }
    // All seven are admitted and waiting on the linger.
    wait_for("seven documents queued", Duration::from_secs(5), || s.stream_stats().queued_items == 7).await;
    // The whole thread stands still past the linger: on a running clock
    // the queue would dispatch before the cancel below is read.
    std::thread::sleep(CANCEL_STALL);
    let queued = s.stream_stats();
    assert_eq!((queued.dispatched, queued.cancelled), (1, 0), "{queued:?}");
    assert_eq!(cancelled_before_exec(&s), 0);
    // Cancel: both halves go. Dropping the response half alone is no
    // cancellation on the wire: the call stays open, and the server runs
    // and answers every queued document. The response half goes first so
    // the call is already abandoned when the sender's end arrives.
    drop(responses);
    drop(tx);
    // The reset is read as the client's cancel.
    wait_for("the cancel counted", Duration::from_secs(5), || s.stream_stats().cancelled == 1).await;
    // The server drops the stream's work: every room it held is released.
    wait_for("the stream's queue dropped", Duration::from_secs(5), || s.stream_stats().queued_items == 0).await;
    // The seven no session was given count the stream once (#2722).
    wait_for("the dropped queue counted", Duration::from_secs(5), || cancelled_before_exec(&s) == 1).await;
    if let Some(d) = jump {
        tokio::time::advance(d).await;
        tokio::task::yield_now().await;
    }
    let stats = s.stream_stats();
    assert_eq!(stats.dispatched, queued.dispatched, "queued work was dispatched after the cancellation");
    assert_eq!(stats.runs, before + 1, "queued work ran after the cancellation");
    assert_eq!((stats.queued_items, stats.queued_bytes), (0, 0), "{stats:?}");
    assert_eq!(cancelled_before_exec(&s), 1);
}

#[tokio::test]
async fn a_failed_document_returns_its_error_with_its_id_and_the_stream_continues() {
    let (s, mut c) = serve().await;
    let mut k = kserve(&s).await;
    let good = "a perfectly ordinary document";
    let over = "x ".repeat(200);
    let want_good = unary(&mut k, good).await;

    let mut stream = open_stream(&mut c, 0, 0, 0).await;
    stream.send("ok-1", NAME, good, None).await;
    stream.send("no-model", "served-nowhere", good, None).await;
    stream.send("ok-2", NAME, good, None).await;
    stream.send("bad-option", NAME, good, Some(AnalyzeOptions { truncate: 9, ..Default::default() })).await;
    // One options, two documents in one batch: the over-limit document
    // fails and the sound one beside it still answers byte for byte.
    stream.send("sound", NAME, good, Some(AnalyzeOptions { truncate: 1, ..Default::default() })).await;
    stream.send("over-limit", NAME, &over, Some(AnalyzeOptions { truncate: 1, ..Default::default() })).await;
    let answers = stream.half_close().collect().await;
    let got: HashMap<_, _> = answers.iter().cloned().collect();

    // Input order: the answers come back in the order sent, failures
    // and all.
    let in_order: Vec<String> = answers.iter().map(|(id, _)| id.clone()).collect();
    assert_eq!(in_order, vec!["ok-1", "no-model", "ok-2", "bad-option", "sound", "over-limit"]);

    match got.get("ok-1").unwrap() {
        Outcome::Vectors(v) => assert_eq!(v.data, want_good),
        o => panic!("ok-1: {o:?}"),
    }
    match got.get("no-model").unwrap() {
        Outcome::Failure(f) => assert_eq!(f.turbo_code, 1280, "TURBO_E_BUNDLE_NOT_FOUND"),
        o => panic!("no-model: {o:?}"),
    }
    match got.get("bad-option").unwrap() {
        Outcome::Failure(f) => assert_eq!(f.turbo_code, 262, "TURBO_E_INVALID_ENUM"),
        o => panic!("bad-option: {o:?}"),
    }
    match got.get("sound").unwrap() {
        Outcome::Vectors(v) => assert_eq!(v.data, want_good, "the sound document beside a failing one"),
        o => panic!("sound: {o:?}"),
    }
    // The same refusal the single-document call makes, with the same code.
    match got.get("over-limit").unwrap() {
        Outcome::Failure(f) => {
            assert_eq!(f.turbo_code, unary_over(&mut k).await, "the stream mirrors the unary refusal")
        }
        o => panic!("over-limit: {o:?}"),
    }
}

/// A batch that fails whole is retried one document at a time, and
/// every hand-over to a session is counted as dispatched: the batch,
/// and each of the two retries. The model ran once, for the sound
/// document's retry.
#[tokio::test]
async fn each_retry_of_a_batch_that_failed_whole_is_counted_as_dispatched() {
    let (s, mut c) = serve().await;
    let mut k = kserve(&s).await;
    let good = "a perfectly ordinary document";
    let want_good = unary(&mut k, good).await;
    let before = s.stream_stats();

    // The linger is long, so the half-close gathers the two documents
    // of one options into one batch.
    let mut stream = open_stream(&mut c, 0, 0, 1000).await;
    let options = Some(AnalyzeOptions { truncate: 1, ..Default::default() });
    stream.send("sound", NAME, good, options.clone()).await;
    stream.send("over-limit", NAME, &"x ".repeat(200), options).await;
    let got = by_id(stream.half_close()).await;
    match got.get("sound").unwrap() {
        Outcome::Vectors(v) => assert_eq!(v.data, want_good),
        o => panic!("sound: {o:?}"),
    }
    assert!(matches!(got.get("over-limit").unwrap(), Outcome::Failure(_)));
    let after = s.stream_stats();
    assert_eq!(after.dispatched - before.dispatched, 3, "one batch and its two retries");
    assert_eq!(after.runs - before.runs, 1, "the model ran for the sound document alone");
}

/// The single-document call's refusal for the over-limit document, the
/// parity the stream's failure mirrors.
async fn unary_over(k: &mut Kserve) -> i32 {
    let mut req = texts_req(NAME, &["x ".repeat(200).as_bytes()]);
    req.parameters.insert(
        "truncate".into(),
        turbo_kserve::proto::InferParameter {
            parameter_choice: Some(turbo_kserve::proto::infer_parameter::ParameterChoice::StringParam(
                "TRUNCATE_NONE".into(),
            )),
        },
    );
    let e = k.model_infer(req).await.expect_err("the single-document call refuses too");
    assert_eq!(refusal(&e), (tonic::Code::OutOfRange, 771));
    771
}

#[tokio::test]
async fn the_stream_advertises_and_enforces_its_caps() {
    let (_s, mut c) = serve().await;
    let list = c.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    let caps = list.server.unwrap().stream.unwrap();
    assert_eq!(caps.max_queued_items_per_stream, stream::MAX_QUEUED_ITEMS_PER_STREAM as u64);
    assert_eq!(caps.max_queued_bytes_per_stream, stream::MAX_QUEUED_BYTES_PER_STREAM as u64);
    assert_eq!(caps.max_inflight_items_per_stream, stream::MAX_INFLIGHT_ITEMS_PER_STREAM as u64);
    assert_eq!(caps.default_batch_linger_ms, stream::DEFAULT_BATCH_LINGER.as_millis() as u64);

    // A header past an advertised cap refuses, naming the limit, before
    // anything is allocated.
    let e = open_err(&mut c, stream_header(0, (caps.max_inflight_items_per_stream + 1) as u32, 0)).await;
    assert_eq!(e.code(), tonic::Code::InvalidArgument);
    assert!(e.message().contains("max_inflight"), "{}", e.message());
    let e = open_err(&mut c, stream_header(2, 0, 0)).await;
    assert_eq!(e.code(), tonic::Code::InvalidArgument);
    assert!(e.message().contains("order"), "{}", e.message());
    let e = open_err(&mut c, stream_doc("x", NAME, "hi", None)).await;
    assert!(e.message().contains("first message"), "{}", e.message());
}

/// Opening a stream that refuses before its first answer: the status
/// the call itself returns.
async fn open_err(c: &mut Analysis, first: AnalyzeStreamRequest) -> tonic::Status {
    let (tx, rx) = tokio::sync::mpsc::channel(4);
    tx.send(first).await.unwrap();
    drop(tx);
    c.analyze_stream(Request::new(ReceiverStream::new(rx))).await.expect_err("the stream refuses")
}
