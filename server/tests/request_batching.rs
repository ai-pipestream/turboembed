//! Request batching (docs/grpc.md): concurrent ModelInfer calls share
//! forward passes and still answer exactly what they would alone; a
//! call's deadline and its priority lane win over the batching window; a
//! full queue refuses at once; and with no delay nothing changes.

#[path = "request_batching/coded.rs"]
mod coded;
use crate::common;
#[path = "request_batching/rerank_tokens.rs"]
mod rerank_tokens;
#[path = "request_batching/support.rs"]
mod support;

use std::time::{Duration, Instant};

use tonic::Code;
use turbo_kserve::Priority;
use turbo_kserve::api::TURBO_E_BUSY;
use turbo_kserve::config::BatchingConfig;

use common::*;
use support::*;

/// The labels of the bulk lane's `cancelled` asks, after the model's.
const CANCELLED_BULK: &str = ",priority=\"bulk\",outcome=\"cancelled\"";

const TEXTS: [&str; 12] = [
    "one",
    "two words",
    "a third text that runs a good deal longer than the first two did",
    "Unicode: caf\u{e9}, na\u{ef}ve, \u{4e2d}\u{6587}",
    "five",
    "the sixth is of middling length",
    "seven seven seven seven seven seven seven",
    "8",
    "nine has punctuation, a question? And an answer!",
    "ten",
    "eleven is nearly the last of them",
    "twelve",
];

/// The acceptance test: N single-text calls sent at once run in fewer
/// than N forward passes, and every vector is the unbatched one bit for
/// bit, texts of different lengths in one padded batch included.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_single_text_calls_share_passes_and_answer_bit_for_bit() {
    shared_passes_answer_bit_for_bit(cpu()).await;
}

/// The same on a CUDA device: the model is loaded on the device, and a
/// row's vector out of a padded batch there is the one it has alone.
#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cuda_concurrent_single_text_calls_share_passes_and_answer_bit_for_bit() {
    use turbo_kserve::api::{Runtime, field};
    let rt = Runtime::create().unwrap();
    let device = (0..16).find(|&i| rt.device_info(i).is_ok_and(|d| field(&d.backend) == "cuda"));
    let Some(device) = device else {
        assert!(
            turbo_pins::device_skip_allowed("cuda"),
            "the cuda backend lists no device; TURBO_TEST_REQUIRE_CUDA=0 lets the test skip"
        );
        eprintln!("CUDA unavailable; skipped");
        return;
    };
    shared_passes_answer_bit_for_bit(device).await;
}

async fn shared_passes_answer_bit_for_bit(device: u32) {
    let reqs: Vec<_> = TEXTS.iter().enumerate().map(|(k, t)| embed(&format!("call-{k}"), &[t], &[])).collect();
    let reference = alone_on(device, &tiny(), 0, &reqs).await;
    assert!(reference.iter().all(Result::is_ok), "{reference:?}");

    let s = serve_model_on(device, &tiny(), 1, 0, vec![batching(Duration::from_millis(300))]).await;
    let batched = together(&s, &reqs, None).await;
    for (k, (b, a)) in batched.iter().zip(&reference).enumerate() {
        assert_same(b, a, TEXTS[k]);
    }
    let n = TEXTS.len() as f64;
    assert!(passes(&s) < n, "{} forward passes for {n} calls", passes(&s));
    assert_eq!(model_metric(&s, "turbo_kserve_batch_size_sum", ""), n, "every row ran once");
    assert_eq!(model_metric(&s, "turbo_kserve_model_batch_requests_sum", ""), n);
    assert_eq!(model_metric(&s, "turbo_kserve_model_batch_requests_count", ""), passes(&s));
    let page = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../docs/metrics.md")).unwrap();
    assert!(page.contains("| `turbo_kserve_model_batch_requests` | histogram | `model` |"), "the family is documented");
    // Each call's wait is counted, the window included.
    assert_eq!(model_metric(&s, "turbo_kserve_model_queue_wait_seconds_count", ",priority=\"bulk\""), n);
    s.stop().await;
}

/// Calls of several rows keep their own rows, row counts and options:
/// a text cut at the token limit is counted for its own call only, and
/// calls with other options never ride in the same pass.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn calls_keep_their_rows_their_counts_and_their_options() {
    let long = "word ".repeat(60);
    let cut = [("max_tokens", int(8))];
    let query = [("prompt_role", string("PROMPT_QUERY")), ("normalize", string("NORMALIZE_NONE"))];
    let reqs = vec![
        embed("pair", &["first of two", "second of two"], &cut),
        embed("cut", &["short", long.as_str(), "short again"], &cut),
        embed("single", &["just one"], &cut),
        embed("query-a", &["what is batched"], &query),
        embed("query-b", &["and what is not", "two rows here"], &query),
        embed("plain", &["no options at all"], &[]),
    ];
    let reference = alone(&tiny(), 0, &reqs).await;
    let truncated = |o: &Answered| o.as_ref().unwrap().parameters["truncated_rows"].clone();
    assert_eq!((truncated(&reference[0]), truncated(&reference[1])), (int(0), int(1)));

    let s = serve_model(&tiny(), 1, 0, vec![batching(Duration::from_millis(300))]).await;
    let batched = together(&s, &reqs, Some("bulk")).await;
    for ((b, a), req) in batched.iter().zip(&reference).zip(&reqs) {
        assert_same(b, a, &req.id);
    }
    // Three sets of options are three batches, not one and not six.
    assert_eq!(passes(&s), 3.0);
    assert_eq!(model_metric(&s, "turbo_kserve_batch_size_sum", ""), 10.0);
    s.stop().await;
}

/// One call's refused rows fail that call alone: the others in its batch
/// still get their own answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_refused_call_does_not_fail_the_calls_batched_with_it() {
    let long = "word ".repeat(200);
    let strict = [("truncate", string("TRUNCATE_NONE"))];
    let reqs = vec![
        embed("fits-a", &["a short text"], &strict),
        embed("too-long", &["short", long.as_str()], &strict),
        embed("fits-b", &["another short text", "and one more"], &strict),
    ];
    let reference = alone(&tiny(), 0, &reqs).await;
    assert!(reference[0].is_ok() && reference[1].is_err() && reference[2].is_ok(), "{reference:?}");

    let s = serve_model(&tiny(), 1, 0, vec![batching(Duration::from_millis(300))]).await;
    let batched = together(&s, &reqs, None).await;
    for ((b, a), req) in batched.iter().zip(&reference).zip(&reqs) {
        assert_same(b, a, &req.id);
    }
    s.stop().await;
}

/// Rerank calls batch the same way: each call's scores and query token
/// counts are its own.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_rerank_calls_share_passes_and_keep_their_scores() {
    let bundle = make_rerank_bundle("PAIR_BERT");
    let long_query = "query ".repeat(20);
    let reqs = vec![
        rerank("a", "alpha", &["alpha beta gamma"]),
        rerank("b", "delta", &["nothing alike", "delta delta"]),
        rerank("c", long_query.as_str(), &["a passage"]),
        rerank("d", "epsilon", &["epsilon and more words after it"]),
        rerank("e", "zeta", &["eta theta"]),
    ];
    let reference = alone(&bundle.0, 0, &reqs).await;
    assert!(reference.iter().all(Result::is_ok), "{reference:?}");

    let s = serve_model(&bundle.0, 1, 0, vec![batching(Duration::from_millis(300))]).await;
    let batched = together(&s, &reqs, Some("interactive")).await;
    for ((b, a), req) in batched.iter().zip(&reference).zip(&reqs) {
        assert_same(b, a, &req.id);
    }
    // Six pairs on sessions of four rows: two passes at least, and fewer
    // than one a call.
    assert!((2.0..5.0).contains(&passes(&s)), "{} passes", passes(&s));
    assert_eq!(model_metric(&s, "turbo_kserve_batch_size_sum", ""), 6.0);
    s.stop().await;
}

/// A deadline nearer than the window runs the call at once; a call with
/// no deadline waits the window out, and that wait is in its queue wait.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_deadline_shorter_than_the_window_runs_at_once() {
    let window = Duration::from_millis(2500);
    let deadline = Duration::from_millis(1500);
    let s = serve_model(&tiny(), 1, 0, vec![batching(window)]).await;
    let k = kserve(&s).await;

    let started = Instant::now();
    let pressed = call(k.clone(), embed("pressed", &["in a hurry"], &[]), None, Some(deadline)).await;
    let took = started.elapsed();
    assert!(pressed.is_ok(), "answered inside its deadline, not held for the window: {pressed:?}");
    assert!(took < window, "pressed call waited for the window: {took:?}");
    let bulk = ",priority=\"bulk\"";
    assert_eq!(model_metric(&s, "turbo_kserve_model_queue_wait_seconds_count", bulk), 1.0, "its wait is counted");
    // Any call answered inside its deadline waited less than the deadline,
    // so the server-side bound is half of it: a batcher that holds the
    // call until just before its deadline still answers it, and fails here.
    let pressed_wait = model_metric(&s, "turbo_kserve_model_queue_wait_seconds_sum", bulk);
    assert!(pressed_wait < (deadline / 2).as_secs_f64(), "pressed call did not run at once: {pressed_wait}");

    let started = Instant::now();
    let patient = call(k.clone(), embed("patient", &["no hurry"], &[]), None, None).await;
    let took = started.elapsed();
    assert!(patient.is_ok(), "{patient:?}");
    assert!(took >= window, "a lone call waits its window for company: {took:?}");
    let waited = model_metric(&s, "turbo_kserve_model_queue_wait_seconds_sum", bulk) - pressed_wait;
    assert!(waited >= window.as_secs_f64(), "the window is queue wait: {waited}");
    let device = model_metric(&s, "turbo_kserve_model_device_seconds_sum", "");
    assert!(device < window.as_secs_f64(), "and not device time: {device}");
    s.stop().await;
}

/// A call that runs out of time while its batch waits for a session is
/// refused on time and never reaches the device.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_call_out_of_time_in_the_queue_never_runs() {
    let s = serve_model(&tiny(), 1, 0, vec![batching(Duration::from_millis(20))]).await;
    let k = kserve(&s).await;
    let held = s.hold(NAME).unwrap();
    let timeout = Duration::from_millis(200);
    let late = call(k.clone(), embed("late", &["too late"], &[]), Some("bulk"), Some(timeout)).await;
    // gRPC's own timeout and the server's deadline race to say so.
    assert!(matches!(late.unwrap_err().0, Code::DeadlineExceeded | Code::Cancelled));
    // The client's timer started before the call reached the server, so
    // the client can hear first, while the server still counts the call
    // as waited for. One more timeout from here the server's deadline,
    // which began no later than now, has passed for certain.
    tokio::time::sleep(timeout).await;
    drop(held);
    wait_for("the dead call to be dropped", NO_ANSWER, || cancelled_before_exec(&s) == 1).await;
    wait_for("the queue to empty", NO_ANSWER, || s.batching_queued_rows(NAME).unwrap() == 0).await;
    assert_eq!(passes(&s), 0.0, "no forward pass for a call nobody waits for");
    assert_eq!(model_metric(&s, "turbo_kserve_model_session_requests_total", CANCELLED_BULK), 1.0);
    let after = call(k, embed("after", &["still served"], &[]), Some("bulk"), None).await;
    assert!(after.is_ok(), "{after:?}");
    s.stop().await;
}

/// The cap is on rows that wait: calls that ran out of time behind a
/// held session give their room to the next call, which is queued, not
/// refused, and each of them counts as cancelled in its lane.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn calls_out_of_time_leave_their_room_in_a_full_queue() {
    let cfg = BatchingConfig { max_queued_rows: 4, ..batching(Duration::from_millis(20)) };
    let s = serve_model(&tiny(), 1, 4, vec![cfg]).await;
    let k = kserve(&s).await;
    let held = s.hold(NAME).unwrap();
    let timeout = Duration::from_millis(200);
    let send = |id: String, timeout| tokio::spawn(call(k.clone(), embed(&id, &["a row"], &[]), Some("bulk"), timeout));
    let late: Vec<_> = (0..4).map(|n| send(format!("late-{n}"), Some(timeout))).collect();
    wait_for("four rows to queue", NO_ANSWER, || s.batching_queued_rows(NAME).unwrap() == 4).await;
    for l in late {
        let out = within("a late call", NO_ANSWER, l).await.unwrap();
        assert!(matches!(out.unwrap_err().0, Code::DeadlineExceeded | Code::Cancelled));
    }
    // One more timeout, so that the server too knows each is out of time
    // (see a_call_out_of_time_in_the_queue_never_runs).
    tokio::time::sleep(timeout).await;
    assert_eq!(s.batching_queued_rows(NAME).unwrap(), 4, "nothing asked for their room yet");

    let after = send("after".into(), None);
    wait_for("the next call to be queued or refused", NO_ANSWER, || {
        s.batching_queued_rows(NAME).unwrap() == 1 || after.is_finished()
    })
    .await;
    assert_eq!(s.batching_queued_rows(NAME).unwrap(), 1, "the call after waits in the room the dead ones left");
    assert_eq!(cancelled_before_exec(&s), 4);
    assert_eq!(model_metric(&s, "turbo_kserve_model_session_requests_total", CANCELLED_BULK), 4.0);
    drop(held);
    let after = within("the call after", NO_ANSWER, after).await.unwrap();
    assert!(after.is_ok(), "{after:?}");
    assert_eq!(passes(&s), 1.0, "one pass, of the one call anyone waits for");
    assert_eq!(model_metric(&s, "turbo_kserve_batch_size_sum", ""), 1.0);
    s.stop().await;
}

/// An interactive call is not held for queued bulk rows: it never joins
/// their batch, and when a session frees it runs before the bulk batches
/// that were queued ahead of it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_interactive_call_runs_ahead_of_queued_bulk_batches() {
    let s = serve_model(&tiny(), 1, 4, vec![batching(Duration::from_millis(50))]).await;
    let k = kserve(&s).await;
    let held = s.hold(NAME).unwrap();

    let send = |req, lane| tokio::spawn(call(k.clone(), req, Some(lane), None));
    let depths = || s.priority_queue_depths(NAME).unwrap();
    let bulk: Vec<_> = (0..12).map(|n| send(embed(&format!("bulk-{n}"), &["a bulk row"], &[]), "bulk")).collect();
    wait_for("the bulk rows to queue", NO_ANSWER, || s.batching_queued_rows(NAME).unwrap() == 12).await;
    wait_for("the bulk batch to ask for a session", NO_ANSWER, || depths() == (0, 1)).await;
    let interactive = send(embed("interactive", &["a query"], &[]), "interactive");
    wait_for("the interactive batch to ask", NO_ANSWER, || depths() == (1, 1)).await;
    // The order is read from the server, not from clocks in the client
    // tasks: a second interactive ask, the test's own, is granted after
    // the interactive batch and ahead of every bulk one, and holds the
    // session, so the server stands still right after its first pass.
    let gate = tokio::spawn(s.hold_in_lane(NAME, Priority::Interactive).unwrap());
    wait_for("the gate to ask", NO_ANSWER, || depths() == (2, 1)).await;
    drop(held);

    let gate = within("the gate", NO_ANSWER, gate).await.unwrap().unwrap();
    let answer = within("the interactive call", NO_ANSWER, interactive).await.unwrap();
    assert!(answer.is_ok(), "{answer:?}");
    assert_eq!(passes(&s), 1.0, "the interactive pass ran, and no bulk pass before it");
    assert_eq!(model_metric(&s, "turbo_kserve_model_batch_requests_sum", ""), 1.0, "it ran alone");
    assert_eq!(s.batching_queued_rows(NAME).unwrap(), 12, "every bulk row still waits");
    assert!(bulk.iter().all(|b| !b.is_finished()), "no bulk call is answered yet");
    drop(gate);

    for b in bulk {
        let answer = within("a bulk call", NO_ANSWER, b).await.unwrap();
        assert!(answer.is_ok(), "{answer:?}");
    }
    // Four passes: the interactive call alone, then three bulk batches of
    // four. No bulk row rode with the interactive call.
    let batches = |le: &str| model_metric(&s, "turbo_kserve_model_batch_requests_bucket", &format!(",le=\"{le}\""));
    assert_eq!((batches("1"), batches("2"), batches("4")), (1.0, 1.0, 4.0));
    assert_eq!(model_metric(&s, "turbo_kserve_model_batch_requests_sum", ""), 13.0);
    assert_eq!(passes(&s), 4.0);
    s.stop().await;
}

/// Preferred sizes cut a batch of several calls to the largest size it
/// reaches; what is left under the smallest size still runs.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn preferred_batch_sizes_shape_the_batches() {
    let cfg = BatchingConfig { preferred_batch_sizes: vec![4], ..batching(Duration::from_millis(50)) };
    let s = serve_model(&tiny(), 1, 0, vec![cfg]).await;
    let held = s.hold(NAME).unwrap();
    let k = kserve(&s).await;
    let calls: Vec<_> = (0..6)
        .map(|n| tokio::spawn(call(k.clone(), embed(&format!("call-{n}"), &["a row"], &[]), Some("bulk"), None)))
        .collect();
    wait_for("six rows to queue", NO_ANSWER, || s.batching_queued_rows(NAME).unwrap() == 6).await;
    wait_for("the batch to ask for a session", NO_ANSWER, || s.priority_queue_depths(NAME).unwrap() == (0, 1)).await;
    drop(held);
    for c in calls {
        assert!(within("a call", NO_ANSWER, c).await.unwrap().is_ok());
    }
    let batches = |le: &str| model_metric(&s, "turbo_kserve_model_batch_requests_bucket", &format!(",le=\"{le}\""));
    assert_eq!((batches("1"), batches("2"), batches("4"), batches("8")), (0.0, 1.0, 2.0, 2.0), "four, then two");
    s.stop().await;
}

/// The queue is bounded: a call past `max_queued_rows` is refused
/// UNAVAILABLE with TURBO_E_BUSY at once, and the queued ones still run.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_full_queue_refuses_at_once() {
    let cfg = BatchingConfig { max_queued_rows: 4, ..batching(Duration::from_millis(50)) };
    let s = serve_model(&tiny(), 1, 4, vec![cfg]).await;
    let held = s.hold(NAME).unwrap();
    let k = kserve(&s).await;
    let queued: Vec<_> = (0..4)
        .map(|n| tokio::spawn(call(k.clone(), embed(&format!("queued-{n}"), &["a row"], &[]), Some("bulk"), None)))
        .collect();
    wait_for("four rows to queue", NO_ANSWER, || s.batching_queued_rows(NAME).unwrap() == 4).await;

    let started = Instant::now();
    let over = call(k.clone(), embed("over", &["one row too many"], &[]), Some("bulk"), None);
    let over = within("the refusal of a call past the cap", Duration::from_secs(10), over).await;
    assert_eq!(over.unwrap_err(), (Code::Unavailable, TURBO_E_BUSY));
    assert!(started.elapsed() < Duration::from_secs(5), "refused at once, not after a wait");
    let busy = ",priority=\"bulk\",outcome=\"busy\"";
    assert_eq!(model_metric(&s, "turbo_kserve_model_session_requests_total", busy), 1.0);

    drop(held);
    for c in queued {
        assert!(within("a queued call", NO_ANSWER, c).await.unwrap().is_ok());
    }
    s.stop().await;
}

/// With no delay nothing is batched: a call takes its own session as it
/// always has, a model's own entry of 0 turns off the entry for every
/// model, and the scrape carries no batching family.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn with_no_delay_every_call_runs_as_it_always_has() {
    let every = batching(Duration::from_secs(5));
    let this = BatchingConfig { model: Some(NAME.into()), ..batching(Duration::ZERO) };
    for cfg in [Vec::new(), vec![batching(Duration::ZERO)], vec![every, this]] {
        let s = serve_model(&tiny(), 1, 0, cfg.clone()).await;
        let k = kserve(&s).await;
        let started = Instant::now();
        let first = call(k.clone(), embed("first", &["no window to wait"], &[]), None, None).await;
        assert!(first.is_ok() && started.elapsed() < Duration::from_secs(4), "{cfg:?}: {first:?}");
        // Every session held: BUSY at once, as before, with no queue.
        let held = s.hold(NAME).unwrap();
        let busy = call(k.clone(), embed("busy", &["no session"], &[]), None, None).await;
        assert_eq!(busy.unwrap_err(), (Code::Unavailable, TURBO_E_BUSY), "{cfg:?}");
        drop(held);
        assert_eq!(s.batching_queued_rows(NAME).unwrap(), 0);
        assert!(!s.metrics().contains("turbo_kserve_model_batch_requests"), "{cfg:?}");
        s.stop().await;
    }
}

/// Token rows and a single-output `QUANTIZE_INT8` call carrying its own
/// `int8_ranges` table run alone even on a batching model: they take a
/// session directly, with no window.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn calls_that_cannot_join_run_unbatched() {
    let s = serve_model(&tiny(), 1, 0, vec![batching(Duration::from_secs(5))]).await;
    let mut k = kserve(&s).await;
    let mut tokens = embed("tokens", &[], &[]);
    let ids = |name: &str, v: &[i32]| turbo_kserve::proto::model_infer_request::InferInputTensor {
        name: name.into(),
        datatype: "INT32".into(),
        shape: vec![1, v.len() as i64],
        contents: Some(turbo_kserve::proto::InferTensorContents { int_contents: v.to_vec(), ..Default::default() }),
        ..Default::default()
    };
    tokens.inputs = vec![ids("ids", &[101, 2023, 102]), ids("mask", &[1, 1, 1])];
    let started = Instant::now();
    let out = k.model_infer(tokens).await.unwrap().into_inner();
    assert_eq!(out.outputs[0].shape[0], 1);
    assert!(started.elapsed() < Duration::from_secs(4), "token rows wait for no window");
    let dim = out.outputs[0].shape[1] as usize;
    let mut ranges = vec![-1.0f32; dim];
    ranges.resize(2 * dim, 1.0f32);
    let int8 = with_ranges(embed("int8", &["one"], &[("quantization", string("QUANTIZE_INT8"))]), &ranges, false);
    let started = Instant::now();
    let out = k.model_infer(int8).await.unwrap().into_inner();
    assert_eq!((out.outputs[0].datatype.as_str(), out.outputs[0].shape[0]), ("INT8", 1));
    assert!(started.elapsed() < Duration::from_secs(4), "a QUANTIZE_INT8 call waits for no window");
    assert_eq!(s.batching_queued_rows(NAME).unwrap(), 0);
    assert!(!s.metrics().contains("turbo_kserve_model_batch_requests"));
    s.stop().await;
}
