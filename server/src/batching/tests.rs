//! The queue's rules with no model behind it: when a group fires, what
//! a sealed batch holds, and what a full queue does.

use super::*;

const DELAY_US: u32 = 50_000;

fn batcher(limit: u32, preferred: &[u32], max_queued_rows: u32) -> Batcher {
    batcher_waiting(DELAY_US, limit, preferred, max_queued_rows)
}

fn batcher_waiting(max_queue_delay_us: u32, limit: u32, preferred: &[u32], max_queued_rows: u32) -> Batcher {
    let cfg =
        BatchingConfig { model: None, max_queue_delay_us, preferred_batch_sizes: preferred.to_vec(), max_queued_rows };
    Batcher::new(Some(&cfg), limit).expect("a delay and a limit over 1 batch")
}

fn key(interactive: bool) -> Key {
    Key { interactive, opts: [0; 7] }
}

fn member(rows: usize, deadline: Deadline) -> (Member, oneshot::Receiver<Answer>) {
    let (reply, answer) = oneshot::channel();
    let req = ModelInferRequest { id: format!("{rows} rows"), ..Default::default() };
    (
        Member { req, coded: None, rows, arrived: Instant::now(), arrived_unix_ns: 0, deadline, reply, span: None },
        answer,
    )
}

/// Queues calls of `rows` rows each under `key`, keeping their receivers
/// so they count as waited for.
fn queue(b: &Batcher, key: &Key, rows: &[usize]) -> Vec<oneshot::Receiver<Answer>> {
    rows.iter()
        .map(|&r| {
            let (m, answer) = member(r, Deadline::none());
            assert!(queued(b.push(key, m, unexpected_cancel)), "{r} rows fit");
            answer
        })
        .collect()
}

/// No other thread uses this batcher. A failed try_lock proves the
/// cancellation callback runs before the rows are visible to a reader.
fn assert_queue_locked(b: &Batcher) {
    assert!(matches!(b.queue.try_lock(), Err(std::sync::TryLockError::WouldBlock)));
}

fn unexpected_cancel(lane: Lane) {
    panic!("unexpected cancellation in {lane:?}");
}

fn queued(pushed: Pushed) -> bool {
    !matches!(pushed, Pushed::Full)
}

fn sealed(b: &Batcher, key: &Key) -> Vec<usize> {
    b.seal(key, unexpected_cancel).iter().map(|m| m.rows).collect()
}

#[test]
fn no_delay_or_sessions_of_one_row_make_no_batcher() {
    let off = BatchingConfig { max_queue_delay_us: 0, ..Default::default() };
    let on = BatchingConfig { max_queue_delay_us: 1, ..Default::default() };
    assert!(Batcher::new(None, 64).is_none());
    assert!(Batcher::new(Some(&off), 64).is_none());
    assert!(Batcher::new(Some(&on), 1).is_none());
    assert!(Batcher::new(Some(&on), 2).is_some());
}

#[test]
fn a_short_group_fires_at_its_window_and_a_full_one_at_once() {
    let (b, k) = (batcher(4, &[], 0), key(false));
    let now = Instant::now();
    assert_eq!(b.fire_at(&k, now), None, "no group yet");
    let _waiting = queue(&b, &k, &[1, 2]);
    let at = b.fire_at(&k, now).unwrap();
    let window = Duration::from_micros(DELAY_US.into());
    assert!(at > now && at <= Instant::now() + window, "the oldest call's window, not now");
    let _more = queue(&b, &k, &[1]);
    assert_eq!(b.fire_at(&k, now), Some(now), "4 rows fill a session of 4");
}

#[test]
fn a_deadline_inside_the_window_fires_at_once() {
    // A window of 10 s: the deadlines below are set by the clock as the
    // test runs, and on a loaded host a thread can stand still for longer
    // than a window of milliseconds between two of its lines.
    let (b, k) = (batcher_waiting(10_000_000, 8, &[], 0), key(true));
    let now = Instant::now();
    let _waiting = queue(&b, &k, &[1]);
    assert!(b.fire_at(&k, now).unwrap() > now);
    let (far, _far) = member(1, Deadline::with_timeout(Duration::from_secs(60)));
    assert!(queued(b.push(&k, far, unexpected_cancel)));
    assert!(b.fire_at(&k, now).unwrap() > now, "a deadline past the window changes nothing");
    let (near, _near) = member(1, Deadline::with_timeout(Duration::from_millis(5)));
    assert!(queued(b.push(&k, near, unexpected_cancel)));
    assert_eq!(b.fire_at(&k, now), Some(now), "5 ms is inside a 10 s window");
}

#[test]
fn a_batch_is_whole_calls_in_order_up_to_the_row_limit() {
    let (b, k) = (batcher(4, &[], 0), key(false));
    let _waiting = queue(&b, &k, &[2, 1, 3, 4, 1]);
    assert_eq!(sealed(&b, &k), [2, 1], "the call of 3 would pass 4 rows and is not skipped over");
    assert_eq!(sealed(&b, &k), [3]);
    assert_eq!(sealed(&b, &k), [4]);
    assert_eq!(sealed(&b, &k), [1]);
    assert_eq!(b.lock().rows, 0);
    assert_eq!(b.fire_at(&k, Instant::now()), None, "the empty group is forgotten");
    assert!(b.lock().groups.is_empty());
}

#[test]
fn preferred_sizes_cut_a_batch_to_the_largest_size_it_reaches() {
    let (b, k) = (batcher(16, &[4, 8, 32], 0), key(false));
    assert_eq!(b.preferred, [4, 8], "a size over the session's rows is never formed");
    let _waiting = queue(&b, &k, &[1; 11]);
    let now = Instant::now();
    assert_eq!(b.fire_at(&k, now), Some(now), "11 rows are past the largest size");
    assert_eq!(sealed(&b, &k).len(), 8, "8 of 11, not 11");
    assert_eq!(sealed(&b, &k).len(), 3, "under the smallest size, what is there runs");
    // Whole calls only: 3 + 3 + 3 never comes to 4 or 8, so all run.
    let _odd = queue(&b, &k, &[3, 3, 3]);
    assert_eq!(sealed(&b, &k), [3, 3, 3]);
    // 2 + 2 is 4; the call of 3 waits for the next batch.
    let _mixed = queue(&b, &k, &[2, 2, 3]);
    assert_eq!(sealed(&b, &k), [2, 2]);
    assert_eq!(sealed(&b, &k), [3]);
}

#[test]
fn a_group_with_preferred_sizes_fires_at_its_largest() {
    let (b, k) = (batcher(16, &[4, 8], 0), key(false));
    let now = Instant::now();
    let _waiting = queue(&b, &k, &[1; 7]);
    assert!(b.fire_at(&k, now).unwrap() > now);
    let _one = queue(&b, &k, &[1]);
    assert_eq!(b.fire_at(&k, now), Some(now));
}

#[test]
fn calls_nobody_waits_for_are_dropped_and_counted() {
    let (b, k) = (batcher(4, &[], 0), key(false));
    let mut waiting = queue(&b, &k, &[1, 1, 1]);
    drop(waiting.remove(1));
    let (late, _late) = member(1, Deadline::with_timeout(Duration::ZERO));
    assert!(queued(b.push(&k, late, unexpected_cancel)));
    let mut dead = 0;
    let taken = b.seal(&k, |lane| {
        assert_eq!(lane, Lane::Bulk);
        assert_queue_locked(&b);
        dead += 1;
    });
    assert_eq!((taken.len(), dead), (2, 2), "the caller that left and the one out of time");
    assert_eq!(b.lock().rows, 0);
}

#[test]
fn lanes_and_options_queue_apart() {
    let b = batcher(8, &[], 0);
    let (bulk, interactive) = (key(false), key(true));
    let other = Key { interactive: false, opts: [0, 16, 0, 0, 0, 0, 0] };
    let _a = queue(&b, &bulk, &[1, 1]);
    let _b = queue(&b, &interactive, &[1]);
    let _c = queue(&b, &other, &[2]);
    assert_eq!(sealed(&b, &interactive), [1], "no bulk row rides with an interactive call");
    assert_eq!(sealed(&b, &other), [2]);
    assert_eq!(sealed(&b, &bulk), [1, 1]);
}

#[test]
fn a_full_queue_hands_the_call_back() {
    let (b, k) = (batcher(4, &[], 6), key(false));
    let _waiting = queue(&b, &k, &[4, 2]);
    let (over, _over) = member(1, Deadline::none());
    assert!(!queued(b.push(&key(true), over, unexpected_cancel)), "the cap is the model's, across lanes");
    assert_eq!(sealed(&b, &k), [4]);
    let (fits, _fits) = member(1, Deadline::none());
    assert!(queued(b.push(&k, fits, unexpected_cancel)), "a sealed batch frees its rows");
    // A cap under one session's rows still takes one whole call.
    let small = batcher(8, &[], 2);
    let (whole, _whole) = member(8, Deadline::none());
    assert!(queued(small.push(&k, whole, unexpected_cancel)));
}

#[test]
fn a_full_queue_makes_room_from_calls_nobody_waits_for() {
    let (b, bulk, interactive) = (batcher(4, &[], 4), key(false), key(true));
    let mut waiting = queue(&b, &bulk, &[1, 2]);
    let _query = queue(&b, &interactive, &[1]);
    let (over, _over) = member(1, Deadline::none());
    let pushed = b.push(&bulk, over, unexpected_cancel);
    assert!(!queued(pushed), "4 rows wait and all are waited for");

    // The caller of the 2 rows goes away: its rows are room again, in
    // whichever lane the next call arrives.
    drop(waiting.remove(1));
    assert_eq!(b.lock().rows, 4, "nothing is dropped until the room is asked for");
    let (two, _two) = member(2, Deadline::none());
    let mut dead = Vec::new();
    let pushed = b.push(&interactive, two, |lane| {
        assert_queue_locked(&b);
        dead.push(lane);
    });
    assert!(queued(pushed));
    assert_eq!(dead, [Lane::Bulk], "one bulk call, no interactive one");
    {
        let q = b.lock();
        assert_eq!((q.rows, q.groups[&bulk].rows, q.groups[&interactive].rows), (4, 1, 3));
    }
    assert_eq!(sealed(&b, &bulk), [1]);
    assert_eq!(sealed(&b, &interactive), [1, 2]);

    // A group emptied this way is still its dispatcher's to forget, and a
    // call that joins it meanwhile needs no second dispatcher.
    let gone = queue(&b, &bulk, &[4]);
    drop(gone);
    let (next, _next) = member(4, Deadline::none());
    let mut dead = Vec::new();
    let pushed = b.push(&bulk, next, |lane| {
        assert_queue_locked(&b);
        dead.push(lane);
    });
    assert!(matches!(pushed, Pushed::Joined), "the emptied group is joined, not started again");
    assert_eq!(dead, [Lane::Bulk]);
    assert_eq!(sealed(&b, &bulk), [4]);
}

#[test]
fn reclaiming_rows_reports_both_lanes_before_unlock_even_when_the_new_call_is_refused() {
    let (b, bulk, interactive) = (batcher(6, &[], 6), key(false), key(true));
    let live = queue(&b, &bulk, &[2]);
    drop(queue(&b, &bulk, &[2]));
    drop(queue(&b, &interactive, &[1, 1]));
    let (incoming, _waiting) = member(5, Deadline::none());
    let mut counts = [0, 0];
    let pushed = b.push(&interactive, incoming, |lane| {
        assert_queue_locked(&b);
        match lane {
            Lane::Bulk => counts[0] += 1,
            Lane::Interactive => counts[1] += 1,
            Lane::Direct => panic!("a queued call always has a lane"),
        }
    });
    assert!(matches!(pushed, Pushed::Full));
    assert_eq!(counts, [1, 2], "count calls, including a two-row call, once each");
    assert_eq!(b.queued_rows(), 2);
    assert_eq!(sealed(&b, &bulk), [2]);
    assert_eq!(b.queued_rows(), 0);
    drop(live);
}

#[test]
fn admits_keys_coded_requests_as_their_f32_write_and_keeps_their_spec() {
    use crate::proto::InferTensorContents;
    use crate::proto::infer_parameter::ParameterChoice;
    use crate::proto::model_infer_request::{InferInputTensor, InferRequestedOutputTensor};
    use crate::proto::{InferParameter, ModelInferRequest};
    use turbo::quantize::Quantization;

    let b = batcher(8, &[], 0);
    let text_req = |texts: &[&str], outputs: &[&str], ranges: Option<&[f32]>| {
        let mut inputs = vec![InferInputTensor {
            name: "texts".into(),
            datatype: "BYTES".into(),
            shape: vec![texts.len() as i64],
            contents: Some(InferTensorContents {
                bytes_contents: texts.iter().map(|t| t.as_bytes().to_vec()).collect(),
                ..Default::default()
            }),
            ..Default::default()
        }];
        if let Some(r) = ranges {
            inputs.push(InferInputTensor {
                name: "int8_ranges".into(),
                datatype: "FP32".into(),
                shape: vec![2, (r.len() / 2) as i64],
                contents: Some(InferTensorContents { fp32_contents: r.to_vec(), ..Default::default() }),
                ..Default::default()
            });
        }
        let outputs =
            outputs.iter().map(|n| InferRequestedOutputTensor { name: (*n).into(), ..Default::default() }).collect();
        ModelInferRequest { inputs, outputs, ..Default::default() }
    };

    let plain = admits_for(&b, TURBO_TASK_EMBED, &text_req(&["a"], &[], None), None).unwrap();
    assert!(plain.coded.is_none());
    assert_eq!(plain.rows, 1);

    let ub =
        admits_for(&b, TURBO_TASK_EMBED, &text_req(&["a", "b"], &["vectors", "vectors_ubinary"], None), None).unwrap();
    assert_eq!(ub.key, plain.key, "coded outputs stay out of the batch key");
    assert_eq!(ub.rows, 2);
    assert_eq!(
        ub.coded.as_ref().unwrap().outputs,
        [("vectors", Quantization::F32), ("vectors_ubinary", Quantization::UBinary)]
    );

    let i8 = admits_for(&b, TURBO_TASK_EMBED, &text_req(&["a"], &["vectors_int8"], Some(&[-1.0, 0.0, 1.0, 0.5])), None)
        .unwrap();
    assert_eq!(i8.key, plain.key, "a coded request's int8_ranges table stays out of the batch key");
    assert_eq!(i8.coded.as_ref().unwrap().int8_ranges.as_ref().unwrap().width, 2);

    // A single-output QUANTIZE_INT8 write carrying its own int8_ranges runs alone.
    let mut single_i8 = text_req(&["a"], &[], Some(&[-1.0, 0.0, 1.0, 0.5]));
    single_i8.parameters.insert(
        "quantization".into(),
        InferParameter { parameter_choice: Some(ParameterChoice::StringParam("QUANTIZE_INT8".into())) },
    );
    assert!(admits_for(&b, TURBO_TASK_EMBED, &single_i8, None).is_none());
}
