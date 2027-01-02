//! Coded ModelInfer requests (`vectors_int8`, `vectors_ubinary`) joining F32
//! request batches: shared forward passes, byte-for-byte parity with
//! unbatched runs, per-member table isolation, and check-order preservation.

use std::time::Duration;

use tonic::Code;

use crate::request_batching::common::*;
use crate::request_batching::support::*;

/// Per-dimension minimums, then maximums, across the F32 rows of `resp`.
fn ranges_from(resp: &turbo_kserve::proto::ModelInferResponse) -> Vec<f32> {
    let dim = resp.outputs[0].shape[1] as usize;
    let floats: Vec<f32> =
        resp.raw_output_contents[0].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let rows: Vec<&[f32]> = floats.chunks_exact(dim).collect();
    let min = (0..dim).map(|d| rows.iter().map(|r| r[d]).fold(f32::INFINITY, f32::min));
    let max = (0..dim).map(|d| rows.iter().map(|r| r[d]).fold(f32::NEG_INFINITY, f32::max));
    min.chain(max).collect()
}

async fn sample_ranges() -> (usize, Vec<f32>) {
    let probe = alone(&tiny(), 0, &[embed("probe", &["The quick brown fox", "reset a password", "a"], &[])]).await;
    let resp = probe[0].as_ref().unwrap();
    let dim = resp.outputs[0].shape[1] as usize;
    (dim, ranges_from(resp))
}

/// Plain F32 calls and coded calls (`["vectors", "vectors_int8",
/// "vectors_ubinary"]`, `["vectors_ubinary"]`, `["vectors_int8"]` with
/// distinct per-call range tables, typed and raw) share one F32 forward
/// pass, and every output tensor and response parameter matches the
/// unbatched call byte for byte.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn coded_calls_share_one_f32_pass_with_plain_calls_and_answer_byte_for_byte() {
    let (dim, ranges_a) = sample_ranges().await;
    let mut ranges_b = vec![-0.25f32; dim];
    ranges_b.resize(2 * dim, 0.25f32);
    let long = "word ".repeat(50);
    let cut = [("max_tokens", int(8))];
    let reqs = vec![
        embed("plain-default", &["first plain text"], &cut),
        with_outputs(embed("plain-named", &["named vectors", "second row"], &cut), &["vectors"]),
        with_outputs(
            with_ranges(embed("all-three", &["short", long.as_str()], &cut), &ranges_a, false),
            &["vectors", "vectors_int8", "vectors_ubinary"],
        ),
        with_outputs(embed("ubinary-only", &["packed sign bits alone"], &cut), &["vectors_ubinary"]),
        with_outputs(
            with_ranges(embed("int8-only-b", &["second table", "another row"], &cut), &ranges_b, false),
            &["vectors_int8"],
        ),
        with_outputs(
            with_ranges(raw_embed("raw-reordered", &["raw input contents"], &cut), &ranges_a, true),
            &["vectors_ubinary", "vectors", "vectors_int8"],
        ),
    ];
    let total_rows = 9;
    let reference = alone_detailed(&tiny(), &reqs).await;
    assert!(reference.iter().all(Result::is_ok), "{reference:?}");
    assert_eq!(reference[0].as_ref().unwrap().parameters["truncated_rows"], int(0));
    assert_eq!(reference[2].as_ref().unwrap().parameters["truncated_rows"], int(1));

    let s = serve_model(&tiny(), 1, 0, vec![batching(Duration::from_millis(300))]).await;
    let batched = together_sealed(&s, &reqs, total_rows).await;
    for ((b, a), req) in batched.iter().zip(&reference).zip(&reqs) {
        assert_same_detailed(b, a, &req.id);
    }
    assert_eq!(passes(&s), 1.0, "plain and coded calls shared one F32 pass");
    assert_eq!(model_metric(&s, "turbo_kserve_batch_size_sum", ""), total_rows as f64);
    assert_eq!(model_metric(&s, "turbo_kserve_model_batch_requests_sum", ""), reqs.len() as f64);
    assert_eq!(model_metric(&s, "turbo_kserve_model_batch_requests_count", ""), 1.0);
    s.stop().await;
}

/// Explicit `QUANTIZE_NONE` plain and coded calls coalesce into one pass of
/// their own, distinct from `QUANTIZE_MODEL` calls.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn coded_calls_with_quantize_none_batch_with_plain_quantize_none() {
    let none = [("quantization", string("QUANTIZE_NONE"))];
    let reqs = vec![
        embed("plain-none", &["explicit f32"], &none),
        with_outputs(embed("coded-none", &["coded explicit f32", "row two"], &none), &["vectors", "vectors_ubinary"]),
        embed("plain-model", &["default f32"], &[]),
        with_outputs(embed("coded-model", &["coded default f32"], &[]), &["vectors_ubinary"]),
    ];
    let reference = alone_detailed(&tiny(), &reqs).await;
    assert!(reference.iter().all(Result::is_ok), "{reference:?}");

    let s = serve_model(&tiny(), 1, 0, vec![batching(Duration::from_millis(300))]).await;
    let batched = together_sealed(&s, &reqs, 5).await;
    for ((b, a), req) in batched.iter().zip(&reference).zip(&reqs) {
        assert_same_detailed(b, a, &req.id);
    }
    assert_eq!(passes(&s), 2.0, "one pass for QUANTIZE_NONE and one for QUANTIZE_MODEL");
    s.stop().await;
}

/// A coded call whose `int8_ranges` fails pre-write width or post-write
/// presence/value checks fails that call alone with the unbatched field and
/// message, while plain F32 and valid coded calls in the same sealed batch
/// still succeed cleanly.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_refused_coded_table_leaves_plain_and_valid_coded_batchmates_intact() {
    let (dim, ranges) = sample_ranges().await;
    let mut upside_down = ranges.clone();
    upside_down.swap(0, dim);
    let reqs = vec![
        embed("plain-ok", &["valid plain f32"], &[]),
        with_outputs(embed("missing-table", &["needs ranges"], &[]), &["vectors", "vectors_int8"]),
        with_outputs(with_ranges(embed("stray-table", &["stray ranges"], &[]), &ranges, false), &["vectors_ubinary"]),
        with_outputs(with_ranges(embed("upside-down", &["min over max"], &[]), &upside_down, false), &["vectors_int8"]),
        with_outputs(
            with_ranges(embed("narrow-table", &["wrong width"], &[]), &ranges[..dim], false),
            &["vectors_int8"],
        ),
        with_outputs(embed("coded-ok", &["valid ubinary", "second row"], &[]), &["vectors", "vectors_ubinary"]),
    ];
    let reference = alone_detailed(&tiny(), &reqs).await;
    assert!(reference[0].is_ok() && reference[5].is_ok());
    for bad in &reference[1..5] {
        let (code, turbo_code, field, _) = bad.as_ref().unwrap_err();
        assert_eq!((*code, *turbo_code, *field), (Code::InvalidArgument, 256, 8));
    }

    let s = serve_model(&tiny(), 1, 0, vec![batching(Duration::from_millis(300))]).await;
    let batched = together_sealed(&s, &reqs, 7).await;
    for ((b, a), req) in batched.iter().zip(&reference).zip(&reqs) {
        assert_same_detailed(b, a, &req.id);
    }
    assert_eq!(passes(&s), 2.0, "only the two valid calls ran the encoder");
    s.stop().await;
}

/// On a batching model, table width is still checked before the write and
/// table presence/values after the write's own option checks, with zero
/// encoder passes on refusal.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn batched_coded_table_checks_keep_the_unbatched_order_before_and_after_the_write() {
    let (dim, ranges) = sample_ranges().await;
    let tight = [("max_tokens", int(1))];
    let reqs = vec![
        with_outputs(embed("missing", &["a"], &tight), &["vectors", "vectors_int8"]),
        with_outputs(with_ranges(embed("stray", &["a"], &tight), &ranges, false), &["vectors", "vectors_ubinary"]),
        with_outputs(with_ranges(embed("narrow", &["a"], &tight), &ranges[..dim], false), &["vectors", "vectors_int8"]),
    ];
    let reference = alone_detailed(&tiny(), &reqs).await;
    assert_eq!(reference[0].as_ref().unwrap_err().2, 2, "write check (field 2) precedes missing-table check");
    assert_eq!(reference[1].as_ref().unwrap_err().2, 2, "write check (field 2) precedes stray-table check");
    assert_eq!(reference[2].as_ref().unwrap_err().2, 8, "width check (field 8) precedes write check");

    let s = serve_model(&tiny(), 1, 0, vec![batching(Duration::from_millis(20))]).await;
    let k = kserve(&s).await;
    for (req, want) in reqs.iter().zip(&reference) {
        let got = call_detailed(k.clone(), req.clone()).await;
        assert_same_detailed(&got, want, &req.id);
    }
    assert_eq!(passes(&s), 0.0, "no refused coded call ran the encoder");
    s.stop().await;
}
