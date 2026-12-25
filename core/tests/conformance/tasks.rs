//! The conformance checks for the outputs besides pooled vectors: rerank
//! scores, extractive QA logits, token vectors and sparse term weights, on
//! the device TURBO_TEST_DEVICE names, at TURBO_TEST_PRECISION
//! (docs/conformance.md, Other outputs). A device whose backend does not
//! offer the task, or does not offer the range write that token vectors
//! and sparse terms are read through, is skipped with the reason. The
//! extractive QA, token vector and sparse checks run on the bundles
//! bundles.rs names: the small testdata bundle, and on a backend that
//! loads only compiled artifacts the bundle TURBO_TEST_BUNDLE names.

use std::path::Path;
use std::ptr;

use turbo::backend::TURBO_CAP_UNSUPPORTED;
use turbo::bundle::Bundle;
use turbo::head::Linear;
use turbo::mlm::MlmHead;
use turbo::qa::{ExtractiveQa, QaOptions, WindowLogits};
use turbo::safetensors::{Dtype, File};
use turbo::sparse::MaxLogPool;
use turbo::*;

use super::bundles::{QaBundle, encoder_bundles};
use super::scores::{decision, same_answer, same_order, scale, score_bound, scores_within};
use super::{device, device_backend, precision, turn};
use crate::common::conformance::tolerance;
use crate::common::*;
use crate::{qa_common, rerank_common};

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap()
}

/// Whether the device offers `task` at the session's precision; when it
/// does not, says so with the backend's reason.
fn offered(task: u32, check: &str) -> bool {
    let mut rt = ptr::null_mut();
    assert_eq!(unsafe { turbo_runtime_create(ptr::null(), &mut rt, ptr::null_mut()) }, 0);
    let mut cap: turbo_capability = unsafe { std::mem::zeroed() };
    cap.struct_size = size_of::<turbo_capability>() as u32;
    let mut err = new_error();
    let rc = unsafe { turbo_runtime_capability(rt, device(rt), task, precision(), &mut cap, &mut err) };
    unsafe { turbo_runtime_release(rt) };
    assert_eq!(rc, 0, "{:?}", failure(rc, &err));
    if cap.status == TURBO_CAP_UNSUPPORTED {
        println!("{check}: skipped: the {} backend does not offer it: {}", device_backend(), field(&cap.reason));
        return false;
    }
    true
}

/// `got` against `want` under the tolerance for `compute_dtype`, the
/// values taken as one vector: its cosine and, where the table bounds it,
/// the largest absolute difference. Returns both.
fn within(what: &str, got: &[f32], want: &[f32], compute_dtype: u32) -> (f64, f64) {
    let floor = tolerance(compute_dtype);
    assert_eq!(got.len(), want.len(), "{what}: values");
    let (c, d) = (cosine(got, want), max_abs_diff(got, want));
    assert!(c >= floor.min_cosine, "{what}: cosine {c} is under {}", floor.min_cosine);
    if let Some(most) = floor.max_abs_diff {
        assert!(d <= most, "{what}: max abs diff {d:e} is over {most:e}");
    }
    (c, d)
}

/// One line of `--nocapture` output: `count` of what was compared, and
/// the worst cosine and absolute difference among them.
fn report(what: &str, count: String, compute_dtype: u32, (c, d): (f64, f64)) {
    println!("  {what}: {count}, compute dtype {compute_dtype}, 1 - min cosine {:.3e}, max abs diff {d:.3e}", 1.0 - c);
}

/// One line of `--nocapture` output for a run of `count` scores: the
/// largest difference from the reference, as a fraction of the run's
/// scale, and the bound.
fn report_scores(what: &str, count: usize, compute_dtype: u32, d: f64, bound: f64) {
    println!(
        "  {what}: {count} scores, compute dtype {compute_dtype}, max diff {d:.3e} of the scale, bound {bound:.0e}"
    );
}

/// Rerank scores through turbo_rerank_write_pairs, one pair a write and
/// as many as the session takes, against the transformers scores of
/// testdata/tiny-rerank-reference.
#[test]
fn rerank_scores_match_upstream() {
    if !offered(TURBO_TASK_RERANK, "rerank_scores_match_upstream") {
        return;
    }
    let _turn = turn();
    let f = rerank_common::Fixture::new(root());
    let l = Loaded::load_on(&f.dir, device).unwrap_or_else(|e| panic!("{e:?}"));
    let s = Session::create(l.m, Some(&session_desc(0, 0, precision()))).unwrap_or_else(|e| panic!("{e:?}"));
    let si = s.info();
    let (cases, want) = (f.cases(), f.reference());
    let bound = score_bound(&device_backend(), si.compute_dtype);
    let opts = turbo_rerank_options {
        struct_size: size_of::<turbo_rerank_options>() as u32,
        query_tokens: 0,
        max_tokens: 0,
        stride: 0,
    };
    for per in [1, si.max_batch as usize] {
        let mut got = Vec::new();
        for group in cases.chunks(per) {
            let pairs: Vec<turbo_text_pair> =
                group.iter().map(|(q, p)| turbo_text_pair { query: text(q), passage: text(p) }).collect();
            let mut err = new_error();
            let rc = unsafe { turbo_rerank_write_pairs(s.0, pairs.as_ptr(), pairs.len() as u32, &opts, &mut err) };
            assert_eq!(rc, 0, "{:?}", failure(rc, &err));
            got.extend(s.run().unwrap_or_else(|e| panic!("{e:?}")).rows().into_iter().flatten());
        }
        let what = format!("rerank, {per} pairs a write");
        let d = scores_within(&what, &got, &want, bound);
        let margin = 2.0 * bound * scale(&want);
        let (compared, close) = same_order(&what, &got, &want, margin);
        // At F32 the bound is narrow enough that the small bundle's scores
        // are told apart; a check that compared nothing would say nothing.
        if si.compute_dtype == TURBO_DTYPE_F32 {
            assert!(compared > 0, "{what}: no two scores are far enough apart to compare");
        }
        report_scores(&what, got.len(), si.compute_dtype, d, bound);
        println!("    order: {compared} pairs as the reference ranks them, {close} too close to say");
    }
}

/// Extractive QA start and end logits for every window of every case,
/// one window a run and as many as the session takes, against the
/// transformers logits of testdata/tiny-qa-reference. The head runs where
/// the backend puts it (docs/extractive-qa.md).
#[test]
fn extractive_qa_logits_match_upstream() {
    let check = "extractive_qa_logits_match_upstream";
    if !offered(TURBO_TASK_EXTRACTIVE_QA, check) {
        assert!(
            device_backend() != "npu" || precision() == TURBO_PRECISION_EXACT,
            "the NPU must offer extractive QA at MODEL and FASTEST"
        );
        return;
    }
    let _turn = turn();
    for dir in encoder_bundles(check) {
        if dir == tiny_bundle() {
            qa_against_transformers();
        } else {
            qa_against_the_reference_encoder(&dir);
        }
    }
}

/// Capture the identity at model load. The QA session creates its own
/// runtime, where the same index can point to a different device.
fn load_qa_model(path: &Path) -> (Loaded, &'static str, u32) {
    let mut selected = None;
    let loaded = Loaded::load_on(path, |rt| {
        let index = device(rt);
        selected = Some(unsafe { runtime_device_identity(rt, index) }.unwrap());
        index
    })
    .unwrap_or_else(|e| panic!("{e:?}"));
    let (backend, ordinal) = selected.unwrap();
    (loaded, backend, ordinal)
}

fn open_qa(path: &Path, backend: &str, ordinal: u32, max_batch: u32) -> (ExtractiveQa, turbo_device_info) {
    let o = QaOptions {
        backend: Some(format!("{backend}:{ordinal}")),
        precision: precision(),
        max_batch,
        ..Default::default()
    };
    let qa = ExtractiveQa::open_with(path, &o).unwrap_or_else(|e| panic!("{e:?}"));
    let info = qa.device_info().unwrap();
    assert_eq!(field(&info.backend), backend);
    assert_eq!(info.ordinal, ordinal);
    (qa, info)
}

/// The tiny QA fixture against the transformers logits of
/// testdata/tiny-qa-reference.
fn qa_against_transformers() {
    let f = qa_common::Fixture::new(root());
    let bundle = Bundle::open(&f.dir).unwrap();
    let bytes = bundle.read_verified(&bundle.manifest.reference.file).unwrap();
    let want = File::parse("qa", &bytes).unwrap().get("logits", Dtype::F32, 2).unwrap().f32s();
    let cases: Vec<(&str, &str)> =
        bundle.manifest.reference.cases.iter().map(|c| (c.text.as_str(), c.context.as_deref().unwrap())).collect();
    // The compute dtype a session at this precision reports on the device.
    let (l, backend, ordinal) = load_qa_model(&f.dir);
    let dtype = Session::create(l.m, Some(&session_desc(0, 0, precision()))).unwrap().info().compute_dtype;
    drop(l);
    let bound = score_bound(backend, dtype);
    for max_batch in [1, 0] {
        let (mut qa, _) = open_qa(&f.dir, backend, ordinal, max_batch);
        let got = qa.logits_many(&cases).unwrap();
        let flat: Vec<f32> =
            got.iter().flatten().flat_map(|w| w.start.iter().zip(&w.end).flat_map(|(&s, &e)| [s, e])).collect();
        let what = format!("extractive QA, max_batch {max_batch}");
        let d = scores_within(&what, &flat, &want, bound);
        // The reference's logits in the device's windows, which hold the
        // same tokens in the same order.
        let (pairs, _) = want.as_chunks::<2>();
        let mut rest = pairs.iter();
        let margin = 4.0 * bound * scale(&want);
        let mut decided = 0;
        for (i, (windows, (_, context))) in got.iter().zip(&cases).enumerate() {
            let reference: Vec<WindowLogits> = windows
                .iter()
                .map(|w| {
                    let (start, end) = rest.by_ref().take(w.start.len()).map(|&[s, e]| (s, e)).unzip();
                    WindowLogits { start, end, ..w.clone() }
                })
                .collect();
            let (g, r) = (decision(context, windows), decision(context, &reference));
            decided += usize::from(same_answer(&format!("{what}, case {i}"), &g, &r, margin));
        }
        if dtype == TURBO_DTYPE_F32 {
            assert!(decided > 0, "{what}: no case's answer is clear enough to compare");
        }
        report_scores(&what, flat.len(), dtype, d, bound);
        println!(
            "    answers: {decided} of {} cases as the reference answers them, the rest too close to say",
            cases.len()
        );
    }
}

/// A QA bundle made from the named bundle (bundles.rs, QaBundle): the
/// device's start and end logits for every window of every case, one
/// window a run and as many as the session takes, against the seeded head
/// over the f64 encoder's states of the same windows. On an NPU asked for
/// the INPUT_EMBEDDINGS graph, which cannot carry the context's token
/// type and so is not in the bundle, the load is refused instead.
fn qa_against_the_reference_encoder(from: &Path) {
    let qa_bundle = QaBundle::from(from, root());
    if device_backend() == "npu" && std::env::var("TURBO_NPU_GRAPH_INPUT").is_ok_and(|v| v == "INPUT_EMBEDDINGS") {
        let f = Loaded::load_on(&qa_bundle.dir, device).err().expect("QA has no INPUT_EMBEDDINGS graph to load");
        assert!(f.is(status::BUNDLE_NO_ARTIFACT, "is not the INPUT_EMBEDDINGS asked for"), "{f:?}");
        println!("extractive QA over {}: INPUT_EMBEDDINGS refused: {}", from.display(), f.message);
        return;
    }
    let bundle = Bundle::open(&qa_bundle.dir).unwrap();
    let cases: Vec<(&str, &str)> =
        bundle.manifest.reference.cases.iter().map(|c| (c.text.as_str(), c.context.as_deref().unwrap())).collect();
    let (l, backend, ordinal) = load_qa_model(&qa_bundle.dir);
    if backend == "npu" {
        let m = &bundle.manifest;
        let ir = m.artifacts.iter().find(|a| a.format == manifest::Format::OpenvinoIr).expect("NPU QA needs an IR");
        let hash = model::artifact_sha256(m, ir);
        assert_eq!(field(&l.info().artifact_sha256), hash);
        println!("QA encoder: {} ({}x{}, sha256 {hash}), host span head", ir.name, ir.fixed_batch, ir.fixed_seq);
    }
    let dtype = Session::create(l.m, Some(&session_desc(0, 0, precision()))).unwrap().info().compute_dtype;
    drop(l);
    for max_batch in [1, 0] {
        let (mut qa, info) = open_qa(&qa_bundle.dir, backend, ordinal, max_batch);
        let device_name = field(&info.name);
        let got = qa.logits_many(&cases).unwrap();
        let lengths: Vec<usize> = got.iter().flatten().map(|w| w.start.len()).collect();
        assert_eq!(lengths, qa_bundle.lengths, "the windows and their tokens");
        let flat: Vec<f32> =
            got.iter().flatten().flat_map(|w| w.start.iter().zip(&w.end).flat_map(|(&s, &e)| [s, e])).collect();
        let what = format!("extractive QA over {}, max_batch {max_batch}, on {device_name}", from.display());
        let bound = score_bound(backend, dtype);
        let score_diff = scores_within(&what, &flat, &qa_bundle.logits, bound);
        report_scores(&what, flat.len(), dtype, score_diff, bound);
        let worst = within(&what, &flat, &qa_bundle.logits, dtype);
        report(&what, format!("{} windows, {} logits", lengths.len(), flat.len()), dtype, worst);
    }
}

/// The small bundle's reference cases that fit the session, with the
/// session and its tokenizer's pad id, for the checks that read every
/// token's final hidden state through turbo_embed_write_ranges.
struct TokenRun {
    loaded: Loaded,
    s: Session,
    compute_dtype: u32,
    cases: Vec<(Vec<i32>, Vec<f32>)>,
    pad: i32,
}

impl TokenRun {
    fn new(dir: &Path) -> TokenRun {
        let m: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
        let r = Reference::read(dir, &m);
        let loaded = Loaded::load_on(dir, device).unwrap_or_else(|e| panic!("{e:?}"));
        let mi = loaded.info();
        let mut desc = session_desc(0, 0, precision());
        desc.max_ranges = mi.max_batch * mi.max_seq;
        let s = Session::create(loaded.m, Some(&desc)).unwrap_or_else(|e| panic!("{e:?}"));
        let si = s.info();
        let cases: Vec<_> =
            r.ids.into_iter().zip(r.embeddings).filter(|(ids, _)| ids.len() <= si.max_seq as usize).collect();
        assert!(!cases.is_empty(), "{}: no reference case fits the session", dir.display());
        let pad = Tok::create(dir).unwrap().info().pad_id.max(0);
        TokenRun { loaded, s, compute_dtype: si.compute_dtype, cases, pad }
    }

    /// Every token's state of the `rows`, unnormalized and at full width,
    /// per row; or the failure of the write.
    fn states(&self, rows: &[Vec<i32>]) -> Result<Vec<Vec<Vec<f32>>>, Failure> {
        let t = Tokens::new(rows, self.pad);
        let ranges: Vec<turbo_token_range> = rows
            .iter()
            .enumerate()
            .flat_map(|(r, ids)| (0..ids.len() as u32).map(move |p| range(r as u32, p, p + 1)))
            .collect();
        let o = turbo_embed_options { normalize: TURBO_NORMALIZE_NONE, ..embed_options() };
        self.s.write_ranges(&t.batch(), &ranges, Some(&o))?;
        let mut flat = self.s.run()?.rows().into_iter();
        assert_eq!(flat.len(), ranges.len(), "one state per token range");
        Ok(rows.iter().map(|ids| flat.by_ref().take(ids.len()).collect()).collect())
    }

    /// The states of every case, one row a write and as many as the
    /// session takes; None, having said why, when the device does not
    /// offer the range write.
    fn all_states(&self, check: &str) -> Option<[Vec<Vec<Vec<f32>>>; 2]> {
        let rows: Vec<Vec<i32>> = self.cases.iter().map(|(ids, _)| ids.clone()).collect();
        let mut one = Vec::new();
        for r in &rows {
            match self.states(std::slice::from_ref(r)) {
                Ok(mut s) => one.push(s.remove(0)),
                Err(e) if e.code == status::UNSUPPORTED && device_backend() != "npu" => {
                    println!("{check}: skipped: the {} backend: {}", device_backend(), e.message);
                    return None;
                }
                Err(e) => panic!("{e:?}"),
            }
        }
        let max_batch = self.s.info().max_batch as usize;
        let full = rows.chunks(max_batch).flat_map(|g| self.states(g).unwrap_or_else(|e| panic!("{e:?}"))).collect();
        Some([one, full])
    }
}

/// The f64 encoder's last hidden states of `ids`, as f32.
fn plain_states(plain: &PlainBert, ids: &[i32]) -> Vec<Vec<f32>> {
    let (mask, types) = (vec![1; ids.len()], vec![0; ids.len()]);
    plain.hidden_states(ids, &mask, &types).iter().map(|r| r.iter().map(|&v| v as f32).collect()).collect()
}

/// Each range contains one live token, so there is no batch padding
/// in `states`. Pool the raw device outputs before applying normalization.
fn pool_states(states: &[Vec<f32>], pooling: u32, normalize: u32) -> Vec<f32> {
    let mut row = match pooling {
        TURBO_POOLING_CLS => states[0].clone(),
        TURBO_POOLING_LAST => states.last().unwrap().clone(),
        TURBO_POOLING_MEAN => {
            let mut mean = vec![0f32; states[0].len()];
            for state in states {
                mean.iter_mut().zip(state).for_each(|(m, v)| *m += v / states.len() as f32);
            }
            mean
        }
        _ => panic!("unknown model pooling {pooling}"),
    };
    match normalize {
        TURBO_NORMALIZE_NONE => {}
        TURBO_NORMALIZE_L2 => {
            let n = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
            row.iter_mut().for_each(|v| *v /= n);
        }
        _ => panic!("unknown model normalization {normalize}"),
    }
    row
}

#[test]
fn token_pooling_applies_the_model_normalization_after_pooling() {
    let states = [vec![6.0, 0.0], vec![1.0, 3.0], vec![5.0, 5.0], vec![0.0, 8.0]];
    for (pooling, raw, unit) in [
        (TURBO_POOLING_CLS, [6.0, 0.0], [1.0, 0.0]),
        (TURBO_POOLING_LAST, [0.0, 8.0], [0.0, 1.0]),
        (TURBO_POOLING_MEAN, [3.0, 4.0], [0.6, 0.8]),
    ] {
        assert_eq!(pool_states(&states, pooling, TURBO_NORMALIZE_NONE), raw);
        assert_eq!(pool_states(&states, pooling, TURBO_NORMALIZE_L2), unit);
    }
}

/// Token vectors: every token's final hidden state through
/// turbo_embed_write_ranges, against the f64 encoder over the bundle's
/// weights (common::PlainBert); and the model's pooling and normalization
/// of those states against the upstream sentence vector.
#[test]
fn token_vectors_match_the_reference_encoder_and_pool_to_upstream() {
    let check = "token_vectors_match_the_reference_encoder_and_pool_to_upstream";
    for dir in encoder_bundles(check) {
        token_vectors_of(&dir, check);
    }
}

fn token_vectors_of(dir: &Path, check: &str) {
    let _turn = turn();
    let run = TokenRun::new(dir);
    let Some(ways) = run.all_states(check) else { return };
    let plain = PlainBert::new(dir);
    let dt = run.compute_dtype;
    let model = run.loaded.info();
    for (way, states) in ["one row a write", "full batches"].iter().zip(&ways) {
        let (mut tokens, mut pooled) = ((1.0f64, 0.0f64), (1.0f64, 0.0f64));
        for (i, ((ids, upstream), got)) in run.cases.iter().zip(states).enumerate() {
            for (p, (g, w)) in got.iter().zip(plain_states(&plain, ids)).enumerate() {
                let (c, d) = within(&format!("{way}, case {i}, token {p}"), g, &w, dt);
                tokens = (tokens.0.min(c), tokens.1.max(d));
            }
            let row = pool_states(got, model.pooling, model.normalize);
            let (c, d) = within(&format!("{way}, case {i}, pooled"), &row, upstream, dt);
            pooled = (pooled.0.min(c), pooled.1.max(d));
        }
        report(
            &format!("token vectors of {}, {way}", dir.display()),
            format!("{} tokens", states.iter().map(Vec::len).sum::<usize>()),
            dt,
            tokens,
        );
        report(
            &format!("token vectors pooled of {}, {way}", dir.display()),
            format!("{} rows", states.len()),
            dt,
            pooled,
        );
    }
}

/// An MLM head on the bundle's hidden width, its decoder tied to the word
/// embeddings as BERT ties it, with seeded transform values: the bundles
/// have no trained head, and the head's arithmetic is held to numpy in
/// core/tests/mlm.rs. The transform's values are spread out, not a ramp:
/// a ramp makes every output of the transform nearly the same, and the
/// layer norm after it then magnifies the encoder's last-bit differences
/// (on a 384-wide encoder, four times past the bound).
fn tiny_mlm_head(dir: &Path) -> MlmHead {
    let m: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    let raw = super::bundles::raw_artifact(&m).unwrap();
    let st = St::read(&dir.join(m["artifacts"][raw]["files"][0].as_str().unwrap()));
    let word = format!("{}embeddings.word_embeddings.weight", encoder_prefix(&m["artifacts"][raw]));
    let shape = st.shape(&word);
    let (vocab, hidden) = (shape[0], shape[1]);
    let line = |lo: f32, hi: f32, n: usize| -> Vec<f32> {
        (0..n).map(|i| lo + (hi - lo) * i as f32 / (n - 1) as f32).collect()
    };
    MlmHead::new(
        hidden,
        vocab,
        Linear::new(hidden, hidden, spread(hidden * hidden, 2.0 / (hidden as f32).sqrt()), line(-0.1, 0.1, hidden))
            .unwrap(),
        vec![1.0; hidden],
        vec![0.0; hidden],
        1e-12,
        Linear::new(hidden, vocab, st.f32s(&word), line(-0.05, 0.05, vocab)).unwrap(),
    )
}

/// `n` seeded values in [-scale/2, scale/2), with no run of them in order.
fn spread(n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|k| ((k * 7919 % 1009) as f32 / 1009.0 - 0.5) * scale).collect()
}

/// The SPLADE max-log pool of `states` through `head`.
fn sparse_weights(head: &MlmHead, states: &[Vec<f32>]) -> Vec<f32> {
    let mut pool = MaxLogPool::new(head.vocab);
    for s in states {
        pool.observe(&head.logits(s).unwrap()).unwrap();
    }
    pool.weights()
}

/// Sparse term weights: the device's token states through the MLM head
/// and the max-log pool on the host (as turbo-embed's sparse encoder
/// reads them), against the same head and pool over the f64 encoder's
/// states.
#[test]
fn sparse_weights_match_the_reference_encoder() {
    let check = "sparse_weights_match_the_reference_encoder";
    for dir in encoder_bundles(check) {
        sparse_weights_of(&dir, check);
    }
}

fn sparse_weights_of(dir: &Path, check: &str) {
    let _turn = turn();
    let run = TokenRun::new(dir);
    let Some(ways) = run.all_states(check) else { return };
    let (plain, head) = (PlainBert::new(dir), tiny_mlm_head(dir));
    let want: Vec<Vec<f32>> =
        run.cases.iter().map(|(ids, _)| sparse_weights(&head, &plain_states(&plain, ids))).collect();
    for (way, states) in ["one row a write", "full batches"].iter().zip(&ways) {
        let mut worst = (1.0f64, 0.0f64);
        for (i, (got, w)) in states.iter().zip(&want).enumerate() {
            let got = sparse_weights(&head, got);
            assert!(w.iter().any(|&v| v > 0.0), "case {i}: the reference has no term");
            let (c, d) = within(&format!("sparse, {way}, case {i}"), &got, w, run.compute_dtype);
            worst = (worst.0.min(c), worst.1.max(d));
        }
        report(
            &format!("sparse weights of {}, {way}", dir.display()),
            format!("{} rows of {} terms", want.len(), head.vocab),
            run.compute_dtype,
            worst,
        );
    }
}
