//! The core bundle's sessions and rows (#2915), on the tiny DeBERTa-v2
//! bundle of testdata through the CPU backend: calls at the same time take
//! a session each, the rows of one run are the rows run alone, and a limit
//! over the bundle's is refused.

use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use turbo_analysis::{Annotator, Document, Error, Key, ModelRef, Span, Spans, View};
use turbo_analysis_embed::encoder::test_frames::with_frames;
use turbo_analysis_layers::{Sentences, Tokens};
use turbo_scratch::Scratch;

use super::*;
use crate::{Config, Decode, ExtractionSchema, GlinerAnnotator, Model};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn options(max_batch: u32) -> EncoderOptions {
    EncoderOptions { max_batch, cpu_threads: 1, ..EncoderOptions::default() }
}

fn table(o: &EncoderOptions) -> Result<(Table, turbo::deberta::Config), turbo::status::Error> {
    let snapshot = BundleSnapshot::open(&root().join("testdata/tiny-deberta-bundle"))?;
    Table::open(&snapshot, o, None)
}

/// An input of `words` words after one prompt, its ids from `seed` on.
fn input(words: usize, seed: u32) -> PackedInput {
    PackedInput {
        ids: (0..words as u32 + 4).map(|i| 1000 + seed + i).collect(),
        prompts: vec![1],
        words: (3..3 + words).collect(),
    }
}

fn states(table: &Table, packed: &[&PackedInput]) -> Vec<f32> {
    let mut out = Vec::new();
    table.states(packed, &mut out).unwrap();
    out
}

/// Whether a call encodes while another caller holds a session, and what
/// it read. A call that has to wait is given half a second to show it.
fn encodes_beside_a_held_session(table: &Table, p: &PackedInput) -> Option<Vec<f32>> {
    let (inside, is_inside) = mpsc::channel();
    let (release, released) = mpsc::channel::<()>();
    let (done, is_done) = mpsc::channel();
    let patience = if table.runs.len() > 1 { Duration::from_secs(120) } else { Duration::from_millis(500) };
    std::thread::scope(|scope| {
        scope.spawn(move || {
            table.runs.with_run(|_| {
                inside.send(()).unwrap();
                released.recv().unwrap();
            })
        });
        is_inside.recv().unwrap();
        scope.spawn(move || done.send(states(table, &[p])).unwrap());
        let read = is_done.recv_timeout(patience).ok();
        release.send(()).unwrap();
        read
    })
}

#[test]
fn a_call_waits_for_the_one_session_and_encodes_beside_a_second() {
    let p = input(6, 0);
    let (mut table, _) = table(&options(0)).unwrap();
    let alone = states(&table, &[&p]);
    assert_eq!(table.session_statuses().len(), 1);
    assert_eq!(encodes_beside_a_held_session(&table, &p), None, "one session: the second call waits for it");

    table.open_sessions(2).unwrap();
    assert_eq!(table.session_statuses().len(), 2);
    let beside = encodes_beside_a_held_session(&table, &p).expect("two sessions: the second call does not wait");
    assert_eq!(beside, alone, "a second session reads what the first reads");
    // Asking for no more than there are makes none.
    table.open_sessions(1).unwrap();
    assert_eq!(table.session_statuses().len(), 2);
    assert!(table.session_statuses().iter().all(|s| !s.active && !s.poisoned));
}

#[test]
fn the_rows_of_one_run_are_the_rows_run_alone() {
    let (one, _) = table(&options(0)).unwrap();
    assert_eq!(one.max_batch(), 1, "max_batch 0 is one row a run");
    let (four, _) = table(&options(4)).unwrap();
    assert_eq!(four.max_batch(), 4);
    // Rows of different lengths, so every row but the longest is padded.
    let inputs = [input(3, 0), input(40, 100), input(1, 200), input(17, 300)];
    let packed: Vec<&PackedInput> = inputs.iter().collect();
    let together = states(&four, &packed);
    let alone: Vec<f32> = packed.iter().flat_map(|p| states(&one, &[p])).collect();
    assert_eq!(together.len(), alone.len());
    let worst = together.iter().zip(&alone).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(worst < 1e-5, "rows of one run differ from the rows alone by {worst:e}");
    four.runs.with_run(|run| assert_eq!(run.rows.len(), 4, "the four inputs were one run"));

    let e = one.states(&packed, &mut Vec::new()).unwrap_err();
    assert!(e.detail.contains("4 rows over max_batch 1"), "{e}");
}

#[test]
fn a_limit_over_the_bundles_is_refused_and_a_lower_one_is_the_sessions() {
    // The tiny bundle takes 8 rows of 128 tokens.
    let over = |o: EncoderOptions| table(&o).err().expect("over the bundle's limit");
    let e = over(EncoderOptions { max_seq: 129, ..options(0) });
    assert_eq!((e.code, e.field), (turbo::status::UNSUPPORTED_OPTION, 2), "{e}");
    assert!(e.message.contains("max_seq 129 is over the model's 128"), "{e}");
    let e = over(options(9));
    assert_eq!((e.code, e.field), (turbo::status::UNSUPPORTED_OPTION, 1), "{e}");
    assert!(e.message.contains("max_batch 9 is over the model's 8"), "{e}");

    let (lower, config) = table(&EncoderOptions { max_seq: 64, ..options(0) }).unwrap();
    assert_eq!(config.max_sequence, 64, "the session's sequence is the encoder's longest");
    assert_eq!((lower.model_max_seq, lower.placement.max_seq), (128, 64));
    let err = lower.states(&[&input(80, 0)], &mut Vec::new()).unwrap_err();
    assert!(err.detail.contains("84 tokens over max_seq 64"), "{err}");
}

/// The rows and the first row's ids, so a refusal can be checked against
/// the run a valid call left.
fn run_snapshot(table: &Table) -> (u32, Vec<(u32, u32, u32)>, Vec<i32>) {
    table.runs.with_run(|run| {
        let ids = if run.rows.is_empty() { Vec::new() } else { run.rows.row(0).0.to_vec() };
        let ranges = run.ranges.iter().map(|r| (r.row, r.start, r.end)).collect();
        (run.rows.len(), ranges, ids)
    })
}

/// `Rows::push` accepts a row of exactly its stride and panics one token
/// past it. The guard uses that same bound, before the first push: a later
/// over-long row leaves the caller's buffer and the previous run as they
/// were, and a valid call after the refusal matches a fresh encoder.
/// Removing the guard panics in `Rows::push` on the 65-token row.
#[test]
fn an_exact_stride_is_accepted_and_a_later_over_long_row_changes_nothing() {
    let options = EncoderOptions { max_seq: 64, ..options(4) };
    let (loaded, _) = table(&options).unwrap();
    let (fresh, _) = table(&options).unwrap();
    let exact = input(60, 0);
    let one_past = input(61, 7);
    let short = input(3, 1);
    assert_eq!((exact.ids.len(), one_past.ids.len()), (64, 65));

    let mut out = Vec::new();
    loaded.states(&[&exact], &mut out).unwrap();
    let mut alone = Vec::new();
    fresh.states(&[&exact], &mut alone).unwrap();
    assert_eq!(out, alone, "a row of the stride encodes as a fresh encoder");
    assert_eq!(run_snapshot(&loaded).0, 1);
    let kept = out.clone();
    let before = run_snapshot(&loaded);

    let err = loaded.states(&[&short, &one_past], &mut out).unwrap_err();
    assert!(err.detail.contains("65 tokens over max_seq 64"), "{err}");
    assert_eq!(out, kept, "the caller's buffer stays");
    assert_eq!(run_snapshot(&loaded), before, "the run stays, with no earlier row of this call pushed");
    assert!(loaded.session_statuses().iter().all(|s| !s.active && !s.poisoned));

    out.clear();
    loaded.states(&[&exact], &mut out).unwrap();
    assert_eq!(out, alone, "a valid call after a refusal matches a fresh encoder");
}

/// The heads fixture over the tiny encoder of width 32, its marker ids
/// past the SentencePiece model's pieces and inside the encoder's
/// vocabulary.
fn model_at(max_batch: u32, max_seq: u32, sessions: u32) -> Model {
    model_of(&root().join("testdata/tiny-deberta-bundle"), max_batch, max_seq, sessions)
}

/// As `model_at`, over the encoder bundle at `dir`.
fn model_of(dir: &Path, max_batch: u32, max_seq: u32, sessions: u32) -> Model {
    let config = Config {
        hidden: 16,
        projection_factor: 4,
        prompt_factor: 4,
        out_project_mlp: true,
        token_level: false,
        prompt_projection: true,
        max_width: 3,
        entity_token: 30000,
        separator_token: 30001,
        cls_token: 101,
        eos_token: 102,
    };
    let spm = std::fs::read(root().join("testdata/sentencepiece/unigram-identity.model")).unwrap();
    let identity = ModelRef { id: "turboembed/tiny-deberta".into(), revision: "1".into(), sha256: String::new() };
    let heads = include_bytes!("../tests/fixtures/heads.safetensors");
    let o = EncoderOptions { max_batch, max_seq, cpu_threads: 1, ..EncoderOptions::default() };
    Model::open_on(dir, &o, config, heads, &spm, identity).unwrap().with_sessions(sessions).unwrap()
}

fn model(max_batch: u32, sessions: u32) -> Model {
    model_at(max_batch, 0, sessions)
}

/// Byte spans are the token spans they name, on character boundaries of
/// the view.
fn spans_are_token_bytes(view: &View, tokens: &Tokens, entities: &turbo_analysis_layers::Entities) {
    let text = view.text();
    let (ss, se) = entities.spans.columns();
    let (ts, te) = tokens.spans.columns();
    assert_eq!(entities.tokens.len(), ss.len());
    for (i, range) in entities.tokens.iter().enumerate() {
        let (s, e) = (range.start.get(), range.end.get());
        assert!(s < e && e <= ts.len(), "token range {s}..{e} of {}", ts.len());
        assert_eq!((ss[i], se[i]), (ts[s], te[e - 1]));
        assert!(text.is_char_boundary(ss[i] as usize) && text.is_char_boundary(se[i] as usize));
        assert!(text.get(ss[i] as usize..se[i] as usize).is_some());
    }
}

/// The rows each session's last run took.
fn last_runs(model: &Model) -> Vec<u32> {
    let crate::Backend::Table(table, _) = &model.encoder else { panic!("a core bundle") };
    (0..table.runs.len()).map(|_| table.runs.with_run(|run| run.rows.len())).collect()
}

#[test]
fn a_long_documents_windows_go_through_the_encoder_together() {
    let text = "Alice visited Paris in May and Bob met Carol near Lake Geneva before the long winter .".repeat(40);
    let doc = Document::new(text.trim_end());
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let mut spans = Spans::new(view.id());
    let mut at = 0u32;
    for word in view.text().split(' ') {
        spans.push(Span::new(at, at + word.len() as u32));
        at += word.len() as u32 + 1;
    }
    let tokens = Tokens { spans, sentence: None };
    let schema = ExtractionSchema::new(vec!["person".into(), "place".into()], 0.0, Decode::Flat).unwrap();

    let (alone, together) = (Arc::new(model(0, 1)), Arc::new(model(4, 1)));
    assert_eq!((alone.batch_limit(), together.batch_limit()), (1, 4));
    let windows = crate::window::pack_windows(&alone, &schema, view, &tokens, None).map_err(String::from).unwrap();
    let last = (windows.len() - 1) % 4 + 1;
    assert!(windows.len() > 4 && last > 1, "{} windows: a full run and a part of one", windows.len());

    let annotate = |model: &Arc<Model>| {
        GlinerAnnotator::new(Arc::clone(model), schema.clone()).annotate((view, &tokens, None)).unwrap()
    };
    let ((want, want_logits), (got, got_logits)) = (annotate(&alone), annotate(&together));
    assert!(!want.tokens.is_empty());
    assert_eq!((want.spans.columns(), &want.tokens, &want.kind), (got.spans.columns(), &got.tokens, &got.kind));
    spans_are_token_bytes(view, &tokens, &want);
    spans_are_token_bytes(view, &tokens, &got);
    for (a, b) in want_logits.logits.iter().zip(&got_logits.logits) {
        assert!((a - b).abs() < 1e-4, "logit {a} alone, {b} in a run of rows");
    }
    assert_eq!(last_runs(&alone), [1], "one row a run");
    assert_eq!(last_runs(&together), [last as u32], "the last run took the windows left over, together");
}

fn word_tokens(view: &View, one_sentence: bool) -> (Tokens, Option<Sentences>) {
    let mut spans = Spans::new(view.id());
    let mut at = 0u32;
    for word in view.text().split(' ') {
        spans.push(Span::new(at, at + word.len() as u32));
        at += word.len() as u32 + 1;
    }
    let sentences = one_sentence.then(|| {
        let mut s = Spans::new(view.id());
        s.push(Span::new(0, view.text().len() as u32));
        Sentences { spans: s }
    });
    (Tokens { spans, sentence: None }, sentences)
}

/// `max_seq` below the bundle's is the sequence windows are packed to. A
/// sentence that does not fit is refused with the limit, and a document
/// that fits keeps byte spans on its tokens. `sessions` 0 leaves the one
/// session `open` made.
#[test]
fn a_max_seq_shorter_than_a_window_is_refused_and_a_fitting_span_round_trips() {
    let schema = ExtractionSchema::new(vec!["person".into(), "place".into()], 0.0, Decode::Flat).unwrap();
    let short = Arc::new(model_at(4, 48, 0));
    assert_eq!(short.encoder_session_statuses().len(), 1, "sessions 0 leaves the one session");
    assert_eq!((short.context_limit(), short.model_max_seq(), short.batch_limit()), (48, 128, 4));

    let fit = Document::new("Ann met Bob in Paris.");
    let fit_view = fit.require(&Key::<View>::DEFAULT).unwrap();
    let (fit_tokens, _) = word_tokens(fit_view, false);
    let (entities, _) =
        GlinerAnnotator::new(Arc::clone(&short), schema.clone()).annotate((fit_view, &fit_tokens, None)).unwrap();
    assert!(!entities.tokens.is_empty());
    spans_are_token_bytes(fit_view, &fit_tokens, &entities);

    let long_text = "aa ".repeat(80);
    let long = Document::new(long_text.trim_end());
    let long_view = long.require(&Key::<View>::DEFAULT).unwrap();
    let (long_tokens, sentences) = word_tokens(long_view, true);
    let annotated = GlinerAnnotator::new(short, schema).annotate((long_view, &long_tokens, sentences.as_ref()));
    let Err(err) = annotated else { panic!("a sentence past max_seq") };
    let Error::OverLimit { annotator, limit, max, got } = err else { panic!("{err}") };
    assert_eq!((annotator, limit, max), ("turbo:gliner", "encoder max_sequence", 48));
    assert!(got > max, "{got} over {max}");
}

/// An artifact compiled for one length, as an accelerator's is, is the
/// sequence windows are packed to when the caller names none. A longer
/// document is read whole, in several windows, and no window is longer.
#[test]
fn a_document_over_the_artifacts_frame_is_read_in_windows() {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-gliner-frame-{}", std::process::id())));
    let source = root().join("testdata/tiny-deberta-bundle");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(source.join("manifest.json")).unwrap()).unwrap();
    for file in manifest["files"].as_array().unwrap() {
        let path = file["path"].as_str().unwrap();
        std::fs::create_dir_all(dir.join(path).parent().unwrap()).unwrap();
        std::fs::copy(source.join(path), dir.join(path)).unwrap();
    }
    manifest["artifacts"][0]["fixed_seq"] = 48.into();
    manifest["artifacts"][0]["fixed_batch"] = 1.into();
    std::fs::write(dir.join("manifest.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();
    let framed = Arc::new(model_of(&dir, 0, 0, 0));
    assert_eq!((framed.context_limit(), framed.model_max_seq()), (48, 48));

    let schema = ExtractionSchema::new(vec!["person".into(), "place".into()], 0.0, Decode::Flat).unwrap();
    let long = Document::new("aa ".repeat(200).trim_end());
    let view = long.require(&Key::<View>::DEFAULT).unwrap();
    let (tokens, _) = word_tokens(view, false);
    let windows = crate::window::pack_windows(&framed, &schema, view, &tokens, None).unwrap();
    assert!(windows.len() > 4, "{} windows", windows.len());
    assert!(windows.iter().all(|w| w.packed.ids.len() <= 48));
    let read: std::collections::BTreeSet<usize> = windows.iter().flat_map(|w| w.tokens.clone()).collect();
    assert_eq!(read.into_iter().collect::<Vec<_>>(), (0..200).collect::<Vec<_>>(), "every word is in a window");
    let (entities, _) = GlinerAnnotator::new(framed, schema).annotate((view, &tokens, None)).unwrap();
    spans_are_token_bytes(view, &tokens, &entities);
    let last = entities.tokens.iter().map(|t| t.end.get()).max().unwrap();
    assert!(last > 100, "an entity past the first windows, not {last}");
}

/// Two loaded bundles do not share a session list: holding one of the
/// first still leaves the second free to encode its own rows.
#[test]
fn two_bundles_keep_their_own_sessions() {
    let (mut first, _) = table(&options(1)).unwrap();
    let (second, _) = table(&options(4)).unwrap();
    first.open_sessions(2).unwrap();
    let mut second = second;
    second.open_sessions(8).unwrap();
    assert_eq!((first.session_statuses().len(), second.session_statuses().len()), (2, 8));

    let inputs = [input(2, 0), input(3, 10), input(4, 20), input(5, 30)];
    let packed: Vec<&PackedInput> = inputs.iter().collect();
    let (inside, is_inside) = mpsc::channel();
    let (release, released) = mpsc::channel::<()>();
    let first_runs = &first.runs;
    std::thread::scope(|scope| {
        scope.spawn(move || {
            first_runs.with_run(|_| {
                inside.send(()).unwrap();
                released.recv().unwrap();
            });
        });
        is_inside.recv().unwrap();
        let read = states(&second, &packed);
        assert_eq!(read.len() % second.width, 0);
        assert!(!read.is_empty());
        second.runs.with_run(|run| assert_eq!(run.rows.len(), 4, "the second bundle took four rows"));
        release.send(()).unwrap();
    });
    assert!(encodes_beside_a_held_session(&first, &input(4, 1)).is_some());
    assert!(first.session_statuses().iter().chain(second.session_statuses().iter()).all(|s| !s.active));
}

#[path = "device_documents_tests.rs"]
mod documents;

/// The model with `sessions` sessions, its encoder runs failing from the
/// `runs`-th one on with `code`.
fn failing(sessions: u32, runs: usize, code: i32) -> Model {
    let model = model(1, sessions);
    let crate::Backend::Table(table, _) = &model.encoder else { panic!("a core bundle") };
    *table.fault.lock().unwrap() = Some((runs, code));
    model
}

#[test]
fn a_warm_run_reads_the_states_a_call_reads() {
    let (table, _) = table(&options(2)).unwrap();
    let p = input(3, 7);
    assert_eq!(table.warm(&p).unwrap(), states(&table, &[&p]));
}

#[test]
fn the_warm_pass_runs_the_encoder_once_a_session_and_never_after() {
    // As many runs succeed as there are sessions: a further encoder run,
    // one the heads' errors would flatten to INTERNAL, would fail it.
    for sessions in [1, 2] {
        failing(sessions, sessions as usize, turbo::status::DEVICE_UNAVAILABLE).warm().unwrap();
    }
}

/// An encoder compiled at several lengths runs at each of them, on every
/// session, so that no call is the first at its length.
#[test]
fn the_warm_pass_runs_every_length_on_every_session() {
    let model = model(1, 2);
    let ran = with_frames(&[16, 64, 128], || model.warm().unwrap());
    assert_eq!(ran.len(), 6, "{ran:?}");
    assert!(ran.chunks(3).all(|session| session[0] <= 16 && session[1..] == [64, 128]), "{ran:?}");
}

/// What a call hands back beside a failure is whole runs, those before the
/// one that failed: the runner takes the next one for the failed run. So a
/// window the heads fail on takes its run's earlier windows with it, and
/// one that does not fit is refused at its own run, not before the first.
#[test]
fn a_failed_call_gives_the_whole_runs_before_the_failure() {
    let schema = ExtractionSchema::new(vec!["person".into(), "place".into()], 0.0, Decode::Flat).unwrap();
    for backend in ["cpu", "npu"] {
        let mut model = model(2, 1);
        let crate::Backend::Table(table, _) = &mut model.encoder else { panic!("a core bundle") };
        table.execution.backend = backend.into();
        let score = |packed: &[PackedInput]| {
            let (packed, mut scored) = (packed.iter().collect::<Vec<_>>(), Vec::new());
            let ran = model.score_runs(&packed, &schema, None, &mut Default::default(), &mut scored);
            (scored, ran.err().map(|failure| failure.detail))
        };
        let good: Vec<_> = (1..=5).map(|n| model.pack(&vec!["Ann"; n], &schema).unwrap()).collect();
        let (all, None) = score(&good) else { panic!("five good windows") };
        assert_eq!(all.len(), 5);
        for at in 0..5 {
            let whole = &all[..at / 2 * 2];
            let mut packed = good.clone();
            packed[at].words.clear();
            assert_eq!(score(&packed), (whole.to_vec(), Some("max_tokens limit: 1..=384".into())), "{backend}: {at}");
            // Beside an encode the heads are on a thread this count is not on.
            if backend == "cpu" {
                crate::HEADS_LEFT.set(at);
                assert_eq!(score(&good), (whole.to_vec(), Some("an injected heads failure".into())), "window {at}");
                crate::HEADS_LEFT.set(usize::MAX);
            }
        }
    }
}

#[test]
fn a_failed_warm_run_is_returned_with_the_cores_status() {
    for (sessions, runs) in [(1, 0), (2, 0), (2, 1)] {
        let err = failing(sessions, runs, turbo::status::DEVICE_UNAVAILABLE).warm().unwrap_err();
        assert_eq!(err.code, turbo::status::DEVICE_UNAVAILABLE, "{sessions} sessions, run {runs} failed: {err:?}");
    }
}

/// A gate that gives leave to every ask and keeps what each leave is told of
/// its encoder run.
#[derive(Default)]
struct Hearing(std::sync::Mutex<Vec<bool>>);

struct Leave<'a>(&'a Hearing);

impl turbo_analysis_embed::encoder::Admitted for Leave<'_> {
    fn ran(&self, ok: bool) {
        self.0.0.lock().unwrap().push(ok);
    }
}

impl turbo_analysis_embed::encoder::RunGate for Hearing {
    fn admit(&self) -> Result<Box<dyn turbo_analysis_embed::encoder::Admitted + '_>, turbo::status::Error> {
        Ok(Box::new(Leave(self)))
    }
}

/// A call's leave is told how its encoder run ended, and nothing when the
/// call never runs one. The warming pass has no leave, so nobody hears it.
#[test]
fn a_calls_leave_hears_how_its_encoder_run_ended() {
    let gate = Arc::new(Hearing::default());
    let model = failing(2, 3, turbo::status::DEVICE_UNAVAILABLE).with_run_gate(gate.clone());
    let heard = || std::mem::take(&mut *gate.0.lock().unwrap());
    let crate::Backend::Table(table, _) = &model.encoder else { panic!("a core bundle") };
    model.warm().unwrap();
    let (one, long) = (input(3, 7), input(200, 7));
    assert!(table.states(&[&long], &mut Vec::new()).is_err(), "a row over the session's stride");
    assert_eq!(heard(), [false; 0], "no call has run");
    table.states(&[&one], &mut Vec::new()).unwrap();
    assert!(table.states(&[&one], &mut Vec::new()).is_err() && model.warm().is_err());
    assert_eq!(heard(), [true, false]);
}

/// The pass gives the core bundle's heads the threshold a served call
/// gives them: on a device that threshold picks the heads' compacting
/// path, which the pass then sets up before any call.
#[test]
fn the_warm_pass_gives_the_heads_a_served_calls_threshold() {
    let model = Arc::new(model(1, 1));
    crate::HEADS_THRESHOLD.with(|t| t.set(None));
    model.warm().unwrap();
    let warmed = crate::HEADS_THRESHOLD.with(|t| t.take());
    assert_eq!(warmed, Some(Some(0.5)), "the pass's schema threshold");

    let schema = ExtractionSchema::new(vec!["person".into()], 0.25, Decode::Flat).unwrap();
    let doc = Document::new("Ann met Bob in Paris.");
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let (tokens, _) = word_tokens(view, false);
    GlinerAnnotator::new(model, schema).annotate((view, &tokens, None)).unwrap();
    let served = crate::HEADS_THRESHOLD.with(|t| t.take());
    assert_eq!(served, Some(Some(0.25)), "a served call gives its schema's threshold too");
}

/// A session too short for any input refuses the pass as it refuses a
/// served call: over a limit, `CAPACITY` on the wire, not `INTERNAL`.
#[test]
fn a_warm_pass_over_a_limit_is_capacity_as_a_served_call_is() {
    let short = Arc::new(model_at(1, 4, 1));
    let err = short.warm().unwrap_err();
    assert_eq!(err.code, turbo::status::CAPACITY, "{err:?}");
    assert!(err.message.contains("label prompt max_sequence limit: 4"), "{}", err.message);

    let schema = ExtractionSchema::new(vec!["warm".into()], 0.5, Decode::Flat).unwrap();
    let doc = Document::new("warm");
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let (tokens, _) = word_tokens(view, false);
    let Err(served) = GlinerAnnotator::new(short, schema).annotate((view, &tokens, None)) else {
        panic!("a served call fits no input either")
    };
    assert!(matches!(served, Error::OverLimit { max: 4, .. }), "{served}");
}
