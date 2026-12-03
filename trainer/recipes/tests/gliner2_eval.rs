use std::collections::BTreeMap;

use turbo::deberta::{Config, Encoder};
use turbo::safetensors::File;
use turbo::sentencepiece::SentencePiece;
use turbo_analysis::ModelRef;
use turbo_gliner::{Candidate, Decode, ExtractionSchema as GlinerDecodeSchema, decode_with_thresholds};
use turbo_relation::gliner2::heads::Heads;
use turbo_relation::gliner2::words::lowercase;
use turbo_schema_extract::model::{Classifier, Scores};
use turbo_schema_extract::prompt::Specials;
use turbo_schema_extract::schema::{Cardinality, EntityType, ExtractionSchema};
use turbo_schema_extract::{Gliner2Extractor, Limits};
use turbo_trainer_recipes::corpus::Sentence;
use turbo_trainer_recipes::gliner_calibrate::Calibration;
use turbo_trainer_recipes::{gliner_eval, gliner2_eval, safetensors};

const RELATION_FIXTURE: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../analysis/relation/tests/fixtures/gliner2/reduced.safetensors");
const EXTRA_FIXTURE: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../analysis/schema-extract/tests/fixtures/extra.safetensors");
const SPM_FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/sentencepiece/unigram-identity.model");

fn overlay_safetensors(base: &[u8], over: &[u8]) -> Vec<u8> {
    let (b, o) = (File::parse("base", base).unwrap(), File::parse("over", over).unwrap());
    let names_of = |bytes: &[u8]| -> Vec<String> {
        let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
        header.keys().filter(|k| *k != "__metadata__").cloned().collect()
    };
    let mut names: Vec<String> = names_of(base).into_iter().chain(names_of(over)).collect();
    names.sort();
    names.dedup();
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for name in names {
        let tensor = o.tensor(&name).or_else(|| b.tensor(&name)).unwrap();
        let start = data.len();
        data.extend_from_slice(tensor.data);
        header.insert(
            name,
            serde_json::json!({"dtype": "F32", "shape": tensor.shape, "data_offsets": [start, data.len()]}),
        );
    }
    let mut encoded = serde_json::to_vec(&header).unwrap();
    encoded.resize(encoded.len().next_multiple_of(8), b' ');
    let mut out = (encoded.len() as u64).to_le_bytes().to_vec();
    out.extend(encoded);
    out.extend(data);
    out
}

fn reduced_model_bytes() -> Vec<u8> {
    overlay_safetensors(&std::fs::read(RELATION_FIXTURE).unwrap(), &std::fs::read(EXTRA_FIXTURE).unwrap())
}

fn build_extractor(model_bytes: &[u8], limits: Limits, max_sequence: usize) -> Gliner2Extractor {
    let config = Config {
        hidden: 32,
        intermediate: 48,
        heads: 2,
        layers: 2,
        vocabulary: 800,
        max_sequence,
        position_buckets: 8,
        max_relative_positions: 32,
        layer_norm_eps: 1e-7,
    };
    let canonical = turbo_bundle::deberta::convert(&config, model_bytes, "encoder.").unwrap();
    let encoder = Encoder::from_safetensors(config, &canonical).unwrap();
    let file = File::parse("reduced", model_bytes).unwrap();
    let heads = Heads::load(&file, 32, 8).unwrap();
    let classifier = Classifier::load(&file, 32).unwrap();
    let tokenizer = SentencePiece::parse(&std::fs::read(SPM_FIXTURE).unwrap()).unwrap();
    let specials = Specials { sep_struct: 790, sep_text: 791, p: 792, c: 793, e: 794, l: 795, description: 796 };
    let model = ModelRef {
        id: "reduced".into(),
        revision: "0000000000000000000000000000000000000000".into(),
        sha256: "none".into(),
    };
    Gliner2Extractor::new(encoder, heads, classifier, tokenizer, specials, model, limits).unwrap()
}

fn score_single_batch(
    extractor: &Gliner2Extractor,
    words: &[String],
    labels: &[String],
    guidelines: Option<&BTreeMap<String, String>>,
) -> (usize, usize, Vec<f32>) {
    let text = words.join(" ");
    let mut offset = 0usize;
    let prompt_words = words
        .iter()
        .map(|w| {
            let start = offset;
            let end = start + w.len();
            offset = end + 1;
            turbo_relation::gliner2::words::Word { text: lowercase(w), start, end, subword_len: 0 }
        })
        .collect();
    let schema = ExtractionSchema {
        entities: labels
            .iter()
            .map(|name| EntityType {
                name: name.clone(),
                description: guidelines.and_then(|g| g.get(name).cloned()),
                threshold: None,
                cardinality: Cardinality::Repeated,
                checks: Vec::new(),
            })
            .collect(),
        ..ExtractionSchema::default()
    };
    let prompt = extractor.build_words(&text, &schema, prompt_words).unwrap();
    extractor.check(&prompt).unwrap();
    let pass = extractor.pass_prompt(prompt).unwrap();
    let tokens = pass.prompt().token_first.len();
    let width = pass.width();
    let [Scores::Spans { instances, logits, .. }] = pass.scores() else {
        panic!("expected span task scores");
    };
    assert_eq!(*instances, 1, "reduced model fixture predicts one instance by default");
    (tokens, width, logits.clone())
}

#[test]
fn remaps_thirty_three_labels_multi_word_spans_and_sigmoid_scores() {
    let extractor = build_extractor(&reduced_model_bytes(), Limits::default(), 512);
    let sentence = Sentence {
        words: vec!["Alice".into(), "Marie".into(), "works".into(), "in".into(), "Paris".into()],
        labels: vec!["O".into(); 5],
    };
    let labels: Vec<String> = (0..33).map(|i| format!("type_{i:02}")).collect();
    let found = gliner2_eval::candidates(&extractor, std::slice::from_ref(&sentence), &labels, None).unwrap().remove(0);

    let (t1, w1, l1) = score_single_batch(&extractor, &sentence.words, &labels[..32], None);
    let (_t2, w2, l2) = score_single_batch(&extractor, &sentence.words, &labels[32..], None);

    let mut expected_multi_word = 0usize;
    let mut by_key: BTreeMap<(usize, usize, usize), (f32, f32)> = BTreeMap::new();
    for c in &found {
        assert!(c.label < 33, "label out of bounds: {}", c.label);
        if c.end - c.start >= 2 {
            expected_multi_word += 1;
        }
        assert_eq!(c.score.to_bits(), turbo::head::sigmoid(c.logit).to_bits());
        assert!(by_key.insert((c.label, c.start, c.end), (c.logit, c.score)).is_none());
    }
    assert!(expected_multi_word > 0, "multi-word spans must be emitted");
    assert!(by_key.keys().any(|(label, _, _)| *label == 32), "33rd label must carry global index 32");

    // Verify batch 1 (labels 0..32) and batch 2 (label 32) logits match independent passes.
    for local in 0..32 {
        for start in 0..sentence.words.len() {
            for span_w in 0..w1.min(sentence.words.len() - start) {
                let want = l1[(local * t1 + start) * w1 + span_w];
                let got = by_key.get(&(local, start, start + span_w + 1)).unwrap();
                assert_eq!(got.0.to_bits(), want.to_bits());
            }
        }
    }
    for start in 0..sentence.words.len() {
        for span_w in 0..w2.min(sentence.words.len() - start) {
            let want = l2[start * w2 + span_w];
            let got = by_key.get(&(32, start, start + span_w + 1)).unwrap();
            assert_eq!(got.0.to_bits(), want.to_bits());
        }
    }
}

#[test]
fn adaptive_guideline_batch_shrinking_preserves_global_label_indexes() {
    let limits = Limits { max_prompt_subwords: 56, ..Limits::default() };
    let extractor = build_extractor(&reduced_model_bytes(), limits, 512);
    let sentence = Sentence { words: vec!["Alice".into(), "went".into(), "home".into()], labels: vec!["O".into(); 3] };
    let labels: Vec<String> = (0..6).map(|i| format!("kind_{i}")).collect();
    let guidelines: BTreeMap<String, String> =
        labels.iter().map(|name| (name.clone(), "detailed entity guideline covering boundary spans".into())).collect();

    // Confirm all 6 labels with descriptions exceed max_prompt_subwords in one prompt.
    let schema_all = ExtractionSchema {
        entities: labels
            .iter()
            .map(|name| EntityType {
                name: name.clone(),
                description: guidelines.get(name).cloned(),
                threshold: None,
                cardinality: Cardinality::Repeated,
                checks: Vec::new(),
            })
            .collect(),
        ..ExtractionSchema::default()
    };
    let full_prompt = extractor
        .build_words("Alice went home", &schema_all, turbo_relation::gliner2::words::split("Alice went home"))
        .unwrap();
    assert!(matches!(
        extractor.check(&full_prompt),
        Err(turbo_schema_extract::model::ExtractError::OverLimit { limit: "max_prompt_subwords", .. })
    ));

    let found = gliner2_eval::candidates(&extractor, std::slice::from_ref(&sentence), &labels, Some(&guidelines))
        .unwrap()
        .remove(0);
    let expected_count_per_label = 3 * 4 / 2;
    assert_eq!(found.len(), labels.len() * expected_count_per_label);

    for (global_idx, label) in labels.iter().enumerate() {
        let (t, w, logits) =
            score_single_batch(&extractor, &sentence.words, std::slice::from_ref(label), Some(&guidelines));
        let slice: Vec<&Candidate> = found.iter().filter(|c| c.label == global_idx).collect();
        assert_eq!(slice.len(), expected_count_per_label);
        for c in slice {
            let span_w = c.end - c.start - 1;
            let want = logits[c.start * w + span_w];
            assert_eq!(c.logit.to_bits(), want.to_bits());
            assert_eq!(c.score.to_bits(), turbo::head::sigmoid(want).to_bits());
        }
        let _ = t;
    }
}

#[test]
fn zero_count_head_emits_no_candidates_even_after_lowering_thresholds() {
    let base = reduced_model_bytes();
    let zero_weights = safetensors::write(&[
        ("count_pred.2.weight".into(), vec![20, 64], vec![0.0; 20 * 64]),
        ("count_pred.2.bias".into(), vec![20], std::iter::once(100.0).chain(std::iter::repeat_n(-100.0, 19)).collect()),
    ]);
    let patched = overlay_safetensors(&base, &zero_weights);
    let extractor = build_extractor(&patched, Limits::default(), 512);
    let sentence = Sentence {
        words: vec!["Alice".into(), "in".into(), "Paris".into()],
        labels: vec!["B-person".into(), "O".into(), "B-location".into()],
    };
    let labels = vec!["person".into(), "location".into()];
    let raw = gliner2_eval::candidates(&extractor, std::slice::from_ref(&sentence), &labels, None).unwrap();
    assert!(raw[0].is_empty(), "count=0 batch must emit zero entity candidates");
    let decode_schema = GlinerDecodeSchema::new(labels, 0.0, Decode::Flat).unwrap();
    let decoded = decode_with_thresholds(raw[0].clone(), &decode_schema, &[0.0, 0.0]).unwrap();
    assert!(decoded.is_empty(), "recall stays zero regardless of threshold");
}

#[test]
fn over_limit_words_guidelines_and_sequence_fail_fatally() {
    let words_limit = Limits { max_words: 2, ..Limits::default() };
    let words_model = build_extractor(&reduced_model_bytes(), words_limit, 512);
    let three_words = vec![Sentence { words: vec!["a".into(), "b".into(), "c".into()], labels: vec!["O".into(); 3] }];
    let err = gliner2_eval::candidates(&words_model, &three_words, &["person".into()], None).unwrap_err();
    assert!(err.0.contains("max_words"), "{}", err.0);

    let text_limit = Limits { max_text_bytes: 12, ..Limits::default() };
    let guideline_model = build_extractor(&reduced_model_bytes(), text_limit, 512);
    let one_word = vec![Sentence { words: vec!["Alice".into()], labels: vec!["O".into()] }];
    let long_guide = BTreeMap::from([("person".into(), "this guideline exceeds twelve bytes".into())]);
    let err = gliner2_eval::candidates(&guideline_model, &one_word, &["person".into()], Some(&long_guide)).unwrap_err();
    assert!(err.0.contains("max_text_bytes"), "{}", err.0);

    let seq_model = build_extractor(&reduced_model_bytes(), Limits::default(), 16);
    let twenty_words = vec![Sentence { words: vec!["word".into(); 20], labels: vec!["O".into(); 20] }];
    let err = gliner2_eval::candidates(&seq_model, &twenty_words, &["person".into()], None).unwrap_err();
    assert!(err.0.contains("max_sequence"), "{}", err.0);
}

#[test]
fn reduced_model_calibration_refuses_other_model_or_package() {
    let extractor = build_extractor(&reduced_model_bytes(), Limits::default(), 512);
    let sentence = Sentence {
        words: vec!["Alice".into(), "visited".into(), "Paris".into()],
        labels: vec!["B-person".into(), "O".into(), "B-location".into()],
    };
    let labels = vec!["person".into(), "location".into()];
    let held = vec!["location".into()];
    let raw = gliner2_eval::candidates(&extractor, std::slice::from_ref(&sentence), &labels, None).unwrap();
    let schema = gliner_eval::digest(&labels, 0.5, None);
    let held_schema = gliner_eval::digest(&held, 0.5, None);
    let model_a = "gliner2:reduced@0000000000000000000000000000000000000000#pkga";

    let mut fit = Calibration::fit(&[sentence], &labels, &raw, 0.5, schema.clone(), model_a.into()).unwrap();
    fit.held_thresholds = Some(BTreeMap::from([("location".into(), 0.5)]));
    fit.held_schema = Some(held_schema.clone());
    let bytes = fit.bytes().unwrap();

    Calibration::read(&bytes, &labels, &held, &schema, &held_schema, model_a).unwrap();
    let err_pkg = Calibration::read(
        &bytes,
        &labels,
        &held,
        &schema,
        &held_schema,
        "gliner2:reduced@0000000000000000000000000000000000000000#pkgb",
    )
    .unwrap_err();
    assert!(err_pkg.0.contains("model mismatch"), "{}", err_pkg.0);

    let err_v1 = Calibration::read(
        &bytes,
        &labels,
        &held,
        &schema,
        &held_schema,
        "gliner:reduced@0000000000000000000000000000000000000000#pkga",
    )
    .unwrap_err();
    assert!(err_v1.0.contains("model mismatch"), "{}", err_v1.0);
}
