//! Precision, recall, and F1 evaluation of `OntologyProvider` (dense concept
//! embeddings + alias match + SKOS/OWL `related_ids` coherence) against alias
//! match alone (`CatalogProvider`) over a real 32-concept SKOS Turtle file.
//!
//! - `ontology_eval_hybrid_outperforms_alias_match_alone` runs deterministically
//!   in CI on every build.
//! - `ontology_eval_on_pinned_dense_bundle` runs on a real pretrained dense
//!   encoder bundle when `TURBO_TEST_BUNDLE` is set (checked via
//!   `turbo_pins::require`) on the device `TURBO_TEST_DEVICE` selects.

mod common;
mod ontology_eval_fixture;

use std::path::PathBuf;
use std::sync::Arc;

use common::{TempDir, doc_with_names};
use ontology_eval_fixture::{EVAL_CASES, EVAL_SCHEME_ID, EVAL_SCHEME_TTL};
use turbo::manifest::PromptRole;
use turbo_analysis::{Document, Ix, Key, Layer, ModelRef, Provenance, View};
use turbo_analysis_embed::{Device, EncoderOptions, Precision};
use turbo_analysis_layers::{Entities, Vectors};
use turbo_entity_linker::{
    ConceptEncoder, ConceptProviderOptions, ConceptScheme, EntityLinker, OntologyProvider, SchemeReadOptions,
    extract_context_terms, read_scheme_path,
};
use turbo_vector_index::{IndexBuilder, Metric, Normalization, Space, VectorIndex};

#[derive(Clone, Copy, Debug)]
struct EvalMetrics {
    tp: usize,
    fp: usize,
    fn_count: usize,
    true_nil: usize,
    precision: f64,
    recall: f64,
    f1: f64,
}

fn compute_metrics(docs: &[Document], linker: &EntityLinker) -> EvalMetrics {
    let mut tp = 0usize;
    let mut predicted_pos = 0usize;
    let mut gold_pos = 0usize;
    let mut true_nil = 0usize;

    for (doc, case) in docs.iter().zip(EVAL_CASES) {
        let linked = linker.link(doc).expect("entity linking succeeds");
        assert_eq!(linked.len(), case.mentions.len());
        for (i, &(_, _, gold_iri)) in case.mentions.iter().enumerate() {
            let pred_iri = linked.get(Ix::new(i as u32)).kb_id;
            if gold_iri.is_some() {
                gold_pos += 1;
            }
            if pred_iri.is_some() {
                predicted_pos += 1;
            }
            match (pred_iri, gold_iri) {
                (Some(p), Some(g)) if p == g => tp += 1,
                (None, None) => true_nil += 1,
                _ => {}
            }
        }
    }

    let fp = predicted_pos.saturating_sub(tp);
    let fn_count = gold_pos.saturating_sub(tp);
    let precision = if predicted_pos == 0 { 1.0 } else { tp as f64 / predicted_pos as f64 };
    let recall = if gold_pos == 0 { 1.0 } else { tp as f64 / gold_pos as f64 };
    let f1 = if precision + recall <= 0.0 { 0.0 } else { 2.0 * precision * recall / (precision + recall) };
    EvalMetrics { tp, fp, fn_count, true_nil, precision, recall, f1 }
}

/// Deterministic hashed character-4gram + content-stem unit embedding in R^256
/// used by the self-contained CI evaluation where no external 500 MB checkpoint
/// is downloaded. Every vector is L2-normalized in `Space` and indexed in
/// `turbo_vector_index::VectorIndex` identically to neural bundle vectors.
const HASH_DIM: usize = 256;

fn hashed_semantic_vector(text: &str) -> Vec<f32> {
    let mut v = vec![0.0f32; HASH_DIM];
    for term in extract_context_terms(text) {
        let stem = term.trim_end_matches("ing").trim_end_matches("tion").trim_end_matches("s");
        for (piece, weight) in [(term.as_str(), 1.0f32), (stem, 1.4f32)] {
            if piece.len() < 2 {
                continue;
            }
            let h = turbo_analysis::fnv1a(piece.as_bytes());
            let idx = (h as usize) % HASH_DIM;
            let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
            v[idx] += sign * weight;
        }
        let bytes = term.as_bytes();
        if bytes.len() >= 4 {
            for win in bytes.windows(4) {
                let h = turbo_analysis::fnv1a(win);
                let idx = (h as usize) % HASH_DIM;
                let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
                v[idx] += sign * 0.45;
            }
        }
    }
    let norm = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
    if norm > 1e-12 {
        for x in &mut v {
            *x = (f64::from(*x) / norm) as f32;
        }
    } else {
        v[0] = 1.0;
    }
    v
}

fn build_hashed_index_and_docs(scheme: &ConceptScheme) -> (Arc<VectorIndex<u32>>, Vec<Document>) {
    let model = ModelRef {
        id: "turbo-eval/hashed-char-stem-256".into(),
        revision: "1".into(),
        sha256: "0000000000000000000000000000000000000000000000000000000000000256".into(),
    };
    let space = Space::new(model.clone(), HASH_DIM as u32, Normalization::Unit);
    let mut builder = IndexBuilder::new(space, Metric::Cosine).unwrap();
    for (idx, concept) in scheme.concepts().iter().enumerate() {
        let vec = hashed_semantic_vector(&concept.embedding_text());
        builder.push(&vec, idx as u32).unwrap();
    }
    let vindex = Arc::new(builder.build());

    let mut docs = Vec::with_capacity(EVAL_CASES.len());
    for case in EVAL_CASES {
        let specs: Vec<(&str, &str)> = case.mentions.iter().map(|&(m, k, _)| (m, k)).collect();
        let mut doc = doc_with_names(case.text, &specs);
        let ents = doc.require(&Key::<Entities>::DEFAULT).unwrap();
        let mut data = Vec::with_capacity(ents.len() * HASH_DIM);
        for i in 0..ents.len() {
            let sp = ents.spans.get(Ix::new(i as u32));
            let mention = &case.text[sp.start as usize..sp.end as usize];
            // Combine mention and sentence context (weighted toward the mention)
            let combined = format!("{mention} {mention} {}", case.text);
            data.extend_from_slice(&hashed_semantic_vector(&combined));
        }
        doc.add(
            &Key::<Vectors<Entities>>::DEFAULT,
            Vectors::new(HASH_DIM as u32, data, Vec::new(), model.clone()),
            Provenance::by("test:hashed-entity-vectors"),
        )
        .unwrap();
        docs.push(doc);
    }
    (vindex, docs)
}

#[test]
fn ontology_eval_hybrid_outperforms_alias_match_alone() {
    let tmp = TempDir::new("ontology-eval");
    let scheme_path = tmp.write("open_energy_sosa.ttl", EVAL_SCHEME_TTL.as_bytes());
    let scheme = read_scheme_path(&scheme_path, &SchemeReadOptions::new().with_languages(["en"])).unwrap();
    assert_eq!(scheme.scheme_id(), EVAL_SCHEME_ID);
    assert_eq!(scheme.len(), 32);

    let (vindex, docs) = build_hashed_index_and_docs(&scheme);
    let opts = ConceptProviderOptions { min_dense_similarity: 0.30, ..Default::default() };
    let hybrid_provider = OntologyProvider::from_vector_index(scheme, vindex, opts).unwrap();
    let alias_provider = hybrid_provider.alias_only_provider();

    let alias_linker = EntityLinker::new().add_provider(alias_provider);
    let hybrid_linker = EntityLinker::new().add_provider(hybrid_provider);

    let alias_m = compute_metrics(&docs, &alias_linker);
    let hybrid_m = compute_metrics(&docs, &hybrid_linker);

    println!(
        "CI Ontology Eval (32 concepts, 44 mentions):\n  Alias-only : P={:.3} R={:.3} F1={:.3} (TP={} FP={} FN={} TrueNIL={})\n  Hybrid     : P={:.3} R={:.3} F1={:.3} (TP={} FP={} FN={} TrueNIL={})",
        alias_m.precision,
        alias_m.recall,
        alias_m.f1,
        alias_m.tp,
        alias_m.fp,
        alias_m.fn_count,
        alias_m.true_nil,
        hybrid_m.precision,
        hybrid_m.recall,
        hybrid_m.f1,
        hybrid_m.tp,
        hybrid_m.fp,
        hybrid_m.fn_count,
        hybrid_m.true_nil,
    );

    assert_eq!(alias_m.true_nil, 4, "alias-only leaves all 4 NIL distractors unlinked");
    assert_eq!(hybrid_m.true_nil, 4, "hybrid min_dense_similarity leaves all 4 NIL distractors unlinked");
    assert!(
        hybrid_m.recall >= alias_m.recall + 0.25,
        "dense retrieval must lift recall substantially over alias-only ({:.3} vs {:.3})",
        hybrid_m.recall,
        alias_m.recall
    );
    assert!(
        hybrid_m.f1 >= alias_m.f1 + 0.15,
        "hybrid F1 must outperform alias-only F1 ({:.3} vs {:.3})",
        hybrid_m.f1,
        alias_m.f1
    );
    assert!(hybrid_m.precision >= 0.90, "hybrid precision {:.3}", hybrid_m.precision);
    assert!(hybrid_m.f1 >= 0.90, "hybrid F1 {:.3}", hybrid_m.f1);
}

#[test]
fn ontology_eval_on_pinned_dense_bundle() {
    let Ok(raw_bundle) = std::env::var("TURBO_TEST_BUNDLE") else {
        println!("ontology_eval_on_pinned_dense_bundle: skipped (TURBO_TEST_BUNDLE is not set)");
        return;
    };
    let bundle_dir = turbo_pins::require(PathBuf::from(raw_bundle));
    let device = match std::env::var("TURBO_TEST_DEVICE").as_deref() {
        Err(_) | Ok("cpu") => Device::Cpu,
        Ok(d) => match d.parse::<u32>() {
            Ok(idx) => Device::Index(idx),
            Err(_) => Device::Backend(d.to_owned()),
        },
    };
    let enc_opts = EncoderOptions { device, precision: Precision::Model, ..Default::default() };

    let tmp = TempDir::new("ontology-eval-bundle");
    let scheme_path = tmp.write("open_energy_sosa.ttl", EVAL_SCHEME_TTL.as_bytes());
    let read_opts = SchemeReadOptions::new().with_languages(["en"]);

    let mut encoder = ConceptEncoder::open(&bundle_dir, &enc_opts).unwrap();
    let prov_opts = ConceptProviderOptions { min_dense_similarity: 0.52, ..Default::default() };
    let hybrid_provider = OntologyProvider::load_path(&scheme_path, &read_opts, &mut encoder, prov_opts).unwrap();
    let alias_provider = hybrid_provider.alias_only_provider();

    // Embed all evaluation mention spans on the device in batched passes
    let mut docs = Vec::with_capacity(EVAL_CASES.len());
    for case in EVAL_CASES {
        let specs: Vec<(&str, &str)> = case.mentions.iter().map(|&(m, k, _)| (m, k)).collect();
        let mut doc = doc_with_names(case.text, &specs);
        let view = doc.require(&Key::<View>::DEFAULT).unwrap().clone();
        let vecs = {
            let ents = doc.require(&Key::<Entities>::DEFAULT).unwrap();
            encoder.embed_mentions(&view, ents, PromptRole::Query).unwrap()
        };
        doc.add(&Key::<Vectors<Entities>>::DEFAULT, vecs, Provenance::by("test:bundle-entity-vectors")).unwrap();
        docs.push(doc);
    }

    let norm = hybrid_provider.space().normalization;
    let alias_linker = EntityLinker::new().with_vector_normalization(norm).add_provider(alias_provider);
    let hybrid_linker = EntityLinker::new().with_vector_normalization(norm).add_provider(hybrid_provider);

    let alias_m = compute_metrics(&docs, &alias_linker);
    let hybrid_m = compute_metrics(&docs, &hybrid_linker);

    println!(
        "Pinned Bundle Ontology Eval (model={}, backend={}, device={}, 32 concepts, 44 mentions):\n  Alias-only : P={:.3} R={:.3} F1={:.3} (TP={} FP={} FN={} TrueNIL={})\n  Hybrid     : P={:.3} R={:.3} F1={:.3} (TP={} FP={} FN={} TrueNIL={})",
        encoder.model().id,
        encoder.execution().backend,
        encoder.execution().device,
        alias_m.precision,
        alias_m.recall,
        alias_m.f1,
        alias_m.tp,
        alias_m.fp,
        alias_m.fn_count,
        alias_m.true_nil,
        hybrid_m.precision,
        hybrid_m.recall,
        hybrid_m.f1,
        hybrid_m.tp,
        hybrid_m.fp,
        hybrid_m.fn_count,
        hybrid_m.true_nil,
    );

    assert!(
        hybrid_m.recall > alias_m.recall,
        "real dense bundle recall ({:.3}) must exceed alias-only recall ({:.3})",
        hybrid_m.recall,
        alias_m.recall
    );
    assert!(
        hybrid_m.f1 > alias_m.f1,
        "real dense bundle F1 ({:.3}) must exceed alias-only F1 ({:.3})",
        hybrid_m.f1,
        alias_m.f1
    );
}
