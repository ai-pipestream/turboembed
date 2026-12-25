//! Hold-out evaluation of `OntologyTrainer` and `VocabularyEvidenceStore`
//! comparing **text-only evidence** against **full analysis evidence** over a
//! real 20-concept SKOS scheme (12 seed concepts + 8 held-out concepts + 4
//! held-out seed `altLabel`s) and a 20-document clean-energy & grid-telemetry
//! corpus, plus downstream `OntologyProvider` and `ConceptTagger` verification
//! on CPU and CUDA accelerators.

#[path = "ontology_vocabulary_eval/corpus.rs"]
mod corpus;
#[path = "ontology_vocabulary_eval/fixture.rs"]
mod fixture;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use corpus::{build_full_analysis_doc, build_text_only_doc};
use fixture::{CORPUS_DOCS, HELD_OUT_CONCEPTS, HELD_OUT_SEED_ALT_LABELS, SCHEME_ID, SEED_SCHEME_TTL};
use turbo_analysis::analyzer::Analyzer;
use turbo_analysis::{Document, Key, Layer, View};
use turbo_analysis_embed::{Device, EncoderOptions, Precision};
use turbo_analysis_layers::{Concepts, Sentences, Terms, Tokens};
use turbo_entity_linker::vocabulary_capture::{
    ConceptEmbeddingSet, ConceptStatus, DecisionKind, EvidenceCaptureStep, OntologyRevision, OntologyTrainer,
    TrainerConfig, VocabularyEvidenceHook, VocabularyEvidenceStore,
};
use turbo_entity_linker::{
    ConceptEncoder, ConceptInputSelection, ConceptProviderOptions, ConceptScheme, ConceptTagger, ConceptTaggerConfig,
    SchemeFormat, SchemeReadOptions, fold_alias, read_scheme,
};

static SERIAL_EVAL: Mutex<()> = Mutex::new(());

fn tiny_nomic_bundle() -> PathBuf {
    turbo_pins::require(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-nomic-bundle"))
}

fn required_backend() -> Option<&'static str> {
    let set = |v: &str| std::env::var(v).is_ok_and(|s| !s.is_empty() && s != "0");
    [
        ("TURBO_TEST_REQUIRE_CUDA", "cuda"),
        ("TURBO_TEST_REQUIRE_LEVELZERO", "levelzero"),
        ("TURBO_TEST_REQUIRE_METAL", "metal"),
    ]
    .into_iter()
    .find(|(v, _)| set(v))
    .map(|(_, b)| b)
}

fn encoder_options_from_env() -> EncoderOptions {
    let device = match std::env::var("TURBO_TEST_DEVICE").as_deref() {
        Err(_) | Ok("cpu") => Device::Cpu,
        Ok(d) => match d.parse::<u32>() {
            Ok(idx) => Device::Index(idx),
            Err(_) => Device::Backend(d.to_owned()),
        },
    };
    if let Some(req) = required_backend() {
        assert!(!matches!(device, Device::Cpu), "{req} is required but TURBO_TEST_DEVICE names no accelerator");
    }
    EncoderOptions { device, precision: Precision::Model, ..EncoderOptions::default() }
}

#[derive(Clone, Copy, Debug)]
struct HoldOutReport {
    proposed_count: usize,
    concepts_recovered: usize,
    total_held_out_concepts: usize,
    labels_recovered: usize,
    total_held_out_labels: usize,
    seed_alt_labels_recovered: usize,
    total_seed_alt_labels: usize,
    broader_links_recovered: usize,
    total_held_out_broader: usize,
}

fn score_revision(rev: &OntologyRevision) -> HoldOutReport {
    let proposed: Vec<_> = rev.proposed_concepts().collect();
    let mut used_iris: BTreeSet<&str> = BTreeSet::new();
    let mut concepts_recovered = 0usize;
    let mut labels_recovered = 0usize;
    let mut broader_recovered = 0usize;
    let mut total_labels = 0usize;

    for gold in HELD_OUT_CONCEPTS {
        let gold_pref = fold_alias(gold.pref_label);
        total_labels += 1 + gold.alt_labels.len();

        let matched = proposed
            .iter()
            .find(|c| {
                !used_iris.contains(c.iri.as_str()) && c.pref_labels.iter().any(|l| fold_alias(&l.text) == gold_pref)
            })
            .or_else(|| {
                proposed.iter().find(|c| {
                    !used_iris.contains(c.iri.as_str()) && c.alt_labels.iter().any(|l| fold_alias(&l.text) == gold_pref)
                })
            });
        if let Some(concept) = matched {
            used_iris.insert(concept.iri.as_str());
            concepts_recovered += 1;
            let concept_folded: BTreeSet<String> =
                concept.pref_labels.iter().chain(&concept.alt_labels).map(|l| fold_alias(&l.text)).collect();
            // Count clean canonical prefLabel match (exact singular nominal prefLabel).
            if concept.pref_labels.iter().any(|l| fold_alias(&l.text) == gold_pref) {
                labels_recovered += 1;
            }
            for &alt in gold.alt_labels {
                if concept_folded.contains(&fold_alias(alt)) {
                    labels_recovered += 1;
                }
            }
            if concept.broader.iter().any(|b| b == gold.expected_broader_iri) {
                broader_recovered += 1;
            }
        }
    }

    let mut seed_alt_recovered = 0usize;
    for &(seed_iri, held_out_alt) in HELD_OUT_SEED_ALT_LABELS {
        let want = fold_alias(held_out_alt);
        if let Some(seed_c) = rev.concepts.iter().find(|c| c.iri == seed_iri && c.status == ConceptStatus::Accepted)
            && seed_c.alt_labels.iter().any(|l| fold_alias(&l.text) == want)
        {
            seed_alt_recovered += 1;
        }
    }

    HoldOutReport {
        proposed_count: proposed.len(),
        concepts_recovered,
        total_held_out_concepts: HELD_OUT_CONCEPTS.len(),
        labels_recovered: labels_recovered + seed_alt_recovered,
        total_held_out_labels: total_labels + HELD_OUT_SEED_ALT_LABELS.len(),
        seed_alt_labels_recovered: seed_alt_recovered,
        total_seed_alt_labels: HELD_OUT_SEED_ALT_LABELS.len(),
        broader_links_recovered: broader_recovered,
        total_held_out_broader: HELD_OUT_CONCEPTS.len(),
    }
}

fn run_hold_out_comparison(bundle_dir: &Path, label: &str) -> (HoldOutReport, HoldOutReport) {
    let enc_opts = encoder_options_from_env();
    let mut encoder = ConceptEncoder::open(bundle_dir, &enc_opts).expect("open ConceptEncoder");
    if let Some(req) = required_backend() {
        assert_eq!(encoder.execution().backend, req, "ConceptEncoder must execute on {req}");
    }

    let seed_scheme: ConceptScheme =
        read_scheme(SEED_SCHEME_TTL.as_bytes(), SchemeFormat::Turtle, &SchemeReadOptions::new().with_languages(["en"]))
            .expect("valid seed SKOS scheme");
    assert_eq!(seed_scheme.len(), 12);

    // 1. Text-only evidence store
    let mut text_store = VocabularyEvidenceStore::with_default_pii_filter();
    for spec in CORPUS_DOCS {
        let doc = build_text_only_doc(spec);
        text_store.ingest_document(spec.doc_id, &doc).unwrap();
    }
    let text_snap = text_store.snapshot();
    assert_eq!(text_snap.documents_ingested, CORPUS_DOCS.len() as u64);

    // 2. Full analysis evidence store populated through EvidenceCaptureStep in an Analyzer pipeline!
    let full_hook = VocabularyEvidenceHook::new(VocabularyEvidenceStore::with_default_pii_filter());
    let analyzer = Analyzer::builder()
        .given(Key::<View>::DEFAULT)
        .step(EvidenceCaptureStep::new(full_hook.clone()).with_doc_id_prefix("energy"))
        .build()
        .unwrap();
    let mut full_docs: Vec<Document> = CORPUS_DOCS.iter().map(build_full_analysis_doc).collect();
    for res in analyzer.run(&mut full_docs) {
        res.expect("EvidenceCaptureStep succeeds");
    }
    let full_snap = full_hook.snapshot();
    assert_eq!(full_snap.documents_ingested, CORPUS_DOCS.len() as u64);

    let trainer_cfg = TrainerConfig {
        scheme_id: SCHEME_ID.to_owned(),
        revision_id: Some("rev-eval-1".to_owned()),
        min_term_count: 2,
        min_doc_frequency: 2,
        max_proposals: 12,
        existing_link_threshold: 0.78,
        cluster_similarity_threshold: 0.91,
        broader_similarity_threshold: 0.62,
        ..TrainerConfig::default()
    };

    let (text_rev, _text_emb) =
        OntologyTrainer::train_from_scheme(&trainer_cfg, &text_snap, Some(&seed_scheme), &mut encoder)
            .expect("text-only trainer run");
    let (full_rev, full_emb) =
        OntologyTrainer::train_from_scheme(&trainer_cfg, &full_snap, Some(&seed_scheme), &mut encoder)
            .expect("full-analysis trainer run");

    assert_eq!(full_rev.snapshot_version, full_snap.snapshot_version);
    assert_eq!(full_rev.parent_revision_id.as_deref(), Some("seed-v0"));
    assert!(encoder.batches_forwarded() > 0 && encoder.rows_forwarded() > 0);

    // Every proposed concept must carry SKOS Turtle validity and explicit DecisionEvidence rows.
    let exported_ttl = full_rev.to_skos_turtle(true);
    let reparsed =
        read_scheme(exported_ttl.as_bytes(), SchemeFormat::Turtle, &SchemeReadOptions::new().with_languages(["en"]))
            .expect("proposed SKOS revision parses cleanly as valid W3C SKOS Turtle");
    assert_eq!(reparsed.len(), 12 + full_rev.proposed_concepts().count());
    for prop in full_rev.proposed_concepts() {
        assert!(!prop.evidence.is_empty(), "proposed concept {} missing evidence", prop.iri);
        assert!(prop.evidence.iter().any(|e| e.decision == DecisionKind::ProposeConcept));
        assert!(prop.evidence.iter().any(|e| e.decision == DecisionKind::PreferredLabel));
        assert!(!prop.definitions.is_empty(), "proposed concept {} missing extractive definition", prop.iri);
    }

    let text_rep = score_revision(&text_rev);
    let full_rep = score_revision(&full_rev);

    println!(
        "\n=== Vocabulary Capture Hold-Out Evaluation ({label}: model={}, backend={}, device={}) ===",
        encoder.model().id,
        encoder.execution().backend,
        encoder.execution().device
    );
    println!(
        "| Evidence Mode | Proposed Concepts | Held-Out Concepts | Held-Out Labels (pref+alt) | Seed altLabels | Held-Out Broader Links |"
    );
    println!("| --- | ---: | ---: | ---: | ---: | ---: |");
    println!(
        "| Text-only (`turbo:keywords` YAKE) | {} | {}/{} ({:.1}%) | {}/{} ({:.1}%) | {}/{} ({:.1}%) | {}/{} ({:.1}%) |",
        text_rep.proposed_count,
        text_rep.concepts_recovered,
        text_rep.total_held_out_concepts,
        100.0 * text_rep.concepts_recovered as f64 / text_rep.total_held_out_concepts as f64,
        text_rep.labels_recovered,
        text_rep.total_held_out_labels,
        100.0 * text_rep.labels_recovered as f64 / text_rep.total_held_out_labels as f64,
        text_rep.seed_alt_labels_recovered,
        text_rep.total_seed_alt_labels,
        100.0 * text_rep.seed_alt_labels_recovered as f64 / text_rep.total_seed_alt_labels as f64,
        text_rep.broader_links_recovered,
        text_rep.total_held_out_broader,
        100.0 * text_rep.broader_links_recovered as f64 / text_rep.total_held_out_broader as f64,
    );
    println!(
        "| Full analysis (POS/lemma/deps/coref/NER/relations/linker) | {} | {}/{} ({:.1}%) | {}/{} ({:.1}%) | {}/{} ({:.1}%) | {}/{} ({:.1}%) |\n",
        full_rep.proposed_count,
        full_rep.concepts_recovered,
        full_rep.total_held_out_concepts,
        100.0 * full_rep.concepts_recovered as f64 / full_rep.total_held_out_concepts as f64,
        full_rep.labels_recovered,
        full_rep.total_held_out_labels,
        100.0 * full_rep.labels_recovered as f64 / full_rep.total_held_out_labels as f64,
        full_rep.seed_alt_labels_recovered,
        full_rep.total_seed_alt_labels,
        100.0 * full_rep.seed_alt_labels_recovered as f64 / full_rep.total_seed_alt_labels as f64,
        full_rep.broader_links_recovered,
        full_rep.total_held_out_broader,
        100.0 * full_rep.broader_links_recovered as f64 / full_rep.total_held_out_broader as f64,
    );

    verify_proposed_embeddings_load_and_link(&full_rev, &full_emb, &mut encoder);
    (text_rep, full_rep)
}

fn verify_proposed_embeddings_load_and_link(
    revision: &OntologyRevision,
    embeddings: &ConceptEmbeddingSet,
    encoder: &mut ConceptEncoder,
) {
    let provider = embeddings
        .to_ontology_provider(
            revision,
            true,
            ConceptProviderOptions { min_dense_similarity: 0.45, ..ConceptProviderOptions::default() },
        )
        .expect("load proposed revision + ConceptEmbeddingSet into OntologyProvider");

    let mut tagger_cfg = ConceptTaggerConfig {
        inputs: ConceptInputSelection::keywords_only(),
        languages: vec!["en".to_owned()],
        ..ConceptTaggerConfig::default()
    };
    tagger_cfg.linker.nil_threshold = 0.25;
    let tagger = ConceptTagger::new(tagger_cfg).add_provider(provider);

    let probe_spec = fixture::CorpusDocSpec {
        doc_id: "probe-new-concepts",
        date_iso: "2026-04-01",
        category: "grid-telemetry",
        text: "Field engineers connected the string inverter, BMS, VRFB, synchrophasor, and MPPT to the solar panel.",
        entities: &[],
        plural_nouns: &[],
        copulas: &[],
        appositions: &[],
        abbreviations: &[],
        coref_pairs: &[],
        relations: &[],
    };
    let mut doc = build_text_only_doc(&probe_spec);
    assert!(doc.get_key(&Key::<Sentences>::DEFAULT).is_some());
    assert!(doc.get_key(&Key::<Tokens>::DEFAULT).is_some());
    assert!(doc.get_key(&Key::<Terms>::DEFAULT).is_some());

    tagger.annotate_document(&mut doc, Some(encoder)).expect("ConceptTagger links proposed concepts");
    let tagged = doc.require(&Key::<Concepts>::DEFAULT).unwrap();
    assert!(!tagged.is_empty(), "ConceptTagger must emit linked occurrences for proposed concepts");

    let linked_iris: BTreeSet<&str> = (0..tagged.len()).map(|i| tagged.concept_iri.get(i)).collect();
    assert!(
        linked_iris.contains("https://purl.org/open-energy/skos#StringInverter"),
        "expected minted StringInverter IRI in linked concepts: {linked_iris:?}"
    );
    assert!(
        linked_iris.contains("https://purl.org/open-energy/skos#BatteryManagementSystem"),
        "expected BMS acronym to link to minted BatteryManagementSystem IRI: {linked_iris:?}"
    );
    assert!(
        linked_iris.contains("https://purl.org/open-energy/skos#PhasorMeasurementUnit"),
        "expected synchrophasor altLabel to link to minted PhasorMeasurementUnit IRI: {linked_iris:?}"
    );
    assert!(
        linked_iris.contains("https://purl.org/open-energy/skos#PvModule"),
        "expected proposed seed altLabel 'solar panel' to link to seed oeo:PvModule: {linked_iris:?}"
    );
}

#[test]
fn hold_out_eval_full_analysis_outperforms_text_only_and_links_proposed_concepts() {
    let _guard = SERIAL_EVAL.lock().unwrap_or_else(|e| e.into_inner());
    let bundle = tiny_nomic_bundle();
    let (text_rep, full_rep) = run_hold_out_comparison(&bundle, "CI tiny-nomic");

    assert_eq!(full_rep.concepts_recovered, 8, "full analysis must recover all 8/8 held-out concepts");
    assert_eq!(full_rep.seed_alt_labels_recovered, 4, "full analysis must recover all 4/4 seed altLabels");
    assert!(
        full_rep.concepts_recovered > text_rep.concepts_recovered,
        "full analysis concept recall ({}) must beat text-only ({})",
        full_rep.concepts_recovered,
        text_rep.concepts_recovered
    );
    assert!(
        full_rep.labels_recovered > text_rep.labels_recovered + 6,
        "full analysis label recovery ({}) must substantially beat text-only ({})",
        full_rep.labels_recovered,
        text_rep.labels_recovered
    );
    assert!(
        full_rep.broader_links_recovered > text_rep.broader_links_recovered,
        "full analysis broader link recovery ({}) must beat text-only ({})",
        full_rep.broader_links_recovered,
        text_rep.broader_links_recovered
    );
    assert!(full_rep.broader_links_recovered >= 7, "expected >= 7/8 broader links recovered");
}

#[test]
fn hold_out_eval_on_pinned_pretrained_bundle() {
    let _guard = SERIAL_EVAL.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(raw_path) = std::env::var("TURBO_TEST_BUNDLE") else {
        println!("hold_out_eval_on_pinned_pretrained_bundle: skipped (TURBO_TEST_BUNDLE is not set)");
        return;
    };
    let bundle_dir = turbo_pins::require(PathBuf::from(raw_path));
    let (text_rep, full_rep) = run_hold_out_comparison(&bundle_dir, "Pinned Pretrained Bundle");

    assert_eq!(full_rep.concepts_recovered, 8, "pinned bundle full analysis recovers 8/8 held-out concepts");
    assert_eq!(full_rep.seed_alt_labels_recovered, 4, "pinned bundle full analysis recovers 4/4 seed altLabels");
    assert!(full_rep.concepts_recovered > text_rep.concepts_recovered);
    assert!(full_rep.labels_recovered > text_rep.labels_recovered + 6);
    assert!(full_rep.broader_links_recovered > text_rep.broader_links_recovered);
    assert!(full_rep.broader_links_recovered >= 7);
}
