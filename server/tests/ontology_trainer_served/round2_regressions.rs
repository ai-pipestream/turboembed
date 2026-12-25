//! Served gRPC Round 2 regression tests for:
//! 1. Refusing malformed `seed_revision` / `auto_train_seed` spans (`start > end`, out of range)
//!    and invalid/unspecified `DecisionKind` tags with `TURBO_E_INVALID_ARGUMENT` by field name.
//! 2. Automatic incremental server training (`auto_train_document_interval`) scrubbing
//!    disallowed PII `DecisionEvidence` rows and ghost `PiiTag`s after PII tightening.

use std::time::Duration;

use tonic::Code;
use turbo_analysis::export::export;
use turbo_analysis::{Document, Edge, Edges, Ix, IxRange, Key, Provenance, Span, Spans, TagSet, ViewId};
use turbo_analysis_layers::{
    CustomKinds, Entities, Pii, PiiDetectors, PiiEvidence, PiiKind, PiiMention, Sentences, Tokens,
};
use turbo_entity_linker::layer::{LinkedEntities, NilReason};
use turbo_kserve::api::TURBO_E_INVALID_ARGUMENT;
use turbo_kserve::config::DEFAULT_MAX_MESSAGE_BYTES as MAX;
use turbo_kserve::proto::ontology::turbo_ontology_trainer_service_client::TurboOntologyTrainerServiceClient;
use turbo_kserve::proto::ontology::{
    ConceptStatus, ConfigureOntologyEvidenceRequest, DecisionEvidence as PbDecisionEvidence, DecisionKind,
    EvidencePointer as PbEvidencePointer, ExtractiveDefinition as PbDefinition, GetOntologyRevisionRequest,
    GetVocabularyEvidenceStatusRequest, ListOntologyRevisionsRequest, LocalizedLabel as PbLabel,
    OntologyConcept as PbConcept, OntologyRevision as PbRevision, OntologySchemeHeader as PbSchemeHeader,
    OntologyTrainerConfig, PiiFilterConfig, PiiKindPolicy, TermEvidenceKey as PbEvidenceKey, TrainOntologyRequest,
};
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::*;
use turbo_kserve::results::disclosure::{Disclosure, PiiOutputPolicy};
use turbo_kserve::results::document::codecs;
use turbo_kserve::sink::{DEFAULT_SINK_QUEUE_BYTES, DEFAULT_SINK_QUEUE_ITEMS, SinkConfig, SinkTyped};
use turbo_kserve::{Serve, Server};

use super::automatic_runs::status_with_revisions;
use super::common::refusal;
use super::helpers::{SERVED_GPU_LOCK, requested_device_name, required_backend, run_progressive, test_embed_bundle};

pub(super) async fn start_trainer_node(
    tag: &str,
) -> (
    turbo_scratch::Scratch,
    Server,
    String,
    AnalysisServiceClient<tonic::transport::Channel>,
    TurboOntologyTrainerServiceClient<tonic::transport::Channel>,
) {
    let dir =
        turbo_scratch::Scratch::at(std::env::temp_dir().join(format!("ontology-r2-{tag}-{}", std::process::id())));
    std::fs::create_dir_all(dir.path()).unwrap();
    let srv = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        Vec::new(),
        MAX,
        Serve {
            admin: true,
            pii_output: PiiOutputPolicy::ALL,
            ontology_trainer_sink: true,
            ontology_trainer_dir: Some(dir.path().join("store")),
            ..Serve::default()
        },
    )
    .await
    .unwrap();
    let uri = format!("http://{}", srv.local_addr());
    let mut analysis = AnalysisServiceClient::connect(uri.clone())
        .await
        .unwrap()
        .max_decoding_message_size(MAX)
        .max_encoding_message_size(MAX);
    let ontology = TurboOntologyTrainerServiceClient::connect(uri.clone())
        .await
        .unwrap()
        .max_decoding_message_size(MAX)
        .max_encoding_message_size(MAX);
    let loaded = analysis
        .load_bundle(LoadBundleRequest {
            name: "embed".into(),
            bundle: test_embed_bundle().to_string_lossy().into_owned(),
            sessions: 1,
            device_name: requested_device_name(),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    if let Some(req) = required_backend() {
        assert_eq!(loaded.capabilities.unwrap().execution.unwrap().backend, req as i32);
    }
    (dir, srv, uri, analysis, ontology)
}

pub(super) fn sample_seed_revision() -> PbRevision {
    PbRevision {
        revision_id: "seed-rev-0".into(),
        parent_revision_id: None,
        snapshot_version: 0,
        pii_filter: Some(PiiFilterConfig { enabled: true, global_permission_ref: None, allowed_kinds: Vec::new() }),
        scheme: Some(PbSchemeHeader {
            scheme_id: "https://purl.org/open-energy/skos#Scheme".into(),
            namespace: "https://purl.org/open-energy/skos#".into(),
            pref_labels: vec![PbLabel { text: "Open Energy".into(), lang: "en".into(), pii_tags: Vec::new() }],
            categories: Vec::new(),
            first_seen_epoch_day: None,
            last_seen_epoch_day: None,
        }),
        concepts: vec![PbConcept {
            iri: "https://purl.org/open-energy/skos#SolarInverter".into(),
            status: ConceptStatus::Accepted as i32,
            pref_labels: vec![PbLabel { text: "Solar inverter".into(), lang: "en".into(), pii_tags: Vec::new() }],
            alt_labels: Vec::new(),
            hidden_labels: Vec::new(),
            definitions: vec![PbDefinition {
                text: "Solar power converter.".into(),
                lang: "en".into(),
                source_doc_id: "seed-doc".into(),
                source_start: 0,
                source_end: 22,
                pii_tags: Vec::new(),
            }],
            broader: Vec::new(),
            narrower: Vec::new(),
            related: Vec::new(),
            entity_kinds: Vec::new(),
            categories: Vec::new(),
            first_seen_epoch_day: None,
            last_seen_epoch_day: None,
            pii_tags: Vec::new(),
            evidence: vec![PbDecisionEvidence {
                decision: DecisionKind::ProposeConcept as i32,
                subject_iri: "https://purl.org/open-energy/skos#SolarInverter".into(),
                value: "Solar inverter".into(),
                source_layer: "turbo:entities".into(),
                evidence_key: Some(PbEvidenceKey { folded_surface: "solar inverter".into(), language: "en".into() }),
                term_count: 2,
                doc_frequency: 2,
                score: 0.9,
                pointers: vec![PbEvidencePointer { doc_id: "seed-doc".into(), start: 0, end: 14 }],
                detail: "seed".into(),
            }],
        }],
    }
}

#[tokio::test]
async fn proto_conversion_refuses_malformed_spans_and_invalid_decision_kinds_by_field_name() {
    let _gpu = SERVED_GPU_LOCK.lock().await;
    let (_dir, srv, _uri, _analysis, mut ontology) = start_trainer_node("proto-refusals").await;
    let base_cfg = OntologyTrainerConfig {
        scheme_id: "https://purl.org/open-energy/skos#Scheme".into(),
        min_term_count: 2,
        min_doc_frequency: 2,
        max_proposals: 10,
        ..Default::default()
    };

    let mut inv_def = sample_seed_revision();
    inv_def.concepts[0].definitions[0].source_start = 25;
    inv_def.concepts[0].definitions[0].source_end = 10;

    let mut oor_def = sample_seed_revision();
    oor_def.concepts[0].definitions[0].source_end = u32::MAX;

    let mut inv_ptr = sample_seed_revision();
    inv_ptr.concepts[0].evidence[0].pointers[0].start = 30;
    inv_ptr.concepts[0].evidence[0].pointers[0].end = 5;

    let mut oor_ptr = sample_seed_revision();
    oor_ptr.concepts[0].evidence[0].pointers[0].end = u32::MAX;

    let mut unspec_dec = sample_seed_revision();
    unspec_dec.concepts[0].evidence[0].decision = DecisionKind::Unspecified as i32;

    let mut unknown_dec = sample_seed_revision();
    unknown_dec.concepts[0].evidence[0].decision = 99;

    let cases = [
        (inv_def, "definitions[0]"),
        (oor_def, "definitions[0]"),
        (inv_ptr, "pointers[0]"),
        (oor_ptr, "pointers[0]"),
        (unspec_dec, "decision"),
        (unknown_dec, "decision"),
    ];

    for (bad_seed, expected_sub) in cases {
        let err_cfg = ontology
            .configure_ontology_evidence(ConfigureOntologyEvidenceRequest {
                auto_train_seed: Some(bad_seed.clone()),
                ..Default::default()
            })
            .await
            .unwrap_err();
        let (code_c, tc_c) = refusal(&err_cfg);
        assert_eq!((code_c, tc_c), (Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT));
        assert!(
            err_cfg.message().contains("auto_train_seed") && err_cfg.message().contains(expected_sub),
            "ConfigureOntologyEvidence must name auto_train_seed and {expected_sub}, got: {}",
            err_cfg.message()
        );

        let err_train = ontology
            .train_ontology(TrainOntologyRequest {
                model: "embed".into(),
                config: Some(base_cfg.clone()),
                seed_revision: Some(bad_seed),
                ..Default::default()
            })
            .await
            .unwrap_err();
        let (code_t, tc_t) = refusal(&err_train);
        assert_eq!((code_t, tc_t), (Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT));
        assert!(
            err_train.message().contains("seed_revision") && err_train.message().contains(expected_sub),
            "TrainOntology must name seed_revision and {expected_sub}, got: {}",
            err_train.message()
        );
    }

    srv.stop().await;
}

fn build_incremental_pii_graph(with_pii: bool, idx: usize) -> Vec<u8> {
    let text = if with_pii {
        format!("A string inverter in Phoenix is a power converter inspected by Alice Smith and Alice unit {idx}.")
    } else {
        format!("Each string inverter in Phoenix stabilizes feeder busbars {idx}.")
    };
    let mut doc = Document::new(text.as_str());
    let mut sents = Spans::<Sentences>::new(ViewId::SOURCE);
    sents.push(Span::new(0, text.len() as u32));
    doc.add(&Key::DEFAULT, Sentences { spans: sents }, Provenance::by("test:sentences")).unwrap();

    let mut tok_spans = Spans::<Tokens>::new(ViewId::SOURCE);
    let mut tok_vec = Vec::new();
    let mut at = None;
    for (i, ch) in text.char_indices() {
        if ch.is_alphanumeric() {
            at.get_or_insert(i);
        } else if let Some(s) = at.take() {
            let sp = Span::new(s as u32, i as u32);
            tok_spans.push(sp);
            tok_vec.push(sp);
        }
    }
    if let Some(s) = at {
        let sp = Span::new(s as u32, text.len() as u32);
        tok_spans.push(sp);
        tok_vec.push(sp);
    }
    doc.add(
        &Key::DEFAULT,
        Tokens { spans: tok_spans, sentence: Some(vec![Ix::new(0); tok_vec.len()]) },
        Provenance::by("test:tokens"),
    )
    .unwrap();

    let ents_spec: &[(&str, &str)] = if with_pii {
        &[
            ("string inverter", "INVERTER"),
            ("Phoenix", "LOCATION"),
            ("Alice Smith", "PERSON"),
            ("Alice unit", "INVERTER"),
        ]
    } else {
        &[("string inverter", "INVERTER"), ("Phoenix", "LOCATION")]
    };
    let kinds = TagSet::new("ner", &["INVERTER", "LOCATION", "PERSON"]);
    let (mut esp, mut et, mut ek, mut esc) =
        (Spans::<Entities>::new(ViewId::SOURCE), Vec::new(), Vec::new(), Vec::new());
    for &(surf, k) in ents_spec {
        let s = text.find(surf).unwrap() as u32;
        let sp = Span::new(s, s + surf.len() as u32);
        let lo = tok_vec.iter().position(|t| t.end > sp.start && t.start < sp.end).unwrap() as u32;
        let hi = tok_vec.iter().rposition(|t| t.end > sp.start && t.start < sp.end).unwrap() as u32 + 1;
        esp.push(sp);
        et.push(IxRange::new(lo, hi));
        ek.push(kinds.tag(k).unwrap());
        esc.push(0.95);
    }
    let ent_id = Key::<Entities>::DEFAULT.id();
    doc.add(
        &Key::DEFAULT,
        Entities { spans: esp, tokens: et, kind: ek, kinds, score: esc },
        Provenance::by("test:ent"),
    )
    .unwrap();

    if with_pii {
        let linked = LinkedEntities {
            kb_id: vec![None, None, None, Some("https://purl.org/open-energy/skos#SolarInverter".into())],
            provider_id: vec!["seed".into(); 4],
            canonical_name: vec![String::new(), String::new(), String::new(), "Solar inverter".into()],
            matched_alias: vec![String::new(), String::new(), String::new(), "Alice unit".into()],
            score: vec![0.0, 0.0, 0.0, 0.96],
            nil_reason: vec![
                Some(NilReason::BelowThreshold),
                Some(NilReason::BelowThreshold),
                Some(NilReason::BelowThreshold),
                None,
            ],
            nil_cluster: vec![Some(0), Some(1), Some(2), None],
            candidates: vec![Vec::new(); 4],
        };
        let prov_ent = |name: &'static str| Provenance {
            annotator: name,
            version: "1",
            config: 0,
            model: None,
            execution: None,
            reads: vec![ent_id],
            on: vec![ent_id],
        };
        doc.add(&Key::DEFAULT, linked, prov_ent("test:linked")).unwrap();
        let rel_kinds = TagSet::new("rel", &["inspected_by"]);
        let edges = Edges::<Entities, Entities>::new(
            rel_kinds.clone(),
            [Edge::new(Ix::new(0), Ix::new(2), rel_kinds.tag("inspected_by").unwrap(), 0.93)],
        );
        doc.add(&Key::DEFAULT, edges, prov_ent("test:edges")).unwrap();
    }

    let mut custom = CustomKinds::new();
    let person_k = custom.add("person").unwrap();
    let mut dets = PiiDetectors::new();
    let det = dets.add("test", "1").unwrap();
    let mut pii = Pii::with_tables(ViewId::SOURCE, custom, dets);
    let ev = [PiiEvidence::Shape];
    let mut items = vec![(text.find("Phoenix").unwrap() as u32, "Phoenix", PiiKind::City)];
    if with_pii {
        items.push((text.find("Alice Smith").unwrap() as u32, "Alice Smith", person_k));
        items.push((text.find("Alice unit").unwrap() as u32, "Alice unit", person_k));
    }
    items.sort_by(|a, b| {
        turbo_analysis_layers::mention_order(a.0, a.0 + a.1.len() as u32, a.2)
            .cmp(&turbo_analysis_layers::mention_order(b.0, b.0 + b.1.len() as u32, b.2))
    });
    for (s, surf, kind) in items {
        pii.push(PiiMention {
            span: Span::new(s, s + surf.len() as u32),
            kind,
            detector: det,
            evidence: &ev,
            score: None,
            normalized: surf,
        });
    }
    doc.add(&Key::DEFAULT, pii, Provenance::by("test:pii")).unwrap();
    export(&doc, codecs()).unwrap().to_bytes().unwrap()
}

#[tokio::test]
async fn served_auto_train_incremental_tightening_scrubs_seed_evidence_and_ghost_pii_tags() {
    let _gpu = SERVED_GPU_LOCK.lock().await;
    let (_dir, trainer_srv, trainer_uri, _analysis, mut ontology) = start_trainer_node("auto-pii").await;
    let trainer_cfg = OntologyTrainerConfig {
        scheme_id: "https://purl.org/open-energy/skos#Scheme".into(),
        min_term_count: 2,
        min_doc_frequency: 2,
        max_proposals: 12,
        ..Default::default()
    };
    ontology
        .configure_ontology_evidence(ConfigureOntologyEvidenceRequest {
            pii_filter: Some(PiiFilterConfig {
                enabled: true,
                global_permission_ref: None,
                allowed_kinds: vec![
                    PiiKindPolicy { kind: "city".into(), permission_ref: "consent:city-v1".into() },
                    PiiKindPolicy { kind: "person".into(), permission_ref: "consent:person-v1".into() },
                ],
            }),
            default_language: Some("en".into()),
            auto_train_document_interval: 2,
            auto_train_model: Some("embed".into()),
            auto_train_config: Some(trainer_cfg.clone()),
            auto_train_seed: Some(sample_seed_revision()),
        })
        .await
        .unwrap();

    let upstream = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        Vec::new(),
        MAX,
        Serve {
            admin: true,
            pii_output: PiiOutputPolicy::ALL,
            sink: Some(SinkConfig {
                endpoint: trainer_uri.clone(),
                max_queue_items: DEFAULT_SINK_QUEUE_ITEMS,
                max_queue_bytes: DEFAULT_SINK_QUEUE_BYTES,
                documents: true,
                typed: Some(SinkTyped { view: 0, offsets: OffsetMode::Utf8 }),
                pii_output: Disclosure::FULL,
            }),
            ..Serve::default()
        },
    )
    .await
    .unwrap();
    let mut up_client = AnalysisServiceClient::connect(format!("http://{}", upstream.local_addr())).await.unwrap();

    for idx in 0..2 {
        run_progressive(
            &mut up_client,
            AnalyzePipelineRequest {
                doc_id: format!("opt-doc-{idx}"),
                initial_graph: build_incremental_pii_graph(true, idx),
                steps: vec!["turbo-stem:terms".into(), "turbo-keywords:yake".into()],
                pii_output: Some(PiiOutputOptions { full_text: true, ..Default::default() }),
                ..Default::default()
            },
        )
        .await;
    }
    while ontology
        .get_vocabulary_evidence_status(GetVocabularyEvidenceStatusRequest {})
        .await
        .unwrap()
        .into_inner()
        .status
        .unwrap()
        .revisions_count
        < 1
    {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    ontology
        .configure_ontology_evidence(ConfigureOntologyEvidenceRequest {
            pii_filter: Some(PiiFilterConfig {
                enabled: true,
                global_permission_ref: None,
                allowed_kinds: vec![PiiKindPolicy { kind: "city".into(), permission_ref: "consent:city-v2".into() }],
            }),
            default_language: Some("en".into()),
            auto_train_document_interval: 2,
            auto_train_model: Some("embed".into()),
            auto_train_config: Some(trainer_cfg),
            auto_train_seed: None,
        })
        .await
        .unwrap();

    for idx in 2..4 {
        run_progressive(
            &mut up_client,
            AnalyzePipelineRequest {
                doc_id: format!("tight-doc-{idx}"),
                initial_graph: build_incremental_pii_graph(false, idx),
                steps: vec!["turbo-stem:terms".into(), "turbo-keywords:yake".into()],
                pii_output: Some(PiiOutputOptions { full_text: true, ..Default::default() }),
                ..Default::default()
            },
        )
        .await;
    }
    let start = std::time::Instant::now();
    while upstream.sink_stats().unwrap().offered < 4 && start.elapsed() < Duration::from_secs(10) {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let _ = upstream.close_sink(Duration::from_secs(10)).await;
    status_with_revisions(&trainer_uri, 2).await;

    let listed = ontology.list_ontology_revisions(ListOntologyRevisionsRequest {}).await.unwrap().into_inner();
    assert_eq!(listed.revisions.len(), 2);
    let rev2 = ontology
        .get_ontology_revision(GetOntologyRevisionRequest {
            revision_id: listed.revisions[1].revision_id.clone(),
            include_embeddings: false,
        })
        .await
        .unwrap()
        .into_inner()
        .revision
        .unwrap();

    let si = rev2
        .concepts
        .iter()
        .find(|c| c.iri == "https://purl.org/open-energy/skos#StringInverter")
        .expect("StringInverter retained");
    assert!(si.pii_tags.is_empty(), "no ghost city PiiTag on StringInverter after [city, person] def dropped");
    for c in &rev2.concepts {
        assert!(!c.iri.contains("Alice"));
        for ev in &c.evidence {
            assert!(
                !ev.value.contains("Alice")
                    && !ev.detail.contains("Alice")
                    && !ev.subject_iri.contains("Alice")
                    && !ev.evidence_key.as_ref().is_some_and(|k| k.folded_surface.contains("alice")),
                "disallowed person PII leaked into incremental auto-train DecisionEvidence: {ev:?}"
            );
        }
    }

    upstream.stop().await;
    trainer_srv.stop().await;
}
