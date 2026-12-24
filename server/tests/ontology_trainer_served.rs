//! End-to-end served gRPC tests for `TurboOntologyTrainerService` and
//! `TurboSinkService.StreamDocuments` vocabulary capture:
//!
//! 1. Upstream analysis `turbo-kserve` server forwarding analyzed documents
//!    (`TypedDocumentResult` + `DocumentGraph`) over `--sink-endpoint` to a
//!    downstream ontology trainer `turbo-kserve` server.
//! 2. `ConfigureOntologyEvidence` (including PII opt-out refusal without
//!    `permission_ref`, per-kind `"city"` permission tracking, and automatic
//!    `auto_train_document_interval` snapshot training).
//! 3. `TrainOntology` with a seed scheme, producing a proposed SKOS
//!    `OntologyRevision` + `ConceptEmbeddingSet` on CPU or CUDA, registering
//!    the resulting scheme + embeddings directly into `ConceptSchemes`, and
//!    linking occurrences of the newly proposed concepts via `AnalyzeDocumentProgressive`
//!    (`turbo:concepts`).

#![cfg(feature = "full")]

mod common;
#[path = "ontology_trainer_served/deleted_spans.rs"]
mod deleted_spans;
#[path = "ontology_trainer_served/helpers.rs"]
mod helpers;
#[path = "ontology_trainer_served/kept_store.rs"]
mod kept_store;
#[path = "ontology_trainer_served/refused_configure.rs"]
mod refused_configure;
#[path = "ontology_trainer_served/round2_regressions.rs"]
mod round2_regressions;
#[path = "ontology_trainer_served/wire_syntax_and_stream.rs"]
mod wire_syntax_and_stream;

use std::time::Duration;

use common::refusal;
use helpers::{
    SEED_ENERGY_TTL, SERVED_GPU_LOCK, build_ingested_graph, requested_device_name, required_backend, run_progressive,
    test_embed_bundle,
};
use tonic::Code;
use turbo_kserve::api::TURBO_E_INVALID_ARGUMENT;
use turbo_kserve::config::DEFAULT_MAX_MESSAGE_BYTES as MAX;
use turbo_kserve::proto::ontology::turbo_ontology_trainer_service_client::TurboOntologyTrainerServiceClient;
use turbo_kserve::proto::ontology::{
    ConceptStatus, ConfigureOntologyEvidenceRequest, DecisionKind, GetOntologyRevisionRequest,
    GetVocabularyEvidenceStatusRequest, ListOntologyRevisionsRequest, OntologyTrainerConfig, PiiFilterConfig,
    PiiKindPolicy, TrainOntologyRequest,
};
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::typed_annotation::Value as AnnValue;
use turbo_kserve::proto::result::*;
use turbo_kserve::results::disclosure::{Disclosure, PiiOutputPolicy};
use turbo_kserve::sink::{DEFAULT_SINK_QUEUE_BYTES, DEFAULT_SINK_QUEUE_ITEMS, SinkConfig, SinkTyped};
use turbo_kserve::{Serve, Server};

#[tokio::test]
async fn sink_fed_ontology_trainer_captures_typed_evidence_enforces_pii_and_links_proposed_concepts() {
    let _gpu = SERVED_GPU_LOCK.lock().await;
    let dir = turbo_scratch::Scratch::at(
        std::env::temp_dir().join(format!("ontology-trainer-served-{}", std::process::id())),
    );
    std::fs::create_dir_all(dir.path()).unwrap();

    // 1. Start downstream ontology trainer server serving BOTH TurboSinkService and TurboOntologyTrainerService.
    let trainer_server = Server::start(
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
    let trainer_uri = format!("http://{}", trainer_server.local_addr());

    let mut trainer_analysis = AnalysisServiceClient::connect(trainer_uri.clone())
        .await
        .unwrap()
        .max_decoding_message_size(MAX)
        .max_encoding_message_size(MAX);
    let mut ontology_client = TurboOntologyTrainerServiceClient::connect(trainer_uri.clone())
        .await
        .unwrap()
        .max_decoding_message_size(MAX)
        .max_encoding_message_size(MAX);

    // Load dense embedding bundle onto the trainer server (CPU or CUDA).
    let bundle_path = test_embed_bundle();
    let loaded = trainer_analysis
        .load_bundle(LoadBundleRequest {
            name: "embed".into(),
            bundle: bundle_path.to_string_lossy().into_owned(),
            sessions: 1,
            device_name: requested_device_name(),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    let exec = loaded.capabilities.unwrap().execution.expect("bundle execution info");
    println!("ontology_trainer_served bundle execution: {exec:?}");
    if let Some(req) = required_backend() {
        assert_eq!(exec.backend, req as i32, "trainer bundle must run on required backend {req:?}");
    }

    // Load seed SKOS scheme onto trainer server.
    trainer_analysis
        .load_concept_scheme(LoadConceptSchemeRequest {
            name: "energy-seed".into(),
            content: SEED_ENERGY_TTL.as_bytes().to_vec(),
            format: "turtle".into(),
            ..Default::default()
        })
        .await
        .unwrap();

    // Refusal check: turning off PII filtering for `city` without a permission_ref is refused with TURBO_E_INVALID_ARGUMENT.
    let bad_pii = ontology_client
        .configure_ontology_evidence(ConfigureOntologyEvidenceRequest {
            pii_filter: Some(PiiFilterConfig {
                enabled: true,
                global_permission_ref: None,
                allowed_kinds: vec![PiiKindPolicy { kind: "city".into(), permission_ref: "  ".into() }],
            }),
            ..Default::default()
        })
        .await
        .unwrap_err();
    let (code, tc) = refusal(&bad_pii);
    let msg = bad_pii.message();
    assert_eq!(code, Code::InvalidArgument);
    assert_eq!(tc, TURBO_E_INVALID_ARGUMENT);
    assert!(msg.contains("pii_filter.allowed_kinds.permission_ref"), "unexpected refusal message: {msg}");

    // Configure `city` opt-out with a valid consent reference + automatic training every 3 documents.
    let configured = ontology_client
        .configure_ontology_evidence(ConfigureOntologyEvidenceRequest {
            pii_filter: Some(PiiFilterConfig {
                enabled: true,
                global_permission_ref: None,
                allowed_kinds: vec![PiiKindPolicy {
                    kind: "city".into(),
                    permission_ref: "consent:substation-cities-2026".into(),
                }],
            }),
            default_language: Some("en".into()),
            auto_train_document_interval: 3,
            auto_train_model: Some("embed".into()),
            auto_train_config: Some(OntologyTrainerConfig {
                scheme_id: "https://purl.org/open-energy/skos#Scheme".into(),
                min_term_count: 2,
                min_doc_frequency: 2,
                max_proposals: 10,
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner()
        .status
        .unwrap();
    assert_eq!(configured.auto_train_document_interval, 3);

    // 2. Start upstream analysis server forwarding TypedDocumentResult items to `trainer_uri` via `--sink-endpoint`.
    let analysis_server = Server::start(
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
    let mut upstream_client = AnalysisServiceClient::connect(format!("http://{}", analysis_server.local_addr()))
        .await
        .unwrap()
        .max_decoding_message_size(MAX)
        .max_encoding_message_size(MAX);

    let g1 = build_ingested_graph(
        "A string inverter converts rooftop solar output in Phoenix. Contact ops@grid.example.com.",
        &[("string inverter", "INVERTER"), ("Phoenix", "LOCATION"), ("ops@grid.example.com", "CONCEPT")],
        Some("Phoenix"),
        Some("ops@grid.example.com"),
    );
    let g2 = build_ingested_graph(
        "Each string inverter stabilizes microgrid feeders near Phoenix. Email ops@grid.example.com.",
        &[("string inverter", "INVERTER"), ("Phoenix", "LOCATION"), ("ops@grid.example.com", "CONCEPT")],
        Some("Phoenix"),
        Some("ops@grid.example.com"),
    );
    let g3 = build_ingested_graph(
        "The string inverter regulates substation voltage in Phoenix.",
        &[("string inverter", "INVERTER"), ("Phoenix", "LOCATION")],
        Some("Phoenix"),
        None,
    );

    for (idx, g) in [g1, g2, g3].into_iter().enumerate() {
        run_progressive(
            &mut upstream_client,
            AnalyzePipelineRequest {
                doc_id: format!("sink-doc-{idx}"),
                initial_graph: g,
                steps: vec!["turbo-stem:terms".into(), "turbo-keywords:yake".into(), "turbo:phrase-chunks".into()],
                pii_output: Some(PiiOutputOptions { full_text: true, ..Default::default() }),
                ..Default::default()
            },
        )
        .await;
    }

    let start = std::time::Instant::now();
    while analysis_server.sink_stats().unwrap().offered < 3 && start.elapsed() < Duration::from_secs(10) {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let sink_stats = analysis_server.close_sink(Duration::from_secs(15)).await.expect("sink configured");
    assert_eq!(sink_stats.accepted, 3, "downstream ontology trainer sink must accept all 3 items: {sink_stats:?}");

    let status = ontology_client
        .get_vocabulary_evidence_status(GetVocabularyEvidenceStatusRequest {})
        .await
        .unwrap()
        .into_inner()
        .status
        .unwrap();
    assert_eq!(status.documents_ingested, 3);
    assert!(status.distinct_terms >= 2);
    assert_eq!(status.revisions_count, 1, "auto_train_document_interval=3 must have produced an automatic revision");

    // 3. Explicit `TrainOntology` call building on `seed_loaded_scheme = "energy-seed"` and registering
    //    the resulting scheme + embeddings under `"energy-expanded"` for immediate `turbo:concepts` linking.
    let trained = ontology_client
        .train_ontology(TrainOntologyRequest {
            model: "embed".into(),
            config: Some(OntologyTrainerConfig {
                scheme_id: "https://purl.org/open-energy/skos#Scheme".into(),
                revision_id: Some("rev-energy-v1".into()),
                min_term_count: 2,
                min_doc_frequency: 2,
                max_proposals: 12,
                ..Default::default()
            }),
            seed_revision: None,
            seed_loaded_scheme: Some("energy-seed".into()),
            register_concept_scheme: true,
            register_name: Some("energy-expanded".into()),
            include_proposed_in_registered_scheme: true,
        })
        .await
        .unwrap()
        .into_inner();

    let rev = trained.revision.expect("OntologyRevision");
    let emb = trained.embeddings.expect("ConceptEmbeddingSet");
    assert_eq!(rev.revision_id, "rev-energy-v1");
    assert_eq!(rev.parent_revision_id.as_deref(), Some("loaded-energy-seed"));
    assert!(emb.dim > 0);

    for c in &rev.concepts {
        for lbl in c.pref_labels.iter().chain(&c.alt_labels) {
            assert!(!lbl.text.contains("ops@grid.example.com"), "email PII leaked into label: {}", lbl.text);
        }
        for def in &c.definitions {
            assert!(!def.text.contains("ops@grid.example.com"), "email PII leaked into definition: {}", def.text);
        }
    }

    let string_inv = rev
        .concepts
        .iter()
        .find(|c| {
            c.status == ConceptStatus::Proposed as i32
                && c.pref_labels.iter().any(|l| l.text.eq_ignore_ascii_case("string inverter"))
        })
        .expect("expected proposed 'string inverter' concept");
    assert_eq!(string_inv.iri, "https://purl.org/open-energy/skos#StringInverter");
    assert!(string_inv.evidence.iter().any(|e| e.decision == DecisionKind::ProposeConcept as i32));

    let phoenix = rev
        .concepts
        .iter()
        .find(|c| c.pref_labels.iter().any(|l| l.text == "Phoenix"))
        .expect("expected opted-in 'Phoenix' concept");
    assert_eq!(phoenix.pii_tags.len(), 1);
    assert_eq!(phoenix.pii_tags[0].kind, "city");
    assert_eq!(phoenix.pii_tags[0].permission_ref, "consent:substation-cities-2026");

    let listed = ontology_client.list_ontology_revisions(ListOntologyRevisionsRequest {}).await.unwrap().into_inner();
    assert_eq!(listed.revisions.len(), 2);
    let fetched = ontology_client
        .get_ontology_revision(GetOntologyRevisionRequest {
            revision_id: "rev-energy-v1".into(),
            include_embeddings: true,
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(fetched.revision.unwrap().revision_id, "rev-energy-v1");
    assert!(fetched.embeddings.is_some());

    // 4. Prove the registered `"energy-expanded"` scheme + published embeddings immediately link
    //    occurrences of `"string inverter"` in `AnalyzeDocumentProgressive` (`turbo:concepts`).
    let probe_graph = build_ingested_graph(
        "Technicians commissioned the string inverter beside battery energy storage.",
        &[("string inverter", "INVERTER"), ("battery energy storage", "STORAGE")],
        None,
        None,
    );
    let linked_done = run_progressive(
        &mut trainer_analysis,
        AnalyzePipelineRequest {
            doc_id: "probe-link-proposed".into(),
            model: "embed".into(),
            initial_graph: probe_graph,
            steps: vec!["turbo:concepts".into()],
            concepts: Some(ConceptLinkingOptions {
                scheme_ids: vec!["energy-expanded".into()],
                entities: true,
                keywords: false,
                noun_chunks: false,
                min_score: Some(0.20),
                fuzzy_threshold: Some(0.90),
                languages: vec!["en".into()],
            }),
            typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, chunk_text: false }),
            ..Default::default()
        },
    )
    .await;

    let typed = linked_done.typed.expect("TypedDocumentResult");
    let concepts_layer = typed.layers.iter().find(|l| l.id == "turbo:concepts").expect("turbo:concepts layer");
    let iris: Vec<&str> = concepts_layer
        .annotations
        .iter()
        .filter_map(|a| match &a.value {
            Some(AnnValue::ConceptTag(ct)) => Some(ct.concept_iri.as_str()),
            _ => None,
        })
        .collect();
    assert!(
        iris.contains(&"https://purl.org/open-energy/skos#StringInverter"),
        "newly proposed StringInverter concept must link over gRPC: {iris:?}"
    );
    assert!(
        iris.contains(&"https://purl.org/open-energy/skos#BatteryStorage"),
        "seed BatteryStorage concept must also link over gRPC: {iris:?}"
    );

    analysis_server.stop().await;
    trainer_server.stop().await;
}
