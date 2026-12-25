//! Served gRPC regression test for child-view `TypedDocumentResult` sink
//! ingestion when earlier tokens or entities carry `SpanOutcome::Deleted` empty
//! spans, and when entity spans include leading/multiple whitespace around
//! determiners.

use std::time::Duration;

use turbo_kserve::config::DEFAULT_MAX_MESSAGE_BYTES as MAX;
use turbo_kserve::proto::ontology::turbo_ontology_trainer_service_client::TurboOntologyTrainerServiceClient;
use turbo_kserve::proto::ontology::{ConceptStatus, DecisionKind, OntologyTrainerConfig, TrainOntologyRequest};
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::*;
use turbo_kserve::results::disclosure::{Disclosure, PiiOutputPolicy};
use turbo_kserve::sink::{DEFAULT_SINK_QUEUE_BYTES, DEFAULT_SINK_QUEUE_ITEMS, SinkConfig, SinkTyped};
use turbo_kserve::{Serve, Server};

use super::helpers::{
    SEED_ENERGY_TTL, SERVED_GPU_LOCK, build_deleted_prefix_view_graph, requested_device_name, required_backend,
    run_progressive, test_embed_bundle,
};

#[tokio::test]
async fn sink_typed_deleted_leading_spans_and_padded_determiners_preserve_alignment() {
    let _gpu = SERVED_GPU_LOCK.lock().await;
    let dir = turbo_scratch::Scratch::at(
        std::env::temp_dir().join(format!("ontology-trainer-deleted-spans-{}", std::process::id())),
    );
    std::fs::create_dir_all(dir.path()).unwrap();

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
    if let Some(req) = required_backend() {
        let exec = loaded.capabilities.unwrap().execution.expect("bundle execution info");
        assert_eq!(exec.backend, req as i32);
    }

    trainer_analysis
        .load_concept_scheme(LoadConceptSchemeRequest {
            name: "energy-seed".into(),
            content: SEED_ENERGY_TTL.as_bytes().to_vec(),
            format: "turtle".into(),
            ..Default::default()
        })
        .await
        .unwrap();

    // Upstream server forwards TypedDocumentResult projected onto child view 1 ("trimmed"),
    // where Token 0 and Entity 0 carry SpanOutcome::Deleted empty spans (0..0).
    let analysis_server = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        Vec::new(),
        MAX,
        Serve {
            admin: true,
            pii_output: PiiOutputPolicy::ALL,
            sink: Some(SinkConfig {
                endpoint: trainer_uri,
                max_queue_items: DEFAULT_SINK_QUEUE_ITEMS,
                max_queue_bytes: DEFAULT_SINK_QUEUE_BYTES,
                documents: true,
                typed: Some(SinkTyped { view: 1, offsets: OffsetMode::Utf8 }),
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

    let (view1_text_0, g0) = build_deleted_prefix_view_graph(false);
    let (view1_text_1, g1) = build_deleted_prefix_view_graph(true);
    let view_texts = [("deleted-doc-0", view1_text_0), ("deleted-doc-1", view1_text_1)];

    for ((doc_id, _), graph) in view_texts.iter().zip([g0, g1]) {
        run_progressive(
            &mut upstream_client,
            AnalyzePipelineRequest {
                doc_id: (*doc_id).into(),
                initial_graph: graph,
                steps: vec!["turbo-stem:terms".into(), "turbo-keywords:yake".into()],
                pii_output: Some(PiiOutputOptions { full_text: true, ..Default::default() }),
                ..Default::default()
            },
        )
        .await;
    }

    let start = std::time::Instant::now();
    while analysis_server.sink_stats().unwrap().offered < 2 && start.elapsed() < Duration::from_secs(10) {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let sink_stats = analysis_server.close_sink(Duration::from_secs(15)).await.expect("sink configured");
    assert_eq!(sink_stats.accepted, 2, "child-view typed documents must be accepted: {sink_stats:?}");

    let trained = ontology_client
        .train_ontology(TrainOntologyRequest {
            model: "embed".into(),
            config: Some(OntologyTrainerConfig {
                scheme_id: "https://purl.org/open-energy/skos#Scheme".into(),
                revision_id: Some("rev-deleted-align".into()),
                min_term_count: 2,
                min_doc_frequency: 2,
                max_proposals: 12,
                ..Default::default()
            }),
            seed_revision: None,
            seed_loaded_scheme: Some("energy-seed".into()),
            register_concept_scheme: false,
            register_name: None,
            include_proposed_in_registered_scheme: false,
        })
        .await
        .unwrap()
        .into_inner();
    let rev = trained.revision.expect("OntologyRevision");

    // 1. Seed BatteryStorage received "battery bank" (Entity 2), NOT "grid alias" (Entity 3).
    let battery = rev
        .concepts
        .iter()
        .find(|c| c.iri == "https://purl.org/open-energy/skos#BatteryStorage")
        .expect("seed BatteryStorage present");
    assert!(
        battery.alt_labels.iter().any(|l| l.text.eq_ignore_ascii_case("battery bank")),
        "Entity 2 linked_entities hit must attach 'battery bank' as altLabel: {:?}",
        battery.alt_labels
    );
    assert!(
        !battery.alt_labels.iter().any(|l| l.text.eq_ignore_ascii_case("grid alias")),
        "Entity 3 must not inherit Entity 2's link when Entity 0 is deleted: {:?}",
        battery.alt_labels
    );

    // 2. "Microgrid controller" (lemma from PosTags + Lemmas aligned past deleted Token 0) is proposed
    //    with exact trimmed UTF-8 EvidencePointer spans, CopulaPredicate broader -> SolarInverter,
    //    and Edge relation -> BatteryStorage.
    let mc = rev
        .concepts
        .iter()
        .find(|c| {
            c.status == ConceptStatus::Proposed as i32
                && c.pref_labels.iter().any(|l| l.text.eq_ignore_ascii_case("microgrid controller"))
        })
        .expect("expected proposed 'Microgrid controller' concept");
    assert!(
        mc.alt_labels.iter().any(|l| l.text.eq_ignore_ascii_case("microgrid controllers")),
        "inflected plural surface must attach as altLabel: {:?}",
        mc.alt_labels
    );
    assert!(
        mc.broader.contains(&"https://purl.org/open-energy/skos#SolarInverter".to_owned()),
        "copula dependency past deleted Token 0 must attach SolarInverter as skos:broader: {:?}",
        mc.broader
    );
    assert!(
        mc.related.contains(&"https://purl.org/open-energy/skos#BatteryStorage".to_owned()),
        "entity edge (1 -> 2) past deleted Entity 0 must attach BatteryStorage as skos:related: {:?}",
        mc.related
    );

    for ev in mc.evidence.iter().filter(|e| e.decision == DecisionKind::ProposeConcept as i32) {
        assert!(!ev.pointers.is_empty());
        for ptr in &ev.pointers {
            let (_, text) = view_texts.iter().find(|(id, _)| *id == ptr.doc_id).expect("known doc_id");
            let s = ptr.start as usize;
            let e = ptr.end as usize;
            assert!(text.is_char_boundary(s) && text.is_char_boundary(e));
            let sliced = &text[s..e];
            assert!(
                sliced == "microgrid controller" || sliced == "microgrid controllers",
                "pointer span {s}..{e} must slice exact trimmed surface, got {sliced:?}"
            );
        }
    }

    analysis_server.stop().await;
    trainer_server.stop().await;
}
