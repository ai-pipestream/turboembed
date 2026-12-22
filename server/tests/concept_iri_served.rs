//! End-to-end served gRPC verification for concept IRIs and scheme identifiers
//! on `OpenSpanSchema.label_specs` and `OpenRelationSchema.labels` across
//! GLiNER, GLiNER2, GLiREL, ensemble consensus, `TypedDocumentResult`,
//! `InspectDocumentGraph`, `RoundTripDocumentGraph`, `RoundTripTypedDocument`,
//! and `TURBO_E_INVALID_ARGUMENT` refusals.

#![cfg(feature = "full")]

mod common;
#[path = "gliner2_progressive/fixture.rs"]
mod gliner2_fixture;
#[path = "gliner_progressive/fixture.rs"]
mod gliner_fixture;
#[path = "glirel_progressive/fixture.rs"]
mod glirel_fixture;
#[path = "concept_iri_served/refusals.rs"]
mod refusals;

use std::path::Path;

pub(crate) use common::refusal;
use tokio_stream::StreamExt as _;
use turbo_analysis::export::{DocumentGraph, export, import};
use turbo_analysis::{
    Document, Edges, Evidence, Ix, IxRange, Key, Layer, Provenance, Span, Spans, Tag, TagConcept, TagSet, ViewId,
};
use turbo_analysis_layers::{Entities, Sentences, Tokens};
use turbo_kserve::config::DEFAULT_MAX_MESSAGE_BYTES as MAX;
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::typed_annotation::Value;
use turbo_kserve::proto::result::*;
use turbo_kserve::results::document::codecs;
use turbo_kserve::{Serve, Server};
use turbo_relation::Relations;
use turbo_scratch::Scratch;

pub(crate) const ISO_PUMP_IRI: &str = "https://data.15926.org/rdl/RDS416834";
const SKOS_PUMP_IRI: &str = "http://www.w3.org/2004/02/skos/core#Concept";
const UNICODE_LOC_IRI: &str = "https://example.org/概念/場所";
const DCTERMS_REL_IRI: &str = "http://purl.org/dc/terms/relation";
const URN_LOCATED_IRI: &str = "urn:example:rel:located-in";

pub(crate) async fn serve_all() -> (Server, AnalysisServiceClient<tonic::transport::Channel>) {
    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), Vec::new(), MAX, Serve { admin: true, ..Serve::default() })
            .await
            .unwrap();
    let mut client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr()))
        .await
        .unwrap()
        .max_decoding_message_size(MAX)
        .max_encoding_message_size(MAX);
    let gliner_pkg = gliner_fixture::package();
    let gliner2_pkg = gliner2_fixture::package();
    let glirel_pkg = glirel_fixture::package_with_core();
    for (name, path) in [("gliner", &gliner_pkg), ("gliner2", &gliner2_pkg), ("glirel", &glirel_pkg)] {
        load_model(&mut client, name, path).await;
    }
    (server, client)
}

async fn load_model(client: &mut AnalysisServiceClient<tonic::transport::Channel>, name: &str, path: &Path) {
    client
        .load_bundle(LoadBundleRequest {
            name: name.into(),
            bundle: path.to_string_lossy().into_owned(),
            sessions: 1,
            select_device: true,
            ..Default::default()
        })
        .await
        .unwrap();
}

pub(crate) async fn run_complete(
    client: &mut AnalysisServiceClient<tonic::transport::Channel>,
    req: AnalyzePipelineRequest,
) -> DocumentGraphResponse {
    let mut stream = client.analyze_document_progressive(req).await.unwrap().into_inner();
    let mut complete = None;
    while let Some(ev) = stream.next().await {
        match ev.unwrap().event {
            Some(Event::StepFailed(f)) => panic!("unexpected step failure: {f:?}"),
            Some(Event::Complete(done)) => complete = Some(done),
            _ => {}
        }
    }
    complete.expect("complete progressive event")
}

pub(crate) fn open_span_specs(nested: bool) -> OpenSpanSchema {
    OpenSpanSchema {
        threshold: Some(0.0),
        nested,
        label_specs: vec![
            OpenSpanLabel {
                name: "Pump".into(),
                prompt: Some("person".into()),
                iri: Some(ISO_PUMP_IRI.into()),
                scheme: Some("iso-15926".into()),
            },
            OpenSpanLabel {
                name: "Pump".into(),
                prompt: Some("human individual".into()),
                iri: Some(SKOS_PUMP_IRI.into()),
                scheme: Some("skos".into()),
            },
            OpenSpanLabel {
                name: "Place".into(),
                prompt: Some("location".into()),
                iri: Some(UNICODE_LOC_IRI.into()),
                scheme: Some("geo".into()),
            },
            OpenSpanLabel { name: "Plain".into(), prompt: None, iri: None, scheme: None },
        ],
        ..Default::default()
    }
}

pub(crate) fn relation_schema() -> OpenRelationSchema {
    OpenRelationSchema {
        threshold: Some(0.0),
        within_sentence: true,
        labels: vec![
            OpenRelationLabel {
                name: "drives".into(),
                domain: vec![ISO_PUMP_IRI.into()],
                range: vec![UNICODE_LOC_IRI.into()],
                iri: Some(DCTERMS_REL_IRI.into()),
                scheme: Some("dcterms".into()),
                ..Default::default()
            },
            OpenRelationLabel {
                name: "drives".into(),
                domain: vec![SKOS_PUMP_IRI.into()],
                range: vec!["Place".into()],
                iri: Some("https://schema.org/isRelatedTo".into()),
                scheme: Some("schema-org".into()),
                ..Default::default()
            },
            OpenRelationLabel {
                name: "located in".into(),
                domain: Vec::new(),
                range: Vec::new(),
                iri: Some(URN_LOCATED_IRI.into()),
                scheme: None,
                ..Default::default()
            },
        ],
    }
}

fn seeded_concept_graph() -> Vec<u8> {
    // "Alpha drives Paris. Beta drives Paris."
    let text = "Alpha drives Paris. Beta drives Paris.";
    let mut doc = Document::new(text);
    let tok_ranges = [(0, 5), (6, 12), (13, 18), (18, 19), (20, 24), (25, 31), (32, 37), (37, 38)];
    let mut tok_spans = Spans::new(ViewId::SOURCE);
    for (a, b) in tok_ranges {
        tok_spans.push(Span::new(a, b));
    }
    let mut sent_spans = Spans::new(ViewId::SOURCE);
    sent_spans.push(Span::new(0, 19));
    sent_spans.push(Span::new(20, 38));
    let kinds = TagSet::try_with_concepts(
        "ner",
        &["Pump", "Pump", "Place"],
        vec![
            TagConcept::new(Some(ISO_PUMP_IRI), Some("iso-15926")),
            TagConcept::new(Some(SKOS_PUMP_IRI), Some("skos")),
            TagConcept::new(Some(UNICODE_LOC_IRI), Some("geo")),
        ],
    )
    .unwrap();
    let mut ent_spans = Spans::new(ViewId::SOURCE);
    for &(a, b) in &[(0, 5), (13, 18), (20, 24), (32, 37)] {
        ent_spans.push(Span::new(a, b));
    }
    let entities = Entities {
        spans: ent_spans,
        tokens: vec![IxRange::new(0, 1), IxRange::new(2, 3), IxRange::new(4, 5), IxRange::new(6, 7)],
        kind: vec![Tag(0), Tag(2), Tag(1), Tag(2)],
        kinds,
        score: vec![1.0; 4],
    };
    let mut ent_p = Provenance::by("test:entities");
    ent_p.reads.push(Key::<Tokens>::DEFAULT.id());
    let ev = turbo_analysis::EvidenceStep::new(Key::<Entities>::DEFAULT);
    doc.add(&Key::DEFAULT, Sentences { spans: sent_spans }, Provenance::by("test:sentences")).unwrap();
    doc.add(&Key::DEFAULT, Tokens { spans: tok_spans, sentence: None }, Provenance::by("test:tokens")).unwrap();
    doc.add(&Key::DEFAULT, entities, ent_p).unwrap();
    let built_ev = ev.build(&doc).unwrap();
    let mut ev_p = Provenance::by(turbo_analysis::EvidenceStep::<Entities>::ID);
    ev_p.reads.push(Key::<Entities>::DEFAULT.id());
    doc.add(&Key::<Evidence<Entities>>::DEFAULT, built_ev, ev_p).unwrap();
    export(&doc, codecs()).unwrap().to_bytes().unwrap()
}

fn verify_typed_concepts(typed: &TypedDocumentResult, entities: &Entities, relations: &Relations) {
    let ent_layer = typed.layers.iter().find(|l| l.id == "turbo:entities" && l.instance.is_empty()).unwrap();
    assert_eq!(ent_layer.annotations.len(), entities.len());
    for (i, ann) in ent_layer.annotations.iter().enumerate() {
        let Some(Value::Entity(ent)) = &ann.value else { panic!("expected EntityAnnotation: {ann:?}") };
        let ix = Ix::new(i as u32);
        assert_eq!(ent.iri.as_deref(), entities.iri(ix), "entity {i}");
        assert_eq!(ent.scheme.as_deref(), entities.scheme(ix), "entity {i}");
        assert!(!ent.votes.is_empty(), "entity {i} has evidence vote");
        for v in &ent.votes {
            assert_eq!(v.iri.as_deref(), entities.iri(ix), "entity vote {i}");
            assert_eq!(v.scheme.as_deref(), entities.scheme(ix), "entity vote {i}");
        }
    }

    let rel_layer = typed.layers.iter().find(|l| l.id == "turbo:relations").unwrap();
    assert_eq!(rel_layer.annotations.len(), relations.len());
    for (i, ann) in rel_layer.annotations.iter().enumerate() {
        let Some(Value::Relation(rel)) = &ann.value else { panic!("expected RelationAnnotation: {ann:?}") };
        let ix = Ix::new(i as u32);
        assert_eq!(rel.iri.as_deref(), relations.iri(ix), "relation {i}");
        assert_eq!(rel.scheme.as_deref(), relations.scheme(ix), "relation {i}");
    }
}

#[tokio::test]
async fn open_span_and_zero_shot_relations_propagate_concept_iris_across_gliner_gliner2_and_glirel() {
    let (server, mut client) = serve_all().await;
    for relation_model in ["gliner2", "glirel"] {
        let req = AnalyzePipelineRequest {
            doc_id: format!("concepts-{relation_model}"),
            text: "Ada Lovelace visited Paris in France.".into(),
            model: "gliner".into(),
            relation_model: relation_model.into(),
            steps: vec![
                "turbo-sentdetect:rules".into(),
                "turbo-tokenize:uax29-untyped".into(),
                "turbo:subwords".into(),
                "turbo:gliner".into(),
                "turbo:zero-shot-relations".into(),
            ],
            open_span: Some(open_span_specs(true)),
            relations: Some(relation_schema()),
            typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, chunk_text: false }),
            ..Default::default()
        };
        let complete = run_complete(&mut client, req).await;
        let doc = import(&DocumentGraph::from_bytes(&complete.graph).unwrap(), codecs()).unwrap();
        let entities = doc.get::<Entities>().unwrap();
        let ent_ev = doc.get::<Evidence<Entities>>().unwrap();
        let relations = doc.get::<Relations>().unwrap();
        let edges = doc.get::<Edges<Entities, Entities>>().unwrap();
        let rel_ev = doc.get::<Evidence<Relations>>().unwrap();

        assert!(!entities.is_empty(), "{relation_model}: zero-threshold fixture emits entities");
        assert!(!relations.is_empty(), "{relation_model}: zero-threshold fixture emits relations");
        ent_ev.verify(&doc).unwrap();
        rel_ev.verify(&doc).unwrap();

        assert!(
            (0..entities.len()).any(|i| entities.iri(Ix::new(i as u32)).is_some()),
            "{relation_model}: expected concept-tagged entities"
        );
        for i in 0..entities.len() {
            let ix = Ix::new(i as u32);
            assert_eq!(ent_ev.iri_of(i), entities.iri(ix));
            assert_eq!(ent_ev.scheme_of(i), entities.scheme(ix));
        }
        for i in 0..relations.len() {
            let ix = Ix::new(i as u32);
            assert!(relations.iri(ix).is_some(), "{relation_model}: every relation label carried an IRI");
            assert_eq!(rel_ev.iri_of(i), relations.iri(ix));
            assert_eq!(rel_ev.scheme_of(i), relations.scheme(ix));
            assert_eq!(edges.kinds.iri(edges.kind[i]), relations.iri(ix));
            assert_eq!(edges.kinds.scheme(edges.kind[i]), relations.scheme(ix));
        }

        let streamed_typed = complete.typed.as_ref().expect("streamed TypedDocumentResult");
        verify_typed_concepts(streamed_typed, entities, relations);

        let echoed_graph = client
            .round_trip_document_graph(DocumentGraphRequest { graph: complete.graph.clone(), pii_output: None })
            .await
            .unwrap()
            .into_inner();
        assert_eq!(echoed_graph.graph, complete.graph);

        let inspected = client
            .inspect_document_graph(InspectDocumentGraphRequest {
                doc_id: format!("inspect-{relation_model}"),
                graph: complete.graph.to_vec(),
                offsets: OffsetMode::Utf16 as i32,
                ..Default::default()
            })
            .await
            .unwrap()
            .into_inner();
        verify_typed_concepts(&inspected, entities, relations);

        let echoed_typed = client.round_trip_typed_document(inspected.clone()).await.unwrap().into_inner();
        assert_eq!(echoed_typed, inspected);
    }
    server.stop().await;
}

#[tokio::test]
async fn seeded_entity_iris_disambiguate_relation_domains_across_gliner2_and_glirel() {
    let (server, mut client) = serve_all().await;
    for relation_model in ["gliner2", "glirel"] {
        let seeded_done = run_complete(
            &mut client,
            AnalyzePipelineRequest {
                doc_id: format!("seeded-{relation_model}"),
                initial_graph: seeded_concept_graph(),
                relation_model: relation_model.into(),
                steps: vec!["turbo:zero-shot-relations".into()],
                relations: Some(relation_schema()),
                typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, chunk_text: false }),
                ..Default::default()
            },
        )
        .await;
        let seeded_doc = import(&DocumentGraph::from_bytes(&seeded_done.graph).unwrap(), codecs()).unwrap();
        let seeded_rels = seeded_doc.get::<Relations>().unwrap();
        let rel_iris: Vec<Option<&str>> = (0..seeded_rels.len()).map(|i| seeded_rels.iri(Ix::new(i as u32))).collect();
        assert!(rel_iris.contains(&Some(DCTERMS_REL_IRI)), "{relation_model}: {rel_iris:?}");
        assert!(rel_iris.contains(&Some("https://schema.org/isRelatedTo")), "{relation_model}: {rel_iris:?}");
        assert!(rel_iris.contains(&Some(URN_LOCATED_IRI)), "{relation_model}: {rel_iris:?}");
        verify_typed_concepts(seeded_done.typed.as_ref().unwrap(), seeded_doc.get::<Entities>().unwrap(), seeded_rels);
    }
    server.stop().await;
}

#[tokio::test]
async fn gliner_ensemble_propagates_concept_iris_to_voters_consensus_and_votes() {
    let (server, mut client) = serve_all().await;
    let base_pkg = gliner_fixture::package();
    let scratch = Scratch::at(std::env::temp_dir().join(format!("concept-iri-voter-{}", std::process::id())));
    std::fs::create_dir_all(scratch.path()).unwrap();
    let second_pkg = scratch.join("second");
    let mut heads = std::fs::read(base_pkg.join("heads.safetensors")).unwrap();
    let tail = heads.len() - 4;
    heads[tail] ^= 1;
    turbo_gliner::package::Manifest::write_tuned(&base_pkg, &second_pkg, &heads).unwrap();
    load_model(&mut client, "gliner-v2", &second_pkg).await;

    let mut open_span = open_span_specs(false);
    open_span.ensemble = Some(EntityEnsemble { additional_models: vec!["gliner-v2".into()], min_votes: 2 });
    let complete = run_complete(
        &mut client,
        AnalyzePipelineRequest {
            doc_id: "ensemble-concepts".into(),
            text: "Alice met Bob in London.".into(),
            model: "gliner".into(),
            steps: vec![
                "turbo-sentdetect:rules".into(),
                "turbo-tokenize:uax29-untyped".into(),
                "turbo:subwords".into(),
                "turbo:gliner".into(),
            ],
            open_span: Some(open_span),
            typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, chunk_text: false }),
            ..Default::default()
        },
    )
    .await;

    let doc = import(&DocumentGraph::from_bytes(&complete.graph).unwrap(), codecs()).unwrap();
    for instance in ["", "ner-voter-1", "ner-voter-2"] {
        let ent = doc.require(&Key::<Entities>::named(instance)).unwrap();
        let ev = doc.require(&Key::<Evidence<Entities>>::named(instance)).unwrap();
        assert!(!ent.is_empty(), "instance {instance:?} produced entities");
        ev.verify(&doc).unwrap();
        for i in 0..ent.len() {
            let ix = Ix::new(i as u32);
            assert_eq!(ev.iri_of(i), ent.iri(ix), "instance {instance:?} row {i}");
            assert_eq!(ev.scheme_of(i), ent.scheme(ix), "instance {instance:?} row {i}");
        }
    }

    let merged = doc.require(&Key::<Entities>::DEFAULT).unwrap();
    let typed = complete.typed.as_ref().unwrap();
    let ent_layer = typed.layers.iter().find(|l| l.id == "turbo:entities" && l.instance.is_empty()).unwrap();
    assert_eq!(ent_layer.annotations.len(), merged.len());
    for (i, ann) in ent_layer.annotations.iter().enumerate() {
        let Some(Value::Entity(ent)) = &ann.value else { panic!("expected EntityAnnotation") };
        let ix = Ix::new(i as u32);
        assert_eq!(ent.iri.as_deref(), merged.iri(ix));
        assert_eq!(ent.scheme.as_deref(), merged.scheme(ix));
        assert_eq!(ent.votes[0].iri.as_deref(), merged.iri(ix));
        assert_eq!(ent.votes[0].scheme.as_deref(), merged.scheme(ix));
    }
    server.stop().await;
}
