use tonic::Code;
use turbo_analysis::export::export;
use turbo_analysis::{Document, Evidence, Key, Layer, Provenance, Tag, TagConcept, TagSet, View};
use turbo_analysis_layers::Categories;
use turbo_kserve::api::TURBO_E_INVALID_ARGUMENT;
use turbo_kserve::proto::result::typed_annotation::Value;
use turbo_kserve::proto::result::*;
use turbo_kserve::results::document::codecs;

use super::{ISO_PUMP_IRI, open_span_specs, refusal, relation_schema, run_complete, serve_all};

fn base_req() -> AnalyzePipelineRequest {
    AnalyzePipelineRequest {
        doc_id: "bad-concepts".into(),
        text: "Ann visited Paris.".into(),
        model: "gliner".into(),
        relation_model: "gliner2".into(),
        steps: vec![
            "turbo-sentdetect:rules".into(),
            "turbo-tokenize:uax29-untyped".into(),
            "turbo:subwords".into(),
            "turbo:gliner".into(),
            "turbo:zero-shot-relations".into(),
        ],
        open_span: Some(open_span_specs(false)),
        relations: Some(relation_schema()),
        ..Default::default()
    }
}

fn expect_bad(err: tonic::Status, want_field: &str, needle: &str) {
    assert_eq!(refusal(&err), (Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT), "{err:?}");
    assert_eq!(err.metadata().get("turbo-field").map(|v| v.to_str().unwrap()), Some(want_field), "{err:?}");
    assert!(err.message().contains(needle), "expected {needle:?} in {:?}", err.message());
}

#[tokio::test]
async fn server_refuses_invalid_request_concept_iris_schemes_and_mixed_label_modes() {
    let (server, mut client) = serve_all().await;

    for bad_iri in ["", "/concepts/1", "Concept", "#frag", "http://exa mple.org", "https://ex.org/%2G", "http:///x"] {
        let mut r1 = base_req();
        r1.open_span.as_mut().unwrap().label_specs[0].iri = Some(bad_iri.into());
        expect_bad(client.analyze_document_progressive(r1).await.unwrap_err(), "14", "open_span");

        let mut r2 = base_req();
        r2.relations.as_mut().unwrap().labels[0].iri = Some(bad_iri.into());
        expect_bad(client.analyze_document_progressive(r2).await.unwrap_err(), "15", "relations");
    }

    for bad_scheme in ["", "   ", "iso\x07bad"] {
        let mut r1 = base_req();
        r1.open_span.as_mut().unwrap().label_specs[0].scheme = Some(bad_scheme.into());
        expect_bad(client.analyze_document_progressive(r1).await.unwrap_err(), "14", "scheme");

        let mut r2 = base_req();
        r2.relations.as_mut().unwrap().labels[0].scheme = Some(bad_scheme.into());
        expect_bad(client.analyze_document_progressive(r2).await.unwrap_err(), "15", "scheme");
    }

    let mut mixed = base_req();
    mixed.open_span.as_mut().unwrap().labels = vec!["person".into()];
    expect_bad(client.analyze_document_progressive(mixed).await.unwrap_err(), "14", "label_specs");

    let mut dup_span = base_req();
    let copy = dup_span.open_span.as_ref().unwrap().label_specs[0].clone();
    dup_span.open_span.as_mut().unwrap().label_specs.push(copy);
    expect_bad(client.analyze_document_progressive(dup_span).await.unwrap_err(), "14", "duplicate");

    let mut dup_rel = base_req();
    let copy_rel = dup_rel.relations.as_ref().unwrap().labels[0].clone();
    dup_rel.relations.as_mut().unwrap().labels.push(copy_rel);
    expect_bad(client.analyze_document_progressive(dup_rel).await.unwrap_err(), "15", "appears twice");

    server.stop().await;
}

#[tokio::test]
async fn round_trip_typed_document_validates_concept_iris_on_entities_votes_relations_and_evidence() {
    let (server, mut client) = serve_all().await;

    let valid_done = run_complete(
        &mut client,
        AnalyzePipelineRequest {
            typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, chunk_text: false }),
            ..base_req()
        },
    )
    .await;
    let valid_typed = valid_done.typed.unwrap();

    // Bad EntityAnnotation.iri
    let mut bad_ent = valid_typed.clone();
    let ent_layer = bad_ent.layers.iter_mut().find(|l| l.id == "turbo:entities").unwrap();
    if let Some(Value::Entity(ent)) = &mut ent_layer.annotations[0].value {
        ent.iri = Some("/not-an-absolute-iri".into());
    }
    expect_bad(client.round_trip_typed_document(bad_ent).await.unwrap_err(), "0", "turbo:entities[0].iri");

    // Bad EntityVote.iri
    let mut bad_vote = valid_typed.clone();
    let ent_layer = bad_vote.layers.iter_mut().find(|l| l.id == "turbo:entities").unwrap();
    if let Some(Value::Entity(ent)) = &mut ent_layer.annotations[0].value {
        ent.votes[0].iri = Some("ConceptWithoutScheme".into());
    }
    expect_bad(client.round_trip_typed_document(bad_vote).await.unwrap_err(), "0", "votes[0].iri");

    // Bad RelationAnnotation.iri
    let mut bad_rel = valid_typed;
    let rel_layer = bad_rel.layers.iter_mut().find(|l| l.id == "turbo:relations").unwrap();
    if let Some(Value::Relation(rel)) = &mut rel_layer.annotations[0].value {
        rel.iri = Some("https://ex.org/%ZZ".into());
    }
    expect_bad(client.round_trip_typed_document(bad_rel).await.unwrap_err(), "0", "turbo:relations[0].iri");

    // EvidenceAnnotation wire projection and RoundTripTypedDocument validation on category evidence.
    let mut cat_doc = Document::new("Hydraulic pump assembly.");
    let cat_tags =
        TagSet::try_with_concepts("topics", &["Pump"], vec![TagConcept::new(Some(ISO_PUMP_IRI), Some("iso-15926"))])
            .unwrap();
    let mut cats = Categories::<View>::new(cat_tags);
    cats.push(Tag(0), &[0.95]);
    cat_doc
        .add(&Key::DEFAULT, cats, Provenance { reads: vec![Key::<View>::DEFAULT.id()], ..Provenance::by("test:cat") })
        .unwrap();
    let cat_ev = turbo_analysis::EvidenceStep::new(Key::<Categories<View>>::DEFAULT).build(&cat_doc).unwrap();
    cat_doc
        .add(
            &Key::<Evidence<Categories<View>>>::DEFAULT,
            cat_ev,
            Provenance { on: vec![Key::<Categories<View>>::DEFAULT.id()], ..Provenance::by("test:ev") },
        )
        .unwrap();
    let cat_graph = export(&cat_doc, codecs()).unwrap().to_bytes().unwrap();
    let mut cat_typed = client
        .inspect_document_graph(InspectDocumentGraphRequest {
            doc_id: "cat-ev".into(),
            graph: cat_graph,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    let ev_id = Evidence::<Categories<View>>::NAME.to_string();
    let ev_layer = cat_typed.layers.iter_mut().find(|l| l.id == ev_id).unwrap();
    let Some(Value::Evidence(ev_ann)) = &mut ev_layer.annotations[0].value else {
        panic!("expected EvidenceAnnotation")
    };
    assert_eq!(ev_ann.iri.as_deref(), Some(ISO_PUMP_IRI));
    assert_eq!(ev_ann.scheme.as_deref(), Some("iso-15926"));
    ev_ann.iri = Some("relative/iri".into());
    expect_bad(client.round_trip_typed_document(cat_typed).await.unwrap_err(), "0", &format!("{ev_id}[0].iri"));

    server.stop().await;
}
