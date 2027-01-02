//! End-to-end tests for `TypedDocumentResult` projection (`InspectDocumentGraph`)
//! and wire validation (`RoundTripTypedDocument`) across `Utf8`, `Utf16`, and
//! `CodePoint` offset modes, discontinuous spans, multi-source entity voting,
//! derived views, and malformed wire refusals.

#![cfg(feature = "full")]

use crate::common;
use crate::typed_document_fixture as fixture;

use turbo_analysis::export::export;
use turbo_analysis::{Document, Ix, IxRange, Key, Provenance, Span, Spans, Tag, ViewId};
use turbo_analysis_layers::{Chunks, Cut, Entities, LayoutBoxes, PosTags, Sentences, Tokens};
use turbo_chunker::chunk_citations;
use turbo_kserve::api::TURBO_E_INVALID_ARGUMENT;
use turbo_kserve::offsets::OffsetMode;
use turbo_kserve::proto::result::{
    AnchorKind, InspectDocumentGraphRequest, LayerProvenance, LayerWireStatus, OffsetMode as ProtoOffsetMode,
    SpanFragment, TypedAnnotation, TypedDocumentResult, TypedLayer, typed_annotation::Value,
};
use turbo_kserve::results::Wire;
use turbo_kserve::results::document::codecs;
use turbo_kserve::results::typed::{document_to_typed_with, inspect_document_graph, round_trip_typed_document};

use fixture::*;

/// The fixture holds a `turbo:pii` layer, so its graph and texts leave only
/// with `full_text` (#1904); these tests are about the projection itself.
fn full_text() -> Option<turbo_kserve::proto::result::PiiOutputOptions> {
    Some(turbo_kserve::proto::result::PiiOutputOptions { full_text: true, ..Default::default() })
}
use turbo_kserve::results::disclosure::Disclosure;

#[test]
fn typed_document_projects_layers_discontinuous_spans_and_entity_votes_in_all_offset_modes() {
    let doc = build_rich_document();
    let (beijing, cafe, price) = (byte_span("北京"), byte_span("Café"), byte_span("$42.50"));

    for (mode, proto_mode) in [
        (OffsetMode::Utf8, ProtoOffsetMode::Utf8),
        (OffsetMode::Utf16, ProtoOffsetMode::Utf16),
        (OffsetMode::CodePoint, ProtoOffsetMode::CodePoint),
    ] {
        let typed = document_to_typed_with("doc-1", &doc, ViewId::SOURCE, mode, &Disclosure::FULL).unwrap();
        assert_eq!(typed.doc_id, "doc-1");
        assert_eq!(typed.raw_text, TEXT);
        assert_eq!(typed.offsets, proto_mode as i32);
        assert_eq!(typed.views.len(), 2);
        assert_eq!(typed.views[1].instance, "clean");
        assert!(!typed.models.is_empty(), "deduplicated model table populated");

        for layer in &typed.layers {
            assert_eq!(layer.status, LayerWireStatus::Ok as i32, "layer {} status", layer.id);
        }

        let ent_layer = typed.layers.iter().find(|l| l.id == "turbo:entities").unwrap();
        assert_eq!(ent_layer.annotations.len(), 2);

        let struct_layer = typed.layers.iter().find(|l| l.id == "turbo:structure").unwrap();
        let struct_kinds: Vec<&str> = struct_layer
            .annotations
            .iter()
            .map(|a| match &a.value {
                Some(Value::Structure(s)) => s.kind.as_str(),
                other => panic!("expected Structure value, got {other:?}"),
            })
            .collect();
        assert_eq!(struct_kinds, vec!["paragraph", "loose_list", "html"]);
        let ent0 = &ent_layer.annotations[0];
        assert_eq!(ent0.spans.len(), 1);
        assert!((ent0.probability.unwrap() - 0.92).abs() < 1e-6);
        let Some(Value::Entity(e0)) = &ent0.value else { panic!("expected Entity value") };
        assert_eq!(e0.kind, "LOC");
        assert_eq!(e0.canonical, "北京");
        assert_eq!(e0.votes.len(), 1);
        assert_eq!(e0.votes[0].annotator, "test:ner");

        let ent1 = &ent_layer.annotations[1];
        assert_eq!(ent1.spans.len(), 2, "discontinuous entity preserves both fragments");
        assert_eq!(ent1.probability, None, "rule-based entity with 0.0 score omits probability");

        match mode {
            OffsetMode::Utf8 => {
                assert_eq!(ent0.spans[0], SpanFragment::exact(beijing.start, beijing.end));
                assert_eq!(ent1.spans[0], SpanFragment::exact(cafe.start, cafe.end));
                assert_eq!(ent1.spans[1], SpanFragment::exact(price.start, price.end));
            }
            OffsetMode::Utf16 => {
                assert_eq!(ent0.spans[0], SpanFragment::exact(java_utf16(beijing.start), java_utf16(beijing.end)));
            }
            OffsetMode::CodePoint => {
                let cp_start = TEXT[..beijing.start as usize].chars().count() as u32;
                let cp_end = TEXT[..beijing.end as usize].chars().count() as u32;
                assert_eq!(ent0.spans[0], SpanFragment::exact(cp_start, cp_end));
            }
        }

        let back = round_trip_typed_document(&typed).unwrap();
        assert_eq!(back, typed);
        let via_wire = TypedDocumentResult::from_msg(&typed).unwrap();
        assert_eq!(via_wire.to_msg(), typed);
    }

    let clean_typed =
        document_to_typed_with("doc-clean", &doc, ViewId(1), OffsetMode::Utf8, &Disclosure::FULL).unwrap();
    assert_eq!(clean_typed.view, 1);
    assert_eq!(round_trip_typed_document(&clean_typed).unwrap(), clean_typed);
}

#[tokio::test]
async fn inspect_document_graph_preserves_standalone_zone_and_clock() {
    let (server, mut client) = common::serve_no_admin().await;
    let text = "In Pacific timezone, meet at 3pm PST";
    let times = turbo_grammar::TimeAnnotator::english()
        .with_time_zones(turbo_grammar::time::zone::Region::NorthAmerica)
        .find(text, ViewId::SOURCE, None);
    let mut doc = Document::new(text);
    add(&mut doc, times, Provenance::by("turbo-grammar:times"));
    let graph = export(&doc, codecs()).unwrap().to_bytes().unwrap();
    let typed = client
        .inspect_document_graph(InspectDocumentGraphRequest {
            graph,
            offsets: ProtoOffsetMode::Utf8 as i32,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    let rows = &typed.layers.iter().find(|l| l.id == "turbo:times").unwrap().annotations;
    assert_eq!(rows.len(), 2);
    let Some(Value::Time(zone)) = &rows[0].value else { panic!("expected standalone zone") };
    assert_eq!(rows[0].spans, [SpanFragment::exact(3, 19)]);
    assert_eq!((zone.kind.as_str(), zone.grain.as_str(), zone.timex.as_str()), ("timezone", "minute", "-08:00"));
    assert_eq!((zone.start, zone.end, zone.duration_ms, zone.ambiguous), (None, None, None, false));
    let Some(Value::Time(clock)) = &rows[1].value else { panic!("expected attached clock") };
    assert_eq!((clock.kind.as_str(), clock.timex.as_str(), clock.start), ("time", "T15-08:00", Some(54_000)));
    server.stop().await;
}

#[tokio::test]
async fn inspect_and_round_trip_typed_document_over_grpc_with_refusals() {
    let (server, mut client) = common::serve_no_admin().await;
    let whole = Span::new(0, TEXT.len() as u32);
    let (cafe, beijing, price) = (byte_span("Café"), byte_span("北京"), byte_span("$42.50"));
    let mut export_doc = Document::new(TEXT);
    add(&mut export_doc, Sentences { spans: spans(&[whole]) }, Provenance::by("test:sent"));
    add(
        &mut export_doc,
        Tokens { spans: spans(&[cafe, beijing, price]), sentence: Some(vec![Ix::new(0); 3]) },
        Provenance::by("test:tok"),
    );
    let on_tok = Provenance { on: vec![Key::<Tokens>::DEFAULT.id()], ..Provenance::by("test:pos") };
    add(
        &mut export_doc,
        PosTags {
            tagset: tagset("pos", &["NN", "NNP", "SYM"]),
            tags: vec![Tag(0), Tag(1), Tag(2)],
            prob: Some(vec![0.9, 0.95, 0.8]),
        },
        on_tok.clone(),
    );
    let mut ent_spans = Spans::<Entities>::new(ViewId::SOURCE);
    ent_spans.try_push_fragments(&[beijing]).unwrap();
    ent_spans.try_push_fragments(&[cafe, price]).unwrap();
    add(
        &mut export_doc,
        Entities {
            spans: ent_spans,
            tokens: vec![IxRange::new(1, 2), IxRange::new(0, 3)],
            kind: vec![Tag(0), Tag(1)],
            kinds: tagset("ner", &["LOC", "PRODUCT"]),
            score: vec![0.92, 0.0],
        },
        on_tok,
    );
    let mut layout = LayoutBoxes::new(ViewId::SOURCE);
    layout.push(cafe, 1, 10.0, 20.0, 80.0, 40.0);
    layout.push(beijing, 2, 15.0, 30.0, 90.0, 50.0);
    layout.push(price, 2, 15.0, 55.0, 100.0, 75.0);
    add(&mut export_doc, layout.clone(), Provenance::by("test:layout"));

    let mut chunk_spans = Spans::<Chunks>::new(ViewId::SOURCE);
    chunk_spans.try_push_fragments(&[cafe]).unwrap();
    chunk_spans.try_push_fragments(&[beijing, price]).unwrap();
    let chunks_layer = Chunks {
        spans: chunk_spans,
        level: vec![0, 0],
        parent: vec![None, None],
        sentences: vec![IxRange::new(0, 1), IxRange::new(0, 1)],
        cut: vec![Cut::DocumentStart, Cut::Sentence],
        cost: vec![0, 3],
        model_tokens: vec![1, 2],
        over_budget: vec![false, false],
        prompt_overhead: 0,
    };
    let citations = chunk_citations(&chunks_layer, Some(&layout)).unwrap();
    add(
        &mut export_doc,
        chunks_layer,
        Provenance { reads: vec![Key::<Sentences>::DEFAULT.id()], ..Provenance::by("test:chunks") },
    );
    add(
        &mut export_doc,
        citations,
        Provenance { on: vec![Key::<Chunks>::DEFAULT.id()], ..Provenance::by("test:citations") },
    );
    let graph_bytes = export(&export_doc, codecs()).unwrap().to_bytes().unwrap();

    let inspected = client
        .inspect_document_graph(InspectDocumentGraphRequest {
            doc_id: "grpc-doc".into(),
            graph: graph_bytes,
            view: 0,
            offsets: ProtoOffsetMode::Utf16 as i32,
            pii_output: full_text(),
            binding: None,
            operation_key: String::new(),
            pii_policy: None,
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(inspected.raw_text, TEXT);
    assert!(inspected.layers.iter().any(|l| l.id == "turbo:entities"));
    assert!(inspected.layers.iter().any(|l| l.id == "turbo:chunks"));
    assert!(inspected.layers.iter().any(|l| l.id == "turbo:layout-boxes"));
    assert!(inspected.layers.iter().any(|l| l.id == "turbo:chunk-citations"));
    let chunk_layer = inspected.layers.iter().find(|l| l.id == "turbo:chunks").unwrap();
    let Some(Value::Chunk(c1)) = &chunk_layer.annotations[1].value else {
        panic!("expected Chunk value");
    };
    assert_eq!((c1.page_start, c1.page_end), (Some(2), Some(2)));
    assert_eq!(c1.page_boxes.len(), 1);
    assert_eq!((c1.page_boxes[0].page, c1.page_boxes[0].x0, c1.page_boxes[0].y1), (2, 15.0, 75.0));

    let echoed = client.round_trip_typed_document(inspected.clone()).await.unwrap().into_inner();
    assert_eq!(echoed, inspected);

    let mut bad_surrogate = inspected.clone();
    let tok_layer = bad_surrogate.layers.iter_mut().find(|l| l.id == "turbo:tokens").unwrap();
    tok_layer.annotations[0].spans[0].start = java_utf16(byte_span("\u{1f600}").start) + 1;
    let err = client.round_trip_typed_document(bad_surrogate).await.unwrap_err();
    assert_eq!(err.code(), tonic::Code::InvalidArgument, "{err}");

    let mut bad_inverted = inspected.clone();
    let tok_layer = bad_inverted.layers.iter_mut().find(|l| l.id == "turbo:tokens").unwrap();
    tok_layer.annotations[0].spans[0] = SpanFragment::exact(4, 2);
    let err = round_trip_typed_document(&bad_inverted).unwrap_err();
    assert_eq!(err.code, TURBO_E_INVALID_ARGUMENT);

    let mut bad_prob = inspected.clone();
    let pos_layer = bad_prob.layers.iter_mut().find(|l| l.id == "turbo:pos").unwrap();
    pos_layer.annotations[0].probability = Some(1.5);
    let err = round_trip_typed_document(&bad_prob).unwrap_err();
    assert_eq!(err.code, TURBO_E_INVALID_ARGUMENT);

    let mut bad_ix = inspected.clone();
    let ent_layer = bad_ix.layers.iter_mut().find(|l| l.id == "turbo:entities").unwrap();
    if let Some(Value::Entity(ref mut e)) = ent_layer.annotations[0].value {
        e.token_end = 99;
    }
    let err = round_trip_typed_document(&bad_ix).unwrap_err();
    assert_eq!(err.code, TURBO_E_INVALID_ARGUMENT);

    // Duplicate model_ref in models table must be refused.
    let mut dup_model = inspected.clone();
    dup_model.models.push(dup_model.models[0].clone());
    let err = round_trip_typed_document(&dup_model).unwrap_err();
    assert_eq!(err.code, TURBO_E_INVALID_ARGUMENT);

    // Unknown model_ref on a layer or annotation must be refused, both when
    // models is populated and when models is empty.
    let mut unknown_model = inspected.clone();
    unknown_model.layers[0].model_refs = vec!["bogus".into()];
    let err = round_trip_typed_document(&unknown_model).unwrap_err();
    assert_eq!(err.code, TURBO_E_INVALID_ARGUMENT);

    let mut empty_models_with_ref = inspected.clone();
    empty_models_with_ref.models.clear();
    empty_models_with_ref.layers[0].model_refs = vec!["bogus".into()];
    empty_models_with_ref.layers[0].annotations[0].model_ref = Some("also-bogus".into());
    let err = client.round_trip_typed_document(empty_models_with_ref).await.unwrap_err();
    assert_eq!(err.code(), tonic::Code::InvalidArgument, "{err}");

    // Out-of-bounds indexes_layer bound must be refused.
    let mut bad_bound = inspected.clone();
    let ent_layer = bad_bound.layers.iter_mut().find(|l| l.id == "turbo:entities").unwrap();
    ent_layer.indexes_layer[0].bound = 999;
    let err = client.round_trip_typed_document(bad_bound).await.unwrap_err();
    assert_eq!(err.code(), tonic::Code::InvalidArgument, "{err}");

    let err = inspect_document_graph(&InspectDocumentGraphRequest {
        doc_id: "bad".into(),
        graph: vec![0xff, 0x00, 0x01],
        view: 0,
        offsets: ProtoOffsetMode::Utf8 as i32,
        pii_output: full_text(),
        binding: None,
        operation_key: String::new(),
        pii_policy: None,
    })
    .unwrap_err();
    assert_eq!(err.code, TURBO_E_INVALID_ARGUMENT);

    let _: (AnchorKind, TypedLayer, TypedAnnotation) =
        (AnchorKind::Text, inspected.layers[0].clone(), inspected.layers[0].annotations[0].clone());

    server.stop().await;
}

#[test]
fn shared_modality_named_evidence_exact_instances_aligned_anchors_and_nested_groups() {
    use turbo_analysis::{Evidence, EvidenceStep, Groups};
    use turbo_analysis_layers::{
        Block, DeonticKind, EpistemicStatus, Modality, ModalityPolarity, ModalityTag, Structure,
    };

    // 1. Shared Modality payload preserved in all 3 offset modes + 5. Nested Structure group round-trips.
    let mut doc = Document::new("A B C");
    let mut modality = Modality::new(ViewId::SOURCE);
    modality.push(
        Span::new(0, 5),
        ModalityTag {
            polarity: ModalityPolarity::Negated,
            epistemic: EpistemicStatus::Hedged,
            deontic: DeonticKind::Prohibition,
            cue: Some(Span::new(0, 1)),
            confidence: 0.85,
        },
    );
    doc.add(&Key::<Modality>::DEFAULT, modality, Provenance::by("test:modality")).unwrap();

    let structure = Structure {
        spans: spans(&[Span::new(0, 5), Span::new(0, 1)]),
        kind: vec![Block::Section, Block::Paragraph],
        parent: vec![None, Some(Ix::new(0))],
        depth: vec![0, 1],
    };
    doc.add(&Key::<Structure>::DEFAULT, structure, Provenance::by("test:struct")).unwrap();
    doc.add(
        &Key::<Groups<Structure>>::DEFAULT,
        Groups::new([[Ix::new(0), Ix::new(1)]]),
        Provenance { reads: vec![Key::<Structure>::DEFAULT.id()], ..Provenance::by("test:struct-groups") },
    )
    .unwrap();

    // 2. Default entity at 0..1 with default evidence, plus named "gold" entity at 4..5 with no evidence.
    doc.add(
        &Key::<Tokens>::DEFAULT,
        Tokens { spans: spans(&[Span::new(0, 1)]), sentence: None },
        Provenance::by("test:tok-default"),
    )
    .unwrap();
    doc.add(
        &Key::<Tokens>::named("gold"),
        Tokens { spans: spans(&[Span::new(0, 1), Span::new(2, 3), Span::new(4, 5)]), sentence: None },
        Provenance::by("test:tok-gold"),
    )
    .unwrap();
    doc.add(
        &Key::<Entities>::DEFAULT,
        Entities {
            spans: spans(&[Span::new(0, 1)]),
            tokens: vec![IxRange::new(0, 1)],
            kind: vec![Tag(0)],
            kinds: tagset("ner", &["PER"]),
            score: vec![0.9],
        },
        Provenance { reads: vec![Key::<Tokens>::DEFAULT.id()], ..Provenance::by("review:default-ner") },
    )
    .unwrap();
    let ev = EvidenceStep::new(Key::<Entities>::DEFAULT).build(&doc).unwrap();
    doc.add(
        &Key::<Evidence<Entities>>::DEFAULT,
        ev,
        Provenance { on: vec![Key::<Entities>::DEFAULT.id()], ..Provenance::by("test:ev") },
    )
    .unwrap();

    // 3. Named entity indexing named "gold" tokens at token range 2..3 (exceeding default token len 1).
    doc.add(
        &Key::<Entities>::named("gold"),
        Entities {
            spans: spans(&[Span::new(4, 5)]),
            tokens: vec![IxRange::new(2, 3)],
            kind: vec![Tag(0)],
            kinds: tagset("ner", &["ORG"]),
            score: vec![0.95],
        },
        Provenance { reads: vec![Key::<Tokens>::named("gold").id()], ..Provenance::by("review:gold-ner") },
    )
    .unwrap();

    for mode in [OffsetMode::Utf8, OffsetMode::Utf16, OffsetMode::CodePoint] {
        let typed = document_to_typed_with("probe-doc", &doc, ViewId::SOURCE, mode, &Disclosure::FULL).unwrap();
        let mod_layer = typed.layers.iter().find(|l| l.id == "turbo:modality").unwrap();
        assert_eq!(mod_layer.annotations.len(), 1);
        let Some(Value::Modality(m)) = &mod_layer.annotations[0].value else {
            panic!("expected Modality value");
        };
        assert_eq!(m.polarity, "negated");
        assert_eq!(m.epistemic, "hedged");
        assert_eq!(m.deontic, "prohibition");

        let gold_ent = typed.layers.iter().find(|l| l.id == "turbo:entities" && l.instance == "gold").unwrap();
        let Some(Value::Entity(ge)) = &gold_ent.annotations[0].value else {
            panic!("expected Entity value");
        };
        assert!(ge.votes.is_empty(), "named gold entity must not inherit default entity evidence");
        assert_eq!(ge.token_start, 2);
        assert_eq!(ge.token_end, 3);

        let grp_layer = typed.layers.iter().find(|l| l.id.starts_with("turbo:groups")).unwrap();
        let Some(Value::Group(grp)) = &grp_layer.annotations[0].value else {
            panic!("expected Group value");
        };
        assert_eq!(grp.members, vec![0, 1]);

        assert_eq!(round_trip_typed_document(&typed).unwrap(), typed);
    }

    let base = document_to_typed_with("probe-doc", &doc, ViewId::SOURCE, OffsetMode::Utf8, &Disclosure::FULL).unwrap();

    // Missing default index target is not replaced by named instance ("gold").
    let mut missing_default_tok = base.clone();
    missing_default_tok.layers.retain(|l| !(l.id == "turbo:tokens" && l.instance.is_empty()));
    assert!(round_trip_typed_document(&missing_default_tok).is_err());

    // Missing aligned anchor (turbo:tokens@absent) is refused.
    // The envelope needs a provenance entry per layer; give the probe
    // layers one so the refusal is the anchor's, not the envelope's.
    let probe_provenance = |instance: &str| LayerProvenance {
        layer: "turbo:pos".into(),
        instance: instance.into(),
        model_ref: String::new(),
        provenance_digest: vec![0; 32],
        content_digest: None,
        input_snapshot_digest: None,
        codec_schema: 1,
        reads: Vec::new(),
        on: Vec::new(),
    };
    let mut missing_anchor = base.clone();
    missing_anchor.provenance.push(probe_provenance(""));
    missing_anchor.layers.push(TypedLayer {
        id: "turbo:pos".into(),
        instance: String::new(),
        status: LayerWireStatus::Ok as i32,
        scope: AnchorKind::Aligned as i32,
        model_refs: Vec::new(),
        anchor_layer: Some("turbo:tokens@absent".into()),
        annotations: Vec::new(),
        indexes_layer: Vec::new(),
        custom_pii_kinds: Vec::new(),
        native_view: None,
        error: None,
    });
    let err = round_trip_typed_document(&missing_anchor).unwrap_err();
    assert!(err.message.contains("absent"), "{}", err.message);

    // Aligned POS annotation with out-of-range target_index (99) is refused.
    let mut bad_aligned_idx = base;
    bad_aligned_idx.provenance.push(probe_provenance("gold"));
    bad_aligned_idx.layers.push(TypedLayer {
        id: "turbo:pos".into(),
        instance: "gold".into(),
        status: LayerWireStatus::Ok as i32,
        scope: AnchorKind::Aligned as i32,
        model_refs: Vec::new(),
        anchor_layer: Some("turbo:tokens@gold".into()),
        annotations: (0..3)
            .map(|i| TypedAnnotation {
                spans: vec![SpanFragment::exact(i * 2, i * 2 + 1)],
                probability: Some(0.9),
                model_ref: None,
                value: Some(Value::PosTag(turbo_kserve::proto::result::PosTagAnnotation {
                    tagset: "pos".into(),
                    tag: "NN".into(),
                    target_index: if i == 1 { 99 } else { i },
                })),
            })
            .collect(),
        indexes_layer: Vec::new(),
        custom_pii_kinds: Vec::new(),
        native_view: None,
        error: None,
    });
    assert!(round_trip_typed_document(&bad_aligned_idx).is_err());
}
