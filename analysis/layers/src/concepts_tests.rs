use turbo_analysis::export::{DocumentGraph, ExportError, Writer, export, import};
use turbo_analysis::{Document, FilterRule, Ix, Key, Layer, Provenance, Span, View, ViewBuilder, ViewId};

use crate::export::codecs;
use crate::{ConceptCandidatePath, ConceptInputSource, ConceptOccurrence, Concepts};

fn sample_row<'a>(
    span: Span,
    concept_iri: &'a str,
    pref_label: &'a str,
    score: f64,
    candidate_path: ConceptCandidatePath,
    input_source: ConceptInputSource,
) -> ConceptOccurrence<'a> {
    ConceptOccurrence {
        span,
        scheme_id: "https://purl.org/open-energy/skos#Scheme",
        concept_iri,
        pref_label,
        score,
        provider_id: "open-energy",
        candidate_path,
        input_source,
    }
}

#[test]
fn concepts_check_validates_columns_iris_schemes_labels_scores_and_spans() {
    assert_eq!(Concepts::ID, "turbo:concepts");
    let mut layer = Concepts::new(ViewId::SOURCE);
    assert!(layer.is_empty());
    assert_eq!(layer.check(), Ok(()));

    layer.push(sample_row(
        Span::new(0, 11),
        "https://purl.org/open-energy/skos#PvModule",
        "Photovoltaic module",
        0.92,
        ConceptCandidatePath::Both,
        ConceptInputSource::Entity,
    ));
    layer
        .try_push_fragments(
            &[Span::new(16, 21), Span::new(30, 35)],
            sample_row(
                Span::new(0, 0),
                "https://purl.org/open-energy/skos#Inverter",
                "Solar inverter",
                0.78,
                ConceptCandidatePath::Alias,
                ConceptInputSource::NounChunk,
            ),
        )
        .unwrap();
    assert_eq!(layer.len(), 2);
    assert_eq!(layer.check(), Ok(()));
    assert!(layer.content_hash().is_some());

    // Blank scheme_id
    let mut bad_scheme = layer.clone();
    bad_scheme.push(ConceptOccurrence {
        scheme_id: "   ",
        ..sample_row(
            Span::new(40, 44),
            "https://purl.org/open-energy/skos#Tls",
            "TLS",
            0.8,
            ConceptCandidatePath::Dense,
            ConceptInputSource::Keyword,
        )
    });
    assert!(bad_scheme.check().unwrap_err().contains("scheme_id"));

    // Relative / malformed concept_iri
    for bad_iri in ["", "PvModule", "/concepts/1", "http://", "https://example.org/bad iri"] {
        let mut bad = Concepts::new(ViewId::SOURCE);
        bad.push(sample_row(
            Span::new(0, 4),
            bad_iri,
            "Photovoltaic module",
            0.5,
            ConceptCandidatePath::Alias,
            ConceptInputSource::Entity,
        ));
        assert!(bad.check().unwrap_err().contains("concept_iri"), "expected refusal for {bad_iri:?}");
    }

    // Blank pref_label
    let mut bad_label = Concepts::new(ViewId::SOURCE);
    bad_label.push(sample_row(
        Span::new(0, 4),
        "https://purl.org/open-energy/skos#Tls",
        " \t ",
        0.5,
        ConceptCandidatePath::Alias,
        ConceptInputSource::Entity,
    ));
    assert!(bad_label.check().unwrap_err().contains("pref_label"));

    // Blank or whitespace-padded provider_id
    for bad_provider in ["", "  ", " open-energy", "open-energy\n"] {
        let mut bad = Concepts::new(ViewId::SOURCE);
        bad.push(ConceptOccurrence {
            provider_id: bad_provider,
            ..sample_row(
                Span::new(0, 4),
                "https://purl.org/open-energy/skos#Tls",
                "TLS",
                0.5,
                ConceptCandidatePath::Alias,
                ConceptInputSource::Entity,
            )
        });
        assert!(bad.check().unwrap_err().contains("provider_id"), "expected refusal for {bad_provider:?}");
    }

    // Out-of-range and non-finite scores
    for bad_score in [-0.01, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bad = Concepts::new(ViewId::SOURCE);
        bad.push(sample_row(
            Span::new(0, 4),
            "https://purl.org/open-energy/skos#Tls",
            "TLS",
            bad_score,
            ConceptCandidatePath::Dense,
            ConceptInputSource::Keyword,
        ));
        assert!(bad.check().unwrap_err().contains("score"), "expected refusal for {bad_score}");
    }

    // Inverted span
    let mut inverted = Concepts::new(ViewId::SOURCE);
    inverted.push(sample_row(
        Span { start: 10, end: 4 },
        "https://purl.org/open-energy/skos#Tls",
        "TLS",
        0.5,
        ConceptCandidatePath::Alias,
        ConceptInputSource::Entity,
    ));
    assert!(inverted.check().unwrap_err().contains("ends before it starts"));

    // Column length mismatch
    let mut mismatched = layer.clone();
    mismatched.score.pop();
    assert!(mismatched.check().unwrap_err().contains("must match concept span count"));
}

#[test]
fn concepts_codec_round_trips_and_rejects_malformed_or_truncated_bytes() {
    let text = "Solar panel feeds the Solar ... inverter and lithium storage.";
    let mut doc = Document::new(text);
    let mut layer = Concepts::new(ViewId::SOURCE);
    layer.push(sample_row(
        Span::new(0, 11),
        "https://purl.org/open-energy/skos#PvModule",
        "Photovoltaic module",
        0.95,
        ConceptCandidatePath::Both,
        ConceptInputSource::Entity,
    ));
    layer
        .try_push_fragments(
            &[Span::new(22, 27), Span::new(32, 40)],
            sample_row(
                Span::new(0, 0),
                "https://purl.org/open-energy/skos#Inverter",
                "Solar inverter",
                0.81,
                ConceptCandidatePath::Alias,
                ConceptInputSource::NounChunk,
            ),
        )
        .unwrap();
    layer.push(sample_row(
        Span::new(45, 60),
        "https://purl.org/open-energy/skos#BatteryStorage",
        "Battery energy storage",
        0.74,
        ConceptCandidatePath::Dense,
        ConceptInputSource::Keyword,
    ));

    doc.add(&Key::<Concepts>::DEFAULT, layer.clone(), Provenance::by("test:concepts")).unwrap();

    let codec_set = codecs();
    let graph = export(&doc, &codec_set).unwrap();
    let bytes = graph.to_bytes().unwrap();
    let decoded_graph = DocumentGraph::from_bytes(&bytes).unwrap();
    let restored_doc = import(&decoded_graph, &codec_set).unwrap();
    let restored = restored_doc.require(&Key::<Concepts>::DEFAULT).unwrap();

    assert_eq!(restored.len(), 3);
    for (ix, want) in layer.iter() {
        assert_eq!(restored.get(ix), want);
        let got_frags: Vec<Span> = restored.spans.fragments(ix).collect();
        let want_frags: Vec<Span> = layer.spans.fragments(ix).collect();
        assert_eq!(got_frags, want_frags);
    }

    // Truncated body is rejected on import
    let body = graph.layers[0].body.as_ref().expect("encoded layer body").clone();
    for cut in [0, 1, body.len() / 2, body.len() - 1] {
        let mut bad_graph = graph.clone();
        bad_graph.layers[0].body = Some(body[..cut].to_vec());
        assert!(matches!(import(&bad_graph, &codec_set), Err(ExportError::Malformed(_))), "cut at {cut}");
    }

    // Trailing byte is rejected
    let mut trailing_graph = graph.clone();
    let mut with_trailing = body.clone();
    with_trailing.push(0);
    trailing_graph.layers[0].body = Some(with_trailing);
    assert!(matches!(import(&trailing_graph, &codec_set), Err(ExportError::Malformed(_))));

    // Invalid candidate_path enum byte is rejected
    let mut bad_enum_w = Writer::new();
    bad_enum_w.bytes(&body[..body.len() - 2]).unwrap();
    bad_enum_w.u8(99);
    bad_enum_w.u8(0);
    let mut bad_enum_graph = graph;
    bad_enum_graph.layers[0].body = Some(bad_enum_w.finish());
    assert!(import(&bad_enum_graph, &codec_set).is_err());
}

#[test]
fn concepts_projects_across_views_and_filters_overlaps() {
    let mut doc = Document::new(">>> Solar panel and BESS");
    let v0 = doc.require(&Key::<View>::DEFAULT).unwrap().clone();
    let mut vb = ViewBuilder::new(v0.text());
    vb.replace(4, "");
    let (derived_text, align) = vb.finish();
    doc.add(&Key::<View>::named("clean"), View::derived(&v0, derived_text, align), Provenance::by("test")).unwrap();
    let child_id = doc.require(&Key::<View>::named("clean")).unwrap().id();

    let mut layer = Concepts::new(child_id);
    layer.push(sample_row(
        Span::new(0, 11),
        "https://purl.org/open-energy/skos#PvModule",
        "Photovoltaic module",
        0.93,
        ConceptCandidatePath::Both,
        ConceptInputSource::Entity,
    ));
    layer.push(sample_row(
        Span::new(0, 5),
        "https://purl.org/open-energy/skos#SolarSystem",
        "Solar power system",
        0.65,
        ConceptCandidatePath::Alias,
        ConceptInputSource::Keyword,
    ));

    let projected = doc.project_layer(&layer, ViewId::SOURCE).unwrap();
    assert_eq!(projected.spans.view(), ViewId::SOURCE);
    assert_eq!(projected.get(Ix::new(0)).span, Span::new(4, 15));
    assert_eq!(projected.get(Ix::new(1)).span, Span::new(4, 9));

    let filtered = projected.filter(FilterRule::HighestScore);
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered.get(Ix::new(0)).concept_iri, "https://purl.org/open-energy/skos#PvModule");
}
