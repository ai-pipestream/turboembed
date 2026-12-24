//! Tests for JSON-LD (`@id` = `concept_iri` + IRI round-trip), JSONL
//! (`concepts-jsonl`), and RFC 4180 CSV (`concepts-csv`) exports of
//! [`Concepts`] (`turbo:concepts`) across UTF-8, UTF-16, and CodePoint offsets.

use turbo_analysis::{Document, Ix, Key, Provenance, Span, View, ViewBuilder, ViewId};
use turbo_analysis_layers::{ConceptCandidatePath, ConceptInputSource, ConceptOccurrence, Concepts};
use turbo_formats::doc_export::{
    ConceptsCsvFormatter, ConceptsJsonlFormatter, DocumentFormatter, ExportOffsetMode, FormatExportError,
    FormatterRegistry, JSONLD_CONTEXT, JsonLdFormatter, format_concepts_csv, format_concepts_jsonl,
    parse_jsonld_concepts,
};

#[test]
fn jsonld_carries_concept_iri_as_at_id_and_round_trips_across_offset_modes_and_views() {
    // Multi-byte UTF-8 ("Zoë", 4 bytes / 3 UTF-16 / 3 CP) + astral emoji ("🔋", 4 bytes / 2 UTF-16 / 1 CP).
    let source = ">>> Zoë 🔋 Solar panel powers the \"BESS, v2\" bank.";
    let mut doc = Document::new(source);

    // Strip leading ">>> " (4 bytes) in a child view to prove view-to-source projection too.
    let mut vb = ViewBuilder::new(source);
    vb.replace(4, "");
    let (child_text, alignment) = vb.finish();
    let src_view = doc.get::<View>().unwrap().clone();
    let child_key = Key::<View>::named("clean");
    doc.add(&child_key, View::derived(&src_view, child_text.clone(), alignment), Provenance::by("test:view")).unwrap();
    let child_view = doc.get_key(&child_key).unwrap().id();

    let sp_start = child_text.find("Solar panel").unwrap() as u32;
    let bess_start = child_text.find("\"BESS, v2\"").unwrap() as u32;
    let powers_start = child_text.find("powers").unwrap() as u32;
    let bank_start = child_text.find("bank").unwrap() as u32;

    let mut concepts = Concepts::new(child_view);
    concepts.push(ConceptOccurrence {
        span: Span::new(sp_start, sp_start + 11),
        scheme_id: "https://purl.org/open-energy/skos#Scheme",
        concept_iri: "https://purl.org/open-energy/skos#PvModule",
        pref_label: "Photovoltaic module",
        score: 0.9375,
        provider_id: "provider:energy-skos",
        candidate_path: ConceptCandidatePath::Both,
        input_source: ConceptInputSource::Entity,
    });
    concepts.push(ConceptOccurrence {
        span: Span::new(bess_start, bess_start + 10),
        scheme_id: "https://purl.org/open-energy/skos#Scheme",
        concept_iri: "https://purl.org/open-energy/skos#BatteryStorage",
        pref_label: "Battery, \"stationary\" storage",
        score: 0.8125,
        provider_id: "provider:energy-dense",
        candidate_path: ConceptCandidatePath::Dense,
        input_source: ConceptInputSource::Keyword,
    });
    // Discontinuous two-fragment noun-chunk concept occurrence.
    concepts
        .try_push_fragments(
            &[Span::new(powers_start, powers_start + 6), Span::new(bank_start, bank_start + 4)],
            ConceptOccurrence {
                span: Span::new(powers_start, bank_start + 4),
                scheme_id: "urn:skos:grid-ops",
                concept_iri: "https://purl.org/open-energy/skos#PowerBank",
                pref_label: "Power bank",
                score: 0.75,
                provider_id: "urn:skos:grid-ops",
                candidate_path: ConceptCandidatePath::Alias,
                input_source: ConceptInputSource::NounChunk,
            },
        )
        .unwrap();
    doc.add(&Key::<Concepts>::DEFAULT, concepts, Provenance::by("turbo-entity-linker:concepts")).unwrap();

    assert!(JSONLD_CONTEXT.contains("\"schemeId\": \"turbo:schemeId\""));
    assert!(JSONLD_CONTEXT.contains("\"prefLabel\": \"turbo:prefLabel\""));
    assert!(JSONLD_CONTEXT.contains("\"candidatePath\": \"turbo:candidatePath\""));

    let expected_source = doc.project_layer(doc.get::<Concepts>().unwrap(), ViewId::SOURCE).unwrap();

    for mode in [ExportOffsetMode::Utf8, ExportOffsetMode::Utf16, ExportOffsetMode::CodePoint] {
        let jsonld = JsonLdFormatter.format_to_vec("doc-concepts", &doc, mode).unwrap();
        let jsonld_str = std::str::from_utf8(&jsonld).unwrap();
        assert!(jsonld_str.contains("\"@id\": \"https://purl.org/open-energy/skos#PvModule\""));
        assert!(jsonld_str.contains("\"@id\": \"https://purl.org/open-energy/skos#BatteryStorage\""));
        assert!(jsonld_str.contains("\"@id\": \"https://purl.org/open-energy/skos#PowerBank\""));

        let parsed = parse_jsonld_concepts(&doc, &jsonld).unwrap();
        assert_eq!(parsed.spans.view(), ViewId::SOURCE);
        assert_eq!(parsed.spans.len(), expected_source.spans.len());
        for i in 0..3u32 {
            let ix = Ix::new(i);
            let got = parsed.get(ix);
            let want = expected_source.get(ix);
            assert_eq!(got.span, want.span, "mode={mode:?} row={i}");
            assert_eq!(got.scheme_id, want.scheme_id);
            assert_eq!(got.concept_iri, want.concept_iri);
            assert_eq!(got.pref_label, want.pref_label);
            assert!((got.score - want.score).abs() < 1e-6);
            assert_eq!(got.provider_id, want.provider_id);
            assert_eq!(got.candidate_path, want.candidate_path);
            assert_eq!(got.input_source, want.input_source);
            let got_frags: Vec<Span> = parsed.spans.fragments(ix).collect();
            let want_frags: Vec<Span> = expected_source.spans.fragments(ix).collect();
            assert_eq!(got_frags, want_frags, "mode={mode:?} row={i} fragments");
        }
    }
}

#[test]
fn concepts_jsonl_and_csv_export_rfc4180_and_validate_required_layer() {
    let reg = FormatterRegistry::standard();
    let empty_doc = Document::new("plain text without concepts");
    assert!(matches!(
        reg.format_to_vec("concepts-jsonl", "d0", &empty_doc, ExportOffsetMode::Utf8),
        Err(FormatExportError::MissingLayer("turbo:concepts"))
    ));
    assert!(matches!(
        reg.format_to_vec("concepts-csv", "d0", &empty_doc, ExportOffsetMode::Utf8),
        Err(FormatExportError::MissingLayer("turbo:concepts"))
    ));

    // Document without concepts exports JSON-LD with no turbo:concepts section and round-trips to empty Concepts.
    let bare_jsonld = JsonLdFormatter.format_to_vec("d0", &empty_doc, ExportOffsetMode::Utf8).unwrap();
    let bare_concepts = parse_jsonld_concepts(&empty_doc, &bare_jsonld).unwrap();
    assert_eq!(bare_concepts.spans.len(), 0);

    let text = "Zoë installed \"Solar, panel\" and BESS.";
    let mut doc = Document::new(text);
    let sp_start = text.find("\"Solar, panel\"").unwrap() as u32;
    let bess_start = text.find("BESS").unwrap() as u32;
    let mut concepts = Concepts::new(ViewId::SOURCE);
    concepts.push(ConceptOccurrence {
        span: Span::new(sp_start, sp_start + 14),
        scheme_id: "https://purl.org/open-energy/skos#Scheme",
        concept_iri: "https://purl.org/open-energy/skos#PvModule",
        pref_label: "Module, \"PV\"",
        score: 0.95,
        provider_id: "provider:energy",
        candidate_path: ConceptCandidatePath::Both,
        input_source: ConceptInputSource::Entity,
    });
    concepts.push(ConceptOccurrence {
        span: Span::new(bess_start, bess_start + 4),
        scheme_id: "https://purl.org/open-energy/skos#Scheme",
        concept_iri: "https://purl.org/open-energy/skos#BatteryStorage",
        pref_label: "Battery energy storage",
        score: 0.80,
        provider_id: "provider:energy",
        candidate_path: ConceptCandidatePath::Alias,
        input_source: ConceptInputSource::NounChunk,
    });
    doc.add(&Key::<Concepts>::DEFAULT, concepts, Provenance::by("test")).unwrap();

    // JSONL export via registry and direct function.
    let (_, jsonl_bytes) = reg.format_to_vec("concepts-jsonl", "doc-1", &doc, ExportOffsetMode::Utf16).unwrap();
    let mut direct_jsonl = Vec::new();
    format_concepts_jsonl("doc-1", &doc, ExportOffsetMode::Utf16, &mut direct_jsonl).unwrap();
    assert_eq!(jsonl_bytes, direct_jsonl);
    let jsonl_str = String::from_utf8(jsonl_bytes).unwrap();
    let lines: Vec<&str> = jsonl_str.split('\n').filter(|l| !l.is_empty()).collect();
    assert_eq!(lines.len(), 2);
    assert!(lines[0].contains("\"offset_mode\": \"utf16\""));
    assert!(lines[0].contains("\"concept_iri\": \"https://purl.org/open-energy/skos#PvModule\""));
    assert!(lines[0].contains("\"candidate_path\": \"both\""));
    assert!(lines[0].contains("\"input_source\": \"entity\""));
    assert!(lines[1].contains("\"candidate_path\": \"alias\""));
    assert!(lines[1].contains("\"input_source\": \"noun_chunk\""));
    assert_eq!(ConceptsJsonlFormatter.format_to_string("doc-1", &doc, ExportOffsetMode::Utf16).unwrap(), jsonl_str);

    // CSV export via registry and direct function: RFC 4180 CRLF + doubled quotes.
    let (_, csv_bytes) = reg.format_to_vec("concepts-csv", "doc-1", &doc, ExportOffsetMode::CodePoint).unwrap();
    let mut direct_csv = Vec::new();
    format_concepts_csv("doc-1", &doc, ExportOffsetMode::CodePoint, &mut direct_csv).unwrap();
    assert_eq!(csv_bytes, direct_csv);
    let csv_str = String::from_utf8(csv_bytes).unwrap();
    assert!(csv_str.starts_with(
        "doc_id,offset_mode,index,start,end,text,scheme_id,concept_iri,pref_label,score,provider_id,candidate_path,input_source\r\n"
    ));
    assert!(csv_str.contains(
        "doc-1,codepoint,0,14,28,\"\"\"Solar, panel\"\"\",https://purl.org/open-energy/skos#Scheme,https://purl.org/open-energy/skos#PvModule,\"Module, \"\"PV\"\"\",0.950000,provider:energy,both,entity\r\n"
    ));
    assert_eq!(ConceptsCsvFormatter.format_to_string("doc-1", &doc, ExportOffsetMode::CodePoint).unwrap(), csv_str);
}

#[test]
fn parse_jsonld_concepts_rejects_invalid_iri_and_mid_surrogate_utf16_offsets() {
    let doc = Document::new("🔋 Solar");
    // Surrogate-splitting UTF-16 offset 1 falls inside '🔋' (UTF-16 0..2).
    let bad_utf16 = br#"{
      "offsetMode": "utf16",
      "layers": {
        "turbo:concepts": [
          {
            "@id": "https://purl.org/open-energy/skos#PvModule",
            "start": 1,
            "end": 8,
            "schemeId": "https://purl.org/open-energy/skos#Scheme",
            "prefLabel": "PV",
            "score": 0.9,
            "providerId": "p1",
            "candidatePath": "alias",
            "inputSource": "entity"
          }
        ]
      }
    }"#;
    assert!(matches!(parse_jsonld_concepts(&doc, bad_utf16), Err(FormatExportError::InvalidData(_))));

    // Relative / non-absolute @id IRI is rejected by Concepts::check().
    let bad_iri = br#"{
      "offsetMode": "utf8",
      "layers": {
        "turbo:concepts": [
          {
            "@id": "not-an-iri",
            "start": 5,
            "end": 10,
            "schemeId": "https://purl.org/open-energy/skos#Scheme",
            "prefLabel": "PV",
            "score": 0.9,
            "providerId": "p1",
            "candidatePath": "alias",
            "inputSource": "entity"
          }
        ]
      }
    }"#;
    assert!(matches!(parse_jsonld_concepts(&doc, bad_iri), Err(FormatExportError::InvalidData(_))));
}

#[test]
fn cross_view_discontinuous_insertion_coalesces_and_round_trips_jsonld() {
    let mut doc = Document::new("Solarpanel");
    let mut vb = ViewBuilder::new("Solarpanel");
    vb.keep(5);
    vb.replace(5, " --- ");
    let (child_text, alignment) = vb.finish();
    assert_eq!(child_text, "Solar --- panel");

    let src_view = doc.get::<View>().unwrap().clone();
    let child_key = Key::<View>::named("expanded");
    doc.add(&child_key, View::derived(&src_view, child_text, alignment), Provenance::by("test:expanded")).unwrap();
    let child_view = doc.get_key(&child_key).unwrap().id();

    let mut concepts = Concepts::new(child_view);
    // 1. Discontinuous child fragments straddling an insertion coalesce to contiguous 0..10 on source.
    concepts
        .try_push_fragments(
            &[Span::new(0, 5), Span::new(10, 15)],
            ConceptOccurrence {
                span: Span::new(0, 15),
                scheme_id: "https://purl.org/open-energy/skos#Scheme",
                concept_iri: "https://purl.org/open-energy/skos#PvModule",
                pref_label: "Photovoltaic module",
                score: 0.91,
                provider_id: "provider:energy-skos",
                candidate_path: ConceptCandidatePath::Alias,
                input_source: ConceptInputSource::Entity,
            },
        )
        .unwrap();
    // 2. Discontinuous child fragments where the second lies inside the child-only insertion drop the empty fragment.
    concepts
        .try_push_fragments(
            &[Span::new(0, 5), Span::new(6, 9)],
            ConceptOccurrence {
                span: Span::new(0, 9),
                scheme_id: "https://purl.org/open-energy/skos#Scheme",
                concept_iri: "https://purl.org/open-energy/skos#SolarPrefix",
                pref_label: "Solar prefix",
                score: 0.77,
                provider_id: "provider:energy-skos",
                candidate_path: ConceptCandidatePath::Alias,
                input_source: ConceptInputSource::Keyword,
            },
        )
        .unwrap();
    // 3. Discontinuous child-only fragments collapse to a single empty source span at the insertion offset (5..5).
    concepts
        .try_push_fragments(
            &[Span::new(5, 6), Span::new(8, 9)],
            ConceptOccurrence {
                span: Span::new(5, 9),
                scheme_id: "https://purl.org/open-energy/skos#Scheme",
                concept_iri: "https://purl.org/open-energy/skos#InsertedMarker",
                pref_label: "Inserted marker",
                score: 0.55,
                provider_id: "provider:energy-skos",
                candidate_path: ConceptCandidatePath::Alias,
                input_source: ConceptInputSource::NounChunk,
            },
        )
        .unwrap();
    doc.add(&Key::<Concepts>::DEFAULT, concepts, Provenance::by("test:concepts")).unwrap();

    let expected = doc.project_layer(doc.get::<Concepts>().unwrap(), ViewId::SOURCE).unwrap();
    assert_eq!(expected.spans.get(Ix::new(0)), Span::new(0, 10));
    assert_eq!(expected.spans.fragments(Ix::new(0)).collect::<Vec<_>>(), vec![Span::new(0, 10)]);
    assert_eq!(expected.spans.get(Ix::new(1)), Span::new(0, 5));
    assert_eq!(expected.spans.fragments(Ix::new(1)).collect::<Vec<_>>(), vec![Span::new(0, 5)]);
    assert_eq!(expected.spans.get(Ix::new(2)), Span::new(5, 5));
    assert_eq!(expected.spans.fragments(Ix::new(2)).collect::<Vec<_>>(), vec![Span::new(5, 5)]);

    for mode in [ExportOffsetMode::Utf8, ExportOffsetMode::Utf16, ExportOffsetMode::CodePoint] {
        let jsonld = JsonLdFormatter.format_to_vec("doc-expanded", &doc, mode).unwrap();
        let parsed = parse_jsonld_concepts(&doc, &jsonld).unwrap();
        assert_eq!(parsed.spans.len(), expected.spans.len());
        for i in 0..expected.spans.len() as u32 {
            let ix = Ix::new(i);
            let got = parsed.get(ix);
            let want = expected.get(ix);
            assert_eq!(got.span, want.span, "mode={mode:?} row={i}");
            assert_eq!(got.scheme_id, want.scheme_id);
            assert_eq!(got.concept_iri, want.concept_iri);
            assert_eq!(got.pref_label, want.pref_label);
            assert!((got.score - want.score).abs() < 1e-6);
            assert_eq!(got.provider_id, want.provider_id);
            assert_eq!(got.candidate_path, want.candidate_path);
            assert_eq!(got.input_source, want.input_source);
            assert_eq!(
                parsed.spans.fragments(ix).collect::<Vec<_>>(),
                expected.spans.fragments(ix).collect::<Vec<_>>(),
                "mode={mode:?} row={i} fragments"
            );
        }
    }

    let jsonl = ConceptsJsonlFormatter.format_to_string("doc-expanded", &doc, ExportOffsetMode::Utf8).unwrap();
    assert!(
        jsonl.contains(
            "\"start\": 0, \"end\": 10, \"fragments\": [{\"start\": 0, \"end\": 10}], \"text\": \"Solarpanel\""
        )
    );
    assert!(
        jsonl.contains("\"start\": 0, \"end\": 5, \"fragments\": [{\"start\": 0, \"end\": 5}], \"text\": \"Solar\"")
    );
    assert!(jsonl.contains("\"start\": 5, \"end\": 5, \"fragments\": [{\"start\": 5, \"end\": 5}], \"text\": \"\""));
    let csv = ConceptsCsvFormatter.format_to_string("doc-expanded", &doc, ExportOffsetMode::Utf8).unwrap();
    assert!(csv.contains("doc-expanded,utf8,0,0,10,Solarpanel,"));
}

fn labelled(raw_label: &[u8], text: &str) -> Vec<u8> {
    let mut json = br#"{"offsetMode": "utf8", "layers": {"turbo:concepts": [{"@id": "https://ex.org/c", "start": 0, "end": 1,
        "schemeId": "https://ex.org/s", "score": 0.9, "providerId": "p", "candidatePath": "alias", "inputSource": "entity",
        "prefLabel": ""#
        .to_vec();
    json.extend_from_slice(raw_label);
    json.extend_from_slice(br#""}]}, "text": ""#);
    json.extend_from_slice(text.as_bytes());
    json.extend_from_slice(b"\"}");
    json
}

/// Plain runs, escapes and multi-byte characters next to one another, and
/// bytes that are no text.
#[test]
fn parse_jsonld_concepts_reads_runs_between_escapes() {
    let doc = Document::new("x");
    let read = |raw: &[u8]| parse_jsonld_concepts(&doc, &labelled(raw, "x"));
    for (raw, want) in [
        (r#"plain"#, "plain"),
        (r#"é\"é\\🔋\n🔋"#, "é\"é\\🔋\n🔋"),
        (r#"\u00e9a\ud83d\udd0bb\/"#, "éa🔋b/"),
        (r#"\t.\t"#, "\t.\t"),
    ] {
        assert_eq!(read(raw.as_bytes()).unwrap().get(Ix::new(0)).pref_label, want, "{raw}");
    }
    for bad in [&b"a\xffb"[..], b"a\xc3", b"a\x01b", b"a\nb"] {
        assert!(matches!(read(bad), Err(FormatExportError::InvalidData(_))), "{bad:?}");
    }
}

/// Reading takes one pass over the text. A pass over the rest of the input
/// per character would not finish this one within an hour.
#[test]
fn parse_jsonld_concepts_reads_a_document_of_eight_megabytes() {
    let json = labelled(b"PV", &"é word ".repeat(1 << 20));
    assert_eq!(parse_jsonld_concepts(&Document::new("x"), &json).unwrap().spans.len(), 1);
}
