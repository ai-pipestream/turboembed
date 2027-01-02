//! End-to-end served gRPC tests for `LoadConceptScheme`, `UnloadConceptScheme`,
//! `CapabilitiesResponse.concept_schemes`, `AnalyzeDocumentProgressive`
//! (`turbo:concepts` over `entities`, `keywords`, and `noun_chunks`),
//! `ConceptTagAnnotation` projection and validation, PII disclosure gating,
//! and `FormatDocument` (`jsonld` IRI round-trip, `concepts-jsonl`,
//! `concepts-csv`) on CPU and real CUDA accelerators.

#![cfg(feature = "full")]

mod common;
#[path = "concepts_served/fixture.rs"]
mod fixture;
#[path = "progressive_heads/bundle.rs"]
mod head_bundle;

use common::refusal;
use fixture::{
    ENERGY_SCHEME_TTL, NET_OSSIE_YAML, build_seeded_graph, requested_device_name, required_backend, run_complete,
    start_server, test_embed_bundle,
};
use serde_json::json;
use tonic::Code;
use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis::{Ix, Key, Layer as _};
use turbo_analysis_layers::{
    ConceptCandidatePath, ConceptInputSource, Concepts, PosTags, Tokens, WordDependencies, WordPosTags, Words,
};
use turbo_formats::doc_export::parse_jsonld_concepts;
use turbo_kserve::api::{TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_INVALID_ARGUMENT, TURBO_E_UNSUPPORTED};
use turbo_kserve::proto::result::typed_annotation::Value;
use turbo_kserve::proto::result::*;
use turbo_kserve::results::disclosure::PiiOutputPolicy;
use turbo_kserve::results::document::codecs;

#[tokio::test]
async fn served_concept_tagging_links_entities_keywords_and_noun_chunks_and_round_trips_jsonld() {
    let (server, mut client) = start_server(true, PiiOutputPolicy::ALL).await;

    let bundle_path = test_embed_bundle();
    let loaded = client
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
    println!("concepts_served bundle execution: {exec:?}");
    if let Some(req) = required_backend() {
        assert_eq!(exec.backend, req as i32, "served bundle must run on required backend {req:?}");
    }

    let energy_caps = client
        .load_concept_scheme(LoadConceptSchemeRequest {
            name: "energy".into(),
            content: ENERGY_SCHEME_TTL.as_bytes().to_vec(),
            format: "turtle".into(),
            provider_id: "provider:energy-skos".into(),
            min_dense_similarity: Some(-1.0),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner()
        .capabilities
        .unwrap();
    assert_eq!(energy_caps.name, "energy");
    assert_eq!(energy_caps.scheme_id, "https://purl.org/open-energy/skos#Scheme");
    assert_eq!(energy_caps.provider_id, "provider:energy-skos");
    assert_eq!(energy_caps.concept_count, 3);

    let net_caps = client
        .load_concept_scheme(LoadConceptSchemeRequest {
            name: "net".into(),
            content: NET_OSSIE_YAML.as_bytes().to_vec(),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner()
        .capabilities
        .unwrap();
    assert_eq!(net_caps.scheme_id, "https://vocab.example.org/net#Scheme");
    assert_eq!(net_caps.concept_count, 1);

    let caps = client.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    assert_eq!(caps.concept_schemes.len(), 2);

    let (seed_doc, seed_bytes) = build_seeded_graph(false);
    let complete = run_complete(
        &mut client,
        AnalyzePipelineRequest {
            doc_id: "served-concepts".into(),
            model: "embed".into(),
            initial_graph: seed_bytes,
            steps: vec![
                "turbo-stem:terms".into(),
                "turbo-keywords:yake".into(),
                "turbo:phrase-chunks".into(),
                "turbo:concepts".into(),
            ],
            concepts: Some(ConceptLinkingOptions {
                scheme_ids: vec!["energy".into(), "https://vocab.example.org/net#Scheme".into()],
                entities: true,
                keywords: true,
                noun_chunks: true,
                min_score: Some(0.15),
                fuzzy_threshold: Some(0.92),
                languages: vec!["en".into()],
            }),
            typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, chunk_text: false }),
            ..Default::default()
        },
    )
    .await;

    let out_doc = import(&DocumentGraph::from_bytes(&complete.graph).unwrap(), codecs()).unwrap();
    let concepts = out_doc.require(&Key::<Concepts>::DEFAULT).unwrap();
    assert!(concepts.spans.len() >= 4, "expected Solar panel, dense paraphrase, Wind turbine, and TLS links");

    let rows: Vec<_> = concepts.iter().map(|(_, r)| r).collect();
    assert!(rows.iter().any(|r| {
        r.concept_iri == "https://purl.org/open-energy/skos#PvModule"
            && r.scheme_id == "https://purl.org/open-energy/skos#Scheme"
            && r.provider_id == "provider:energy-skos"
            && r.candidate_path == ConceptCandidatePath::Both
            && r.input_source == ConceptInputSource::Entity
    }));
    assert!(
        rows.iter().any(|r| {
            r.candidate_path == ConceptCandidatePath::Dense && r.input_source == ConceptInputSource::Entity
        })
    );
    assert!(rows.iter().any(|r| {
        r.concept_iri == "https://purl.org/open-energy/skos#WindTurbine"
            && r.input_source == ConceptInputSource::NounChunk
    }));
    assert!(rows.iter().any(|r| {
        r.concept_iri == "https://vocab.example.org/net#Tls" && r.input_source == ConceptInputSource::Keyword
    }));

    let typed = complete.typed.expect("streamed TypedDocumentResult");
    let c_layer = typed.layers.iter().find(|l| l.id == "turbo:concepts").expect("typed turbo:concepts layer");
    assert_eq!(c_layer.annotations.len(), concepts.spans.len());
    for (i, ann) in c_layer.annotations.iter().enumerate() {
        let Some(Value::ConceptTag(ct)) = &ann.value else { panic!("expected ConceptTagAnnotation: {ann:?}") };
        let want = concepts.get(Ix::new(i as u32));
        assert_eq!(ct.scheme_id, want.scheme_id);
        assert_eq!(ct.concept_iri, want.concept_iri);
        assert_eq!(ct.pref_label, want.pref_label);
        assert_eq!(ct.provider_id, want.provider_id);
        assert_eq!(ct.candidate_path, want.candidate_path.as_str());
        assert_eq!(ct.input_source, want.input_source.as_str());
    }
    let inspected = client
        .inspect_document_graph(InspectDocumentGraphRequest {
            doc_id: "served-concepts".into(),
            graph: complete.graph.to_vec(),
            offsets: OffsetMode::Utf16 as i32,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    let echoed = client.round_trip_typed_document(inspected.clone()).await.unwrap().into_inner();
    assert_eq!(echoed, inspected);

    let mut bad_typed = inspected;
    let bad_layer = bad_typed.layers.iter_mut().find(|l| l.id == "turbo:concepts").unwrap();
    if let Some(Value::ConceptTag(ct)) = &mut bad_layer.annotations[0].value {
        ct.concept_iri = "relative/not-an-iri".into();
    }
    let bad_err = client.round_trip_typed_document(bad_typed).await.unwrap_err();
    assert_eq!(refusal(&bad_err), (Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT));

    for mode in [OffsetMode::Utf8, OffsetMode::Utf16, OffsetMode::CodePoint] {
        let jsonld = client
            .format_document(FormatDocumentRequest {
                doc_id: "served-concepts".into(),
                graph: complete.graph.to_vec(),
                format_id: "jsonld".into(),
                offsets: mode as i32,
                ..Default::default()
            })
            .await
            .unwrap()
            .into_inner();
        let jsonld_text = std::str::from_utf8(&jsonld.content).unwrap();
        assert!(jsonld_text.contains("\"@id\": \"https://purl.org/open-energy/skos#PvModule\""));
        assert!(jsonld_text.contains("\"@id\": \"https://vocab.example.org/net#Tls\""));
        let parsed = parse_jsonld_concepts(&seed_doc, &jsonld.content).unwrap();
        assert_eq!(parsed.spans.len(), concepts.spans.len());
        for i in 0..concepts.spans.len() as u32 {
            let got = parsed.get(Ix::new(i));
            let want = concepts.get(Ix::new(i));
            assert_eq!(got.span, want.span, "mode={mode:?} row={i}");
            assert_eq!(got.scheme_id, want.scheme_id);
            assert_eq!(got.concept_iri, want.concept_iri);
            assert_eq!(got.pref_label, want.pref_label);
            assert_eq!(got.provider_id, want.provider_id);
            assert_eq!(got.candidate_path, want.candidate_path);
            assert_eq!(got.input_source, want.input_source);
        }
    }

    for fmt_id in ["concepts-jsonl", "concepts-csv"] {
        let exported = client
            .format_document(FormatDocumentRequest {
                doc_id: "served-concepts".into(),
                graph: complete.graph.to_vec(),
                format_id: fmt_id.into(),
                offsets: OffsetMode::Utf8 as i32,
                ..Default::default()
            })
            .await
            .unwrap()
            .into_inner();
        let text = String::from_utf8(exported.content).unwrap();
        assert!(text.contains("https://purl.org/open-energy/skos#PvModule"), "{fmt_id}: {text}");
        assert!(text.contains("https://vocab.example.org/net#Tls"), "{fmt_id}: {text}");
    }

    server.stop().await;
}

#[tokio::test]
async fn refuses_unknown_scheme_invalid_options_non_admin_and_withholds_on_pii() {
    let (non_admin_srv, mut non_admin_client) = start_server(false, PiiOutputPolicy::ALL).await;
    let non_admin_err = non_admin_client
        .load_concept_scheme(LoadConceptSchemeRequest {
            content: ENERGY_SCHEME_TTL.as_bytes().to_vec(),
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert_eq!(refusal(&non_admin_err), (Code::Unimplemented, TURBO_E_UNSUPPORTED));
    non_admin_srv.stop().await;

    let (server, mut client) = start_server(true, PiiOutputPolicy::NONE).await;
    let Err(missing_err) = client
        .analyze_document_progressive(AnalyzePipelineRequest {
            text: "Solar panel.".into(),
            steps: vec![
                "turbo-sentdetect:rules".into(),
                "turbo-tokenize:uax29-untyped".into(),
                "turbo-geo:names".into(),
                "turbo:concepts".into(),
            ],
            concepts: Some(ConceptLinkingOptions {
                scheme_ids: vec!["missing-scheme".into()],
                entities: true,
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
    else {
        panic!("unknown scheme must refuse before streaming");
    };
    assert_eq!(refusal(&missing_err), (Code::NotFound, TURBO_E_BUNDLE_NOT_FOUND));
    assert!(missing_err.message().contains("missing-scheme"), "expected missing scheme name: {missing_err:?}");

    let Err(unused_err) = client
        .analyze_document_progressive(AnalyzePipelineRequest {
            text: "Solar panel.".into(),
            steps: vec!["turbo-sentdetect:rules".into()],
            concepts: Some(ConceptLinkingOptions {
                scheme_ids: vec!["energy".into()],
                entities: true,
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
    else {
        panic!("concepts without turbo:concepts step must refuse");
    };
    assert_eq!(refusal(&unused_err), (Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT));

    client
        .load_concept_scheme(LoadConceptSchemeRequest {
            name: "energy".into(),
            content: ENERGY_SCHEME_TTL.as_bytes().to_vec(),
            ..Default::default()
        })
        .await
        .unwrap();
    let (_, pii_graph) = build_seeded_graph(true);
    let pii_done = run_complete(
        &mut client,
        AnalyzePipelineRequest {
            doc_id: "pii-concepts".into(),
            initial_graph: pii_graph,
            steps: vec!["turbo:concepts".into()],
            concepts: Some(ConceptLinkingOptions {
                scheme_ids: vec!["energy".into()],
                entities: true,
                ..Default::default()
            }),
            ..Default::default()
        },
    )
    .await;
    assert!(pii_done.graph.is_empty(), "graph bytes withheld when PII findings are present");
    let findings = pii_done.findings.expect("findings projection returned");
    let withheld_concepts = findings.layers.iter().find(|l| l.id == "turbo:concepts").unwrap();
    assert!(
        withheld_concepts.annotations.is_empty(),
        "turbo:concepts annotations must be withheld on PII findings-only output"
    );

    client.unload_concept_scheme(UnloadConceptSchemeRequest { name: "energy".into() }).await.unwrap();
    assert!(client.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner().concept_schemes.is_empty());
    let unload_err =
        client.unload_concept_scheme(UnloadConceptSchemeRequest { name: "energy".into() }).await.unwrap_err();
    assert_eq!(refusal(&unload_err), (Code::NotFound, TURBO_E_BUNDLE_NOT_FOUND));

    server.stop().await;
}

#[tokio::test]
async fn progressive_word_splitting_heads_and_shared_provider_id_link_noun_chunks() {
    let dir = head_bundle::bundle("concepts-word-split", |m| {
        let mut pos = head_bundle::heads()[0].clone();
        pos["labels"] = json!(["NOUN"]);
        let mut deps = head_bundle::heads()[2].clone();
        deps["labels"] = json!(["root", "nsubj", "obj"]);
        m["heads"] = json!([pos, deps, head_bundle::contraction_head()]);
    });

    let (server, mut client) = start_server(true, PiiOutputPolicy::ALL).await;
    let loaded = client
        .load_bundle(LoadBundleRequest {
            name: "word-split".into(),
            bundle: dir.to_string_lossy().into_owned(),
            sessions: 1,
            device_name: requested_device_name(),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    let exec = loaded.capabilities.unwrap().execution.expect("bundle execution info");
    if let Some(req) = required_backend() {
        assert_eq!(exec.backend, req as i32, "word-split bundle must run on required backend {req:?}");
    }

    // Two distinct schemes sharing the same provider_id override ("corporate-skos").
    client
        .load_concept_scheme(LoadConceptSchemeRequest {
            name: "energy".into(),
            content: ENERGY_SCHEME_TTL.as_bytes().to_vec(),
            format: "turtle".into(),
            provider_id: "corporate-skos".into(),
            min_dense_similarity: Some(1.0),
            ..Default::default()
        })
        .await
        .unwrap();
    client
        .load_concept_scheme(LoadConceptSchemeRequest {
            name: "net".into(),
            content: NET_OSSIE_YAML.as_bytes().to_vec(),
            provider_id: "corporate-skos".into(),
            min_dense_similarity: Some(1.0),
            ..Default::default()
        })
        .await
        .unwrap();

    for steps in [
        vec![
            "turbo-sentdetect:rules".to_owned(),
            "turbo-tokenize:uax29-untyped".to_owned(),
            "turbo-tagger:heads".to_owned(),
            "turbo:concepts".to_owned(),
        ],
        vec![
            "turbo-sentdetect:rules".to_owned(),
            "turbo-tokenize:uax29-untyped".to_owned(),
            "turbo-tagger:words".to_owned(),
            "turbo-tagger:pos".to_owned(),
            "turbo-tagger:dependencies".to_owned(),
            "turbo:concepts".to_owned(),
        ],
    ] {
        let complete = run_complete(
            &mut client,
            AnalyzePipelineRequest {
                doc_id: "word-split-concepts".into(),
                model: "word-split".into(),
                text: "BESS and TLS didn't fail.".into(),
                steps: steps.clone(),
                concepts: Some(ConceptLinkingOptions {
                    scheme_ids: vec!["energy".into(), "net".into()],
                    entities: false,
                    keywords: false,
                    noun_chunks: true,
                    min_score: Some(0.15),
                    fuzzy_threshold: Some(0.95),
                    languages: vec!["en".into()],
                }),
                ..Default::default()
            },
        )
        .await;

        let out_doc = import(&DocumentGraph::from_bytes(&complete.graph).unwrap(), codecs()).unwrap();
        assert!(out_doc.get::<PosTags>().is_none(), "word-splitting pipeline writes WordPosTags, not PosTags");
        let tokens = out_doc.require(&Key::<Tokens>::DEFAULT).unwrap();
        let words = out_doc.require(&Key::<Words>::DEFAULT).unwrap();
        let _ = out_doc.require(&Key::<WordPosTags>::DEFAULT).unwrap();
        let _ = out_doc.require(&Key::<WordDependencies>::DEFAULT).unwrap();
        assert!(words.len() > tokens.len(), "didn't must split into syntactic words ({steps:?})");

        let concepts = out_doc.require(&Key::<Concepts>::DEFAULT).unwrap();
        let rows: Vec<_> = concepts.iter().map(|(_, r)| r).collect();
        assert!(
            rows.iter().any(|r| {
                r.scheme_id == "https://purl.org/open-energy/skos#Scheme"
                    && r.concept_iri == "https://purl.org/open-energy/skos#BatteryStorage"
                    && r.provider_id == "corporate-skos"
                    && r.input_source == ConceptInputSource::NounChunk
            }),
            "expected BatteryStorage from energy scheme ({steps:?}): {rows:?}"
        );
        assert!(
            rows.iter().any(|r| {
                r.scheme_id == "https://vocab.example.org/net#Scheme"
                    && r.concept_iri == "https://vocab.example.org/net#Tls"
                    && r.provider_id == "corporate-skos"
                    && r.input_source == ConceptInputSource::NounChunk
            }),
            "expected Tls from net scheme sharing corporate-skos ({steps:?}): {rows:?}"
        );
    }

    server.stop().await;
}

#[tokio::test]
async fn concepts_are_linked_by_vectors_only_with_a_model_the_call_names() {
    let (server, mut client) = start_server(true, PiiOutputPolicy::ALL).await;
    let scheme = LoadConceptSchemeRequest {
        name: "energy".into(),
        content: ENERGY_SCHEME_TTL.as_bytes().to_vec(),
        format: "turtle".into(),
        min_dense_similarity: Some(-1.0),
        ..Default::default()
    };
    client.load_concept_scheme(scheme).await.unwrap();
    let testdata = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata");
    for (name, bundle) in [("tagger", "tiny-bert-heads-bundle"), ("embedder", "tiny-bert-bundle")] {
        let load = LoadBundleRequest {
            name: name.into(),
            bundle: testdata.join(bundle).to_string_lossy().into_owned(),
            sessions: 1,
            device_name: requested_device_name(),
            ..Default::default()
        };
        client.load_bundle(load).await.unwrap();
        for model in ["", name] {
            let request = AnalyzePipelineRequest {
                doc_id: "named".into(),
                model: model.into(),
                initial_graph: build_seeded_graph(false).1,
                steps: vec!["turbo:concepts".into()],
                concepts: Some(ConceptLinkingOptions {
                    scheme_ids: vec!["energy".into()],
                    entities: true,
                    ..Default::default()
                }),
                ..Default::default()
            };
            let complete = run_complete(&mut client, request).await;
            let doc = import(&DocumentGraph::from_bytes(&complete.graph).unwrap(), codecs()).unwrap();
            let concepts = doc.get::<Concepts>().unwrap();
            assert!(!concepts.is_empty(), "{name} {model:?}");
            let by_vectors = concepts.candidate_path.iter().any(|p| *p != ConceptCandidatePath::Alias);
            assert_eq!(by_vectors, !model.is_empty(), "{name} {model:?}");
        }
    }
    server.stop().await;
}
