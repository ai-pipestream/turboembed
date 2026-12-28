//! Served gRPC Round 2 regression tests for:
//! 1. Shared syntax filtering on wire `TypedDocumentResult` rejecting adjectival
//!    copulas (`"A string inverter is modular"`) and interior finite-verb chunks.
//! 2. `AnalyzeStream` (`Outcome::DocumentGraph`) ingestion over `--sink-endpoint`.

use std::time::Duration;

use tokio_stream::StreamExt as _;
use turbo_analysis::export::export;
use turbo_analysis::{Document, Ix, IxRange, Key, Provenance, Span, Spans, TagSet, ViewId};
use turbo_analysis_layers::{Dependencies, PhraseChunks, PosTags, Sentences, Tokens};
use turbo_kserve::config::DEFAULT_MAX_MESSAGE_BYTES as MAX;
use turbo_kserve::proto::ontology::{GetVocabularyEvidenceStatusRequest, OntologyTrainerConfig, TrainOntologyRequest};
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::analyze_stream_request::Kind as StreamReqKind;
use turbo_kserve::proto::result::*;
use turbo_kserve::results::disclosure::{Disclosure, PiiOutputPolicy};
use turbo_kserve::results::document::codecs;
use turbo_kserve::sink::{DEFAULT_SINK_QUEUE_BYTES, DEFAULT_SINK_QUEUE_ITEMS, SinkConfig, SinkTyped};
use turbo_kserve::{Serve, Server};

use super::helpers::{SERVED_GPU_LOCK, run_progressive};
use super::round2_regressions::{sample_seed_revision, start_trainer_node};

fn build_adjectival_copula_graph(idx: usize) -> Vec<u8> {
    let text = format!("A string inverter is modular. Busbar converts voltage {idx}.");
    let mut doc = Document::new(text.as_str());
    let mut sents = Spans::<Sentences>::new(ViewId::SOURCE);
    sents.push(Span::new(0, 29));
    sents.push(Span::new(30, text.len() as u32));
    doc.add(&Key::DEFAULT, Sentences { spans: sents }, Provenance::by("test:sentences")).unwrap();

    let toks_spec = [
        ("A", "DET", Some(2usize), "det", 0u32),
        ("string", "NOUN", Some(2), "compound", 0),
        ("inverter", "NOUN", Some(4), "nsubj", 0),
        ("is", "AUX", Some(4), "cop", 0),
        ("modular", "ADJ", None, "root", 0),
        ("Busbar", "NOUN", Some(6), "nsubj", 1),
        ("converts", "VERB", None, "root", 1),
        ("voltage", "NOUN", Some(6), "obj", 1),
    ];
    let upos = TagSet::new("upos", &["DET", "NOUN", "AUX", "ADJ", "VERB"]);
    let ud = TagSet::new("ud", &["det", "compound", "nsubj", "cop", "root", "obj"]);
    let (mut tsp, mut tsents, mut ptags, mut heads, mut rels) =
        (Spans::<Tokens>::new(ViewId::SOURCE), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut from = 0usize;
    for (w, p, h, r, s_ix) in toks_spec {
        let s = from + text[from..].find(w).unwrap();
        let e = s + w.len();
        from = e;
        tsp.push(Span::new(s as u32, e as u32));
        tsents.push(Ix::new(s_ix));
        ptags.push(upos.tag(p).unwrap());
        heads.push(h.map(|i| Ix::new(i as u32)));
        rels.push(ud.tag(r).unwrap());
    }
    let tok_id = Key::<Tokens>::DEFAULT.id();
    doc.add(&Key::DEFAULT, Tokens { spans: tsp, sentence: Some(tsents) }, Provenance::by("test:tokens")).unwrap();
    let prov = |name: &'static str| Provenance {
        annotator: name,
        version: "1",
        config: 0,
        model: None,
        execution: None,
        reads: vec![tok_id],
        on: vec![tok_id],
    };
    doc.add(&Key::DEFAULT, PosTags { tagset: upos, tags: ptags, prob: None }, prov("test:pos")).unwrap();
    doc.add(&Key::DEFAULT, Dependencies::<Tokens> { head: heads, relation: rels, relations: ud }, prov("test:deps"))
        .unwrap();

    let chunk_kinds = TagSet::new("chunks", &["NP"]);
    let mut pc_spans = Spans::<PhraseChunks>::new(ViewId::SOURCE);
    pc_spans.push(Span::new(2, 17));
    pc_spans.push(Span::new(30, 53));
    doc.add(
        &Key::DEFAULT,
        PhraseChunks {
            spans: pc_spans,
            tokens: vec![IxRange::new(1, 3), IxRange::new(5, 8)],
            kind: vec![chunk_kinds.tag("NP").unwrap(); 2],
            kinds: chunk_kinds,
        },
        Provenance::by("test:chunks"),
    )
    .unwrap();
    export(&doc, codecs()).unwrap().to_bytes().unwrap()
}

#[tokio::test]
async fn wire_typed_rejects_adjectival_copula_and_interior_verb_chunk() {
    let _gpu = SERVED_GPU_LOCK.lock().await;
    let (_dir, trainer_srv, trainer_uri, _analysis, mut ontology) = start_trainer_node("wire-syntax").await;
    let upstream = Server::start(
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
                doc_id: format!("wire-cop-{idx}"),
                initial_graph: build_adjectival_copula_graph(idx),
                steps: vec!["turbo-stem:terms".into()],
                ..Default::default()
            },
        )
        .await;
    }
    let start = std::time::Instant::now();
    while upstream.sink_stats().unwrap().offered < 2 && start.elapsed() < Duration::from_secs(10) {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let sink_stats = upstream.close_sink(Duration::from_secs(10)).await.unwrap();
    assert_eq!(sink_stats.accepted, 2);

    let mut modular_seed = sample_seed_revision();
    modular_seed.concepts[0].iri = "https://purl.org/open-energy/skos#Modular".into();
    modular_seed.concepts[0].pref_labels[0].text = "Modular".into();

    let trained = ontology
        .train_ontology(TrainOntologyRequest {
            model: "embed".into(),
            config: Some(OntologyTrainerConfig {
                scheme_id: "https://purl.org/open-energy/skos#Scheme".into(),
                min_term_count: 2,
                min_doc_frequency: 2,
                max_proposals: 16,
                cluster_similarity_threshold: 0.999,
                ..Default::default()
            }),
            seed_revision: Some(modular_seed),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner()
        .revision
        .unwrap();

    let si = trained
        .concepts
        .iter()
        .find(|c| c.pref_labels.iter().any(|l| l.text.eq_ignore_ascii_case("string inverter")))
        .expect("String inverter proposed");
    assert!(
        !si.evidence.iter().any(|e| e.detail.contains("copula_predicate")),
        "adjectival copula 'is modular' must emit no CopulaPredicate evidence on wire path: {:?}",
        si.evidence
    );
    assert!(
        !trained
            .concepts
            .iter()
            .any(|c| c.pref_labels.iter().any(|l| l.text.to_ascii_lowercase().contains("converts"))),
        "interior finite-verb span 'Busbar converts voltage' must be rejected on wire path"
    );

    upstream.stop().await;
    trainer_srv.stop().await;
}

#[tokio::test]
async fn sink_ingests_analyze_stream_document_graphs() {
    let _gpu = SERVED_GPU_LOCK.lock().await;
    let (_dir, trainer_srv, trainer_uri, _analysis, mut ontology) = start_trainer_node("wire-stream").await;
    let upstream = Server::start(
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
                typed: None,
                pii_output: Disclosure::FULL,
            }),
            ..Serve::default()
        },
    )
    .await
    .unwrap();
    let mut up_client = AnalysisServiceClient::connect(format!("http://{}", upstream.local_addr())).await.unwrap();

    let stream_msgs = vec![
        AnalyzeStreamRequest { kind: Some(StreamReqKind::Header(AnalyzeStreamHeader::default())) },
        AnalyzeStreamRequest {
            kind: Some(StreamReqKind::Document(AnalyzeDocument {
                id: "astream-0".into(),
                text: b"A synchrophasor gateway is on substation busbars.".to_vec(),
                output: AnalyzeOutput::DocumentGraph as i32,
                ..Default::default()
            })),
        },
        AnalyzeStreamRequest {
            kind: Some(StreamReqKind::Document(AnalyzeDocument {
                id: "astream-1".into(),
                text: b"Each synchrophasor gateway is for phasor telemetry.".to_vec(),
                output: AnalyzeOutput::DocumentGraph as i32,
                ..Default::default()
            })),
        },
    ];
    let mut resp_stream = up_client.analyze_stream(tokio_stream::iter(stream_msgs)).await.unwrap().into_inner();
    let mut got = 0usize;
    while let Some(ans) = resp_stream.next().await {
        assert!(matches!(ans.unwrap().outcome, Some(analyze_stream_response::Outcome::DocumentGraph(_))));
        got += 1;
    }
    assert_eq!(got, 2);

    let start = std::time::Instant::now();
    while upstream.sink_stats().unwrap().offered < 2 && start.elapsed() < Duration::from_secs(10) {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let sink_stats = upstream.close_sink(Duration::from_secs(10)).await.unwrap();
    assert_eq!(sink_stats.accepted, 2);

    let status = ontology
        .get_vocabulary_evidence_status(GetVocabularyEvidenceStatusRequest {})
        .await
        .unwrap()
        .into_inner()
        .status
        .unwrap();
    assert_eq!(status.documents_ingested, 2, "AnalyzeStream DocumentGraph items must be ingested");

    let trained = ontology
        .train_ontology(TrainOntologyRequest {
            model: "embed".into(),
            config: Some(OntologyTrainerConfig {
                scheme_id: "https://purl.org/open-energy/skos#Scheme".into(),
                min_term_count: 2,
                min_doc_frequency: 2,
                max_proposals: 16,
                cluster_similarity_threshold: 0.999,
                ..Default::default()
            }),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner()
        .revision
        .unwrap();
    assert!(
        trained
            .concepts
            .iter()
            .any(|c| c.pref_labels.iter().any(|l| l.text.eq_ignore_ascii_case("synchrophasor gateway"))),
        "AnalyzeStream Outcome::DocumentGraph items must feed ontology trainer: {:?}",
        trained.concepts
    );

    upstream.stop().await;
    trainer_srv.stop().await;
}
