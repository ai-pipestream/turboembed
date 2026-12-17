#![cfg(feature = "full")]

mod common;
#[path = "gliner2_progressive/fixture.rs"]
mod fixture;

use std::sync::Arc;

use fixture::package;
use tokio_stream::StreamExt as _;
use turbo::sentencepiece::SentencePiece;
use turbo_analysis::export::{DocumentGraph, export, import};
use turbo_analysis::{Document, Evidence, IxRange, Key, Layer, Provenance, Span, Spans, TagSet, ViewId};
use turbo_analysis_layers::{Entities, Sentences, Tokens};
use turbo_kserve::config::DEFAULT_MAX_MESSAGE_BYTES as MAX;
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::*;
use turbo_kserve::results::document::codecs;
use turbo_kserve::{Serve, Server};
use turbo_relation::Relations;
use turbo_relation::gliner2::prompt;

const TEXT: &str = "Jobs founded Apple in Cupertino. Cook works for Apple.";

fn spans<L>(ranges: &[(u32, u32)]) -> Spans<L> {
    let mut out = Spans::new(ViewId::SOURCE);
    for &(start, end) in ranges {
        out.push(Span::new(start, end));
    }
    out
}

fn initial_graph() -> Vec<u8> {
    let tokens =
        [(0, 4), (5, 12), (13, 18), (19, 21), (22, 31), (31, 32), (33, 37), (38, 43), (44, 47), (48, 53), (53, 54)];
    let mentions = [(0, 4, "PERSON"), (13, 18, "ORG"), (22, 31, "LOC"), (33, 37, "PERSON"), (48, 53, "ORG")];
    graph(TEXT, &[(0, 32), (33, 54)], &tokens, &mentions)
}

/// A seeded document: `text` with its sentences, its tokens, and the
/// entities at `mentions`, each of which is one of the tokens.
fn graph(text: &str, sentences: &[(u32, u32)], tokens: &[(u32, u32)], mentions: &[(u32, u32, &str)]) -> Vec<u8> {
    let mut doc = Document::new(text);
    let sentences = Sentences { spans: spans(sentences) };
    let kinds = TagSet::new("entity-kinds", &["PERSON", "ORG", "LOC"]);
    let token_of = |start: u32, end: u32| tokens.iter().position(|t| *t == (start, end)).unwrap() as u32;
    let ranges: Vec<(u32, u32)> = mentions.iter().map(|m| (m.0, m.1)).collect();
    let entities = Entities {
        spans: spans(&ranges),
        tokens: ranges.iter().map(|&(start, end)| token_of(start, end)).map(|i| IxRange::new(i, i + 1)).collect(),
        kind: mentions.iter().map(|m| kinds.tag(m.2).unwrap()).collect(),
        kinds: Arc::clone(&kinds),
        score: vec![1.0; mentions.len()],
    };
    let tokens = Tokens { spans: spans(tokens), sentence: None };
    doc.add(&Key::<Sentences>::DEFAULT, sentences, Provenance::by("test:sentences")).unwrap();
    doc.add(&Key::<Tokens>::DEFAULT, tokens, Provenance::by("test:tokens")).unwrap();
    doc.add(&Key::<Entities>::DEFAULT, entities, Provenance::by("test:entities")).unwrap();
    export(&doc, codecs()).unwrap().to_bytes().unwrap()
}

async fn serve() -> (Server, AnalysisServiceClient<tonic::transport::Channel>, BundleCapabilities) {
    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), Vec::new(), MAX, Serve { admin: true, ..Serve::default() })
            .await
            .unwrap();
    let mut client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr()))
        .await
        .unwrap()
        .max_decoding_message_size(MAX)
        .max_encoding_message_size(MAX);
    let loaded = client
        .load_bundle(LoadBundleRequest {
            name: "relations".into(),
            bundle: package().to_string_lossy().into_owned(),
            device: 0,
            sessions: 1,
            precision: 0,
            max_batch: 0,
            max_seq: 0,
            select_device: true,
            device_name: None,
            user: String::new(),
            vocabulary: None,
            accept_licences: Vec::new(),
        })
        .await
        .unwrap()
        .into_inner();
    let capabilities = loaded.capabilities.unwrap();
    assert_eq!(capabilities.task, "TASK_RELATION");
    assert_eq!(capabilities.head_steps, ["turbo:zero-shot-relations"]);
    // The limit is the loaded encoder's max_sequence, not a constant
    // (#2905): the fixture's encoder takes 128 subwords, and a longer
    // prompt is refused, never cut.
    assert_eq!((capabilities.context_limit, capabilities.truncate_limit), (128, 0));
    assert_eq!(capabilities.schema.as_ref().unwrap().max_prompt_subwords, 128);
    let listed = client.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    assert_eq!(listed.bundles.len(), 1);
    assert_eq!(capabilities.source, Some(common::package_source(&package())));
    assert_eq!(listed.bundles[0].source, capabilities.source);
    assert_eq!(listed.bundles[0].task, "TASK_RELATION");
    for bundle in [&capabilities, &listed.bundles[0]] {
        let schema = bundle.schema.as_ref().expect("relation schema limits");
        assert_eq!((schema.max_text_bytes, schema.max_words), (0, 0));
        assert!(schema.max_prompt_subwords > 0);
    }
    (server, client, capabilities)
}

async fn analyze(
    client: &mut AnalysisServiceClient<tonic::transport::Channel>,
    labels: Vec<OpenRelationLabel>,
) -> DocumentGraphResponse {
    let (failures, complete) = run(client, initial_graph(), labels).await;
    assert!(failures.is_empty(), "{failures:?}");
    complete
}

/// The relation step over a seeded document: the steps that failed, and
/// the complete graph.
async fn run(
    client: &mut AnalysisServiceClient<tonic::transport::Channel>,
    initial_graph: Vec<u8>,
    labels: Vec<OpenRelationLabel>,
) -> (Vec<AnalysisStepFailure>, DocumentGraphResponse) {
    let mut stream = client
        .analyze_document_progressive(AnalyzePipelineRequest {
            doc_id: "seeded-relations".into(),
            initial_graph,
            relation_model: "relations".into(),
            steps: vec!["turbo:zero-shot-relations".into()],
            relations: Some(OpenRelationSchema { labels, threshold: Some(0.0), within_sentence: true }),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    let (mut failures, mut complete) = (Vec::new(), None);
    while let Some(event) = stream.next().await {
        match event.unwrap().event {
            Some(Event::StepFailed(failure)) => failures.push(failure),
            Some(Event::Complete(done)) => complete = Some(done),
            _ => {}
        }
    }
    (failures, complete.expect("a complete relation graph"))
}

fn label(name: &str, domain: &str, range: &str) -> OpenRelationLabel {
    OpenRelationLabel {
        name: name.into(),
        threshold: None,
        symmetric: false,
        domain: vec![domain.into()],
        range: vec![range.into()],
    }
}

#[tokio::test]
async fn seeded_gliner2_relations_round_trip_through_the_real_server() {
    let (server, mut client, capabilities) = serve().await;
    let complete = analyze(
        &mut client,
        vec![label("founded", "PERSON", "ORG"), label("located in", "ORG", "LOC"), label("works for", "PERSON", "ORG")],
    )
    .await;
    let doc = import(&DocumentGraph::from_bytes(&complete.graph).unwrap(), codecs()).unwrap();
    let relations = doc.get::<Relations>().unwrap_or_else(|| panic!("relations layer: {complete:?}"));
    let entities = doc.get::<Entities>().unwrap();
    for (i, expected) in ["Jobs", "Apple", "Cupertino", "Cook", "Apple"].into_iter().enumerate() {
        let span = entities.spans.get(turbo_analysis::Ix::new(i as u32));
        assert_eq!(&doc.source()[span.start as usize..span.end as usize], expected);
    }
    let edges = doc.get::<turbo_analysis::Edges<Entities, Entities>>().unwrap();
    assert_eq!(edges.from.len(), 5);
    let rows: Vec<_> = (0..relations.spans.len())
        .map(|i| {
            let (subject, object, kind, score) = relations.mention(turbo_analysis::Ix::new(i as u32));
            (subject.get(), object.get(), kind.to_owned(), score)
        })
        .collect();
    assert_eq!(rows.len(), 5, "{rows:?}");
    for (subject, object, expected) in
        [(0, 1, "founded"), (0, 1, "works for"), (1, 2, "located in"), (3, 4, "founded"), (3, 4, "works for")]
    {
        assert!(rows.iter().any(|(s, o, kind, _)| (*s, *o, kind.as_str()) == (subject, object, expected)));
    }
    for (i, (subject, object, kind, score)) in rows.iter().enumerate() {
        assert!(*subject < 5 && *object < 5 && !kind.is_empty());
        assert!((0.0..=1.0).contains(score));
        assert_eq!((edges.from[i].get(), edges.to[i].get(), edges.score[i]), (*subject, *object, *score));
        let span = relations.spans.get(turbo_analysis::Ix::new(i as u32));
        let head = entities.spans.get(turbo_analysis::Ix::new(*subject as u32));
        let tail = entities.spans.get(turbo_analysis::Ix::new(*object as u32));
        assert_eq!(span, Span::new(head.start.min(tail.start), head.end.max(tail.end)));
        assert!(doc.source().get(span.start as usize..span.end as usize).is_some());
    }
    let provenance = doc.provenance(Key::<Relations>::DEFAULT.id()).unwrap();
    assert_eq!(provenance.model.as_ref().unwrap().sha256, capabilities.model.unwrap().sha256);
    doc.get::<Evidence<Relations>>().unwrap().verify(&doc).unwrap();

    let echoed = client
        .round_trip_document_graph(DocumentGraphRequest { graph: complete.graph.clone(), pii_output: None })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(echoed.graph, complete.graph);

    let negative = analyze(&mut client, vec![label("competes with", "ORG", "ORG")]).await;
    let negative_doc = import(&DocumentGraph::from_bytes(&negative.graph).unwrap(), codecs()).unwrap();
    assert_eq!(negative_doc.get::<Relations>().unwrap().len(), 0);
    assert!(negative_doc.get::<turbo_analysis::Edges<Entities, Entities>>().unwrap().from.is_empty());
    negative_doc.get::<Evidence<Relations>>().unwrap().verify(&negative_doc).unwrap();
    server.stop().await;
}

/// One sentence of a PERSON, an ORG and `fill` more words.
fn padded_graph(text: &str, fill: usize) -> Vec<u8> {
    let end = text.len() as u32;
    let mut tokens = vec![(0, 4), (5, 12), (13, 18)];
    tokens.extend((0..fill as u32).map(|i| (19 + 4 * i, 22 + 4 * i)));
    tokens.push((end - 1, end));
    graph(text, &[(0, end)], &tokens, &[(0, 4, "PERSON"), (13, 18, "ORG")])
}

#[tokio::test]
async fn a_prompt_is_refused_only_when_it_is_longer_than_the_limit_listed() {
    let (server, mut client, loaded) = serve().await;
    // `Capabilities` lists what `LoadBundle` answered: the encoder's 128
    // subwords in both fields (#2984).
    let listed = client.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner().bundles.remove(0);
    for bundle in [&loaded, &listed] {
        assert_eq!((bundle.context_limit, bundle.schema.as_ref().unwrap().max_prompt_subwords), (128, 128));
    }
    let limit = listed.context_limit as usize;
    let relation = "founded";
    let labels = || vec![label(relation, "PERSON", "ORG")];
    let tokenizer = SentencePiece::parse(&std::fs::read(package().join("spm.model")).unwrap()).unwrap();
    let specials = fixture::SPECIALS;
    let prompt_len = |text: &str| prompt::build(&tokenizer, &specials, text, &[relation]).ids.len();
    let text = |fill| format!("Jobs founded Apple{}.", " and".repeat(fill));
    // Each padding word contributes one subword in this fixture.
    let overhead = prompt_len(&text(0));
    let graph_at = |length: usize| {
        let fill = length.checked_sub(overhead).expect("prompt length covers schema and unpadded text");
        let text = text(fill);
        assert_eq!(prompt_len(&text), length);
        padded_graph(&text, fill)
    };

    let (failures, complete) = run(&mut client, graph_at(limit), labels()).await;
    assert!(failures.is_empty(), "{failures:?}");
    let doc = import(&DocumentGraph::from_bytes(&complete.graph).unwrap(), codecs()).unwrap();
    // The encoder ran on it: the one pair the label admits is scored.
    let relations = doc.get::<Relations>().unwrap_or_else(|| panic!("relations layer: {complete:?}"));
    assert_eq!(relations.spans.len(), 1, "{complete:?}");
    let (subject, object, kind, score) = relations.mention(turbo_analysis::Ix::new(0));
    assert_eq!((subject.get(), object.get(), kind), (0, 1, relation));
    assert!((0.0..=1.0).contains(&score), "{score}");
    for got in [limit + 1, limit + 2] {
        let (failures, _) = run(&mut client, graph_at(got), labels()).await;
        let [failure] = &failures[..] else { panic!("one failed step: {failures:?}") };
        let wire = failure.failure.as_ref().unwrap();
        assert_eq!(wire.turbo_code, turbo_kserve::api::TURBO_E_CAPACITY, "{wire:?}");
        let said = format!("over its encoder max_sequence {limit}, got {got}");
        assert!(wire.message.ends_with(&said), "{}", wire.message);
    }
    server.stop().await;
}

#[tokio::test]
#[ignore = "requires GLINER2_PACKAGE"]
async fn real_gliner2_package_serves_and_extracts_on_device() {
    let pkg = turbo_pins::require(std::env::var("GLINER2_PACKAGE").expect("GLINER2_PACKAGE"));
    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), Vec::new(), MAX, Serve { admin: true, ..Serve::default() })
            .await
            .unwrap();
    let mut client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr()))
        .await
        .unwrap()
        .max_decoding_message_size(MAX)
        .max_encoding_message_size(MAX);
    let loaded = client
        .load_bundle(LoadBundleRequest {
            name: "relations".into(),
            bundle: pkg.to_string_lossy().into_owned(),
            device: 0,
            sessions: 1,
            precision: 0,
            max_batch: 1,
            max_seq: 128,
            select_device: true,
            device_name: None,
            user: String::new(),
            vocabulary: None,
            accept_licences: Vec::new(),
        })
        .await
        .unwrap()
        .into_inner();
    let capabilities = loaded.capabilities.unwrap();
    assert_eq!(capabilities.task, "TASK_RELATION");
    assert_eq!(capabilities.source, Some(common::package_source(&pkg)));
    let listed = client.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    assert_eq!(common::the_one_bundle(&listed).source, capabilities.source);
    let complete = analyze(&mut client, vec![label("founded", "PERSON", "ORG")]).await;
    let doc = import(&DocumentGraph::from_bytes(&complete.graph).unwrap(), codecs()).unwrap();
    assert!(!doc.get::<Relations>().unwrap().spans.is_empty());
    server.stop().await;
}
