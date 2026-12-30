use std::path::Path;
use std::sync::Arc;

use serde_json::Value;
use tokio_stream::StreamExt as _;
use turbo_analysis::export::{DocumentGraph, export, import};
use turbo_analysis::{Document, IxRange, Key, Provenance, Span, Spans, TagSet, ViewId};
use turbo_analysis_layers::{Entities, Sentences, Tokens};
use turbo_kserve::api::{Runtime, field};
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::*;
use turbo_kserve::results::document::codecs;
use turbo_relation::Relations;

pub fn spans<L>(ranges: &[(u32, u32)]) -> Spans<L> {
    let mut out = Spans::new(ViewId::SOURCE);
    for &(start, end) in ranges {
        out.push(Span::new(start, end));
    }
    out
}

pub fn graph(
    text: &str,
    sentences: &[(u32, u32)],
    tokens: &[(u32, u32)],
    mentions: &[(u32, u32, u32, u32, &str)],
) -> Vec<u8> {
    let mut doc = Document::new(text);
    let sentences = Sentences { spans: spans(sentences) };
    let kinds = TagSet::new("entity-kinds", &["PERSON", "ORG", "LOC", "ENT"]);
    let ranges: Vec<(u32, u32)> = mentions.iter().map(|m| (m.0, m.1)).collect();
    let entities = Entities {
        spans: spans(&ranges),
        tokens: mentions.iter().map(|m| IxRange::new(m.2, m.3)).collect(),
        kind: mentions.iter().map(|m| kinds.tag(m.4).unwrap()).collect(),
        kinds: Arc::clone(&kinds),
        score: vec![1.0; mentions.len()],
    };
    let tokens = Tokens { spans: spans(tokens), sentence: None };
    doc.add(&Key::<Sentences>::DEFAULT, sentences, Provenance::by("test:sentences")).unwrap();
    doc.add(&Key::<Tokens>::DEFAULT, tokens, Provenance::by("test:tokens")).unwrap();
    doc.add(&Key::<Entities>::DEFAULT, entities, Provenance::by("test:entities")).unwrap();
    export(&doc, codecs()).unwrap().to_bytes().unwrap()
}

pub fn device_available(backend: &str) -> Option<(u32, u32, String)> {
    let rt = Runtime::create().ok()?;
    (0..rt.device_count().ok()?).find_map(|i| {
        let d = rt.device_info(i).ok()?;
        (field(&d.backend) == backend).then(|| (i, d.ordinal, field(&d.name)))
    })
}

pub fn label(name: &str, domain: &str, range: &str) -> OpenRelationLabel {
    let opt = |s: &str| if s.is_empty() { Vec::new() } else { vec![s.to_owned()] };
    OpenRelationLabel { name: name.into(), domain: opt(domain), range: opt(range), ..Default::default() }
}

pub async fn run_relations(
    client: &mut AnalysisServiceClient<tonic::transport::Channel>,
    relation_model: &str,
    initial_graph: Vec<u8>,
    labels: Vec<OpenRelationLabel>,
    threshold: f32,
    within_sentence: bool,
) -> (Vec<AnalysisStepFailure>, DocumentGraphResponse) {
    let mut stream = client
        .analyze_document_progressive(AnalyzePipelineRequest {
            doc_id: "seeded-glirel".into(),
            initial_graph,
            relation_model: relation_model.into(),
            steps: vec!["turbo:zero-shot-relations".into()],
            relations: Some(OpenRelationSchema { labels, threshold: Some(threshold), within_sentence }),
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

pub fn extract_rows(graph_bytes: &[u8]) -> (Document, Vec<(usize, usize, String, f32)>) {
    let doc = import(&DocumentGraph::from_bytes(graph_bytes).unwrap(), codecs()).unwrap();
    let relations = doc.get::<Relations>().expect("relations layer");
    let mut rows: Vec<_> = (0..relations.spans.len())
        .map(|i| {
            let (s, o, kind, score) = relations.mention(turbo_analysis::Ix::new(i as u32));
            (s.get(), o.get(), kind.to_owned(), score as f32)
        })
        .collect();
    rows.sort_by(|a, b| (a.0, a.1, &a.2).cmp(&(b.0, b.1, &b.2)));
    (doc, rows)
}

/// The GLiNER2 reference texts (analysis/relation), each with its labels and
/// a graph whose entities are its words.
#[allow(dead_code)]
pub fn gliner2_cases() -> Vec<(String, Vec<String>, Vec<u8>)> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../analysis/relation/tests/fixtures/gliner2/real.json");
    let reference: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    reference["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| {
            let text = case["text"].as_str().unwrap().to_owned();
            let labels: Vec<String> =
                case["labels"].as_array().unwrap().iter().map(|l| l.as_str().unwrap().to_owned()).collect();
            let mut toks = Vec::new();
            let mut i = 0;
            let bytes = text.as_bytes();
            while i < bytes.len() {
                while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                let start = i;
                while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                if i > start {
                    toks.push((start as u32, i as u32));
                }
            }
            let mentions: Vec<(u32, u32, u32, u32, &str)> =
                toks.iter().enumerate().map(|(idx, &(s, e))| (s, e, idx as u32, (idx + 1) as u32, "ENT")).collect();
            let seeded = graph(&text, &[(0, text.len() as u32)], &toks, &mentions);
            (text, labels, seeded)
        })
        .collect()
}
