//! Writes the served `turbo-namefind:rule-entities` spans for the #1731 gate.
//!
//! The gate in `turbo-query` (`examples/rule_entities_gate.rs`) scores its
//! own library pipeline as the `rules` row. The server serves a different
//! one: UAX #29 words, the cased extractors, `TimeEntityFilter::DatesAndTimes`
//! and the server's own date and clock resolution
//! (`progressive/steps/rule_entities/times.rs`), which keeps grammar dates
//! with no numeric twin (`tomorrow`) and splits date-and-clock mentions.
//! This example measures that served answer: a real server is started on a
//! loopback port with no model, every exported document goes through
//! `AnalyzeDocumentProgressive` with the three steps of [`STEPS`], and the
//! default `Entities` layer is written back in the gate's peer format, so
//! `rule_entities_gate score --peer served=FILE` scores it beside the rules
//! and the peers on the same documents.
//!
//! ```sh
//! cargo run --release -p turbo-query --example rule_entities_gate -- export --set masc --masc MASC-3.0.0 --out masc.jsonl
//! cargo run --release -p turbo-kserve --example rule_entities_served -- --docs masc.jsonl --out masc.served.jsonl
//! ```
//!
//! Input: one JSON object per line, `{"id", "text"}`. Output: one per line,
//! `{"id", "entities": [{"start", "end", "label"}]}`, UTF-8 byte offsets into
//! the input text, in the input's order.

use std::path::PathBuf;

use serde_json::{Value, json};
use tokio_stream::StreamExt as _;
use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis::{Annotator, Document, Ix, Layer, ViewId};
use turbo_analysis_layers::Entities;
use turbo_kserve::config::DEFAULT_MAX_MESSAGE_BYTES as MAX;
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::*;
use turbo_kserve::results::document::codecs;
use turbo_kserve::{Serve, Server};
use turbo_namefind::RuleEntitiesAnnotator;

type Fail = Box<dyn std::error::Error>;
type Client = AnalysisServiceClient<tonic::transport::Channel>;

/// The request a client sends for rule entities alone, as in
/// `server/tests/progressive_rule_entities.rs`: rule sentences, UAX #29
/// words, then the rule step, which adds the money, quantity, temporal and
/// time extractors it needs.
const STEPS: [&str; 3] = ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", RuleEntitiesAnnotator::ID];

async fn analyze(client: &mut Client, id: &str, text: &str) -> Result<Document, Fail> {
    let req = AnalyzePipelineRequest {
        doc_id: id.to_owned(),
        text: text.to_owned(),
        steps: STEPS.iter().map(|&s| s.to_owned()).collect(),
        ..Default::default()
    };
    let mut stream = client.analyze_document_progressive(req).await?.into_inner();
    let (mut complete, mut failed) = (None, None);
    while let Some(ev) = stream.next().await {
        match ev?.event {
            Some(Event::Complete(c)) => complete = Some(c),
            Some(Event::StepFailed(f)) => failed = failed.or(f.failure),
            _ => {}
        }
    }
    if let Some(f) = failed {
        return Err(format!("{id}: code {}: {}", f.turbo_code, f.message).into());
    }
    let c = complete.ok_or_else(|| format!("{id}: no Complete event"))?;
    if let Some(bad) = c.layers.iter().find(|l| l.status != LayerWireStatus::Ok as i32) {
        return Err(format!("{id}: layer {} failed: {:?}", bad.layer, bad.error).into());
    }
    Ok(import(&DocumentGraph::from_bytes(&c.graph)?, codecs())?)
}

/// The default `Entities` layer as peer spans: UTF-8 byte offsets into
/// `text`, each checked to slice it on character boundaries.
fn spans(id: &str, text: &str, doc: &Document) -> Result<Vec<Value>, Fail> {
    let Some(e) = doc.get::<Entities>() else { return Ok(Vec::new()) };
    if e.spans.view() != ViewId::SOURCE {
        return Err(format!("{id}: entities are not on the source view").into());
    }
    (0..e.len())
        .map(|i| {
            let s = e.spans.get(Ix::new(i as u32));
            if text.get(s.start as usize..s.end as usize).is_none() || s.start >= s.end {
                return Err(format!("{id}: span {}..{} does not slice the text", s.start, s.end).into());
            }
            Ok(json!({ "start": s.start, "end": s.end, "label": e.kinds.label(e.kind[i]) }))
        })
        .collect()
}

#[tokio::main]
async fn main() -> Result<(), Fail> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let docs = PathBuf::from(flag("--docs").ok_or("--docs FILE (rule_entities_gate export)")?);
    let out = PathBuf::from(flag("--out").ok_or("--out FILE")?);

    // No model: the rule steps need none. A server without a model starts
    // only with the admin calls on, as in the server's own tests.
    let server =
        Server::start("127.0.0.1:0".parse()?, Vec::new(), MAX, Serve { admin: true, ..Serve::default() }).await?;
    server.load().await?;
    let mut client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr()))
        .await?
        .max_decoding_message_size(MAX)
        .max_encoding_message_size(MAX);

    let mut lines = Vec::new();
    for line in std::fs::read_to_string(&docs)?.lines().filter(|l| !l.trim().is_empty()) {
        let v: Value = serde_json::from_str(line)?;
        let id = v["id"].as_str().ok_or("a line without id")?;
        let text = v["text"].as_str().ok_or_else(|| format!("{id}: no text"))?;
        let doc = analyze(&mut client, id, text).await?;
        if doc.text(ViewId::SOURCE) != text {
            return Err(format!("{id}: the served document text differs from the input").into());
        }
        lines.push(json!({ "id": id, "entities": spans(id, text, &doc)? }).to_string());
    }
    std::fs::write(&out, lines.join("\n") + "\n")?;
    println!("{} documents written to {}", lines.len(), out.display());
    Ok(())
}
