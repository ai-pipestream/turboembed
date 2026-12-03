//! Replays every `grpcurl` call in `docs/grpc-quickstart.md` against a live
//! `turbo-kserve` server and verifies the documented Python block matches
//! `clients/python/quickstart_smoke.py`.

mod common;

use std::path::Path;

use serde_json::Value;
use tokio_stream::StreamExt as _;
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::analyze_stream_request::Kind;
use turbo_kserve::proto::result::analyze_stream_response::Outcome;
use turbo_kserve::proto::result::pii_value::Form;
use turbo_kserve::proto::result::typed_annotation::Value as AnnValue;
use turbo_kserve::proto::result::{
    AnalyzeDocument, AnalyzeOptions, AnalyzeOrder, AnalyzePipelineRequest, AnalyzeStreamHeader, AnalyzeStreamRequest,
    DocumentGraphResponse, OffsetMode, TypedResultOptions,
};
use turbo_kserve::{Serve, Server};

use common::{Analysis, cpu, tiny};

struct CodeBlock {
    lang: String,
    body: String,
}

fn fenced_blocks(md: &str) -> Vec<CodeBlock> {
    let mut blocks = Vec::new();
    let mut in_lang: Option<String> = None;
    let mut buf = String::new();
    for line in md.lines() {
        if let Some(rest) = line.strip_prefix("```") {
            if let Some(lang) = in_lang.take() {
                blocks.push(CodeBlock { lang, body: std::mem::take(&mut buf) });
            } else {
                in_lang = Some(rest.trim().to_owned());
            }
        } else if in_lang.is_some() {
            buf.push_str(line);
            buf.push('\n');
        }
    }
    blocks
}

fn decode_base64(input: &str) -> Vec<u8> {
    let bytes: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    assert_eq!(bytes.len() % 4, 0, "base64 length must be a multiple of 4");
    let val = |b: u8| -> u8 {
        match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => panic!("invalid base64 byte {b:?}"),
        }
    };
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for chunk in bytes.as_chunks::<4>().0 {
        let pad = chunk.iter().rev().take_while(|&&b| b == b'=').count();
        let n = (u32::from(val(chunk[0])) << 18)
            | (u32::from(val(chunk[1])) << 12)
            | (if chunk[2] == b'=' { 0 } else { u32::from(val(chunk[2])) << 6 })
            | (if chunk[3] == b'=' { 0 } else { u32::from(val(chunk[3])) });
        out.push((n >> 16) as u8);
        if pad < 2 {
            out.push((n >> 8) as u8);
        }
        if pad == 0 {
            out.push(n as u8);
        }
    }
    out
}

fn extract_grpcurl_call(sh_block: &str) -> Option<(&str, Vec<Value>)> {
    if !sh_block.contains("grpcurl ") {
        return None;
    }
    if let Some((_, after_eof)) = sh_block.split_once("<<'EOF'\n") {
        let (json_lines, _) = after_eof.split_once("\nEOF").expect("closing EOF");
        let msgs: Vec<Value> =
            json_lines.lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).unwrap()).collect();
        return Some(("AnalyzeStream", msgs));
    }
    let (_, after_d) = sh_block.split_once("-d '").expect("-d '...' payload");
    let (json_str, tail) = after_d.split_once('\'').expect("closing quote after -d JSON");
    let method = tail.split('/').next_back().expect("service/method").trim();
    Some((method, vec![serde_json::from_str(json_str).expect("valid grpcurl JSON")]))
}

fn parse_offsets(v: Option<&Value>) -> i32 {
    match v.and_then(Value::as_str) {
        Some("OFFSET_MODE_CODE_POINT") => OffsetMode::CodePoint as i32,
        Some("OFFSET_MODE_UTF16") => OffsetMode::Utf16 as i32,
        _ => OffsetMode::Utf8 as i32,
    }
}

fn to_pipeline_request(v: &Value) -> AnalyzePipelineRequest {
    let steps = v
        .get("steps")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().map(|s| s.as_str().unwrap().to_owned()).collect())
        .unwrap_or_default();
    let typed_result =
        v.get("typed_result").map(|tr| TypedResultOptions { view: 0, offsets: parse_offsets(tr.get("offsets")) });
    AnalyzePipelineRequest {
        doc_id: v["doc_id"].as_str().unwrap().to_owned(),
        text: v["text"].as_str().unwrap().to_owned(),
        offsets: parse_offsets(v.get("offsets")),
        profile: v.get("profile").and_then(Value::as_str).unwrap_or("").to_owned(),
        steps,
        model: v.get("model").and_then(Value::as_str).unwrap_or("").to_owned(),
        typed_result,
        ..Default::default()
    }
}

fn to_stream_request(v: &Value) -> AnalyzeStreamRequest {
    if let Some(h) = v.get("header") {
        let order = match h["order"].as_str().unwrap() {
            "ANALYZE_ORDER_INPUT" => AnalyzeOrder::Input as i32,
            other => panic!("unexpected order: {other}"),
        };
        return AnalyzeStreamRequest { kind: Some(Kind::Header(AnalyzeStreamHeader { order, ..Default::default() })) };
    }
    let d = &v["document"];
    let options = d.get("options").map(|o| AnalyzeOptions {
        truncate: o.get("truncate").and_then(Value::as_u64).unwrap_or(0) as u32,
        max_tokens: o.get("max_tokens").and_then(Value::as_u64).unwrap_or(0) as u32,
        ..Default::default()
    });
    AnalyzeStreamRequest {
        kind: Some(Kind::Document(AnalyzeDocument {
            id: d["id"].as_str().unwrap().to_owned(),
            model: d["model"].as_str().unwrap().to_owned(),
            text: decode_base64(d["text"].as_str().unwrap()),
            options,
            ..Default::default()
        })),
    }
}

async fn run_progressive(client: &mut Analysis, req: AnalyzePipelineRequest) -> DocumentGraphResponse {
    let mut stream = client.analyze_document_progressive(req).await.unwrap().into_inner();
    let (mut saw_started, mut saw_ready, mut saw_receipt) = (false, false, false);
    let mut complete = None;
    while let Some(item) = stream.next().await {
        match item.unwrap().event.unwrap() {
            Event::Started(_) => saw_started = true,
            Event::LayersReady(_) => saw_ready = true,
            Event::StepFailed(f) => panic!("step {} failed: {:?}", f.step_id, f.failure),
            Event::Complete(c) => complete = Some(c),
            Event::Receipt(_) => saw_receipt = true,
        }
    }
    assert!(saw_started && saw_ready && saw_receipt, "missing progressive lifecycle event");
    complete.expect("complete event")
}

async fn verify_default_typed(client: &mut Analysis, req: AnalyzePipelineRequest) {
    let done = run_progressive(client, req).await;
    let typed = done.typed.expect("complete.typed populated");
    let (mut sentences, mut tokens, mut entities, mut chunks, mut chunk_vecs) = (0, 0, 0, 0, 0);
    for layer in &typed.layers {
        let is_chunk_vec = layer.anchor_layer.as_deref() == Some("turbo:chunks")
            && layer.id.split('<').next() == Some("turbo:embeddings");
        for ann in &layer.annotations {
            match &ann.value {
                Some(AnnValue::Sentence(_)) => sentences += 1,
                Some(AnnValue::Token(_)) => tokens += 1,
                Some(AnnValue::Entity(_)) => entities += 1,
                Some(AnnValue::Chunk(_)) => chunks += 1,
                Some(AnnValue::Vector(v)) if is_chunk_vec && !v.empty && v.dim > 0 => chunk_vecs += 1,
                _ => {}
            }
        }
    }
    assert!(
        sentences >= 2 && tokens > 5 && entities >= 1 && chunks >= 1 && chunk_vecs >= chunks,
        "sentences={sentences} tokens={tokens} entities={entities} chunks={chunks} chunk_vecs={chunk_vecs} layers={:?}",
        typed.layers.iter().map(|l| (&l.id, &l.anchor_layer, l.annotations.len())).collect::<Vec<_>>()
    );
}

async fn verify_pii(client: &mut Analysis, req: AnalyzePipelineRequest) {
    let done = run_progressive(client, req).await;
    let typed = done.typed.expect("complete.typed populated");
    assert!(typed.raw_text.is_empty(), "raw_text must be withheld by default");
    assert!(typed.withheld_text_len.unwrap_or(0) > 0);
    let findings: Vec<_> = typed
        .layers
        .iter()
        .filter(|l| l.id == "turbo:pii")
        .flat_map(|l| l.annotations.iter())
        .filter_map(|a| match &a.value {
            Some(AnnValue::Pii(p)) => Some((a, p)),
            _ => None,
        })
        .collect();
    assert!(!findings.is_empty(), "expected at least one PII finding");
    for (ann, pii) in findings {
        assert!(!ann.spans.is_empty());
        assert!(pii.kind_ref.is_some());
        assert!(matches!(pii.value.as_ref().and_then(|v| v.form.as_ref()), Some(Form::Withheld(_))));
    }
}

async fn verify_stream(client: &mut Analysis, msgs: &[Value]) {
    let reqs: Vec<_> = msgs.iter().map(to_stream_request).collect();
    let mut stream = client.analyze_stream(tokio_stream::iter(reqs)).await.unwrap().into_inner();
    let mut by_id = std::collections::BTreeMap::new();
    while let Some(resp) = stream.next().await {
        let r = resp.unwrap();
        by_id.insert(r.id.clone(), r);
    }
    assert_eq!(by_id.len(), 3);
    match by_id["s1"].outcome.as_ref().unwrap() {
        Outcome::Vectors(v) => assert!(!v.tokens.as_ref().unwrap().truncated),
        other => panic!("s1 unexpected: {other:?}"),
    }
    match by_id["s2"].outcome.as_ref().unwrap() {
        Outcome::Vectors(v) => {
            let tok = v.tokens.as_ref().unwrap();
            assert!(tok.truncated && tok.kept > 0 && tok.kept <= 8, "{tok:?}");
        }
        other => panic!("s2 unexpected: {other:?}"),
    }
    assert!(matches!(by_id["s3"].outcome.as_ref(), Some(Outcome::Failure(_))));
}

async fn serve_potion_alias() -> (Server, Analysis) {
    let cfg = ModelConfig {
        bundle: tiny().to_str().unwrap().to_owned(),
        name: Some("potion-base-8M".into()),
        device: Device::Index(cpu()),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions: 2,
    };
    let s = Server::start("127.0.0.1:0".parse().unwrap(), vec![cfg], MAX, Serve::default()).await.unwrap();
    s.load().await.unwrap();
    let c = AnalysisServiceClient::connect(format!("http://{}", s.local_addr()))
        .await
        .unwrap()
        .max_decoding_message_size(MAX);
    (s, c)
}

#[tokio::test]
async fn quickstart_grpcurl_and_python_examples_run_against_live_server() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let doc = std::fs::read_to_string(root.join("docs/grpc-quickstart.md")).expect("docs/grpc-quickstart.md");
    let py_file =
        std::fs::read_to_string(root.join("clients/python/quickstart_smoke.py")).expect("quickstart_smoke.py");
    let blocks = fenced_blocks(&doc);
    let py_blocks: Vec<_> = blocks.iter().filter(|b| b.lang == "python").collect();
    assert_eq!(py_blocks.len(), 1, "expected exactly one Python block in docs/grpc-quickstart.md");
    assert_eq!(py_blocks[0].body, py_file, "docs Python snippet diverged from clients/python/quickstart_smoke.py");

    let calls: Vec<_> =
        blocks.iter().filter(|b| b.lang == "sh").filter_map(|b| extract_grpcurl_call(&b.body)).collect();
    assert_eq!(calls.len(), 4, "expected 4 grpcurl calls in docs/grpc-quickstart.md");

    let (srv, mut client) = serve_potion_alias().await;
    for (method, payloads) in calls {
        match method {
            "AnalyzeDocumentProgressive" => {
                let req = to_pipeline_request(&payloads[0]);
                if req.profile == "minimal-v1" {
                    let done = run_progressive(&mut client, req).await;
                    assert!(done.typed.is_none());
                } else if req.profile == "default-v1" {
                    verify_default_typed(&mut client, req).await;
                } else {
                    assert_eq!(req.steps, ["turbo-pii:pii"]);
                    verify_pii(&mut client, req).await;
                }
            }
            "AnalyzeStream" => verify_stream(&mut client, &payloads).await,
            other => panic!("unexpected grpcurl method: {other}"),
        }
    }
    srv.stop().await;
}
