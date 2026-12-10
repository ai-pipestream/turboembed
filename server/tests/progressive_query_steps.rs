//! The query steps of `AnalyzeDocumentProgressive` (#3523):
//! `turbo:rerank` scores the level 0 chunks as `RerankAndHighlight`
//! scores them, `turbo:extractive-qa` answers as a `ModelInfer` with no
//! parameters answers, on the recorded rerank and QA fixture texts, and a
//! request that asks for them wrongly is refused with `query` named.

mod common;

use std::collections::HashMap;

use common::*;
use tokio_stream::StreamExt as _;
use tonic::Code;
use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis_embed::{Answers, Question, Reranked};
use turbo_analysis_layers::Chunks;
use turbo_kserve::api::{TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_INVALID_ARGUMENT};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::proto::infer_parameter::ParameterChoice;
use turbo_kserve::proto::model_infer_request::InferInputTensor;
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::*;
use turbo_kserve::proto::{InferTensorContents, ModelInferRequest};
use turbo_kserve::results::document::codecs;
use turbo_kserve::{Serve, Server};

/// The steps that make the chunks the rerank step orders.
const CHUNK_STEPS: &[&str] = &[
    "turbo-structure:blocks",
    "turbo-sentdetect:rules",
    "turbo-tokenize:uax29-untyped",
    "turbo:structure-boundaries",
    "turbo:subwords",
    "turbo:chunker",
];

/// The recorded rerank fixture's passages, one paragraph each, and more
/// text so the document cuts into several chunks.
const PASSAGES: &[&str] = &[
    "Paris is in France.",
    "Berlin is in Germany.",
    "Café 東京 🙂 serves coffee near the station every morning before the trains leave for the coast.",
    "The printer in room 4 jams on every second page, so the office sends its reports to the library instead.",
    "France borders Spain, Italy, Switzerland, Germany, Luxembourg and Belgium, and Paris is its capital city.",
];

/// The recorded QA fixture's questions and contexts that have text.
const QA_CASES: &[(&str, &str)] = &[
    ("Where is the café?", "The café is in Montréal."),
    (
        "What is here?",
        "alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha alpha Café 東京 here.",
    ),
    (
        "question question question question question question question question question question question question question question question question question question question question ",
        "emoji 🙂 café",
    ),
    (
        "What does the tiny encoder test?",
        "The tiny encoder tests deterministic extractive question answering spans across windows.",
    ),
];

fn model(bundle: &std::path::Path, name: Option<&str>, device: u32) -> ModelConfig {
    ModelConfig {
        bundle: bundle.to_str().unwrap().into(),
        name: name.map(Into::into),
        device: Device::Index(device),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    }
}

/// A loaded server on `device` serving the tiny embedder, a reranker
/// named `rerank` and a QA model named `qa`, and the bundles it serves.
async fn serve(device: u32) -> (Server, Analysis, Kserve, [BundleDir; 2]) {
    let (rerank, qa) = (make_rerank_bundle("PAIR_BERT"), make_qa_bundle());
    let models =
        vec![model(&tiny(), None, device), model(&rerank.0, Some("rerank"), device), model(&qa.0, Some("qa"), device)];
    let s = Server::start("127.0.0.1:0".parse().unwrap(), models, MAX, Serve::default()).await.unwrap();
    s.load().await.unwrap();
    let a = AnalysisServiceClient::connect(format!("http://{}", s.local_addr()))
        .await
        .unwrap()
        .max_decoding_message_size(MAX);
    let k = kserve(&s).await;
    (s, a, k, [rerank, qa])
}

fn request(text: &str, steps: &[&str], query: Option<PipelineQuery>) -> AnalyzePipelineRequest {
    AnalyzePipelineRequest {
        doc_id: "doc-1".into(),
        text: text.into(),
        steps: steps.iter().map(|s| s.to_string()).collect(),
        // The tiny embedder makes the chunks' subwords; a pipeline with no
        // subwords uses no model of the request's own.
        model: if steps.contains(&"turbo:subwords") { NAME.into() } else { String::new() },
        query,
        ..Default::default()
    }
}

fn query(text: &str, rerank_model: &str, qa_model: &str) -> Option<PipelineQuery> {
    Some(PipelineQuery { text: text.into(), rerank_model: rerank_model.into(), qa_model: qa_model.into() })
}

/// The step ids the run started with and its final document.
async fn run(c: &mut Analysis, req: AnalyzePipelineRequest) -> (Vec<String>, turbo_analysis::Document) {
    let mut stream = c.analyze_document_progressive(req).await.unwrap().into_inner();
    let (mut started, mut complete) = (None, None);
    while let Some(ev) = stream.next().await {
        match ev.unwrap().event {
            Some(Event::Started(s)) => started = Some(s.step_ids),
            Some(Event::Complete(g)) => complete = Some(g),
            Some(Event::StepFailed(f)) => panic!("step failed: {f:?}"),
            _ => {}
        }
    }
    let graph = DocumentGraph::from_bytes(&complete.unwrap().graph).unwrap();
    (started.unwrap(), import(&graph, codecs()).unwrap())
}

/// The standalone `RerankAndHighlight` raw scores of `passages`, by input
/// index.
async fn standalone_scores(c: &mut Analysis, query: &str, passages: &[String]) -> Vec<f32> {
    let candidates = passages
        .iter()
        .enumerate()
        .map(|(i, text)| RerankCandidateInputProto { doc_id: i.to_string(), text: text.clone(), ..Default::default() })
        .collect();
    let resp = c
        .rerank_and_highlight(RerankAndHighlightRequest {
            query: query.into(),
            rerank_model: "rerank".into(),
            candidates,
            highlight_mode: RerankHighlightMode::None as i32,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    let mut scores = vec![f32::NAN; passages.len()];
    for r in resp.results {
        scores[r.input_index as usize] = r.raw_logit;
    }
    scores
}

/// What a `ModelInfer` with no parameters answers: the spans, scores,
/// probabilities and the null score and probability.
type Infer = (Vec<(u32, u32)>, Vec<f64>, Vec<f64>, f64, f64);

async fn standalone_answer(k: &mut Kserve, question: &str, context: &str) -> Infer {
    let input = |name: &str, text: &str| InferInputTensor {
        name: name.into(),
        datatype: "BYTES".into(),
        shape: vec![1],
        parameters: HashMap::new(),
        contents: Some(InferTensorContents { bytes_contents: vec![text.as_bytes().to_vec()], ..Default::default() }),
    };
    let resp = k
        .model_infer(ModelInferRequest {
            model_name: "qa".into(),
            inputs: vec![input("question", question), input("context", context)],
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    let raw = &resp.raw_output_contents;
    let spans: Vec<i32> = raw[0].as_chunks::<4>().0.iter().map(|&b| i32::from_le_bytes(b)).collect();
    let f64s = |b: &[u8]| b.as_chunks::<8>().0.iter().map(|&c| f64::from_le_bytes(c)).collect::<Vec<_>>();
    let double = |name: &str| match resp.parameters[name].parameter_choice {
        Some(ParameterChoice::DoubleParam(v)) => v,
        ref other => panic!("{name}: {other:?}"),
    };
    let spans = spans.as_chunks::<2>().0.iter().map(|&[s, e]| (s as u32, e as u32)).collect();
    (spans, f64s(&raw[1]), f64s(&raw[2]), double("null_score"), double("null_probability"))
}

fn answers_of(doc: &turbo_analysis::Document) -> Infer {
    let a = doc.get::<Answers>().unwrap();
    assert_eq!(a.spans.view(), turbo_analysis::ViewId::SOURCE, "answers are over the source view");
    let spans = a.spans.iter().map(|(_, s)| (s.start, s.end)).collect();
    (spans, a.scores.clone(), a.probabilities.clone(), a.null_score, a.null_probability)
}

async fn parity(device: u32) {
    let (s, mut a, mut k, _bundles) = serve(device).await;
    let text = PASSAGES.join("\n\n");
    let question = "What is France?";
    let mut steps = CHUNK_STEPS.to_vec();
    steps.extend(["turbo:rerank", "turbo:extractive-qa"]);
    let (started, doc) = run(&mut a, request(&text, &steps, query(question, "rerank", "qa"))).await;
    assert_eq!(started[0], "turbo:question", "the question step runs first: {started:?}");
    assert_eq!(doc.get::<Question>().unwrap().0, question);

    // The level 0 chunks, in text order, and their scores standalone.
    let chunks = doc.get::<Chunks>().unwrap();
    let view = doc.text(chunks.spans.view());
    let level0: Vec<u32> = (0..chunks.level.len() as u32).filter(|&i| chunks.level[i as usize] == 0).collect();
    assert!(level0.len() >= 2, "the text cuts into several chunks: {level0:?}");
    let passages: Vec<String> = level0
        .iter()
        .map(|&i| {
            let sp = chunks.spans.get(turbo_analysis::Ix::new(i));
            view[sp.start as usize..sp.end as usize].to_owned()
        })
        .collect();
    let want = standalone_scores(&mut a, question, &passages).await;
    let reranked = doc.get::<Reranked<Chunks>>().unwrap();
    assert_eq!(reranked.items.len(), level0.len(), "every level 0 chunk is scored once");
    for (item, score) in reranked.items.iter().zip(&reranked.scores) {
        let at = level0.iter().position(|&i| i == item.get() as u32).expect("a level 0 chunk");
        assert_eq!(score.to_bits(), want[at].to_bits(), "chunk {at}: step {score} != standalone {}", want[at]);
    }
    assert!(reranked.scores.windows(2).all(|w| w[0] >= w[1]), "highest first: {:?}", reranked.scores);
    let rerank_ref = doc.provenance(turbo_analysis::Key::<Reranked<Chunks>>::DEFAULT.id()).unwrap();
    assert_eq!(rerank_ref.annotator, "turbo:rerank");
    assert_eq!(answers_of(&doc), standalone_answer(&mut k, question, &text).await, "the whole document");

    // The recorded QA cases, each its own document.
    let mut answered = 0;
    for (question, context) in QA_CASES {
        let (_, doc) = run(&mut a, request(context, &["turbo:extractive-qa"], query(question, "", ""))).await;
        let want = standalone_answer(&mut k, question, context).await;
        answered += usize::from(!want.0.is_empty());
        assert_eq!(answers_of(&doc), want, "{question:?} over {context:?}");
    }
    assert!(answered > 0, "a case the default decoding answers, so the spans are compared too");

    // Every query step is counted under its own id.
    let metrics = s.metrics();
    for step in ["turbo:question", "turbo:rerank", "turbo:extractive-qa"] {
        let line = format!("turbo_kserve_steps_total{{step=\"{step}\",outcome=\"ok\",turbo_code=\"TURBO_OK\"}}");
        assert!(metrics.contains(&line), "{line} missing");
    }
    s.stop().await;
}

#[tokio::test]
async fn cpu_query_steps_score_and_answer_as_the_standalone_calls() {
    parity(cpu()).await;
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn cuda_query_steps_score_and_answer_as_the_standalone_calls() {
    use turbo_kserve::api::{Runtime, field};
    let rt = Runtime::create().unwrap();
    let device = (0..16).find(|&i| rt.device_info(i).is_ok_and(|d| field(&d.backend) == "cuda"));
    let Some(device) = device else {
        assert!(
            turbo_pins::device_skip_allowed("cuda"),
            "the cuda backend lists no device; TURBO_TEST_REQUIRE_CUDA=0 lets the test skip"
        );
        eprintln!("CUDA unavailable; skipped");
        return;
    };
    parity(device).await;
}

#[tokio::test]
async fn a_wrong_query_is_refused_with_the_field_named() {
    let (s, mut a, _k, _bundles) = serve(cpu()).await;
    let text = PASSAGES.join("\n\n");
    let mut rerank = CHUNK_STEPS.to_vec();
    rerank.push("turbo:rerank");
    let cases = [
        (
            request(&text, CHUNK_STEPS, query("q", "", "")),
            TURBO_E_INVALID_ARGUMENT,
            "query is set but the steps include no turbo:question, turbo:rerank or turbo:extractive-qa",
        ),
        (request(&text, &rerank, None), TURBO_E_INVALID_ARGUMENT, "turbo:rerank requires query.text"),
        (
            request(&text, &["turbo:extractive-qa"], query("", "", "")),
            TURBO_E_INVALID_ARGUMENT,
            "turbo:extractive-qa requires query.text",
        ),
        (
            request(&text, &rerank, query("q", "rerank", "qa")),
            TURBO_E_INVALID_ARGUMENT,
            "query.qa_model is set but the steps do not include turbo:extractive-qa",
        ),
        (
            request(&text, &rerank, query("q", "qa", "")),
            TURBO_E_BUNDLE_NOT_FOUND,
            "pipeline requires bundle 'TASK_RERANK', which model 'qa' does not provide",
        ),
    ];
    for (req, want, message) in cases {
        let e = a.analyze_document_progressive(req).await.unwrap_err();
        let (code, turbo) = refusal(&e);
        assert_eq!(turbo, want, "{e:?}");
        assert!(matches!(code, Code::InvalidArgument | Code::NotFound), "{e:?}");
        assert!(e.message().contains(message), "{message:?} not in {:?}", e.message());
        if want == TURBO_E_INVALID_ARGUMENT {
            assert_eq!(e.metadata().get("turbo-field").unwrap().to_str().unwrap(), "20", "{e:?}");
        }
    }
    s.stop().await;
}

#[tokio::test]
async fn a_query_step_with_no_model_of_its_task_is_refused() {
    let s = Server::start("127.0.0.1:0".parse().unwrap(), vec![model(&tiny(), None, cpu())], MAX, Serve::default())
        .await
        .unwrap();
    s.load().await.unwrap();
    let mut a = AnalysisServiceClient::connect(format!("http://{}", s.local_addr())).await.unwrap();
    let e = a
        .analyze_document_progressive(request("Paris is in France.", &["turbo:extractive-qa"], query("Where?", "", "")))
        .await
        .unwrap_err();
    assert_eq!(refusal(&e).1, TURBO_E_BUNDLE_NOT_FOUND, "{e:?}");
    assert!(e.message().contains("requires bundle 'TASK_EXTRACTIVE_QA', which is not loaded"), "{e:?}");
    s.stop().await;
}
