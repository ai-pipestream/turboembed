//! The query steps of `AnalyzeDocumentProgressive` (#3523):
//! `turbo:rerank` scores the level 0 chunks as `RerankAndHighlight`
//! scores them, `turbo:extractive-qa` answers as a `ModelInfer` with no
//! parameters answers, on the recorded rerank and QA fixture texts, and a
//! request that asks for them wrongly is refused with `query` named.

#![cfg(feature = "full")]

mod common;

use std::collections::HashMap;

use common::*;
use tokio_stream::StreamExt as _;
use tonic::Code;
use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis::{Key, Span, View, ViewId};
use turbo_analysis_embed::{Answers, Question, Reranked};
use turbo_analysis_layers::Chunks;
use turbo_kserve::api::{TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_BUSY, TURBO_E_INVALID_ARGUMENT};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES as MAX, Device, ModelConfig};
use turbo_kserve::priority::{MAX_QUEUE_DEPTH, Priority};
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
        let (_, doc) = run(&mut a, request(context, &["turbo:extractive-qa"], query(question, "", "qa"))).await;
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
            request(&text, &rerank, query("q", "", "")),
            TURBO_E_INVALID_ARGUMENT,
            "turbo:rerank requires query.rerank_model to name a served TASK_RERANK model",
        ),
        (
            request(&text, &["turbo:extractive-qa"], query("q", "", " ")),
            TURBO_E_INVALID_ARGUMENT,
            "turbo:extractive-qa requires query.qa_model to name a served TASK_EXTRACTIVE_QA model",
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
        .analyze_document_progressive(request(
            "Paris is in France.",
            &["turbo:extractive-qa"],
            query("Where?", "", NAME),
        ))
        .await
        .unwrap_err();
    assert_eq!(refusal(&e).1, TURBO_E_BUNDLE_NOT_FOUND, "{e:?}");
    let says = format!("requires bundle 'TASK_EXTRACTIVE_QA', which model '{NAME}' does not provide");
    assert!(e.message().contains(&says), "{e:?}");
    s.stop().await;
}

/// Steps that normalize, then cut the source into the chunks rerank scores.
const NORM_CHUNK_STEPS: &[&str] = &[
    "turbo:normalize",
    "turbo-structure:blocks",
    "turbo-sentdetect:rules",
    "turbo-tokenize:uax29-untyped",
    "turbo:structure-boundaries",
    "turbo:subwords",
    "turbo:chunker",
];

/// A normalizer writes a child view and projects chunk spans back to the
/// source view. Rerank and QA keep those spans there: the span text is the
/// source slice, the span projects to the child view and back, and the
/// view's `OffsetTable` converts it among UTF-8 bytes, UTF-16 code units
/// and code points. Earlier steps still run, in file order.
#[tokio::test]
async fn a_normalizer_keeps_rerank_and_qa_spans_on_the_source_view() {
    let (_s, mut a, mut k, _bundles) = serve(cpu()).await;
    // U+FB01 and U+00A0 change under NFKC. The passages add a chunk whose
    // UTF-16 length differs from its byte length.
    let text = format!("The \u{FB01}le\u{00A0}is here.\n\n{}", PASSAGES.join("\n\n"));
    let question = "What is France?";
    let mut steps = NORM_CHUNK_STEPS.to_vec();
    steps.extend(["turbo:rerank", "turbo:extractive-qa"]);
    let (started, doc) = run(&mut a, request(&text, &steps, query(question, "rerank", "qa"))).await;

    let at = |id: &str| started.iter().position(|s| s == id).unwrap_or_else(|| panic!("{id} missing from {started:?}"));
    // The chain normalizer answers as turbo:normalize:chain, the annotator id.
    for id in NORM_CHUNK_STEPS {
        let present = match *id {
            "turbo:normalize" => started.iter().any(|s| s == "turbo:normalize" || s == "turbo:normalize:chain"),
            other => started.iter().any(|s| s == other),
        };
        assert!(present, "{id} was dropped from {started:?}");
    }
    let normalize_at =
        started.iter().position(|s| s == "turbo:normalize" || s == "turbo:normalize:chain").expect("normalize missing");
    assert!(normalize_at < at("turbo:chunker"), "normalize runs before the chunker: {started:?}");
    assert!(at("turbo:chunker") < at("turbo:rerank"), "rerank does not skip the chunker: {started:?}");
    assert!(at("turbo:question") < at("turbo:rerank"), "the question is available to rerank: {started:?}");
    assert!(started.iter().any(|s| s == "turbo:extractive-qa"), "{started:?}");

    let child = doc.get_key(&Key::<View>::named("normalized")).expect("the normalizer writes a child view");
    assert_eq!(child.parent(), Some(ViewId::SOURCE));
    let source = doc.text(ViewId::SOURCE);
    assert_ne!(child.text(), source, "NFKC changes the ligature and the no-break space");
    assert!(source.contains('\u{FB01}') && source.contains('\u{00A0}'));
    assert!(!child.text().contains('\u{FB01}') && !child.text().contains('\u{00A0}'));

    let chunks = doc.get::<Chunks>().unwrap();
    assert_eq!(chunks.spans.view(), ViewId::SOURCE, "chunks are projected back to the source view");
    let mut saw_multibyte = false;
    let mut saw_normalized = false;
    for (_, span) in chunks.spans.iter() {
        let (bytes, units, points) = assert_span_tracks(&doc, ViewId::SOURCE, child.id(), span);
        saw_multibyte |= bytes != units || bytes != points;
        let slice = &source[span.start as usize..span.end as usize];
        if slice.contains('\u{FB01}') || slice.contains('\u{00A0}') {
            let projected = doc.map_span(ViewId::SOURCE, child.id(), span).unwrap();
            let child_slice = &child.text()[projected.start as usize..projected.end as usize];
            if slice.contains('\u{FB01}') {
                assert!(child_slice.contains("fi") && !child_slice.contains('\u{FB01}'), "{child_slice:?}");
            }
            if slice.contains('\u{00A0}') {
                assert!(!child_slice.contains('\u{00A0}'), "{child_slice:?}");
            }
            saw_normalized = true;
        }
    }
    assert!(saw_multibyte, "a chunk span needs a UTF-16 or code point length other than its byte length");
    assert!(saw_normalized, "a chunk must cover the ligature or the no-break space");

    let level0: Vec<u32> = (0..chunks.level.len() as u32).filter(|&i| chunks.level[i as usize] == 0).collect();
    assert!(level0.len() >= 2, "the text cuts into several chunks: {level0:?}");
    let passages: Vec<String> = level0
        .iter()
        .map(|&i| {
            let sp = chunks.spans.get(turbo_analysis::Ix::new(i));
            source[sp.start as usize..sp.end as usize].to_owned()
        })
        .collect();
    let want = standalone_scores(&mut a, question, &passages).await;
    let reranked = doc.get::<Reranked<Chunks>>().unwrap();
    assert_eq!(reranked.items.len(), level0.len(), "every level 0 chunk is scored once");
    for (item, score) in reranked.items.iter().zip(&reranked.scores) {
        let at = level0.iter().position(|&i| i == item.get() as u32).expect("a level 0 chunk");
        assert_eq!(score.to_bits(), want[at].to_bits(), "chunk {at} scored something other than its source slice");
    }

    let answers = doc.get::<Answers>().unwrap();
    assert_eq!(answers.spans.view(), ViewId::SOURCE);
    for (_, span) in answers.spans.iter() {
        assert_span_tracks(&doc, ViewId::SOURCE, child.id(), span);
    }

    // A recorded QA context whose text NFKC leaves unchanged, so the step's
    // source-view spans still match ModelInfer, and é is not one byte.
    let mut answered = 0;
    for (question, context) in QA_CASES {
        let (_, qa_doc) =
            run(&mut a, request(context, &["turbo:normalize", "turbo:extractive-qa"], query(question, "", "qa"))).await;
        let qa_child = qa_doc.get_key(&Key::<View>::named("normalized")).unwrap();
        assert_eq!(answers_of(&qa_doc), standalone_answer(&mut k, question, context).await, "{question:?}");
        let layer = qa_doc.get::<Answers>().unwrap();
        answered += usize::from(!layer.spans.is_empty());
        for (_, span) in layer.spans.iter() {
            let slice = &qa_doc.text(ViewId::SOURCE)[span.start as usize..span.end as usize];
            let (bytes, units, _) = assert_span_tracks(&qa_doc, ViewId::SOURCE, qa_child.id(), span);
            if !slice.is_ascii() {
                assert_ne!(bytes, units, "answer {slice:?} must exercise UTF-16 conversion");
            }
        }
    }
    assert!(answered > 0, "a normalized document still answers, so the answer spans are checked");
}

/// The span's text is `view`'s slice. It projects to `child` and back, and
/// its endpoints round-trip through UTF-16 and code points. Returns the
/// span's length in bytes, UTF-16 units and code points.
fn assert_span_tracks(doc: &turbo_analysis::Document, view: ViewId, child: ViewId, span: Span) -> (u32, u32, u32) {
    let text = doc.text(view);
    assert!(
        text.is_char_boundary(span.start as usize) && text.is_char_boundary(span.end as usize),
        "span {span:?} splits a code point"
    );
    let slice = &text[span.start as usize..span.end as usize];
    assert_eq!(slice, text.get(span.start as usize..span.end as usize).unwrap());
    assert!(!slice.is_empty(), "a span is nonempty");

    let projected = doc.map_span(view, child, span).unwrap();
    let back = doc.map_span(child, view, projected).unwrap();
    assert_eq!((back.start, back.end), (span.start, span.end), "projection does not round-trip {slice:?}");
    let child_text = doc.text(child);
    assert!(
        child_text.is_char_boundary(projected.start as usize) && child_text.is_char_boundary(projected.end as usize),
        "projected span {projected:?} splits a code point"
    );
    let _child_slice = &child_text[projected.start as usize..projected.end as usize];

    let (bytes, units, points) = offset_lengths(doc, view, span);
    let _ = offset_lengths(doc, child, projected);
    (bytes, units, points)
}

/// Length of `span` in bytes, UTF-16 code units and code points, after
/// each conversion round-trips through the view's `OffsetTable`.
fn offset_lengths(doc: &turbo_analysis::Document, view: ViewId, span: Span) -> (u32, u32, u32) {
    let text = doc.text(view);
    let table = doc.offsets(view);
    let utf16 = table.span_to_utf16_typed(text, span);
    let from_utf16 = table.span_from_utf16(text, utf16).unwrap();
    assert_eq!((from_utf16.start, from_utf16.end), (span.start, span.end));
    let points = table.span_to_code_point_typed(text, span);
    let from_points = table.span_from_code_point(text, points).unwrap();
    assert_eq!((from_points.start, from_points.end), (span.start, span.end));
    (span.end - span.start, utf16.end.0 - utf16.start.0, points.end.0 - points.start.0)
}

/// A query step whose ask for its model's session finds the queue full
/// is refused for now: the step's failure, its layer and the scrape's
/// step count carry `TURBO_E_BUSY`, as an embedding step's do, and the
/// same call is served once the queue has room.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_query_step_refused_by_a_full_queue_fails_busy() {
    let (s, mut a, _k, _bundles) = serve(0).await;
    for (name, step) in [("rerank", "turbo:rerank"), ("qa", "turbo:extractive-qa")] {
        let steps: Vec<&str> = CHUNK_STEPS.iter().copied().chain([step]).collect();
        let asked = match name {
            "rerank" => query("Where is Paris?", "rerank", ""),
            _ => query("Where is Paris?", "", "qa"),
        };
        let call = || request("Paris is in France.", &steps, asked.clone());

        // The model's one session is held, and each of the asks that fill
        // its queue gives the session back as soon as it is given it.
        let held = s.hold(name).unwrap();
        let waiting: Vec<_> = (0..MAX_QUEUE_DEPTH)
            .map(|_| {
                let ask = s.hold_in_lane(name, Priority::Bulk).unwrap();
                tokio::spawn(async move { drop(ask.await.map_err(|refused| refused.message).expect("the session")) })
            })
            .collect();
        let until = std::time::Instant::now() + std::time::Duration::from_secs(120);
        while s.priority_queue_depths(name).unwrap() != (0, MAX_QUEUE_DEPTH) {
            assert!(std::time::Instant::now() < until, "{name}: the bulk lane did not fill");
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }

        let mut stream = a.analyze_document_progressive(call()).await.unwrap().into_inner();
        let mut failed = Vec::new();
        while let Some(event) = stream.next().await {
            if let Some(Event::StepFailed(failure)) = event.unwrap().event {
                failed.push(failure);
            }
        }
        let [failure] = &failed[..] else { panic!("{step}: one failed step, got {failed:?}") };
        let wire = failure.failure.as_ref().unwrap();
        assert_eq!(
            (failure.step_id.as_str(), wire.turbo_code, wire.message.as_str()),
            (step, TURBO_E_BUSY, &*format!("step '{step}' failed: no session free"))
        );
        let error = failure.error.as_ref().unwrap();
        let busy = (LayerErrorKind::Busy as i32, TURBO_E_BUSY, step);
        assert_eq!((error.kind, error.turbo_code, error.annotator.as_str()), busy);
        for layer in &failure.layers {
            let error = layer.error.as_ref().unwrap();
            assert_eq!((error.kind, error.turbo_code, error.annotator.as_str()), busy, "{layer:?}");
        }
        assert!(!failure.layers.is_empty(), "{step}: the layer it could not write is in the event");
        let counted =
            format!("turbo_kserve_steps_total{{step=\"{step}\",outcome=\"failed\",turbo_code=\"TURBO_E_BUSY\"}} 1");
        assert!(s.metrics().lines().any(|line| line == counted), "{counted} in\n{}", s.metrics());

        drop(held);
        for ask in waiting {
            ask.await.unwrap();
        }
        let (_, doc) = run(&mut a, call()).await;
        assert!(doc.get::<Question>().is_some(), "{step}: the same call, with room to wait, is served");
    }
    s.stop().await;
}
