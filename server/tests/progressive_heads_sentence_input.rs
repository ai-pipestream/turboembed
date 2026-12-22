//! The native sentence head's V1 input contract over the actual progressive RPC.
#![cfg(feature = "full")]

#[path = "progressive_heads/bundle.rs"]
mod bundle;
mod common;
#[path = "progressive_heads/harness.rs"]
mod harness;

use bundle::*;
use harness::*;
use serde_json::json;
use turbo::manifest::HeadSpec;
use turbo_analysis::{Annotator, Document, Key, Span, View};
use turbo_analysis_layers::{PosTags, Sentences, Tokens};
use turbo_tagger::{MultiTask, SentenceTagger, WordEncoder};
use turbo_tokenize::uax29::UntypedWordTokenizer;
use turbo_trainer::{Config, Example, fit};

const DOC: &str = "¿Vamos al café. ¿Vamos al café.\n¿Vamos al café. ¿Vamos al café.";
const GOLD: [(u32, u32); 4] = [(0, 17), (18, 35), (36, 53), (54, 71)];
const FORMS: [&str; 5] = ["¿", "Vamos", "al", "café", "."];

// The C analyzer uses its own public tokenizer (not the progressive
// UAX tokenizer). Compare its token stream with the same unbundled
// tokenizer and assert the versioned head's source spans independently.
fn abi_rows(bundle: &str, text: &str, sentence: bool) -> Vec<(u64, u64)> {
    use turbo::*;
    let t = |s: &str| turbo_text { ptr: s.as_ptr().cast(), len: s.len() as u64 };
    unsafe {
        let mut desc: turbo_analyzer_desc = std::mem::zeroed();
        desc.struct_size = size_of::<turbo_analyzer_desc>() as u32;
        desc.bundle_path = t(bundle);
        let mut error: turbo_error = std::mem::zeroed();
        error.struct_size = size_of::<turbo_error>() as u32;
        let mut analyzer = std::ptr::null_mut();
        assert_eq!(
            turbo_analyzer_create(&desc, &mut analyzer, &mut error),
            status::OK,
            "{:?}",
            std::ffi::CStr::from_ptr(error.message.as_ptr())
        );
        let mut result = std::ptr::null_mut();
        let code = if sentence {
            turbo_analyzer_detect_sentences(analyzer, t(text), &mut result, &mut error)
        } else {
            turbo_analyzer_tokenize(analyzer, t(text), &mut result, &mut error)
        };
        assert_eq!(code, status::OK, "{:?}", std::ffi::CStr::from_ptr(error.message.as_ptr()));
        let mut rows = std::ptr::null();
        let mut count = 0;
        assert_eq!(turbo_analysis_result_spans(result, &mut rows, &mut count, &mut error), status::OK);
        let out = std::slice::from_raw_parts(rows, count as usize)
            .iter()
            .map(|r| (r.source_byte_start as u64, r.source_byte_end as u64))
            .collect();
        turbo_analysis_result_release(result);
        turbo_analyzer_release(analyzer);
        out
    }
}

#[tokio::test]
async fn source_sentence_head_keeps_lexical_tokens_and_repairs_served_boundaries() {
    let mut source = sentence_head();
    source["kind"] = json!("HEAD_SOURCE_SENTENCE_BOUNDARY_V1");
    let spec: HeadSpec = serde_json::from_value(source.clone()).unwrap();
    let dir = bundle("sentence-input-v1", |m| m["heads"] = json!([source, heads()[0].clone()]));
    // This is the same synthetic training witness used in the recipe test,
    // not held-out prose; fitting it tests representability/train-serve
    // consistency rather than real-world language accuracy.
    let forms = FORMS.repeat(4);
    let mut encoder = WordEncoder::open(&dir, &encoder_options(64)).unwrap();
    let mut features = encoder.features(std::slice::from_ref(&forms), spec.word_pooling).unwrap();
    let model_input = Example {
        features: features.pop().unwrap(),
        labels: [0, 0, 0, 0, 1].repeat(4),
        forms: forms.iter().map(|f| (*f).into()).collect(),
        language: None,
    };
    let examples = vec![model_input; 12];
    let c = Config { epochs: 6, batch: 4, lr: 0.05, threads: 1, ..Config::default() };
    let (fitted, _) = fit(&spec, encoder.hidden(), &examples, &examples, &c).unwrap();
    assert_eq!(turbo_trainer::fit::score_boundary(&fitted.to_boundary().unwrap(), &examples).unwrap(), 1.0);
    set_tensors(&dir, &spec.tensor_prefix, &fitted.tensors());
    let legacy = bundle("sentence-input-legacy", |m| m["heads"] = json!([sentence_head(), heads()[0].clone()]));
    set_tensors(&legacy, &spec.tensor_prefix, &fitted.tensors());
    assert_eq!(abi_rows(dir.to_str().unwrap(), DOC, true), GOLD.map(|(a, b)| (a as u64, b as u64)));
    assert_eq!(abi_rows(dir.to_str().unwrap(), DOC, false), abi_rows("", DOC, false));

    // The old generic shared-token path explicitly refuses V1 rather than
    // interpreting its learned rows as lexical rows.
    assert!(MultiTask::<(Sentences,)>::open(&dir, &[None], &encoder_options(64)).is_err());

    let (server, mut client) = serve_models(vec![model(&dir, "boundary", 64), model(&legacy, "legacy", 64)]).await;
    let mut req = request(DOC, "annotate-v1", &[]);
    req.model = "boundary".into();
    let events = run(&mut client, req).await;
    let done = complete(&events);
    let served = document(done);
    let sentences = served.get::<Sentences>().unwrap();
    let spans: Vec<_> = sentences.spans.iter().map(|(_, s)| (s.start, s.end)).collect();
    assert_eq!(spans, GOLD);

    // Same RPC exports the unchanged default lexical token spans, with
    // all eight sentence marks still absent. No global tokenizer swap.
    let local = Document::new(DOC);
    let view = local.require(&Key::<View>::DEFAULT).unwrap();
    let (lexical,) = UntypedWordTokenizer::default().annotate((view, None)).unwrap();
    let forms: Vec<_> = lexical.spans.iter().map(|(_, s)| &DOC[s.range()]).collect();
    assert_eq!(forms, ["Vamos", "al", "café"].repeat(4));
    let tokens = served.get::<Tokens>().unwrap();
    assert_eq!(tokens.spans.columns(), lexical.spans.columns());
    assert!(tokens.sentence.is_none());
    assert_eq!(served.get::<PosTags>().unwrap().tags.len(), lexical.spans.len());
    let direct = SentenceTagger::open(&dir, None, &encoder_options(64)).unwrap();
    let spans: Vec<Span> = direct.sentences(view, &lexical, None).unwrap().spans.iter().map(|(_, s)| s).collect();
    assert_eq!(spans, GOLD.map(|(a, b)| Span::new(a, b)));
    offsets_agree(done, DOC);
    let mut legacy_req = request(DOC, "annotate-v1", &[]);
    legacy_req.model = "legacy".into();
    let events = run(&mut client, legacy_req).await;
    let legacy_done = complete(&events);
    let legacy_doc = document(legacy_done);
    let legacy_direct = SentenceTagger::open(&legacy, None, &encoder_options(64)).unwrap();
    let legacy_spans = legacy_direct.sentences(view, &lexical, None).unwrap();
    assert_eq!(legacy_doc.get::<Sentences>().unwrap().spans.columns(), legacy_spans.spans.columns());
    assert_eq!(legacy_doc.get::<Tokens>().unwrap().spans.columns(), lexical.spans.columns());
    eprintln!("legacy RPC spans: {:?}", legacy_spans.spans.columns());

    // Independently offset-checked authentic prose exercises deployed
    // source coverage on unrelated text. The tiny synthetic head has not
    // been trained on these excerpts; compare inference paths, not accuracy.
    let records: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("../../testdata/sentence-source-v1-prose.json")).unwrap();
    for row in records {
        let text = row["text"].as_str().unwrap();
        let local = Document::new(text);
        let view = local.require(&Key::<View>::DEFAULT).unwrap();
        let (lexical,) = UntypedWordTokenizer::default().annotate((view, None)).unwrap();
        let expected = direct.sentences(view, &lexical, None).unwrap();
        let mut req = request(text, "annotate-v1", &[]);
        req.model = "boundary".into();
        let events = run(&mut client, req).await;
        let done = complete(&events);
        let got = document(done);
        assert_eq!(got.get::<Tokens>().unwrap().spans.columns(), lexical.spans.columns());
        assert_eq!(got.get::<Sentences>().unwrap().spans.columns(), expected.spans.columns());
        offsets_agree(done, text);
    }
    server.stop().await;
}
