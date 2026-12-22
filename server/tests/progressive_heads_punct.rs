//! Punctuation on the server (#4495): the search tokens leave a full
//! stop out, the split step writes it as a word outside every token, and
//! the dependency head reads it with the other words. The parser head
//! here is fitted on a treebank's reading of three sentences, the full
//! stop a word and a `punct` dependent as a treebank has it, and then
//! serves the raw text of the first: `FormatDocument` `conllu` gives the
//! treebank's rows back, the full stop's among them.

#![cfg(feature = "full")]

#[path = "progressive_heads/bundle.rs"]
mod bundle;
mod common;
#[path = "progressive_heads/harness.rs"]
mod harness;

use bundle::*;
use harness::*;
use serde_json::json;
use turbo::manifest::{HeadSpec, WordPooling};
use turbo_kserve::proto::result::typed_annotation::Value;
use turbo_kserve::proto::result::*;
use turbo_tagger::WordEncoder;
use turbo_trainer::fit_parse::attachment;
use turbo_trainer::{Config, ParseExample, fit_parser};

/// The sentence of #4476.
const DOC: &str = "She didn't answer the second question.";

const RELATIONS: [&str; 8] = ["root", "nsubj", "aux", "advmod", "obj", "det", "amod", "punct"];

/// A word of a treebank sentence: its form, its head (0 the root) and
/// its relation.
type Row = (&'static str, u32, &'static str);

/// [`DOC`] as a UD treebank reads it: `didn't` is two words and the full
/// stop is the eighth, on the root.
const GOLD: [Row; 8] = [
    ("She", 4, "nsubj"),
    ("did", 4, "aux"),
    ("n't", 4, "advmod"),
    ("answer", 0, "root"),
    ("the", 7, "det"),
    ("second", 7, "amod"),
    ("question", 4, "obj"),
    (".", 4, "punct"),
];

const MET: [Row; 4] = [("Ann", 2, "nsubj"), ("met", 0, "root"), ("Bob", 2, "obj"), (".", 2, "punct")];

const SLEPT: [Row; 5] =
    [("The", 3, "det"), ("old", 3, "amod"), ("dog", 4, "nsubj"), ("slept", 0, "root"), (".", 4, "punct")];

fn parser_head() -> serde_json::Value {
    json!({
        "name": "deps", "layer": "turboembed:dependencies", "kind": "HEAD_BIAFFINE_PARSER",
        "labels": RELATIONS, "scheme": "SCHEME_TAGS", "word_pooling": "WORD_POOLING_FIRST",
        "decode": "DECODE_MST", "biaffine": {"arc": 16, "rel": 8},
        "artifact": "weights-f32", "tensor_prefix": "heads.deps"
    })
}

/// The bundle's parser head fitted on the three sentences, each word
/// read by its form as the server reads the words of a split sentence.
fn fit(dir: &std::path::Path) {
    let spec: HeadSpec = serde_json::from_value(parser_head()).unwrap();
    let treebank: [&[Row]; 3] = [&GOLD, &MET, &SLEPT];
    let forms: Vec<Vec<&str>> = treebank.iter().map(|s| s.iter().map(|r| r.0).collect()).collect();
    let features = WordEncoder::open(dir, &encoder_options(MAX_SEQ)).unwrap().features(&forms, WordPooling::First);
    let examples: Vec<ParseExample> = treebank
        .iter()
        .zip(features.unwrap())
        .map(|(sentence, features)| ParseExample {
            features,
            heads: sentence.iter().map(|r| r.1).collect(),
            rels: sentence.iter().map(|r| RELATIONS.iter().position(|l| *l == r.2).unwrap() as u32).collect(),
            language: None,
        })
        .collect();
    let hidden = examples[0].features.len() / GOLD.len();
    let c = Config { epochs: 300, batch: 3, lr: 1e-2, patience: 0, threads: 1, ..Config::default() };
    let (model, _) = fit_parser(&spec, hidden, &examples, &examples, &c).unwrap();
    let fitted = attachment(&model.to_core().unwrap(), &examples).unwrap();
    assert_eq!(fitted.las(), 1.0, "the parser fits its three sentences");
    set_tensors(dir, &spec.tensor_prefix, &model.tensors());
}

async fn conllu(client: &mut common::Analysis, graph: &[u8], offsets: OffsetMode) -> String {
    let formatted = client
        .format_document(FormatDocumentRequest {
            doc_id: String::new(),
            graph: graph.to_vec(),
            format_id: "conllu".into(),
            offsets: offsets as i32,
            pii_output: None,
        })
        .await
        .unwrap()
        .into_inner();
    String::from_utf8(formatted.content).unwrap()
}

#[tokio::test]
async fn the_full_stop_the_tokens_leave_out_is_a_punct_row() {
    let dir = bundle("punct", |m| m["heads"] = json!([parser_head(), contraction_head()]));
    fit(&dir);
    let (server, mut client) = serve_models(vec![model(&dir, "syntax", MAX_SEQ)]).await;
    let events = run(&mut client, request(DOC, "annotate-v1", &[])).await;
    let complete = complete(&events);

    // The search tokens are unchanged: six, the full stop none of them.
    let typed = typed(complete, OffsetMode::Utf8);
    let layer = |id: &str| typed.layers.iter().find(|l| l.id == id).unwrap_or_else(|| panic!("no {id}"));
    assert_eq!(layer("turbo:tokens").annotations.len(), 6);
    // The words are the treebank's eight; the last is outside every
    // token, with the full stop's own bytes.
    let words = &layer("turbo:words").annotations;
    assert_eq!(words.len(), GOLD.len());
    let Some(Value::Word(stop)) = &words[7].value else { panic!("{:?}", words[7]) };
    assert_eq!((stop.token_start, stop.token_end), (6, 6));
    assert_eq!((words[7].spans[0].start, words[7].spans[0].end), (37, 38));
    offsets_agree(complete, DOC);

    // The typed document's check takes the mark, and refuses a word with
    // an empty token range and no bytes of its own or a gap past the
    // last one.
    assert_eq!(client.round_trip_typed_document(typed.clone()).await.unwrap().into_inner(), typed);
    for (edit, named) in ["empty or inverted token range 6..6", "token_end 7 exceeds"].into_iter().enumerate() {
        let mut bad = typed.clone();
        let words = bad.layers.iter_mut().find(|l| l.id == "turbo:words").unwrap();
        let Some(Value::Word(word)) = words.annotations[7].value.as_mut() else { unreachable!() };
        if edit == 0 {
            word.subspan = None;
        } else {
            (word.token_start, word.token_end) = (7, 7);
        }
        let refused = client.round_trip_typed_document(bad).await.unwrap_err();
        assert_eq!(refused.code(), tonic::Code::InvalidArgument, "{refused}");
        assert!(refused.message().contains(named), "{refused}");
    }

    let mut want = format!("# newdoc id = doc\n# sent_id = doc-1\n# text = {DOC}\n");
    for (i, (form, head, relation)) in GOLD.iter().enumerate() {
        if *form == "did" {
            want.push_str("2-3\tdidn't\t_\t_\t_\t_\t_\t_\t_\t_\n");
        }
        let misc = if *form == "question" { "SpaceAfter=No" } else { "_" };
        want.push_str(&format!("{}\t{form}\t_\t_\t_\t_\t{head}\t{relation}\t_\t{misc}\n", i + 1));
    }
    want.push('\n');
    let text = conllu(&mut client, &complete.graph, OffsetMode::Utf8).await;
    assert_eq!(text, want);
    assert!(text.contains("8\t.\t_\t_\t_\t_\t4\tpunct\t_\t_\n"), "{text}");

    // A letter of two bytes ahead of the mark: the row of the full stop
    // names its range in the space the caller asked for.
    let accented = DOC.replace("She", "Zo\u{00EB}");
    let events = run(&mut client, request(&accented, "annotate-v1", &[])).await;
    let complete = harness::complete(&events);
    offsets_agree(complete, &accented);
    // The full stop is bytes 38..39, one more than its UTF-16 units and
    // its code points.
    for (offsets, range) in
        [(OffsetMode::Utf16, "TokenRangeUtf16=37:38"), (OffsetMode::CodePoint, "TokenRangeCp=37:38")]
    {
        let text = conllu(&mut client, &complete.graph, offsets).await;
        let stop = text.lines().find(|l| l.starts_with("8\t.\t")).unwrap_or_else(|| panic!("{text}"));
        assert_eq!(stop.rsplit('\t').next(), Some(range), "{stop}");
    }
    server.stop().await;
}
