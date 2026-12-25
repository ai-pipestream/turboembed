//! Punctuation on the server (#4495): the search tokens leave a full
//! stop out, the split step writes it as a word outside every token, and
//! the dependency head reads it with the other words. The parser head
//! here is fitted on a treebank's reading of three sentences, the full
//! stop a word and a `punct` dependent as a treebank has it, and then
//! serves the raw text of the first: `FormatDocument` `conllu` gives the
//! treebank's rows back, the full stop's among them.
//!
//! A bundle with no split head writes no words, and its parser and tag
//! heads still have to read the punctuation they were trained on: there
//! the tree and the tags are written on the tokens, with the marks left
//! out of them.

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
use turbo_analysis_layers::{Dependencies, PosTags, Tokens, Words};
use turbo_kserve::proto::result::typed_annotation::Value;
use turbo_kserve::proto::result::*;
use turbo_tagger::WordEncoder;
use turbo_trainer::fit_parse::attachment;
use turbo_trainer::{Config, Example, ParseExample, fit, fit_parser};

/// The sentence of #4476.
const DOC: &str = "She didn't answer the second question.";

const RELATIONS: [&str; 11] =
    ["root", "nsubj", "aux", "advmod", "obj", "det", "amod", "punct", "vocative", "conj", "cc"];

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

/// The bundle's parser head fitted on the sentences of `treebank`, each
/// word read by its form as the server reads the words of a split sentence.
fn fit_deps(dir: &std::path::Path, treebank: &[&[Row]]) {
    let spec: HeadSpec = serde_json::from_value(parser_head()).unwrap();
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
    let hidden = examples[0].features.len() / treebank[0].len();
    let c = Config { epochs: 900, batch: treebank.len(), lr: 1e-2, patience: 0, threads: 1, ..Config::default() };
    let (model, _) = fit_parser(&spec, hidden, &examples, &examples, &c).unwrap();
    let fitted = attachment(&model.to_core().unwrap(), &examples).unwrap();
    assert_eq!(fitted.las(), 1.0, "the parser fits its sentences");
    set_tensors(dir, &spec.tensor_prefix, &model.tensors());
}

/// A tag head whose tags are the words' relations.
fn tag_head() -> serde_json::Value {
    json!({
        "name": "pos", "layer": "turboembed:pos", "kind": "HEAD_TOKEN_TAGGER",
        "labels": RELATIONS, "scheme": "SCHEME_TAGS", "word_pooling": "WORD_POOLING_FIRST",
        "adapter": {"bilstm": {"hidden": 8, "layers": 1}},
        "decode": "DECODE_ARGMAX", "artifact": "weights-f32", "tensor_prefix": "heads.pos"
    })
}

/// The bundle's tag head fitted on the sentences of `treebank` as
/// [`fit_deps`] fits the parser head.
fn fit_tags(dir: &std::path::Path, treebank: &[&[Row]]) {
    let spec: HeadSpec = serde_json::from_value(tag_head()).unwrap();
    let forms: Vec<Vec<&str>> = treebank.iter().map(|s| s.iter().map(|r| r.0).collect()).collect();
    let mut encoder = WordEncoder::open(dir, &encoder_options(MAX_SEQ)).unwrap();
    let examples: Vec<Example> = treebank
        .iter()
        .zip(encoder.features(&forms, WordPooling::First).unwrap())
        .map(|(sentence, features)| Example {
            features,
            labels: sentence.iter().map(|r| RELATIONS.iter().position(|l| *l == r.2).unwrap() as u32).collect(),
            forms: Vec::new(),
            language: None,
        })
        .collect();
    let c = Config { epochs: 900, batch: treebank.len(), lr: 1e-2, patience: 0, threads: 1, ..Config::default() };
    let (model, report) = fit(&spec, encoder.hidden(), &examples, &examples, &c).unwrap();
    assert_eq!(report.dev[report.best_epoch], 1.0, "the tag head fits its sentences");
    set_tensors(dir, &spec.tensor_prefix, &model.tensors());
}

/// Two pairs of sentences that differ in their punctuation and in nothing
/// else, and have different trees for it.
const PAIRS: [&[Row]; 4] = [
    &[("Eat", 0, "root"), ("Bob", 1, "obj"), (".", 1, "punct")],
    &[("Eat", 0, "root"), (",", 3, "punct"), ("Bob", 1, "vocative"), (".", 1, "punct")],
    &[
        ("Ann", 2, "nsubj"),
        ("saw", 0, "root"),
        ("Bob", 2, "obj"),
        (",", 5, "punct"),
        ("fed", 2, "conj"),
        ("him", 5, "obj"),
        ("and", 8, "cc"),
        ("slept", 2, "conj"),
        (".", 2, "punct"),
    ],
    &[
        ("Ann", 2, "nsubj"),
        ("saw", 0, "root"),
        ("Bob", 5, "nsubj"),
        ("\"", 5, "punct"),
        ("fed", 2, "conj"),
        ("him", 5, "obj"),
        ("and", 8, "cc"),
        ("slept", 5, "conj"),
        (".", 2, "punct"),
    ],
];

/// `rows` without its marks: the rows of the tokens, their heads counted
/// among the tokens.
fn on_tokens(rows: &[Row]) -> Vec<Row> {
    let is_mark = |form: &str| !form.contains(char::is_alphanumeric);
    let token = |i: u32| i - rows[..i as usize].iter().filter(|r| is_mark(r.0)).count() as u32;
    rows.iter().filter(|r| !is_mark(r.0)).map(|&(form, head, rel)| (form, token(head), rel)).collect()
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
    fit_deps(&dir, &[&GOLD, &MET, &SLEPT]);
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
    // an empty token range and no bytes of its own, a gap past the last
    // one, and a mark whose bytes are in another gap than its range
    // names (the space ahead of `didn't`) or inside a token.
    assert_eq!(client.round_trip_typed_document(typed.clone()).await.unwrap().into_inner(), typed);
    let refusals = [
        "empty or inverted token range 6..6",
        "token_end 7 exceeds",
        "word mark 3..4 is not in the gap before token 6",
        "word mark 36..37 is not in the gap before token 6",
        "word mark 37..38 is not in the gap before token 5",
    ];
    for (edit, named) in refusals.into_iter().enumerate() {
        let mut bad = typed.clone();
        let words = bad.layers.iter_mut().find(|l| l.id == "turbo:words").unwrap();
        let stop = &mut words.annotations[7];
        let Some(Value::Word(word)) = stop.value.as_mut() else { unreachable!() };
        let own = word.subspan.as_mut().unwrap();
        match edit {
            0 => word.subspan = None,
            1 => (word.token_start, word.token_end) = (7, 7),
            2 => (own.start, own.end) = (3, 4),
            3 => (own.start, own.end) = (36, 37),
            _ => (word.token_start, word.token_end) = (5, 5),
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

#[tokio::test]
async fn without_a_split_head_the_syntax_heads_read_the_marks_the_tokens_leave_out() {
    let dir = bundle("punct-tokens", |m| m["heads"] = json!([parser_head(), tag_head()]));
    fit_deps(&dir, &PAIRS);
    fit_tags(&dir, &PAIRS);
    let (server, mut client) = serve_models(vec![model(&dir, "syntax", MAX_SEQ)]).await;
    let texts = ["Eat Bob.", "Eat, Bob.", "Ann saw Bob, fed him and slept.", "Ann saw Bob \" fed him and slept."];
    // Each sentence as a document, and all of them as one.
    let cases: Vec<(String, Vec<&[Row]>)> = texts
        .iter()
        .zip(PAIRS)
        .map(|(text, rows)| (text.to_string(), vec![rows]))
        .chain([(texts.join("\n\n"), PAIRS.to_vec())])
        .collect();
    for (text, sentences) in cases {
        // Both heads, and each on its own: a tag is the same without the tree.
        let on =
            |heads: &[&'static str]| [&["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped"][..], heads].concat();
        for (profile, steps) in [
            ("annotate-v1", Vec::new()),
            ("", on(&["turbo-tagger:pos", "turbo-tagger:dependencies"])),
            ("", on(&["turbo-tagger:dependencies"])),
            ("", on(&["turbo-tagger:pos"])),
        ] {
            let events = run(&mut client, request(&text, profile, &steps)).await;
            let doc = document(complete(&events));
            assert!(doc.get::<Words>().is_none(), "no step writes words");
            let tokens = doc.get::<Tokens>().unwrap();
            let mut want = Vec::new();
            for rows in &sentences {
                let first = want.len() as u32;
                want.extend(on_tokens(rows).into_iter().map(|(form, head, rel)| {
                    (form.to_owned(), if head == 0 { 0 } else { first + head }, rel.to_owned())
                }));
            }
            let runs = |step: &str| steps.is_empty() || steps.contains(&step);
            assert_eq!(doc.get::<PosTags>().is_some(), runs("turbo-tagger:pos"));
            if let Some(pos) = doc.get::<PosTags>() {
                let got: Vec<&str> = pos.tags.iter().map(|&t| pos.tagset.label(t)).collect();
                assert_eq!(got, want.iter().map(|w| w.2.as_str()).collect::<Vec<_>>(), "{text:?} {steps:?}");
            }
            assert_eq!(doc.get::<Dependencies<Tokens>>().is_some(), runs("turbo-tagger:dependencies"));
            let Some(deps) = doc.get::<Dependencies<Tokens>>() else { continue };
            let got: Vec<(String, u32, String)> = (0..tokens.spans.len())
                .map(|i| {
                    let span = tokens.spans.get(turbo_analysis::Ix::new(i as u32));
                    (
                        text[span.range()].to_owned(),
                        deps.head[i].map_or(0, |h| h.get() as u32 + 1),
                        deps.relations.label(deps.relation[i]).to_owned(),
                    )
                })
                .collect();
            assert_eq!(got, want, "{text:?} {steps:?}");
        }
    }
    server.stop().await;
}

/// A text without a sentence break is one sentence, however long: 200 lines
/// of JSON have 5,800 words with their marks. The step gives one tree.
#[tokio::test]
async fn a_page_of_json_is_one_sentence_with_one_tree() {
    let dir = bundle("punct-json", |m| m["heads"] = json!([parser_head()]));
    let (server, mut client) = serve_models(vec![model(&dir, "syntax", MAX_SEQ)]).await;
    let text = vec![r#"{"name": "Ann", "pets": ["dog", "cat"], "age": 30}"#; 200].join(" ");
    let steps = ["turbo-tokenize:uax29-untyped", "turbo-tagger:dependencies"];
    let events = run(&mut client, request(&text, "", &steps)).await;
    let doc = document(complete(&events));
    let deps = doc.get::<Dependencies<Tokens>>().unwrap();
    deps.check_forest().unwrap();
    assert_eq!((deps.head.len(), doc.get::<Tokens>().unwrap().spans.len()), (1400, 1400));
    assert_eq!(deps.head.iter().filter(|h| h.is_none()).count(), 1);
    server.stop().await;
}
