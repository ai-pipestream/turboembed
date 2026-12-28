//! The language-specific tag step under a split head (#4477 with #4476):
//! when a request runs the bundle's token split head, `turbo-tagger:xpos`
//! reads `turbo:words` like the universal tag step and writes the `xpos`
//! instance of the word-anchored tags, so `FormatDocument` `conllu` fills
//! column 5 on the word rows; a token-anchored `xpos` instance beside
//! word-anchored columns is refused by name, like any other column.

#![cfg(feature = "full")]

#[path = "progressive_heads/bundle.rs"]
mod bundle;
mod common;
#[path = "progressive_heads/harness.rs"]
mod harness;

use bundle::*;
use harness::*;
use serde_json::json;
use tonic::Code;
use turbo_analysis::export::export;
use turbo_analysis::{Document, Key, Layer as _, Provenance, View};
use turbo_analysis_layers::{PosTags, Sentences, Tokens, WordPosTags, Words, XPOS_INSTANCE};
use turbo_kserve::api::TURBO_E_INVALID_ARGUMENT;
use turbo_kserve::proto::result::*;
use turbo_kserve::results::document::codecs;
use turbo_tagger::HeadRunner;
use turbo_tagger::multi::{word_forms, word_sequences};

/// The sentence of #4476: `didn't` is two words in a UD treebank.
const DOC: &str = "She didn't answer the second question.";

const PENN: [&str; 8] = ["NNP", "VBD", "IN", "DT", "JJ", "NN", "CC", ","];
const UPOS: [&str; 5] = ["NOUN", "VERB", "DET", "ADJ", "PUNCT"];

/// The universal tag, parser, lemma and morphology heads, the split head
/// and the language-specific tag head.
fn syntax_bundle(name: &str) -> turbo_scratch::Scratch {
    bundle(name, |m| {
        let h = heads();
        m["heads"] = json!([h[0].clone(), h[2].clone(), h[3].clone(), morph_head(), contraction_head(), xpos_head()]);
    })
}

fn word_xpos(doc: &Document) -> &WordPosTags {
    doc.require(&Key::<WordPosTags>::named(XPOS_INSTANCE)).unwrap()
}

/// The data rows of a CoNLL-U file: its ten columns, ranges included.
fn rows(conllu: &str) -> Vec<Vec<&str>> {
    conllu.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).map(|l| l.split('\t').collect()).collect()
}

async fn conllu(client: &mut common::Analysis, graph: Vec<u8>) -> Result<String, tonic::Status> {
    let req = FormatDocumentRequest {
        doc_id: String::new(),
        graph,
        format_id: "conllu".into(),
        offsets: OffsetMode::Utf8 as i32,
        pii_output: None,
    };
    Ok(String::from_utf8(client.format_document(req).await?.into_inner().content).unwrap())
}

#[tokio::test]
async fn under_a_split_head_the_xpos_step_reads_the_words_and_fills_their_column() {
    let dir = syntax_bundle("xpos-words");
    let (server, mut client) = serve_models(vec![model(&dir, "syntax", 0)]).await;
    let events = run(&mut client, request(DOC, "annotate-v1", &[])).await;
    let complete = complete(&events);
    assert!(started(&events).iter().any(|s| s == "turbo-tagger:xpos"), "{:?}", started(&events));
    let written = layers(complete);
    let pos_on_words = WordPosTags::NAME.to_string();
    assert!(written.contains(&(pos_on_words.clone(), String::new())), "{written:?}");
    assert!(written.contains(&(pos_on_words, XPOS_INSTANCE.into())), "{written:?}");
    assert!(!written.iter().any(|(layer, _)| layer == PosTags::ID), "no tags left on the tokens: {written:?}");

    // The Penn tags of the words, as the trainer reads a treebank's words:
    // each word on its own by its form.
    let doc = document(complete);
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let (tokens, words) = (doc.get::<Tokens>().unwrap(), doc.get::<Words>().unwrap());
    let sentences = doc.get::<Sentences>().unwrap();
    let seqs =
        word_sequences(view.text(), tokens, words, &HeadRunner::sequences(view, tokens, Some(sentences)).unwrap())
            .unwrap();
    let forms = word_forms(view, tokens, words, &seqs);
    assert_eq!(forms[0], ["She", "did", "n't", "answer", "the", "second", "question", "."]);
    let want = HeadRunner::open(&dir, Some("xpos"), PosTags::ID, &encoder_options(0)).unwrap().decode(&forms).unwrap();
    let xpos = word_xpos(&doc);
    let want_tags: Vec<u32> = want.iter().flat_map(|d| d.tags.iter().copied()).collect();
    assert_eq!(xpos.tags.iter().map(|t| u32::from(t.0)).collect::<Vec<_>>(), want_tags);
    assert_eq!(xpos.prob.as_deref(), Some(&want.iter().flat_map(|d| d.prob.clone()).collect::<Vec<_>>()[..]));
    assert_eq!(xpos.tagset.name, "xpos");
    assert_eq!(xpos.tags.len(), words.len());

    // Column 5 on every word row, the range line left empty.
    let text = conllu(&mut client, complete.graph.to_vec()).await.unwrap();
    let rows = rows(&text);
    let on_words: Vec<&Vec<&str>> = rows.iter().filter(|r| !r[0].contains('-')).collect();
    assert_eq!(on_words.iter().map(|r| r[1]).collect::<Vec<_>>(), forms[0], "{text}");
    assert!(text.contains("2-3\tdidn't\t_\t_\t_\t_\t_\t_\t_\t_\n"), "{text}");
    for (k, row) in on_words.iter().enumerate() {
        assert_eq!(row[4], xpos.tagset.label(xpos.tags[k]), "word {k}:\n{text}");
        assert!(PENN.contains(&row[4]) && UPOS.contains(&row[3]), "{row:?}");
    }

    // The language's tags on the tokens beside the universal tags on the
    // words: column 5 cannot be read for `did` and `n't`, and the call is
    // refused naming the instance, never written as `_`.
    let steps = ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", "turbo-tagger:words", "turbo-tagger:pos"];
    let mut doc = document(harness::complete(&run(&mut client, request(DOC, "", &steps)).await));
    let n = doc.get::<Tokens>().unwrap().spans.len();
    let set = turbo_analysis::TagSet::new("xpos", &["NN"]);
    let tags = PosTags { tags: vec![set.tag("NN").unwrap(); n], tagset: set, prob: None };
    doc.add(&Key::named(XPOS_INSTANCE), tags, Provenance::by("test")).unwrap();
    let refused = conllu(&mut client, export(&doc, codecs()).unwrap().to_bytes().unwrap()).await.unwrap_err();
    assert_eq!(common::refusal(&refused), (Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT), "{refused:?}");
    let message = refused.message();
    assert!(message.contains("turbo:pos instance xpos is anchored to turbo:tokens"), "{message}");
    assert!(message.contains("word 2 (\"n't\") is one of the words of token 1"), "{message}");
    server.stop().await;
}
