//! `FormatDocument` `conllu` over what `annotate-v1` writes from a bundle
//! with a token split head beside its tagging heads (#4476): the rows
//! are the split head's words and carry the heads' columns, never a
//! file of empty ones.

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
use turbo_analysis::{Key, Provenance};
use turbo_analysis_layers::{Lemmas, Strs, Tokens};
use turbo_kserve::api::TURBO_E_INVALID_ARGUMENT;
use turbo_kserve::proto::result::*;
use turbo_kserve::results::document::codecs;

/// The sentence of #4476: `didn't` is two words in a UD treebank.
const DOC: &str = "She didn't answer the second question.";

/// The data rows of a CoNLL-U file: its ten columns, ranges included.
fn rows(conllu: &str) -> Vec<Vec<&str>> {
    conllu.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).map(|l| l.split('\t').collect()).collect()
}

#[tokio::test]
async fn a_split_head_beside_tagging_heads_leaves_no_conllu_column_empty() {
    let dir = bundle("conllu-split", |m| {
        let h = heads();
        m["heads"] = json!([h[0].clone(), h[2].clone(), h[3].clone(), morph_head(), contraction_head()]);
    });
    let (server, mut client) = serve_models(vec![model(&dir, "syntax", 0)]).await;
    let events = run(&mut client, request(DOC, "annotate-v1", &[])).await;
    let complete = complete(&events);
    assert!(layers(complete).iter().any(|(layer, _)| layer == "turbo:words"), "the split head ran");

    let formatted = client
        .format_document(FormatDocumentRequest {
            doc_id: String::new(),
            graph: complete.graph.to_vec(),
            format_id: "conllu".into(),
            offsets: OffsetMode::Utf8 as i32,
            pii_output: None,
        })
        .await
        .unwrap()
        .into_inner();
    let text = String::from_utf8(formatted.content).unwrap();
    let rows = rows(&text);
    let words: Vec<&Vec<&str>> = rows.iter().filter(|r| !r[0].contains('-')).collect();
    // The heads read the split head's words, so the rows are the words:
    // `did` and `n't` under a range line for `didn't`.
    let forms: Vec<&str> = words.iter().map(|r| r[1]).collect();
    assert_eq!(forms, ["She", "did", "n't", "answer", "the", "second", "question", "."], "{text}");
    assert!(text.contains("2-3\tdidn't\t_\t_\t_\t_\t_\t_\t_\t_\n"), "{text}");
    for row in &words {
        // LEMMA, UPOS, FEATS, HEAD and DEPREL: the five columns the
        // bundle's heads fill.
        for column in [2, 3, 5, 6, 7] {
            // The seeded morphology head may itself answer `_`.
            assert!(column == 5 || row[column] != "_", "column {} of {row:?} is empty:\n{text}", column + 1);
        }
        assert!(["NOUN", "VERB", "DET", "ADJ", "PUNCT"].contains(&row[3]), "{row:?}");
    }
    assert_eq!(words.iter().filter(|r| r[6] == "0").count(), 1, "one root:\n{text}");

    // A caller's graph with word tags beside lemmas of the tokens: the
    // lemma column cannot be read for `did` and `n't`, and the call is
    // refused by name where an empty column would have been written.
    let steps = ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", "turbo-tagger:words", "turbo-tagger:pos"];
    let events = run(&mut client, request(DOC, "", &steps)).await;
    let mut doc = document(harness::complete(&events));
    let mut lemma = Strs::default();
    for _ in 0..doc.get::<Tokens>().unwrap().spans.len() {
        lemma.push("x");
    }
    doc.add(&Key::DEFAULT, Lemmas { lemma }, Provenance::by("test")).unwrap();
    let refused = client
        .format_document(FormatDocumentRequest {
            doc_id: String::new(),
            graph: export(&doc, codecs()).unwrap().to_bytes().unwrap(),
            format_id: "conllu".into(),
            offsets: OffsetMode::Utf8 as i32,
            pii_output: None,
        })
        .await
        .unwrap_err();
    assert_eq!(common::refusal(&refused), (Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT), "{refused:?}");
    let message = refused.message();
    assert!(message.contains("turbo:lemmas is anchored to turbo:tokens"), "{message}");
    assert!(message.contains("word 2 (\"n't\") is one of the words of token 1"), "{message}");
    server.stop().await;
}
