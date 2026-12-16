//! `FormatDocument` `conllu` over what `annotate-v1` writes from a bundle
//! with a token split head beside its tagging heads (#4476): the rows
//! carry the heads' columns, never a file of empty ones.

#![cfg(feature = "full")]

#[path = "progressive_heads/bundle.rs"]
mod bundle;
mod common;
#[path = "progressive_heads/harness.rs"]
mod harness;

use bundle::*;
use harness::*;
use serde_json::json;
use turbo::head::edit_tree::EditTree;
use turbo_kserve::proto::result::*;

/// The sentence of #4476: `didn't` is two words in a UD treebank.
const DOC: &str = "She didn't answer the second question.";

/// A split head that keeps every token but `didn't`, which its seen
/// lookup splits into `did` and `n't` whatever the seeded scorer says.
fn contraction_head() -> serde_json::Value {
    let split = ["did", "n't"].map(|w| EditTree::mine("didn't", w).label()).join(" ");
    json!({
        "name": "words", "layer": "turboembed:words", "kind": "HEAD_TOKEN_SPLIT",
        "labels": ["_", split], "scheme": "SCHEME_TAGS", "word_pooling": "WORD_POOLING_FIRST",
        "decode": "DECODE_EDIT_TREE", "seen": {"min_count": 1, "tokens": [{"token": "didn't", "label": split}]},
        "artifact": "weights-f32", "tensor_prefix": "heads.words"
    })
}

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
    assert!(words.len() >= 6, "a row for every token:\n{text}");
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
    server.stop().await;
}
