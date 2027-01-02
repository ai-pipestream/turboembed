//! Encoder forwards across a whole `AnalyzeDocumentProgressive` request
//! (#1832), counted at the encoder (`turbo_analysis_embed::forwarded_rows`)
//! so every path a request takes is in the count, not just the head
//! group's. Adding compatible head steps adds no encoder read: a request
//! of one head reads the rows a request of every head that reads the same
//! words reads, a sentence at a time and over the whole view. The tagging
//! heads beside a split step read again only the sentences whose words
//! differ from their tokens (#4476): those holding a split or a punctuation
//! mark (#4495). Without a split step they read the marks too, in one read
//! together, beside the tokens only where another head reads those.
//!
//! One test in its own binary: the count is the process's.

#![cfg(feature = "full")]

#[path = "progressive_heads/bundle.rs"]
mod bundle;
mod common;
#[path = "progressive_heads/harness.rs"]
mod harness;

use bundle::*;
use harness::*;
use turbo_analysis_embed::forwarded_rows;

const DOC: &str = "Zoë met Ann in São Paulo, and the quiet old dog slept by the river del Río. Ann walked \
                   the dog while Zoë watched the river and the old dog. Then Zoë and Ann left São Paulo.";

async fn rows(client: &mut common::Analysis, steps: &[&str]) -> u64 {
    rows_of(client, DOC, steps).await
}

async fn rows_of(client: &mut common::Analysis, text: &str, steps: &[&str]) -> u64 {
    let before = forwarded_rows();
    complete(&run(client, request(text, "", steps)).await);
    forwarded_rows() - before
}

#[tokio::test]
async fn compatible_head_steps_add_no_encoder_rows_to_a_request() {
    let dir = bundle("rows-all", |m| {
        let heads = m["heads"].as_array_mut().unwrap();
        heads.extend([morph_head(), span_head(), relation_head(&["PER", "LOC"]), split_head()]);
    });
    let (server, mut client) = serve_models(vec![model(&dir, MODEL, MAX_SEQ)]).await;
    let base = ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped"];
    let with = |extra: &[&'static str]| -> Vec<&'static str> { base.iter().chain(extra).copied().collect() };

    let before = forwarded_rows();
    let mut rules = request(DOC, "", &base);
    rules.model.clear();
    complete(&run(&mut client, rules).await);
    assert_eq!(forwarded_rows() - before, 0, "rule steps read no encoder");
    let one = rows(&mut client, &with(&["turbo-tagger:pos"])).await;
    assert!(one > 3, "each sentence in several windows: {one} rows");
    for extra in [
        &["turbo-tagger:spans"][..],
        &["turbo-tagger:entities", "turbo-tagger:relations"],
        &["turbo-tagger:entities", "turbo-tagger:spans", "turbo-tagger:relations"],
        &["turbo-tagger:dependencies"],
        &["turbo-tagger:pos", "turbo-tagger:morphology", "turbo-tagger:dependencies", "turbo-tagger:lemmas"],
    ] {
        assert_eq!(rows(&mut client, &with(extra)).await, one, "{extra:?}");
    }
    // Every sentence here holds a punctuation mark the tokens leave out:
    // the syntax heads read it with them and the entity head without.
    let beside = ["turbo-tagger:pos", "turbo-tagger:entities", "turbo-tagger:dependencies", "turbo-tagger:lemmas"];
    assert_eq!(rows(&mut client, &with(&beside)).await, 2 * one);
    // Beside the split step the part-of-speech, morphology, dependency
    // and lemma heads read the words, and every sentence here holds a
    // punctuation mark the tokens leave out: each is read once more, for
    // every word step together.
    for extra in [
        &["turbo-tagger:pos", "turbo-tagger:words"][..],
        &[
            "turbo-tagger:pos",
            "turbo-tagger:morphology",
            "turbo-tagger:entities",
            "turbo-tagger:dependencies",
            "turbo-tagger:lemmas",
            "turbo-tagger:spans",
            "turbo-tagger:relations",
            "turbo-tagger:words",
        ],
        &["turbo-tagger:heads"],
    ] {
        assert_eq!(rows(&mut client, &with(extra)).await, 2 * one, "{extra:?}");
    }
    server.stop().await;

    // Over the whole view: the sentence head, coreference and every
    // sentence-scoped head from one read.
    let dir = bundle("rows-whole", |m| {
        m["heads"] = serde_json::json!([heads()[0].clone(), span_head(), sentence_head(), split_head(), coref_head()])
    });
    let (server, mut client) = serve_models(vec![model(&dir, MODEL, MAX_SEQ)]).await;
    let tokens = ["turbo-tokenize:uax29-untyped"];
    let whole = |extra: &[&'static str]| -> Vec<&'static str> { tokens.iter().chain(extra).copied().collect() };
    let one = rows(&mut client, &whole(&["turbo-tagger:sentences"])).await;
    assert!(one > 3, "the view in several windows: {one} rows");
    let on_tokens = whole(&["turbo-tagger:sentences", "turbo-tagger:spans", "turbo-tagger:coref"]);
    assert_eq!(rows(&mut client, &on_tokens).await, one);
    // The part-of-speech head reads the words, beside the split step or
    // without it: the view's words, its four punctuation marks among them,
    // are the one sequence, read once more in one window more than the
    // tokens.
    let marked = whole(&["turbo-tagger:sentences", "turbo-tagger:pos", "turbo-tagger:spans", "turbo-tagger:coref"]);
    assert_eq!(rows(&mut client, &marked).await, 2 * one + 1);
    let all = whole(&[
        "turbo-tagger:sentences",
        "turbo-tagger:pos",
        "turbo-tagger:spans",
        "turbo-tagger:words",
        "turbo-tagger:coref",
    ]);
    assert_eq!(rows(&mut client, &all).await, 2 * one + 1);
    assert_eq!(rows(&mut client, &whole(&["turbo-tagger:heads"])).await, 2 * one + 1);
    server.stop().await;

    // The tagging heads over the split head's words (#4476): a sentence
    // whose words are its tokens is not read again, and a sentence with a
    // split or a punctuation mark (#4495) is read once more for every
    // word step together. Rows as long as the model allows, so each
    // sentence, here a paragraph, is one row.
    let dir = bundle("rows-words", |m| m["heads"].as_array_mut().unwrap().push(contraction_head()));
    let (server, mut client) = serve_models(vec![model(&dir, MODEL, 0)]).await;
    let plain = "She answered the second question\n\nAnn met Bob in Paris\n\nThe old dog slept";
    let split = "She didn't answer the second question\n\nAnn met Bob in Paris\n\nThe old dog slept";
    let marks = "She answered the second question.\n\nAnn met Bob in Paris\n\nThe old dog slept.";
    let on_tokens = with(&["turbo-tagger:pos", "turbo-tagger:dependencies", "turbo-tagger:lemmas"]);
    let on_words =
        with(&["turbo-tagger:pos", "turbo-tagger:dependencies", "turbo-tagger:lemmas", "turbo-tagger:words"]);
    assert_eq!(rows_of(&mut client, plain, &on_tokens).await, 3, "a row a sentence");
    assert_eq!(rows_of(&mut client, plain, &on_words).await, 3, "no word differs from its token");
    assert_eq!(rows_of(&mut client, split, &on_tokens).await, 3);
    assert_eq!(rows_of(&mut client, split, &on_words).await, 4, "the one sentence with a split, once");
    assert_eq!(rows_of(&mut client, split, &with(&["turbo-tagger:heads"])).await, 4);
    assert_eq!(rows_of(&mut client, marks, &on_tokens).await, 3, "each sentence once, with its full stop");
    let named = with(&["turbo-tagger:pos", "turbo-tagger:lemmas", "turbo-tagger:entities"]);
    assert_eq!(rows_of(&mut client, marks, &named).await, 5, "the entity head reads the tokens");
    assert_eq!(rows_of(&mut client, marks, &on_words).await, 5, "the two sentences with a full stop, once each");
    server.stop().await;
}
