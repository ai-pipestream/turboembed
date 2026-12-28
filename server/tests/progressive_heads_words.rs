//! The tagging heads over the syntactic words (#4476): when a request
//! runs the bundle's token split head, the part-of-speech, morphology,
//! lemma and dependency steps read `turbo:words` and write the
//! word-anchored layers. Each layer is compared field for field with the
//! tagger crate's readers of word sequences (`HeadRunner::decode`,
//! `DependencyParser::parse`, `Lemmatizer::lemmatize`), which are the
//! read a trainer makes of a treebank's words; a sentence the split head
//! leaves whole keeps the token read's answers bit for bit.

#![cfg(feature = "full")]

#[path = "progressive_heads/bundle.rs"]
mod bundle;
mod common;
#[path = "progressive_heads/harness.rs"]
mod harness;

use bundle::*;
use harness::*;
use serde_json::json;
use turbo::bundle::Bundle;
use turbo::head::TokenTagger;
use turbo::head::run::decode_tagger;
use turbo::manifest::WordPooling;
use turbo_analysis::{Document, Ix, Key, Layer as _, View};
use turbo_analysis_layers::{
    Dependencies, Lemmas, MorphFeatures, PosTags, Sentences, Tokens, WordDependencies, WordLemmas, WordPosTags, Words,
};
use turbo_tagger::multi::{word_forms, word_sequences};
use turbo_tagger::{DependencyParser, HeadRunner, Lemmatizer, WordEncoder};

/// Three sentences, a contraction in the first alone, a full stop after
/// the first two and no punctuation in the third, Unicode in two, each
/// read in several windows of `MAX_SEQ`.
const DOC: &str = "Zoë didn't answer the second question. Ann met Bob in São Paulo by the river. \
                   The quiet old dog slept by the river";

fn syntax_bundle(name: &str) -> turbo_scratch::Scratch {
    bundle(name, |m| {
        let h = heads();
        m["heads"] = json!([h[0].clone(), h[2].clone(), h[3].clone(), morph_head(), contraction_head()]);
    })
}

/// Each sentence's words (their indices and forms) of a served document.
fn sentences_of<'a>(doc: &'a Document, sentences: &Sentences) -> (Vec<Vec<usize>>, Vec<Vec<&'a str>>) {
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let (tokens, words) = (doc.get::<Tokens>().unwrap(), doc.get::<Words>().unwrap());
    let seqs =
        word_sequences(view.text(), tokens, words, &HeadRunner::sequences(view, tokens, Some(sentences)).unwrap())
            .unwrap();
    let forms = word_forms(view, tokens, words, &seqs);
    (seqs, forms)
}

/// Holds the served word-anchored layers of `doc` to the tagger crate's
/// readers of word sequences, field for field: each word tokenized on
/// its own by its form, as a trainer reads a treebank's words.
fn agrees_with_the_trainers_read(doc: &Document, dir: &std::path::Path, seqs: &[Vec<usize>], forms: &[Vec<&str>]) {
    let total: usize = seqs.iter().map(Vec::len).sum();
    let o = encoder_options(MAX_SEQ);
    let pos = doc.get::<WordPosTags>().unwrap();
    let want = HeadRunner::open(dir, None, PosTags::ID, &o).unwrap().decode(forms).unwrap();
    assert_eq!(pos.tags.len(), total);
    assert_eq!(pos.tags.iter().map(|t| u32::from(t.0)).collect::<Vec<_>>(), want.concat_tags());
    assert_eq!(pos.prob.as_deref(), Some(&want.iter().flat_map(|d| d.prob.clone()).collect::<Vec<_>>()[..]));

    let feats = doc.get::<MorphFeatures<Words>>().unwrap();
    let runner = HeadRunner::open(dir, Some("feats"), MorphFeatures::<Tokens>::ID, &o).unwrap();
    let labels = &runner.tagger().spec().labels;
    let want: Vec<&str> =
        runner.decode(forms).unwrap().concat_tags().into_iter().map(|t| labels[t as usize].as_str()).collect();
    assert_eq!(feats.feats.iter().collect::<Vec<_>>(), want);

    let lemmas = doc.get::<WordLemmas>().unwrap();
    let want = Lemmatizer::open(dir, None, &o).unwrap().lemmatize(forms).unwrap().concat();
    assert_eq!(lemmas.lemma.iter().collect::<Vec<_>>(), want);

    let deps = doc.get::<WordDependencies>().unwrap();
    let parser = DependencyParser::open(dir, None, &o).unwrap();
    let parses = parser.parse(forms).unwrap();
    let mut at = 0;
    for (seq, parse) in seqs.iter().zip(&parses) {
        for (k, &w) in seq.iter().enumerate() {
            assert_eq!(w, at, "the words of the sentences in order");
            let head = (parse.heads[k] > 0).then(|| Ix::<Words>::new(seq[parse.heads[k] as usize - 1] as u32));
            assert_eq!((deps.head[w], u32::from(deps.relation[w].0)), (head, parse.relations[k]), "word {w}");
            at += 1;
        }
    }
    assert_eq!(deps.relations.labels(), parser.relations().labels());
}

#[tokio::test]
async fn tagging_heads_read_the_split_words_as_a_trainer_reads_a_treebank() {
    let dir = syntax_bundle("words-syntax");
    let (server, mut client) = serve_models(vec![model(&dir, "syntax", MAX_SEQ)]).await;
    let events = run(&mut client, request(DOC, "annotate-v1", &[])).await;
    let complete = complete(&events);
    let listed: Vec<String> = layers(complete).into_iter().map(|(layer, _)| layer).collect();
    assert_eq!(
        listed,
        [
            "turbo:dependencies<turbo:words>",
            "turbo:feats<turbo:words>",
            "turbo:lemmas<turbo:words>",
            "turbo:pos<turbo:words>",
            "turbo:sentences",
            "turbo:structure",
            "turbo:tokens",
            "turbo:words",
        ],
        "every tagging layer is on the words and none on the tokens"
    );
    let doc = document(complete);
    let sentences = doc.get::<Sentences>().unwrap();
    let (seqs, forms) = sentences_of(&doc, sentences);
    assert_eq!(forms[0], ["Zoë", "did", "n't", "answer", "the", "second", "question", "."]);
    assert_eq!(forms[1], ["Ann", "met", "Bob", "in", "São", "Paulo", "by", "the", "river", "."]);
    assert_eq!(forms[2], ["The", "quiet", "old", "dog", "slept", "by", "the", "river"]);
    assert_eq!(seqs.len(), 3);
    let total: usize = seqs.iter().map(Vec::len).sum();

    agrees_with_the_trainers_read(&doc, &dir, &seqs, &forms);
    let pos = doc.get::<WordPosTags>().unwrap();
    offsets_agree(complete, DOC);

    // Without the split step the same heads read the tokens, as before:
    // `didn't` is one row, the two full stops are none, and the layers
    // are the token-anchored ones.
    let steps = ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", "turbo-tagger:pos", "turbo-tagger:lemmas"];
    let events = run(&mut client, request(DOC, "", &steps)).await;
    let on_tokens = document(harness::complete(&events));
    assert!(on_tokens.get::<Words>().is_none() && on_tokens.get::<WordPosTags>().is_none());
    let token_pos = on_tokens.get::<PosTags>().unwrap();
    assert_eq!(token_pos.tags.len(), total - 3);
    assert_eq!(on_tokens.get::<Lemmas>().unwrap().lemma.len(), total - 3);
    assert!(on_tokens.get::<Dependencies<Tokens>>().is_none());
    // The sentence with no split and no mark is read once: its words are
    // its tokens, and the answers are the token read's bits.
    let ahead = seqs[0].len() + seqs[1].len();
    assert_eq!(pos.tags[ahead..], token_pos.tags[ahead - 3..]);
    assert_eq!(pos.prob.as_ref().unwrap()[ahead..], token_pos.prob.as_ref().unwrap()[ahead - 3..]);
    server.stop().await;
}

/// Four sentences, each a paragraph, a contraction and a full stop in the
/// second and in the fourth and no punctuation in the others: the
/// sentences read again by their words are not the first ones.
const LATER: &str = "Ann met Bob in São Paulo by the river\n\nZoë didn't answer the second question.\n\n\
                     The quiet old dog slept by the river\n\nBob didn't walk the old dog.";

#[tokio::test]
async fn a_split_in_a_later_sentence_is_read_at_its_own_sentence() {
    let dir = syntax_bundle("words-later");
    let (server, mut client) = serve_models(vec![model(&dir, "syntax", MAX_SEQ)]).await;
    let events = run(&mut client, request(LATER, "annotate-v1", &[])).await;
    let complete = complete(&events);
    let doc = document(complete);
    let (seqs, forms) = sentences_of(&doc, doc.get::<Sentences>().unwrap());
    assert_eq!(seqs.len(), 4);
    assert_eq!(forms[1][..3], ["Zoë", "did", "n't"]);
    assert_eq!(forms[3], ["Bob", "did", "n't", "walk", "the", "old", "dog", "."]);
    assert_eq!(forms[2], ["The", "quiet", "old", "dog", "slept", "by", "the", "river"]);
    // Sentences 1 and 3 are read again by their words and sentences 0
    // and 2 keep the token read: every row is the trainer's read of its
    // own sentence, whichever read it came from.
    agrees_with_the_trainers_read(&doc, &dir, &seqs, &forms);
    offsets_agree(complete, LATER);
    server.stop().await;
}

trait Tags {
    fn concat_tags(&self) -> Vec<u32>;
}

impl Tags for Vec<turbo_tagger::annotate::Decoded> {
    fn concat_tags(&self) -> Vec<u32> {
        self.iter().flat_map(|d| d.tags.iter().copied()).collect()
    }
}

#[tokio::test]
async fn under_a_learned_sentence_head_the_words_are_read_over_the_whole_view() {
    let dir = bundle("words-whole", |m| m["heads"] = json!([heads()[0].clone(), sentence_head(), contraction_head()]));
    let (server, mut client) = serve_models(vec![model(&dir, "whole", MAX_SEQ)]).await;
    let events = run(&mut client, request(DOC, "annotate-v1", &[])).await;
    let complete = complete(&events);
    let doc = document(complete);
    let sentences = doc.get::<Sentences>().unwrap();
    let (seqs, forms) = sentences_of(&doc, sentences);
    let all: Vec<&str> = forms.concat();
    assert_eq!(all[..3], ["Zoë", "did", "n't"]);

    // One sequence of every word of the view, then each learned
    // sentence's slice of it: the plan the token read follows.
    let o = encoder_options(MAX_SEQ);
    let whole = WordEncoder::open(&dir, &o).unwrap().features(std::slice::from_ref(&all), WordPooling::Mean).unwrap();
    let hidden = whole[0].len() / all.len();
    let sliced: Vec<Vec<f32>> =
        seqs.iter().map(|s| whole[0][s[0] * hidden..(s[s.len() - 1] + 1) * hidden].to_vec()).collect();
    let tagger = TokenTagger::load(&Bundle::open(&dir).unwrap(), "pos").unwrap();
    let want = decode_tagger(&tagger, &sliced, &forms).unwrap();
    let pos = doc.get::<WordPosTags>().unwrap();
    assert_eq!(pos.tags.iter().map(|t| u32::from(t.0)).collect::<Vec<_>>(), want.concat_tags());
    assert_eq!(pos.prob.as_deref(), Some(&want.iter().flat_map(|d| d.prob.clone()).collect::<Vec<_>>()[..]));
    assert!(doc.get::<PosTags>().is_none());
    offsets_agree(complete, DOC);
    server.stop().await;
}
