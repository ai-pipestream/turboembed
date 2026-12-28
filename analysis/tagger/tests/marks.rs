//! Heads trained on a treebank's words read a sentence with the
//! punctuation its search tokens leave out, and the layers on the tokens
//! leave the marks' rows out. A layer is the same whichever other heads
//! run beside its own, a head trained on something else reads the tokens
//! alone, and heads that read the same words share one encoder read.

mod common;

use common::*;
use serde_json::json;
use turbo_analysis::{Annotator, Document, Ix, Key, Span, Spans, View, ViewId};
use turbo_analysis_embed::EncoderOptions;
use turbo_analysis_layers::{Dependencies, Entities, Lemmas, MorphFeatures, PosTags, Tokens};
use turbo_tagger::annotate::HeadRunner;
use turbo_tagger::{DependencyParser, EntityTagger, Lemmatizer, MultiTask, PosTagger};

const DOC: &str = "Ann met Bob, fed the dog and slept. Bob slept";

/// The two sentences of [`DOC`] as a treebank has them. The second holds
/// no mark, so its words are its tokens.
const SENTENCES: [&[&str]; 2] =
    [&["Ann", "met", "Bob", ",", "fed", "the", "dog", "and", "slept", "."], &["Bob", "slept"]];

fn is_token(word: &&&str) -> bool {
    word.contains(char::is_alphanumeric)
}

/// The search tokens of [`DOC`], in its two sentences.
fn search_tokens() -> Tokens {
    let mut toks = Tokens { spans: Spans::new(ViewId::SOURCE), sentence: None };
    let (mut at, mut of) = (0, Vec::new());
    for (s, words) in SENTENCES.iter().enumerate() {
        for word in words.iter().filter(is_token) {
            let start = at + DOC[at..].find(word).unwrap();
            at = start + word.len();
            toks.spans.push(Span::new(start as u32, at as u32));
            of.push(Ix::new(s as u32));
        }
    }
    toks.sentence = Some(of);
    toks
}

/// The items of the tokens among the items of [`SENTENCES`]' words.
fn of_tokens<T: Clone>(per_word: &[Vec<T>]) -> Vec<T> {
    let rows = SENTENCES.iter().zip(per_word).flat_map(|(words, items)| words.iter().zip(items));
    rows.filter(|(word, _)| is_token(word)).map(|(_, item)| item.clone()).collect()
}

/// The small bundle with a morphology head beside its four.
fn five_heads(name: &str) -> turbo_scratch::Scratch {
    bundle(name, |m| {
        m["heads"].as_array_mut().unwrap().push(json!({
            "name": "feats", "layer": "turboembed:feats", "kind": "HEAD_TOKEN_TAGGER",
            "labels": ["_", "Number=Sing", "Number=Plur", "Tense=Past"], "scheme": "SCHEME_TAGS",
            "word_pooling": "WORD_POOLING_MEAN", "decode": "DECODE_ARGMAX", "artifact": "weights-f32",
            "tensor_prefix": "heads.feats"
        }));
    })
}

/// One row a run in narrow windows, and the defaults.
fn options() -> [EncoderOptions; 2] {
    [EncoderOptions::default(), EncoderOptions { max_seq: 8, max_batch: 1, ..EncoderOptions::default() }]
}

fn strings<'a>(items: impl Iterator<Item = &'a str>) -> Vec<String> {
    items.map(str::to_owned).collect()
}

/// Tags, morphology and lemmas are the ones the heads give the sentences
/// as the treebank writes them, without the rows of the marks.
#[test]
fn the_syntax_heads_read_the_marks_and_write_the_tokens() {
    let dir = five_heads("marks-read");
    let doc = Document::new(DOC);
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let toks = search_tokens();
    let written = SENTENCES.map(<[&str]>::to_vec);
    for o in options() {
        let run = |name: &str, layer: &str| {
            let run = HeadRunner::open(&dir, Some(name), layer, &o).unwrap();
            let decoded = run.decode(&written).unwrap();
            let labels: Vec<Vec<String>> = decoded
                .iter()
                .map(|d| d.tags.iter().map(|&t| run.tagger().spec().labels[t as usize].clone()).collect())
                .collect();
            (of_tokens(&labels), of_tokens(&decoded.iter().map(|d| d.prob.clone()).collect::<Vec<_>>()))
        };
        let (tags, prob) = run("pos", "turboembed:pos");
        let (pos,) = PosTagger::open(&dir, None, &o).unwrap().annotate((view, &toks, None, None)).unwrap();
        assert_eq!(strings(pos.tags.iter().map(|&t| pos.tagset.label(t))), tags);
        assert_eq!(pos.prob, Some(prob));

        let lemmatizer = Lemmatizer::open(&dir, None, &o).unwrap();
        let (lemmas,) = lemmatizer.annotate((view, &toks, None, None)).unwrap();
        assert_eq!(strings(lemmas.lemma.iter()), of_tokens(&lemmatizer.lemmatize(&written).unwrap()));

        let multi = MultiTask::<(MorphFeatures<Tokens>,)>::open(&dir, &[None], &o).unwrap();
        let (feats,) = multi.annotate((view, &toks, None, None)).unwrap();
        assert_eq!(strings(feats.feats.iter()), run("feats", "turboembed:feats").0);
    }
}

/// A layer does not depend on the layers written beside it, and the
/// entity head, trained on running tokens, keeps reading those.
#[test]
fn a_layer_is_the_same_beside_every_other() {
    type All = (PosTags, MorphFeatures<Tokens>, Entities, Dependencies<Tokens>, Lemmas);
    let dir = five_heads("marks-beside");
    let doc = Document::new(DOC);
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let toks = search_tokens();
    for o in options() {
        let all = MultiTask::<All>::open(&dir, &[None; 5], &o).unwrap();
        let (pos, feats, entities, deps, lemmas) = all.annotate((view, &toks, None, None)).unwrap();
        let syntax = MultiTask::<(Lemmas, PosTags)>::open(&dir, &[None; 2], &o).unwrap();
        let (some_lemmas, some_pos) = syntax.annotate((view, &toks, None, None)).unwrap();
        let (tagged,) = PosTagger::open(&dir, None, &o).unwrap().annotate((view, &toks, None, None)).unwrap();
        for other in [&some_pos, &tagged] {
            assert_eq!((&pos.tags, &pos.prob), (&other.tags, &other.prob));
        }
        let (lemmatized,) = Lemmatizer::open(&dir, None, &o).unwrap().annotate((view, &toks, None, None)).unwrap();
        for other in [&some_lemmas, &lemmatized] {
            assert_eq!(strings(lemmas.lemma.iter()), strings(other.lemma.iter()));
        }
        let alone = MultiTask::<(MorphFeatures<Tokens>,)>::open(&dir, &[None], &o).unwrap();
        let (alone,) = alone.annotate((view, &toks, None, None)).unwrap();
        assert_eq!(strings(feats.feats.iter()), strings(alone.feats.iter()));
        let (parsed,) = DependencyParser::open(&dir, None, &o).unwrap().annotate((view, &toks, None, None)).unwrap();
        assert_eq!((&deps.head, &deps.relation), (&parsed.head, &parsed.relation));

        let tagger = EntityTagger::open(&dir, None, &o).unwrap();
        let (named,) = tagger.annotate((view, &toks, None, None)).unwrap();
        assert_eq!((&entities.tokens, &entities.kind, &entities.score), (&named.tokens, &named.kind, &named.score));
        let by_tokens = SENTENCES.map(|s| s.iter().filter(is_token).copied().collect::<Vec<&str>>());
        let runner = HeadRunner::open(&dir, Some("ner"), "turboembed:entities", &o).unwrap();
        let spans: usize =
            runner.decode(&by_tokens).unwrap().iter().map(|d| runner.tagger().spans(&d.tags).unwrap().len()).sum();
        assert_eq!(named.spans.len(), spans);
    }
}

/// The syntax heads share one read of the sentences, marks included, and
/// the tokens are read beside it only for a head that reads them.
#[test]
fn heads_that_read_the_same_words_share_the_read() {
    let dir = five_heads("marks-rows");
    let doc = Document::new(DOC);
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let toks = search_tokens();
    type Syntax = (PosTags, MorphFeatures<Tokens>, Dependencies<Tokens>, Lemmas);
    // A row a sentence.
    let o = EncoderOptions::default();
    let syntax = MultiTask::<Syntax>::open(&dir, &[None; 4], &o).unwrap();
    syntax.annotate((view, &toks, None, None)).unwrap();
    assert_eq!(syntax.rows(), 2);
    let names = MultiTask::<(PosTags, Entities)>::open(&dir, &[None; 2], &o).unwrap();
    names.annotate((view, &toks, None, None)).unwrap();
    assert_eq!(names.rows(), 3, "both sentences by their tokens, and the one with marks by its words");
}
