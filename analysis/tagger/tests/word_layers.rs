//! The word-anchored layers a bundle's tagging heads write over the
//! syntactic words (#4476), on the small BERT in testdata with its seeded
//! heads: the words of each sentence, a split word read by its own form
//! as a treebank word is in training, and the refusal of a layer asked
//! over the other unit.

mod common;

use std::sync::Arc;

use common::*;
use turbo::manifest::WordPooling;
use turbo_analysis::{Annotator, Document, IxRange, Key, View};
use turbo_analysis_embed::EncoderOptions;
use turbo_analysis_layers::{Dependencies, Lemmas, PosTags, Tokens, WordDependencies, WordLemmas, WordPosTags, Words};
use turbo_tagger::annotate::open_words;
use turbo_tagger::multi::{Head, Input, Outputs, word_forms, word_sequences};
use turbo_tagger::{DependencyParser, Lemmatizer, MultiTask, PosTagger};

type OnWords = (WordPosTags, WordDependencies, WordLemmas);

/// One word a token, but for the tokens `split` names, each by its words.
fn split(text: &str, tokens: &Tokens, split: &[(&str, &[&str])]) -> Words {
    let lists: Vec<Vec<String>> = text
        .split(' ')
        .map(|t| match split.iter().find(|(token, _)| *token == t) {
            Some((_, words)) => words.iter().map(|w| (*w).to_owned()).collect(),
            None => vec![t.to_owned()],
        })
        .collect();
    Words::from_splits(text, tokens, &lists).unwrap()
}

#[test]
fn each_sentence_holds_the_words_of_its_tokens() {
    let text = "Ann didn't go . Bob del rio";
    let toks = tokens(text);
    let words = split(text, &toks, &[("didn't", &["did", "n't"]), ("del", &["de", "el"])]);
    let seqs = word_sequences(&words, &[vec![0, 1, 2, 3], vec![4, 5, 6]]).unwrap();
    assert_eq!(seqs, [vec![0, 1, 2, 3, 4], vec![5, 6, 7, 8]]);
    let doc = Document::new(text);
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    // A word that tiles its token is read by its bytes, a fused one by
    // its explicit form.
    assert_eq!(
        word_forms(view, &toks, &words, &seqs),
        [vec!["Ann", "did", "n't", "go", "."], vec!["Bob", "de", "el", "rio"]]
    );
    // Words that split nothing are the tokens, index for index.
    let same = Words::from_tokens(&toks);
    assert_eq!(word_sequences(&same, &[vec![0, 1, 2, 3], vec![4, 5, 6]]).unwrap(), [vec![0, 1, 2, 3], vec![4, 5, 6]]);
}

#[test]
fn words_no_sentence_can_hold_are_refused_by_name() {
    let text = "Ann met Bob . The dog";
    let toks = tokens(text);
    let words = Words::from_tokens(&toks);
    let refused = |words: &Words, seqs: &[Vec<usize>]| word_sequences(words, seqs).unwrap_err();
    assert_eq!(refused(&words, &[vec![0, 1, 2, 3]]), "a word lies outside every sentence");
    assert_eq!(refused(&words, &[vec![0, 1, 3], vec![4, 5]]), "a sentence whose tokens are not a run of the view's");
    assert_eq!(refused(&words, &[vec![0, 1, 2, 3], vec![]]), "an empty sentence");
    // A multiword unit over the last token of one sentence and the first
    // of the next belongs to neither.
    let mut crossing = Words::new();
    for (a, b) in [(0, 1), (1, 2), (2, 3), (3, 5), (5, 6)] {
        crossing.push_word(IxRange::new(a, b), None, None);
    }
    assert_eq!(refused(&crossing, &[vec![0, 1, 2, 3], vec![4, 5]]), "a word crosses a sentence boundary");
}

/// The poolings the heads read, in first-asked order, as `MultiTask`
/// collects them.
fn poolings(heads: &[Head]) -> Vec<WordPooling> {
    let mut out = Vec::new();
    for p in heads.iter().flat_map(Head::poolings) {
        if !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

#[test]
fn a_split_word_is_read_by_its_own_form_and_each_layer_names_its_unit() {
    let dir = bundle("word-layers", |_| {});
    let o = EncoderOptions::default();
    // `walked` is two words; the reference text holds them as two tokens.
    let (text, as_tokens) = ("Ann walked the old dog .", "Ann walk ed the old dog .");
    let doc = Document::new(text);
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let toks = tokens(text);
    let words = split(text, &toks, &[("walked", &["walk", "ed"])]);
    assert_eq!(words.tokens.len(), toks.spans.len() + 1);

    let multi = MultiTask::<OnWords>::open(&dir, &[None; 3], &o).unwrap();
    let pools = poolings(multi.heads());
    let seqs = word_sequences(&words, &[(0..toks.spans.len()).collect()]).unwrap();
    let forms = word_forms(view, &toks, &words, &seqs);
    let features = Arc::new(open_words(&dir, &o, 1).unwrap().features_pooled(&forms, &pools).unwrap());
    let input = Input::of_words(view, &toks, &words, seqs, pools.clone(), Arc::clone(&features));
    let (pos, deps, lemmas) = OnWords::write(multi.heads(), &input).unwrap();

    // The same forms as the tokens of another text, by the single-head
    // annotators: every row of a word layer is that token's row.
    let ref_doc = Document::new(as_tokens);
    let ref_view = ref_doc.require(&Key::<View>::DEFAULT).unwrap();
    let ref_toks = tokens(as_tokens);
    let (p,) = PosTagger::open(&dir, None, &o).unwrap().annotate((ref_view, &ref_toks, None, None)).unwrap();
    let (d,) = DependencyParser::open(&dir, None, &o).unwrap().annotate((ref_view, &ref_toks, None, None)).unwrap();
    let (l,) = Lemmatizer::open(&dir, None, &o).unwrap().annotate((ref_view, &ref_toks, None, None)).unwrap();
    assert_eq!(pos.tags.len(), 7);
    assert_eq!((&pos.tags, &pos.prob), (&p.tags, &p.prob));
    let word_heads: Vec<Option<usize>> = deps.head.iter().map(|h| h.map(|i| i.get())).collect();
    let token_heads: Vec<Option<usize>> = d.head.iter().map(|h| h.map(|i| i.get())).collect();
    assert_eq!((word_heads, &deps.relation), (token_heads, &d.relation));
    let strs = |l: &turbo_analysis_layers::Strs| l.iter().map(str::to_owned).collect::<Vec<_>>();
    assert_eq!(strs(&lemmas.lemma), strs(&l.lemma));

    // A word layer asked of a read of the tokens is refused by its name,
    // and so is a token layer asked of a read of the words.
    let err = multi.annotate((view, &toks, None, None)).unwrap_err().to_string();
    assert!(err.contains("is written over the words, the read is of the tokens"), "{err}");
    assert!(err.contains("turbo:words"), "{err}");
    let on_tokens = MultiTask::<(PosTags, Dependencies<Tokens>, Lemmas)>::open(&dir, &[None; 3], &o).unwrap();
    let input = Input::of_words(view, &toks, &words, input.seqs.clone(), pools, features);
    let err = <(PosTags, Dependencies<Tokens>, Lemmas)>::write(on_tokens.heads(), &input).err().unwrap();
    assert!(err.contains("is written over the tokens, the read is of the words"), "{err}");
}
