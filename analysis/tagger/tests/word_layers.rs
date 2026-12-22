//! The word-anchored layers a bundle's tagging heads write over the
//! syntactic words (#4476), on the small BERT in testdata with its seeded
//! heads: the words of each sentence, a split word read by its own form
//! as a treebank word is in training, the punctuation the tokens leave
//! out read as the words a treebank has (#4495), and the refusal of a
//! layer asked over the other unit.

mod common;

use std::sync::Arc;

use common::*;
use turbo::manifest::WordPooling;
use turbo_analysis::{Annotator, Document, Ix, IxRange, Key, Span, Spans, View, ViewId};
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
    let seqs = word_sequences(text, &toks, &words, &[vec![0, 1, 2, 3], vec![4, 5, 6]]).unwrap();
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
    let seqs = word_sequences(text, &toks, &same, &[vec![0, 1, 2, 3], vec![4, 5, 6]]).unwrap();
    assert_eq!(seqs, [vec![0, 1, 2, 3], vec![4, 5, 6]]);
}

#[test]
fn words_no_sentence_can_hold_are_refused_by_name() {
    let text = "Ann met Bob . The dog";
    let toks = tokens(text);
    let words = Words::from_tokens(&toks);
    let refused = |words: &Words, seqs: &[Vec<usize>]| word_sequences(text, &toks, words, seqs).unwrap_err();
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

/// The tokens a search tokenizer writes: `forms` where each comes next
/// in `text`, and none for the punctuation between them.
fn search_tokens(text: &str, forms: &[&str]) -> Tokens {
    let mut spans = Spans::new(ViewId::SOURCE);
    let mut from = 0;
    for form in forms {
        let start = from + text[from..].find(form).unwrap();
        from = start + form.len();
        spans.push(Span::new(start as u32, from as u32));
    }
    Tokens { spans, sentence: None }
}

#[test]
fn punctuation_the_tokens_leave_out_is_read_as_a_treebank_word() {
    let dir = bundle("word-marks", |_| {});
    let o = EncoderOptions::default();
    // Two sentences of search tokens; the reference text holds every
    // mark as a token, as a treebank does.
    let (text, as_tokens) = ("Ann walked, the dog ran. \"Bob\" sat.", "Ann walk ed , the dog ran . \" Bob \" sat .");
    let doc = Document::new(text);
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let toks = search_tokens(text, &["Ann", "walked", "the", "dog", "ran", "Bob", "sat"]);
    let mut lists: Vec<Vec<String>> = toks.spans.iter().map(|(_, s)| vec![text[s.range()].to_owned()]).collect();
    lists[1] = vec!["walk".into(), "ed".into()];
    let words = Words::from_splits_and_marks(text, &toks, &lists).unwrap();

    // The full stop ends the first sentence, the quotation mark that
    // touches `Bob` opens the second.
    let seqs = word_sequences(text, &toks, &words, &[vec![0, 1, 2, 3, 4], vec![5, 6]]).unwrap();
    // A sentence of tokens the view does not hold is refused, not read.
    let past = word_sequences(text, &toks, &words, &[vec![0, 1, 2, 3, 4, 5, 6], vec![7]]).unwrap_err();
    assert!(past.contains("outside the tokens"), "{past}");
    let forms = word_forms(view, &toks, &words, &seqs);
    assert_eq!(forms, [vec!["Ann", "walk", "ed", ",", "the", "dog", "ran", "."], vec!["\"", "Bob", "\"", "sat", "."]]);

    let multi = MultiTask::<OnWords>::open(&dir, &[None; 3], &o).unwrap();
    let pools = poolings(multi.heads());
    let features = Arc::new(open_words(&dir, &o, 1).unwrap().features_pooled(&forms, &pools).unwrap());
    let input = Input::of_words(view, &toks, &words, seqs, pools, features);
    let (pos, deps, lemmas) = OnWords::write(multi.heads(), &input).unwrap();

    // The same forms as the tokens of the reference text, a sentence at a
    // time: every row of a word layer is that token's row, the marks' too.
    let ref_doc = Document::new(as_tokens);
    let ref_view = ref_doc.require(&Key::<View>::DEFAULT).unwrap();
    let mut ref_toks = tokens(as_tokens);
    ref_toks.sentence = Some((0..13).map(|i| Ix::new(u32::from(i >= 8))).collect());
    let (p,) = PosTagger::open(&dir, None, &o).unwrap().annotate((ref_view, &ref_toks, None, None)).unwrap();
    let (d,) = DependencyParser::open(&dir, None, &o).unwrap().annotate((ref_view, &ref_toks, None, None)).unwrap();
    let (l,) = Lemmatizer::open(&dir, None, &o).unwrap().annotate((ref_view, &ref_toks, None, None)).unwrap();
    assert_eq!(pos.tags.len(), 13);
    assert_eq!((&pos.tags, &pos.prob), (&p.tags, &p.prob));
    let word_heads: Vec<Option<usize>> = deps.head.iter().map(|h| h.map(|i| i.get())).collect();
    let token_heads: Vec<Option<usize>> = d.head.iter().map(|h| h.map(|i| i.get())).collect();
    assert_eq!((word_heads, &deps.relation), (token_heads, &d.relation));
    let strs = |l: &turbo_analysis_layers::Strs| l.iter().map(str::to_owned).collect::<Vec<_>>();
    assert_eq!(strs(&lemmas.lemma), strs(&l.lemma));
    // The full stop of each sentence has a row of its own in each layer.
    assert!(words.is_mark(Ix::new(7)) && words.is_mark(Ix::new(12)));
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
    let seqs = word_sequences(text, &toks, &words, &[(0..toks.spans.len()).collect()]).unwrap();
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
