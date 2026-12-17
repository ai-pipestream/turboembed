//! The CoNLL-U exporter on documents whose annotation columns are
//! anchored to tokens while a words layer is present (#4476): the rows
//! follow the units the columns describe, and a column is never left
//! empty because its layer is on the other units.

use turbo_analysis::{Document, Ix, IxRange, Key, Provenance, Span, Spans, TagSet, ViewId};
use turbo_analysis_layers::{
    Dependencies, Lemmas, MorphFeatures, PosTags, Sentences, Strs, Tokens, WordLemmas, WordPosTags, Words,
};
use turbo_formats::doc_export::{ConlluFormatter, DocumentFormatter, ExportOffsetMode, FormatExportError};

const TEXT: &str = "She didn't answer.";

fn strs(items: &[&str]) -> Strs {
    let mut out = Strs::default();
    for item in items {
        out.push(item);
    }
    out
}

fn add<L: turbo_analysis::Layer>(doc: &mut Document, layer: L) {
    doc.add(&Key::DEFAULT, layer, Provenance::by("test")).unwrap();
}

/// `She`, `didn't` and `answer` as search tokens (no token for the full
/// stop), one sentence.
fn tokenized() -> Document {
    let mut doc = Document::new(TEXT);
    let mut sentences = Spans::<Sentences>::new(ViewId::SOURCE);
    sentences.push(Span::new(0, TEXT.len() as u32));
    add(&mut doc, Sentences { spans: sentences });
    let mut spans = Spans::<Tokens>::new(ViewId::SOURCE);
    for (start, end) in [(0, 3), (4, 10), (11, 17)] {
        spans.push(Span::new(start, end));
    }
    add(&mut doc, Tokens { spans, sentence: Some(vec![Ix::new(0); 3]) });
    doc
}

/// The layers a bundle's heads write when they read the tokens.
fn token_columns(doc: &mut Document) {
    let upos = TagSet::new("upos", &["PRON", "AUX", "VERB"]);
    let tags = ["PRON", "AUX", "VERB"].map(|l| upos.tag(l).unwrap()).to_vec();
    add(doc, PosTags { tagset: upos, tags, prob: None });
    add(doc, Lemmas { lemma: strs(&["she", "didnot", "answer"]) });
    add(doc, MorphFeatures::<Tokens>::new(strs(&["Case=Nom", "_", "VerbForm=Inf"])));
    let deprel = TagSet::new("deprel", &["nsubj", "aux", "root"]);
    let relation = ["nsubj", "aux", "root"].map(|l| deprel.tag(l).unwrap()).to_vec();
    add(
        doc,
        Dependencies::<Tokens> { head: vec![Some(Ix::new(2)), Some(Ix::new(2)), None], relation, relations: deprel },
    );
}

/// The words a split head writes: `didn't` as `did` and `n't`.
fn split_words() -> Words {
    let mut words = Words::new();
    words.push_token(Ix::new(0));
    words.push_word(IxRange::new(1, 2), None, Some(Span::new(4, 7)));
    words.push_word(IxRange::new(1, 2), None, Some(Span::new(7, 10)));
    words.push_token(Ix::new(2));
    words
}

fn conllu(doc: &Document) -> Result<String, FormatExportError> {
    ConlluFormatter.format_to_string("", doc, ExportOffsetMode::Utf8)
}

const TOKEN_ROWS: &str = "# sent_id = 1\n\
     # text = She didn't answer.\n\
     1\tShe\tshe\tPRON\t_\tCase=Nom\t3\tnsubj\t_\t_\n\
     2\tdidn't\tdidnot\tAUX\t_\t_\t3\taux\t_\t_\n\
     3\tanswer\tanswer\tVERB\t_\tVerbForm=Inf\t0\troot\t_\t_\n\n";

#[test]
fn token_columns_are_written_when_the_words_split_nothing() {
    let mut doc = tokenized();
    token_columns(&mut doc);
    let words = Words::from_tokens(doc.get::<Tokens>().unwrap());
    add(&mut doc, words);
    assert_eq!(conllu(&doc).unwrap(), TOKEN_ROWS);
}

#[test]
fn token_columns_are_written_a_token_a_row_when_the_words_split_a_token() {
    let mut doc = tokenized();
    token_columns(&mut doc);
    add(&mut doc, split_words());
    // Nothing describes `did` and `n't`, so the rows are the tokens the
    // columns describe, with no multiword range line.
    assert_eq!(conllu(&doc).unwrap(), TOKEN_ROWS);
}

#[test]
fn words_with_no_columns_keep_their_word_rows() {
    let mut doc = tokenized();
    add(&mut doc, split_words());
    let out = conllu(&doc).unwrap();
    assert!(out.contains("2-3\tdidn't\t_\t_\t_\t_\t_\t_\t_\t_\n"), "{out}");
    assert!(out.contains("2\tdid\t_\t_\t_\t_\t_\t_\t_\t_\n"), "{out}");
    assert!(out.contains("3\tn't\t_\t_\t_\t_\t_\t_\t_\t_\n"), "{out}");
}

#[test]
fn words_that_are_their_tokens_keep_their_own_forms_beside_token_columns() {
    // One word a token, the word of `didn't` under a form of its own:
    // the rows stay the words and the token columns fill them.
    let mut doc = tokenized();
    token_columns(&mut doc);
    let mut words = Words::new();
    words.push_token(Ix::new(0));
    words.push_word(IxRange::new(1, 2), Some("did_not"), None);
    words.push_token(Ix::new(2));
    add(&mut doc, words);
    assert_eq!(conllu(&doc).unwrap(), TOKEN_ROWS.replace("2\tdidn't\t", "2\tdid_not\t"));
}

fn refused(doc: &Document) -> String {
    match conllu(doc).unwrap_err() {
        FormatExportError::InvalidData(detail) => detail,
        other => panic!("{other:?}"),
    }
}

#[test]
fn the_refusal_names_the_word_that_is_not_its_token() {
    // A word over two tokens, and a word that is a later token alone:
    // each is named by what it is.
    for (ranges, labels, named) in [
        (
            &[(0, 1), (1, 3)][..],
            &["PRON", "VERB"][..],
            "word 1 (\"didn't answer\") is tokens 1 to 2, not token 1 alone",
        ),
        (&[(0, 1), (2, 3)][..], &["PRON", "VERB"][..], "word 1 (\"answer\") is token 2, not token 1 alone"),
    ] {
        let mut doc = tokenized();
        add(&mut doc, Lemmas { lemma: strs(&["she", "didnot", "answer"]) });
        let mut words = Words::new();
        for &(start, end) in ranges {
            words.push_word(IxRange::new(start, end), None, None);
        }
        add(&mut doc, words);
        word_tags(&mut doc, labels);
        let detail = refused(&doc);
        assert!(detail.starts_with("conllu: turbo:lemmas is anchored to turbo:tokens while"), "{detail}");
        assert!(detail.contains(named), "{named} in {detail}");
    }
}

fn word_tags(doc: &mut Document, labels: &[&str]) {
    let upos = TagSet::new("upos", &["PRON", "AUX", "PART", "VERB"]);
    let tags = labels.iter().map(|l| upos.tag(l).unwrap()).collect();
    add(doc, WordPosTags { tagset: upos, tags, prob: None });
}

#[test]
fn a_token_column_beside_word_columns_fills_words_that_are_their_token() {
    let mut doc = tokenized();
    add(&mut doc, Lemmas { lemma: strs(&["she", "didnot", "answer"]) });
    let words = Words::from_tokens(doc.get::<Tokens>().unwrap());
    add(&mut doc, words);
    word_tags(&mut doc, &["PRON", "AUX", "VERB"]);
    let out = conllu(&doc).unwrap();
    assert!(out.contains("2\tdidn't\tdidnot\tAUX\t_\t_\t_\t_\t_\t_\n"), "{out}");
}

#[test]
fn a_token_column_beside_word_columns_is_refused_by_name_when_a_token_is_split() {
    let mut doc = tokenized();
    add(&mut doc, Lemmas { lemma: strs(&["she", "didnot", "answer"]) });
    add(&mut doc, split_words());
    word_tags(&mut doc, &["PRON", "AUX", "PART", "VERB"]);
    assert_eq!(
        refused(&doc),
        "conllu: turbo:lemmas is anchored to turbo:tokens while another column is anchored to turbo:words, and \
         word 2 (\"n't\") is one of the words of token 1, not token 2 alone: anchor every column to the same units"
    );

    // The same words with their own lemmas are written.
    let mut doc = tokenized();
    add(&mut doc, split_words());
    word_tags(&mut doc, &["PRON", "AUX", "PART", "VERB"]);
    add(&mut doc, WordLemmas { lemma: strs(&["she", "do", "not", "answer"]) });
    let out = conllu(&doc).unwrap();
    assert!(out.contains("2\tdid\tdo\tAUX\t"), "{out}");
    assert!(out.contains("3\tn't\tnot\tPART\t"), "{out}");
}
