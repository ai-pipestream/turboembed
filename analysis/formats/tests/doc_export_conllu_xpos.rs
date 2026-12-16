//! The CoNLL-U exporter's XPOS column (#4477): a language's own tags,
//! held in the `xpos` instance of the part-of-speech layer beside the
//! universal tags of the default instance, fill column 5, on the tokens
//! and on the syntactic words.

use turbo_analysis::{Document, Ix, IxRange, Key, Provenance, Span, Spans, TagSet, ViewId};
use turbo_analysis_layers::{PosTags, Sentences, Tokens, WordPosTags, Words, XPOS_INSTANCE};
use turbo_formats::doc_export::{ConlluFormatter, DocumentFormatter, ExportOffsetMode, FormatExportError};

const TEXT: &str = "Dogs don't bark.";

/// `Dogs`, `don't`, `bark` and the full stop, in one sentence.
fn document() -> Document {
    let mut doc = Document::new(TEXT);
    let mut sentences = Spans::<Sentences>::new(ViewId::SOURCE);
    sentences.push(Span::new(0, TEXT.len() as u32));
    doc.add(&Key::DEFAULT, Sentences { spans: sentences }, Provenance::by("test")).unwrap();
    let mut spans = Spans::<Tokens>::new(ViewId::SOURCE);
    for (start, end) in [(0, 4), (5, 10), (11, 15), (15, 16)] {
        spans.push(Span::new(start, end));
    }
    doc.add(&Key::DEFAULT, Tokens { spans, sentence: None }, Provenance::by("test")).unwrap();
    doc
}

fn tags(set: &str, labels: &[&str]) -> (std::sync::Arc<TagSet>, Vec<turbo_analysis::Tag>) {
    let mut distinct: Vec<&str> = labels.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    let set = TagSet::new(set, &distinct);
    let tags = labels.iter().map(|l| set.tag(l).unwrap()).collect();
    (set, tags)
}

fn token_tags(set: &str, labels: &[&str]) -> PosTags {
    let (tagset, tags) = tags(set, labels);
    PosTags { tagset, tags, prob: None }
}

fn word_tags(set: &str, labels: &[&str]) -> WordPosTags {
    let (tagset, tags) = tags(set, labels);
    WordPosTags { tagset, tags, prob: None }
}

/// The data rows of a CoNLL-U file, ranges left out: ten columns each.
fn rows(conllu: &str) -> Vec<Vec<String>> {
    conllu
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| l.split('\t').map(str::to_owned).collect::<Vec<_>>())
        .filter(|r| !r[0].contains('-'))
        .collect()
}

fn column(rows: &[Vec<String>], n: usize) -> Vec<&str> {
    rows.iter().map(|r| r[n - 1].as_str()).collect()
}

fn format(doc: &Document) -> Result<String, FormatExportError> {
    ConlluFormatter.format_to_string("", doc, ExportOffsetMode::Utf8)
}

#[test]
fn the_xpos_instance_fills_column_five_beside_the_universal_tags() {
    let mut doc = document();
    doc.add(&Key::DEFAULT, token_tags("upos", &["NOUN", "AUX", "VERB", "PUNCT"]), Provenance::by("test")).unwrap();
    let without = rows(&format(&doc).unwrap());
    assert_eq!(column(&without, 4), ["NOUN", "AUX", "VERB", "PUNCT"]);
    assert_eq!(column(&without, 5), ["_"; 4], "no language-specific tags, an empty column");

    doc.add(&Key::named(XPOS_INSTANCE), token_tags("xpos", &["NNS", "VBP", "VB", "."]), Provenance::by("test"))
        .unwrap();
    let with = rows(&format(&doc).unwrap());
    assert_eq!(column(&with, 5), ["NNS", "VBP", "VB", "."]);
    // Every other column is what it was without the instance.
    for n in [1, 2, 3, 4, 6, 7, 8, 9, 10] {
        assert_eq!(column(&with, n), column(&without, n), "column {n}");
    }
}

#[test]
fn the_xpos_instance_alone_leaves_the_universal_column_empty() {
    let mut doc = document();
    doc.add(&Key::named(XPOS_INSTANCE), token_tags("xpos", &["NNS", "VBP", "VB", "."]), Provenance::by("test"))
        .unwrap();
    let rows = rows(&format(&doc).unwrap());
    assert_eq!(column(&rows, 4), ["_"; 4]);
    assert_eq!(column(&rows, 5), ["NNS", "VBP", "VB", "."]);
}

#[test]
fn another_instance_of_the_tags_is_not_read_as_xpos() {
    let mut doc = document();
    doc.add(&Key::named("other"), token_tags("other", &["A", "B", "C", "D"]), Provenance::by("test")).unwrap();
    let rows = rows(&format(&doc).unwrap());
    assert_eq!(column(&rows, 4), ["_"; 4]);
    assert_eq!(column(&rows, 5), ["_"; 4]);
}

#[test]
fn word_anchored_xpos_tags_fill_the_word_rows() {
    let mut doc = document();
    let mut words = Words::new();
    words.push_token(Ix::new(0));
    let contraction = IxRange::new(1, 2);
    words.push_word(contraction, None, Some(Span::new(5, 7)));
    words.push_word(contraction, None, Some(Span::new(7, 10)));
    words.push_token(Ix::new(2));
    words.push_token(Ix::new(3));
    doc.add(&Key::DEFAULT, words, Provenance::by("test")).unwrap();
    doc.add(&Key::DEFAULT, word_tags("upos", &["NOUN", "AUX", "PART", "VERB", "PUNCT"]), Provenance::by("test"))
        .unwrap();
    doc.add(&Key::named(XPOS_INSTANCE), word_tags("xpos", &["NNS", "VBP", "RB", "VB", "."]), Provenance::by("test"))
        .unwrap();
    // Token-anchored tags of the language's set too: with the words'
    // own, the word rows read the words'.
    doc.add(&Key::named(XPOS_INSTANCE), token_tags("xpos", &["NNS", "MD", "VB", "."]), Provenance::by("test")).unwrap();

    let text = format(&doc).unwrap();
    let rows = rows(&text);
    assert_eq!(column(&rows, 2), ["Dogs", "do", "n't", "bark", "."], "{text}");
    assert_eq!(column(&rows, 4), ["NOUN", "AUX", "PART", "VERB", "PUNCT"], "{text}");
    assert_eq!(column(&rows, 5), ["NNS", "VBP", "RB", "VB", "."], "{text}");
    assert!(text.contains("2-3\tdon't\t_\t_\t_\t_\t_\t_\t_\t_\n"), "the range line carries no tag:\n{text}");
}

#[test]
fn an_xpos_instance_of_another_length_is_refused() {
    let mut doc = document();
    let (tagset, tags) = tags("xpos", &["NNS", "VBP", "VB"]);
    // Three tags for four tokens: the document refuses the layer, so the
    // exporter never sees a column it would have to cut or pad.
    assert!(doc.add(&Key::named(XPOS_INSTANCE), PosTags { tagset, tags, prob: None }, Provenance::by("test")).is_err());
    let rows = rows(&format(&doc).unwrap());
    assert_eq!(column(&rows, 5), ["_"; 4]);
}
