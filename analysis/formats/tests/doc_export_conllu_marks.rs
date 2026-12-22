//! The CoNLL-U exporter on words that hold marks (#4495): a punctuation
//! mark outside every token is a row of its own in its sentence, with its
//! form, its `punct` arc, the `SpaceAfter` of the word before it, and
//! offsets in each coordinate space.

use turbo_analysis::{Document, Ix, Key, Provenance, Span, Spans, TagSet, ViewId};
use turbo_analysis_layers::{Lemmas, Sentences, Strs, Tokens, WordDependencies, WordPosTags, Words};
use turbo_formats::doc_export::{ConlluFormatter, DocumentFormatter, ExportOffsetMode, FormatExportError};

/// Two sentences: an accented letter (two bytes, one UTF-16 unit) and an
/// emoji (four bytes, two units) come before the last full stop.
const TEXT: &str = "Zo\u{00EB} didn't answer. \"Why?\" \u{1F600} said.";

fn add<L: turbo_analysis::Layer>(doc: &mut Document, layer: L) {
    doc.add(&Key::DEFAULT, layer, Provenance::by("test")).unwrap();
}

/// The search tokens of [`TEXT`] in its two sentences, and the words a
/// split head writes over them: `didn't` as `did` and `n't`, and a mark
/// for each punctuation mark.
fn tokenized() -> Document {
    let mut doc = Document::new(TEXT);
    let mut sentences = Spans::<Sentences>::new(ViewId::SOURCE);
    for (start, end) in [(0, 19), (20, 37)] {
        sentences.push(Span::new(start, end));
    }
    add(&mut doc, Sentences { spans: sentences });
    let mut spans = Spans::<Tokens>::new(ViewId::SOURCE);
    for (start, end) in [(0, 4), (5, 11), (12, 18), (21, 24), (27, 31), (32, 36)] {
        spans.push(Span::new(start, end));
    }
    let tokens = Tokens { spans, sentence: Some([0, 0, 0, 1, 1, 1].map(Ix::new).to_vec()) };
    let mut split: Vec<Vec<String>> = tokens.spans.iter().map(|(_, s)| vec![TEXT[s.range()].to_owned()]).collect();
    split[1] = vec!["did".into(), "n't".into()];
    let words = Words::from_splits_and_marks(TEXT, &tokens, &split).unwrap();
    assert_eq!(words.tokens.len(), 12);
    add(&mut doc, tokens);
    add(&mut doc, words);
    doc
}

/// The tags and the trees a treebank gives the two sentences: every mark
/// a `punct` dependent.
fn word_columns(doc: &mut Document) {
    let upos = TagSet::new("upos", &["PROPN", "AUX", "PART", "VERB", "PUNCT", "PRON", "SYM"]);
    let labels = ["PROPN", "AUX", "PART", "VERB", "PUNCT", "PUNCT", "PRON", "PUNCT", "PUNCT", "SYM", "VERB", "PUNCT"];
    let tags = labels.iter().map(|l| upos.tag(l).unwrap()).collect();
    add(doc, WordPosTags { tagset: upos, tags, prob: None });
    let deprel = TagSet::new("deprel", &["root", "nsubj", "aux", "advmod", "punct", "ccomp"]);
    let arcs: [(Option<u32>, &str); 12] = [
        (Some(3), "nsubj"),
        (Some(3), "aux"),
        (Some(3), "advmod"),
        (None, "root"),
        (Some(3), "punct"),
        (Some(6), "punct"),
        (Some(10), "ccomp"),
        (Some(6), "punct"),
        (Some(6), "punct"),
        (Some(10), "nsubj"),
        (None, "root"),
        (Some(10), "punct"),
    ];
    add(
        doc,
        WordDependencies {
            head: arcs.iter().map(|(h, _)| h.map(Ix::new)).collect(),
            relation: arcs.iter().map(|(_, r)| deprel.tag(r).unwrap()).collect(),
            relations: deprel,
        },
    );
}

fn conllu(doc: &Document, offsets: ExportOffsetMode) -> Result<String, FormatExportError> {
    ConlluFormatter.format_to_string("", doc, offsets)
}

#[test]
fn each_mark_is_a_row_of_its_sentence_with_its_punct_arc() {
    let mut doc = tokenized();
    word_columns(&mut doc);
    let want = "# sent_id = 1\n\
         # text = Zo\u{00EB} didn't answer.\n\
         1\tZo\u{00EB}\t_\tPROPN\t_\t_\t4\tnsubj\t_\t_\n\
         2-3\tdidn't\t_\t_\t_\t_\t_\t_\t_\t_\n\
         2\tdid\t_\tAUX\t_\t_\t4\taux\t_\t_\n\
         3\tn't\t_\tPART\t_\t_\t4\tadvmod\t_\t_\n\
         4\tanswer\t_\tVERB\t_\t_\t0\troot\t_\tSpaceAfter=No\n\
         5\t.\t_\tPUNCT\t_\t_\t4\tpunct\t_\t_\n\
         \n\
         # sent_id = 2\n\
         # text = \"Why?\" \u{1F600} said.\n\
         1\t\"\t_\tPUNCT\t_\t_\t2\tpunct\t_\tSpaceAfter=No\n\
         2\tWhy\t_\tPRON\t_\t_\t6\tccomp\t_\tSpaceAfter=No\n\
         3\t?\t_\tPUNCT\t_\t_\t2\tpunct\t_\tSpaceAfter=No\n\
         4\t\"\t_\tPUNCT\t_\t_\t2\tpunct\t_\t_\n\
         5\t\u{1F600}\t_\tSYM\t_\t_\t6\tnsubj\t_\t_\n\
         6\tsaid\t_\tVERB\t_\t_\t0\troot\t_\tSpaceAfter=No\n\
         7\t.\t_\tPUNCT\t_\t_\t6\tpunct\t_\t_\n\n";
    assert_eq!(conllu(&doc, ExportOffsetMode::Utf8).unwrap(), want);
}

#[test]
fn a_mark_row_carries_its_own_offsets_in_utf16_and_code_points() {
    let mut doc = tokenized();
    word_columns(&mut doc);
    // The last full stop is byte 36: one unit less for the accented
    // letter and two less for the emoji in UTF-16, one and three less in
    // code points.
    let utf16 = conllu(&doc, ExportOffsetMode::Utf16).unwrap();
    assert!(utf16.contains("5\t.\t_\tPUNCT\t_\t_\t4\tpunct\t_\tTokenRangeUtf16=17:18\n"), "{utf16}");
    assert!(utf16.contains("5\t\u{1F600}\t_\tSYM\t_\t_\t6\tnsubj\t_\tTokenRangeUtf16=26:28\n"), "{utf16}");
    assert!(utf16.contains("6\tsaid\t_\tVERB\t_\t_\t0\troot\t_\tSpaceAfter=No|TokenRangeUtf16=29:33\n"), "{utf16}");
    assert!(utf16.contains("7\t.\t_\tPUNCT\t_\t_\t6\tpunct\t_\tTokenRangeUtf16=33:34\n"), "{utf16}");
    let points = conllu(&doc, ExportOffsetMode::CodePoint).unwrap();
    assert!(points.contains("1\t\"\t_\tPUNCT\t_\t_\t2\tpunct\t_\tSpaceAfter=No|TokenRangeCp=19:20\n"), "{points}");
    assert!(points.contains("5\t\u{1F600}\t_\tSYM\t_\t_\t6\tnsubj\t_\tTokenRangeCp=26:27\n"), "{points}");
    assert!(points.contains("7\t.\t_\tPUNCT\t_\t_\t6\tpunct\t_\tTokenRangeCp=32:33\n"), "{points}");
}

#[test]
fn marks_with_no_columns_are_rows_and_a_token_column_beside_them_is_refused_by_name() {
    // The words alone: every mark is a row with empty columns.
    let doc = tokenized();
    let out = conllu(&doc, ExportOffsetMode::Utf8).unwrap();
    assert!(out.contains("4\tanswer\t_\t_\t_\t_\t_\t_\t_\tSpaceAfter=No\n5\t.\t_\t_\t_\t_\t_\t_\t_\t_\n"), "{out}");

    // Lemmas of the tokens beside tags of the words: no lemma describes
    // a mark, and the first word that is not its token is named.
    let mut doc = tokenized();
    word_columns(&mut doc);
    let mut lemma = Strs::default();
    for l in ["zo\u{00EB}", "do", "answer", "why", "\u{1F600}", "say"] {
        lemma.push(l);
    }
    add(&mut doc, Lemmas { lemma });
    match conllu(&doc, ExportOffsetMode::Utf8).unwrap_err() {
        FormatExportError::InvalidData(detail) => {
            assert!(detail.contains("word 2 (\"n't\") is one of the words of token 1, not token 2 alone"), "{detail}")
        }
        other => panic!("{other:?}"),
    }
    // With no split, the first such word is the mark itself.
    let mut doc = Document::new("Go, now");
    let mut spans = Spans::<Tokens>::new(ViewId::SOURCE);
    spans.push(Span::new(0, 2));
    spans.push(Span::new(4, 7));
    let tokens = Tokens { spans, sentence: None };
    let whole = [vec!["Go".to_owned()], vec!["now".to_owned()]];
    let words = Words::from_splits_and_marks("Go, now", &tokens, &whole).unwrap();
    add(&mut doc, tokens);
    add(&mut doc, words);
    let upos = TagSet::new("upos", &["VERB", "PUNCT", "ADV"]);
    let tags = ["VERB", "PUNCT", "ADV"].map(|l| upos.tag(l).unwrap()).to_vec();
    add(&mut doc, WordPosTags { tagset: upos, tags, prob: None });
    let mut lemma = Strs::default();
    lemma.push("go");
    lemma.push("now");
    add(&mut doc, Lemmas { lemma });
    match conllu(&doc, ExportOffsetMode::Utf8).unwrap_err() {
        FormatExportError::InvalidData(detail) => {
            assert!(detail.contains("word 1 (\",\") is a mark outside every token, not token 1 alone"), "{detail}")
        }
        other => panic!("{other:?}"),
    }
}
