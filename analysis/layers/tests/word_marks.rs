//! Marks, the words outside every token (#4495): the punctuation marks
//! and symbols a search tokenizer writes no token for are words a
//! treebank counts. A mark has its own bytes and offsets, no reader of a
//! token's words meets one, and each sentence owns the marks that are its.

use turbo_analysis::export::{DocumentGraph, export, import};
use turbo_analysis::{
    CodePointOffset, Document, Ix, IxRange, Key, Layer, OffsetTable, Provenance, Span, Spans, Tag, TagSet, Utf16Offset,
    ViewId,
};
use turbo_analysis_layers::export::codecs;
use turbo_analysis_layers::{Dependencies, Strs, Tokens, WordLemmas, Words};

/// The tokens of `text` a search tokenizer writes: each of `forms` where
/// it comes next in the text, and nothing for what lies between.
fn search_tokens(text: &str, forms: &[&str]) -> Tokens {
    let mut spans = Spans::new(ViewId::SOURCE);
    let mut from = 0;
    for form in forms {
        let start = from + text[from..].find(form).expect("the form is in the text");
        from = start + form.len();
        spans.push(Span::new(start as u32, from as u32));
    }
    Tokens { spans, sentence: None }
}

/// Words that keep every token whole, with the marks between them.
fn with_marks(text: &str, tokens: &Tokens) -> Words {
    let whole: Vec<Vec<String>> = tokens.spans.iter().map(|(_, span)| vec![text[span.range()].to_owned()]).collect();
    Words::from_splits_and_marks(text, tokens, &whole).unwrap()
}

fn forms<'a>(words: &'a Words, text: &'a str, tokens: &'a Tokens) -> Vec<&'a str> {
    words.iter(text, tokens).map(|w| w.form).collect()
}

/// Each run's words, by form.
fn run_forms<'a>(words: &'a Words, text: &'a str, tokens: &'a Tokens, runs: &[(u32, u32)]) -> Vec<Vec<&'a str>> {
    let runs: Vec<IxRange<Tokens>> = runs.iter().map(|&(a, b)| IxRange::new(a, b)).collect();
    let all = forms(words, text, tokens);
    let of = words.of_token_runs(text, tokens, &runs).unwrap();
    of.iter().map(|r| all[r.start.get()..r.end.get()].to_vec()).collect()
}

#[test]
fn the_full_stop_of_a_sentence_is_a_word_with_its_own_offsets() {
    let text = "She didn't answer the second question.";
    let tokens = search_tokens(text, &["She", "didn't", "answer", "the", "second", "question"]);
    let mut split: Vec<Vec<String>> =
        tokens.spans.iter().map(|(_, span)| vec![text[span.range()].to_owned()]).collect();
    split[1] = vec!["did".into(), "n't".into()];
    let words = Words::from_splits_and_marks(text, &tokens, &split).unwrap();
    assert_eq!(forms(&words, text, &tokens), ["She", "did", "n't", "answer", "the", "second", "question", "."]);

    let stop = Ix::<Words>::new(7);
    assert!(words.is_mark(stop) && !words.is_mark(Ix::new(6)));
    let word = words.get(stop, text, &tokens);
    assert_eq!(word.tokens, IxRange::new(6, 6), "in the gap after the last token");
    assert_eq!((word.token_span, word.subspan), (Span::new(37, 38), Some(Span::new(37, 38))));

    // No token's words hold the mark, by search or by the linear map.
    let by_token = words.by_token(6);
    for t in 0..6u32 {
        assert_eq!(words.of_token(Ix::new(t)), by_token[t as usize]);
        assert!(by_token[t as usize].iter().all(|w| !words.is_mark(w)));
    }
    assert_eq!(by_token[5], IxRange::new(6, 7));
    // The one sentence owns it.
    assert_eq!(words.of_token_runs(text, &tokens, &[IxRange::new(0, 6)]).unwrap(), [IxRange::new(0, 8)]);

    // Without marks the layer is the one the split alone gives.
    let plain = Words::from_splits(text, &tokens, &split).unwrap();
    assert_eq!(forms(&plain, text, &tokens), ["She", "did", "n't", "answer", "the", "second", "question"]);
    // Tokens that leave nothing out have no marks to add.
    let treebank = search_tokens(text, &["She", "didn't", "answer", "the", "second", "question", "."]);
    assert!(with_marks(text, &treebank).is_identity());
    // A text with no token has no word.
    let none = Tokens { spans: Spans::new(ViewId::SOURCE), sentence: None };
    assert_eq!(Words::from_splits_and_marks("...", &none, &[]).unwrap().len(), 0);
}

#[test]
fn a_mark_converts_among_utf8_utf16_and_code_points() {
    // Four bytes and two UTF-16 units for the emoji, two bytes for the
    // inverted mark and each accented letter, three for the ellipsis.
    let text = "\u{1F600} \u{00BF}Qu\u{00E9}?\u{2026} s\u{00ED}!";
    let tokens = search_tokens(text, &["\u{1F600}", "Qu\u{00E9}", "s\u{00ED}"]);
    let words = with_marks(text, &tokens);
    assert_eq!(
        forms(&words, text, &tokens),
        ["\u{1F600}", "\u{00BF}", "Qu\u{00E9}", "?", "\u{2026}", "s\u{00ED}", "!"]
    );
    let offsets = OffsetTable::build(text);
    let spans = |w: u32| {
        let w = Ix::<Words>::new(w);
        let (a, b) = words.utf16_span(w, text, &tokens, &offsets);
        let (c, d) = words.code_point_span(w, text, &tokens, &offsets);
        (words.token_span(w, &tokens), (a.0, b.0), (c.0, d.0))
    };
    // The inverted question mark: bytes 5..7, after the emoji and a space.
    assert_eq!(spans(1), (Span::new(5, 7), (3, 4), (2, 3)));
    // The question mark after the accented word.
    assert_eq!(spans(3), (Span::new(11, 12), (7, 8), (6, 7)));
    // The ellipsis, three bytes and one unit.
    assert_eq!(spans(4), (Span::new(12, 15), (8, 9), (7, 8)));
    // The closing mark, and back from UTF-16 and code points to its bytes.
    let (bytes, utf16, points) = spans(6);
    assert_eq!((bytes, utf16, points), (Span::new(19, 20), (12, 13), (11, 12)));
    assert_eq!(offsets.from_utf16(text, Utf16Offset(utf16.0)).unwrap(), bytes.start);
    assert_eq!(offsets.from_code_point(text, CodePointOffset(points.1)).unwrap(), bytes.end);
}

#[test]
fn a_repeated_mark_is_one_word_and_spaces_part_marks() {
    let text = "Wait... (really?!) -- $5, yes!!\u{200B}!";
    let tokens = search_tokens(text, &["Wait", "really", "5", "yes"]);
    let words = with_marks(text, &tokens);
    assert_eq!(
        forms(&words, text, &tokens),
        ["Wait", "...", "(", "really", "?", "!", ")", "--", "$", "5", ",", "yes", "!!", "!"],
        "a zero width space parts the last two marks and is no word"
    );
    assert_eq!(words.check_against(text, &tokens), Ok(()));
    // A combining mark stays with the punctuation it follows; on its own
    // it is no word.
    let text = "a .\u{0301} \u{0301} b";
    let tokens = search_tokens(text, &["a", "b"]);
    assert_eq!(forms(&with_marks(text, &tokens), text, &tokens), ["a", ".\u{0301}", "b"]);
}

#[test]
fn each_sentence_owns_the_marks_that_are_its() {
    // The full stop ends the first sentence; the quotation mark that
    // touches the second sentence's first word opens it.
    let text = "He left. \"Why?\" she said.";
    let tokens = search_tokens(text, &["He", "left", "Why", "she", "said"]);
    let words = with_marks(text, &tokens);
    assert_eq!(
        run_forms(&words, text, &tokens, &[(0, 2), (2, 5)]),
        [vec!["He", "left", "."], vec!["\"", "Why", "?", "\"", "she", "said", "."]]
    );
    // One run holds every word.
    assert_eq!(words.of_token_runs(text, &tokens, &[IxRange::new(0, 5)]).unwrap(), [IxRange::new(0, 10)]);

    // A closing quotation mark stays with the sentence it closes.
    let text = "\"He left.\" Then she.";
    let tokens = search_tokens(text, &["He", "left", "Then", "she"]);
    let words = with_marks(text, &tokens);
    assert_eq!(
        run_forms(&words, text, &tokens, &[(0, 2), (2, 4)]),
        [vec!["\"", "He", "left", ".", "\""], vec!["Then", "she", "."]]
    );

    // A mark a space before it does not open the next sentence.
    let text = "Quoi ? Non !";
    let tokens = search_tokens(text, &["Quoi", "Non"]);
    let words = with_marks(text, &tokens);
    assert_eq!(run_forms(&words, text, &tokens, &[(0, 1), (1, 2)]), [vec!["Quoi", "?"], vec!["Non", "!"]]);

    // A mark at the start of a line opens what follows.
    let text = "One.\n- two\n- three";
    let tokens = search_tokens(text, &["One", "two", "three"]);
    let words = with_marks(text, &tokens);
    assert_eq!(
        run_forms(&words, text, &tokens, &[(0, 1), (1, 2), (2, 3)]),
        [vec!["One", "."], vec!["-", "two"], vec!["-", "three"]]
    );

    // Marks that touch both sentences are the earlier one's.
    let text = "end.\"Next";
    let tokens = search_tokens(text, &["end", "Next"]);
    let words = with_marks(text, &tokens);
    assert_eq!(run_forms(&words, text, &tokens, &[(0, 1), (1, 2)]), [vec!["end", ".", "\""], vec!["Next"]]);

    // Runs that do not meet each keep the marks around them, and the
    // words of the token between them are in neither.
    let text = "(a) b (c)";
    let tokens = search_tokens(text, &["a", "b", "c"]);
    let words = with_marks(text, &tokens);
    assert_eq!(run_forms(&words, text, &tokens, &[(0, 1), (2, 3)]), [vec!["(", "a", ")"], vec!["(", "c", ")"]]);

    let refused = |runs: &[IxRange<Tokens>]| words.of_token_runs(text, &tokens, runs).unwrap_err();
    assert!(refused(&[IxRange::new(1, 1)]).contains("empty"));
    assert!(refused(&[IxRange::new(0, 4)]).contains("outside the tokens"));
    assert!(refused(&[IxRange::new(0, 2), IxRange::new(1, 3)]).contains("starts before"));
    // A run that meets the last token's end and holds no token of the
    // layer is refused as any run outside the tokens is.
    assert!(refused(&[IxRange::new(0, 3), IxRange::new(3, 4)]).contains("outside the tokens"));
    assert!(refused(&[IxRange::new(2, 3), IxRange::new(3, 3)]).contains("empty"));
}

#[test]
fn a_mark_must_lie_in_the_gap_it_names() {
    let text = "a , b";
    let tokens = search_tokens(text, &["a", "b"]);
    let layer = |before: u32, span: Span| {
        let mut words = Words::new();
        words.push_token(Ix::new(0));
        words.push_mark(Ix::new(before), span);
        words.push_token(Ix::new(1));
        words
    };
    assert_eq!(layer(1, Span::new(2, 3)).check_against(text, &tokens), Ok(()));
    // Inside a token, or in another gap than the one it names.
    assert!(layer(1, Span::new(0, 1)).check_against(text, &tokens).unwrap_err().contains("gap before token 1"));
    assert!(layer(1, Span::new(4, 5)).check_against(text, &tokens).unwrap_err().contains("gap before token 1"));

    // In no token and with no bytes of its own, or with a form.
    let mut bare = Words::new();
    bare.tokens.push(IxRange::new(1, 1));
    assert!(bare.check().unwrap_err().contains("no span of its own"));
    let mut formed = Words::new();
    formed.push_word(IxRange::new(0, 0), Some(","), None);
    assert!(formed.check().unwrap_err().contains("no span of its own"));
    // After its token's words, where it would follow the token it precedes.
    let mut late = Words::new();
    late.push_token(Ix::new(0));
    late.push_token(Ix::new(1));
    late.push_mark(Ix::new(1), Span::new(2, 3));
    assert!(late.check().unwrap_err().contains("out of token order"));
    // Past the tokens.
    let mut past = Words::new();
    past.push_mark(Ix::new(3), Span::new(2, 3));
    assert!(past.check_against(text, &tokens).unwrap_err().contains("points at token 2 of 2"));

    // The one mark's own check, which a boundary that reads words asks
    // without the rest of `check_against`: the same answers, and a word
    // of a token is no mark.
    let good = layer(1, Span::new(2, 3));
    assert_eq!(good.check_mark(text, &tokens, Ix::new(1)), Ok(()));
    assert!(good.check_mark(text, &tokens, Ix::new(0)).unwrap_err().contains("is no mark"));
    let elsewhere = layer(1, Span::new(4, 5));
    assert!(elsewhere.check_mark(text, &tokens, Ix::new(1)).unwrap_err().contains("gap before token 1"));
    assert!(past.check_mark(text, &tokens, Ix::new(0)).unwrap_err().contains("gap before token 3"));
    // Off a character boundary of the text.
    let (text, tokens) = ("a \u{00AB} b", search_tokens("a \u{00AB} b", &["a", "b"]));
    assert!(layer(1, Span::new(2, 3)).check_mark(text, &tokens, Ix::new(1)).unwrap_err().contains("character"));
}

#[test]
fn marks_cross_the_graph_boundary() {
    let text = "Go, now!";
    let tokens = search_tokens(text, &["Go", "now"]);
    let words = with_marks(text, &tokens);
    let mut doc = Document::new(text);
    doc.add(&Key::DEFAULT, tokens, Provenance::by("test")).unwrap();
    doc.add(&Key::DEFAULT, words, Provenance::by("test")).unwrap();
    let graph = export(&doc, &codecs()).unwrap();
    let back = import(&DocumentGraph::from_bytes(&graph.to_bytes().unwrap()).unwrap(), &codecs()).unwrap();
    let (tokens, words) = (back.get::<Tokens>().unwrap(), back.get::<Words>().unwrap());
    assert_eq!(forms(words, text, tokens), ["Go", ",", "now", "!"]);
    assert_eq!(words.tokens, [IxRange::new(0, 1), IxRange::new(1, 1), IxRange::new(1, 2), IxRange::new(2, 2)]);
    assert_eq!(words.len(), 4);
}

#[test]
fn a_token_takes_no_lemma_and_no_arc_from_a_mark() {
    // Tokens "Go" and "now"; words Go , now !
    let text = "Go, now!";
    let tokens = search_tokens(text, &["Go", "now"]);
    let words = with_marks(text, &tokens);
    let mut lemma = Strs::default();
    for l in ["go", ",", "now", "!"] {
        lemma.push(l);
    }
    let lemmas = WordLemmas { lemma };
    let by_token = words.by_token(2);
    assert_eq!(words.token_lemma(by_token[0], &lemmas).as_deref(), Some("go"));
    assert_eq!(words.token_lemma(by_token[1], &lemmas).as_deref(), Some("now"));

    let rels = TagSet::new("ud", &["root", "punct", "advmod"]);
    let deps = |head: [Option<u32>; 4], relation: [u16; 4]| Dependencies::<Words> {
        head: head.map(|h| h.map(Ix::new)).to_vec(),
        relation: relation.map(Tag).to_vec(),
        relations: rels.clone(),
    };
    // A treebank's tree: both marks hang from the root, and so does "now".
    let tree = words.project_dependencies(2, &deps([None, Some(0), Some(0), Some(0)], [0, 1, 2, 1])).unwrap();
    assert_eq!(
        (tree.head.as_slice(), tree.relation.as_slice()),
        (&[None, Some(Ix::new(0))][..], &[Tag(0), Tag(2)][..])
    );

    // A word under a mark takes the token above the mark, and a chain of
    // marks is climbed to its end.
    let under = words.project_dependencies(2, &deps([None, Some(3), Some(1), Some(0)], [0, 1, 2, 1])).unwrap();
    assert_eq!(under.check_forest(), Ok(()));
    assert_eq!(
        (under.head.as_slice(), under.relation.as_slice()),
        (&[None, Some(Ix::new(0))][..], &[Tag(0), Tag(2)][..])
    );

    // Under a mark that is the root, a word is a root itself.
    let orphan = words.project_dependencies(2, &deps([Some(1), None, Some(0), Some(1)], [2, 0, 2, 1])).unwrap();
    assert_eq!(orphan.check_forest(), Ok(()));
    assert_eq!(
        (orphan.head.as_slice(), orphan.relation.as_slice()),
        (&[None, Some(Ix::new(0))][..], &[Tag(0), Tag(2)][..])
    );

    // Two words under it are one tree still: the first is its root and the
    // second hangs from it, straight from the mark or through another.
    for second in [Some(1), Some(3)] {
        let both = words.project_dependencies(2, &deps([Some(1), None, second, Some(1)], [2, 0, 2, 1])).unwrap();
        assert_eq!(both.check_forest(), Ok(()));
        assert_eq!(
            (both.head.as_slice(), both.relation.as_slice()),
            (&[None, Some(Ix::new(0))][..], &[Tag(0), Tag(2)][..])
        );
    }
}

#[test]
fn tokens_and_marks_are_the_words_of_an_unsplit_text() {
    let text = "(\u{201C}Go\u{201D}, now... to $5!)";
    let tokens = search_tokens(text, &["Go", "now", "to", "5"]);
    let whole: Vec<Vec<String>> = tokens.spans.iter().map(|(_, s)| vec![text[s.range()].to_owned()]).collect();
    let words = Words::from_tokens_and_marks(text, &tokens).unwrap();
    assert_eq!(
        forms(&words, text, &tokens),
        ["(", "\u{201C}", "Go", "\u{201D}", ",", "now", "...", "to", "$", "5", "!", ")"]
    );
    let split = Words::from_splits_and_marks(text, &tokens, &whole).unwrap();
    assert_eq!((words.tokens, words.form, words.subspan), (split.tokens, split.form, split.subspan));
    // A text whose tokens leave nothing out is its tokens, and a text with
    // no token has no word.
    let plain = Words::from_tokens_and_marks("Go now", &search_tokens("Go now", &["Go", "now"])).unwrap();
    assert_eq!(plain.tokens, [IxRange::new(0, 1), IxRange::new(1, 2)]);
    assert!(Words::from_tokens_and_marks("...", &search_tokens("...", &[])).unwrap().is_empty());
}

#[test]
fn a_gap_gives_its_first_and_last_marks_when_it_has_many() {
    // Dot leaders, a ruled line and a row of symbols are no sentence's
    // punctuation: every mark is a word a head reads, and a parser's work
    // grows with the cube of a sentence's words.
    for (gap, kept) in [
        (" . . . . . . . . . . . . ", [".", ".", ".", ".", ".", ".", ".", "."]),
        ("\n=-=-=-=-=-=-=-=-=-=-=\n", ["=", "-", "=", "-", "-", "=", "-", "="]),
        (" (): [#] {$} <%> ", ["(", ")", ":", "[", "}", "<", "%", ">"]),
        (
            " \u{1F600}\u{1F44D}\u{1F389}\u{2728}\u{1F525}\u{1F680}\u{2B50}\u{1F4A5}\u{1F308}! ",
            ["\u{1F600}", "\u{1F44D}", "\u{1F389}", "\u{2728}", "\u{2B50}", "\u{1F4A5}", "\u{1F308}", "!"],
        ),
    ] {
        let text = format!("Contents{gap}3");
        let tokens = search_tokens(&text, &["Contents", "3"]);
        for words in [Words::from_tokens_and_marks(&text, &tokens).unwrap(), with_marks(&text, &tokens)] {
            let mut expected = vec!["Contents"];
            expected.extend(kept);
            expected.push("3");
            assert_eq!(forms(&words, &text, &tokens), expected, "{gap:?}");
            assert_eq!(words.check_against(&text, &tokens), Ok(()));
        }
    }
    // Each gap counts for itself, before the first token and after the last
    // as between two, and a gap of that many marks or fewer keeps them all.
    let row = ".,".repeat(20_000);
    let text = format!("{row} a {row} b (\u{201C}c!?\u{201D}). [d] {row}");
    let tokens = search_tokens(&text, &["a", "b", "c", "d"]);
    let words = Words::from_tokens_and_marks(&text, &tokens).unwrap();
    let edge = [".", ",", ".", ",", ".", ",", ".", ","];
    let expected: Vec<&str> = (edge.iter().copied().chain(["a"]))
        .chain(edge.iter().copied().chain(["b", "(", "\u{201C}", "c", "!", "?", "\u{201D}", ")", ".", "[", "d"]))
        .chain(["]", ".", ",", ".", ".", ",", ".", ","])
        .collect();
    assert_eq!(forms(&words, &text, &tokens), expected);
    assert_eq!(words.check_against(&text, &tokens), Ok(()));
    assert_eq!(Words::MAX_GAP_MARKS, 8);
}
