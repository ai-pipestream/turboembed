//! Clause punctuation in the same source view, with and without punctuation tokens.
use turbo_analysis::export::{DocumentGraph, export, import};
use turbo_analysis::{Annotator, Document, Key, ModelRef, Provenance, Span, Spans, View, ViewId};
use turbo_analysis_layers::{Boundaries, Cut, Sentences, Subwords, Tokens};
use turbo_chunker::{Budget, Chunker, ClauseBoundaries, ClauseBreak, ClauseCuts, SentenceClauseCuts};
use turbo_tokenize::{SimpleTokenizer, UntypedWordTokenizer};

fn inputs(text: &str, simple: bool) -> (View, Sentences, Tokens) {
    let doc = Document::new(text);
    let view = doc.get::<View>().unwrap().clone();
    let mut spans = Spans::new(ViewId::SOURCE);
    spans.push(Span::new(0, text.len() as u32));
    let sentences = Sentences { spans };
    let args = (&view, Some(&sentences));
    let (tokens,) =
        if simple { SimpleTokenizer::default().annotate(args) } else { UntypedWordTokenizer::default().annotate(args) }
            .unwrap();
    (view, sentences, tokens)
}

fn cuts(text: &str, simple: bool) -> SentenceClauseCuts {
    let (view, sentences, tokens) = inputs(text, simple);
    let (cuts,) =
        ClauseBoundaries::default().annotate((&sentences, &tokens, None, None, None, None, Some(&view))).unwrap();
    let cut = cuts.sentences.into_iter().next().unwrap();
    assert_eq!(cut.tokens, tokens.spans.iter().map(|(_, s)| s).collect::<Vec<_>>());
    cut
}

#[test]
fn punctuation_candidates_precede_the_same_word_in_either_token_layout() {
    for (text, next, hard) in [
        ("واحد اثنان، ثلاثة أربعة", "ثلاثة", false),
        ("甲乙，丙丁", "丙", false),
        ("two words 、 and more", "and", true),
        ("two words ; then more", "then", true),
        ("甲乙：丙丁", "丙", true),
        ("two words -- then more", "then", true),
        ("two words \u{2014} then more", "then", true),
        ("two words \u{FE32} then more", "then", true),
        ("two words \u{1DA87} three more", "three", false),
    ] {
        for simple in [false, true] {
            let row = cuts(text, simple);
            let candidates: Vec<_> = row
                .breaks
                .iter()
                .enumerate()
                .filter_map(|(i, b)| match b {
                    ClauseBreak::Clause(_) => Some((row.tokens[i + 1].start as usize, true)),
                    ClauseBreak::Phrase(_) => Some((row.tokens[i + 1].start as usize, false)),
                    _ => None,
                })
                .collect();
            assert_eq!(candidates, [(text.find(next).unwrap(), hard)], "{text:?}, simple={simple}");
        }
    }
}

#[test]
fn numeric_and_uri_separators_give_no_phrase_or_clause_candidate() {
    for text in [
        "from $10 – $20 today",
        "rates 10% – 20% today",
        "from 10 – -5 units",
        "from 10 – -$.5 units",
        "from 10 – -,5 units",
        "from €10 \u{FE32} €20 today",
        "from ٢٪ – ٣٪ today",
        "we paid 1,000 yesterday",
        "we met at 12:30 then",
        "we met at １２：３０ then",
        "from 10 – 20 today",
        "we paid 1.000,50 yesterday",
        "read https://example.com for details",
    ] {
        for simple in [false, true] {
            assert!(
                cuts(text, simple).breaks.iter().all(|b| matches!(b, ClauseBreak::Token(_))),
                "{text:?}, simple={simple}"
            );
        }
    }
}

#[test]
fn a_clause_split_keeps_left_punctuation_and_right_prefixes_in_both_token_layouts() {
    for (text, expected) in [
        ("甲乙：丙丁", ["甲乙：", "丙丁"]),
        ("first part ; next part", ["first part ;", "next part"]),
        ("first part; “next part”", ["first part;", "“next part”"]),
        ("first part; $10 remains", ["first part;", "$10 remains"]),
        ("first part; €10 remains", ["first part;", "€10 remains"]),
        ("first part; -5 remains", ["first part;", "-5 remains"]),
        ("first part; +5 remains", ["first part;", "+5 remains"]),
        ("first part; ±5 remains", ["first part;", "±5 remains"]),
        ("il gèle; −5 degrés", ["il gèle;", "−5 degrés"]),
        ("first part; #topic remains", ["first part;", "#topic remains"]),
        (r#"first part; "next part""#, ["first part;", r#""next part""#]),
        (r#"first part;" next part"#, [r#"first part;""#, "next part"]),
        (r#"first part;". next part"#, [r#"first part;"."#, "next part"]),
        (r#"first part; "-5 degrees""#, ["first part;", r#""-5 degrees""#]),
        ("first part;) (next part)", ["first part;)", "(next part)"]),
        ("first part; ∑ next part", ["first part;", "∑ next part"]),
        ("one two, “and more”", ["one two,", "“and more”"]),
        (r#"one two, "and more""#, ["one two,", r#""and more""#]),
    ] {
        for simple in [false, true] {
            check_chunk_graph(text, simple, expected);
        }
    }
}

#[test]
fn currency_and_signs_stay_with_integers_and_leading_fractions() {
    for prefix in ["", "-", "±", "$", "-$", "$-", "+€", "€+", "−£", "£−"] {
        for number in ["5", ".5", ",5", "٫٥"] {
            let right = format!("{prefix}{number} remains");
            let text = format!("first part; {right}");
            for simple in [false, true] {
                check_chunk_graph(&text, simple, ["first part;", &right]);
                let row = cuts(&text, simple);
                assert_eq!(
                    row.breaks.iter().filter(|b| !matches!(b, ClauseBreak::Token(_))).count(),
                    1,
                    "{text}, simple={simple}"
                );
            }
        }
    }
    for right in [r#"".5 remains""#, r#""-,5 remains""#, ".５ remains", "-€\u{202f}5 remains", "- $5 remains"] {
        let text = format!("first part; {right}");
        for simple in [false, true] {
            check_chunk_graph(&text, simple, ["first part;", right]);
        }
    }
}

#[test]
fn fallback_gaps_retain_source_text_without_changing_the_word_tokens_or_costs() {
    for (text, expected) in [
        ("first part + next part", ["first part +", "next part"]),
        ("first part÷next part", ["first part÷", "next part"]),
        ("first part $10 remains", ["first part", "$10 remains"]),
        ("first part$10 remains", ["first part", "$10 remains"]),
        ("un café\u{a0}×\u{a0}du lait", ["un café\u{a0}×", "du lait"]),
    ] {
        let row = cuts(text, false);
        assert!(row.breaks.iter().all(|b| matches!(b, ClauseBreak::Token(_))));
        check_chunk_graph(text, false, expected);
    }
}

#[test]
fn a_token_window_retains_an_ordinary_word_omitted_by_the_clause_tokenizer() {
    let text = "abc xy de";
    let (view, sentences, words) = inputs(text, false);
    // The model counts all three words, but the clause tokenizer supplies only "abc" and "de".
    let mut pieces = Spans::new(ViewId::SOURCE);
    for (_, span) in words.spans.iter() {
        pieces.push(span);
    }
    let subwords = Subwords {
        ids: vec![1; pieces.len()],
        spans: pieces,
        token: None,
        model: ModelRef { id: "test".into(), revision: "1".into(), sha256: "0".repeat(64) },
    };
    let mut spans = Spans::new(ViewId::SOURCE);
    spans.push(Span::new(0, 3));
    spans.push(Span::new(7, 9));
    let tokens = Tokens { spans, sentence: None };
    let (cuts,) =
        ClauseBoundaries::default().annotate((&sentences, &tokens, None, None, None, None, Some(&view))).unwrap();
    let bounds = Boundaries { cost: vec![0], reason: vec![Cut::DocumentStart] };
    let (chunks,) = Chunker { budget: Budget { max: 2, target: 2, size_weight: 100, overhead: 0 } }
        .annotate((&sentences, &subwords, &bounds, None, Some(&cuts), None))
        .unwrap();
    assert_eq!(chunks.spans.iter().map(|(_, s)| &text[s.range()]).collect::<Vec<_>>(), ["abc xy", "de"]);
    assert_eq!(chunks.model_tokens, [2, 1]);
}

fn round_trip(doc: &Document) -> Document {
    let mut codecs = turbo_analysis_layers::export::codecs();
    turbo_chunker::export::register_codecs(&mut codecs);
    let bytes = export(doc, &codecs).unwrap().to_bytes().unwrap();
    import(&DocumentGraph::from_bytes(&bytes).unwrap(), &codecs).unwrap()
}

fn check_chunk_graph(text: &str, simple: bool, expected: [&str; 2]) {
    let (view, sentences, tokens) = inputs(text, simple);
    let (cuts,) =
        ClauseBoundaries::default().annotate((&sentences, &tokens, None, None, None, None, Some(&view))).unwrap();
    let mut doc = Document::new(text);
    doc.add(&Key::DEFAULT, sentences, Provenance::by("test")).unwrap();
    let on_sentences = Provenance { reads: vec![Key::<Sentences>::DEFAULT.id()], ..Provenance::by("test") };
    doc.add(&Key::DEFAULT, cuts.clone(), on_sentences).unwrap();
    let restored = round_trip(&doc);
    let restored_cuts = restored.get::<ClauseCuts>().unwrap();
    assert_eq!(restored_cuts, &cuts);
    let mut spans = Spans::new(ViewId::SOURCE);
    let (_, _, words) = inputs(text, false);
    for (_, span) in words.spans.iter() {
        spans.push(span);
    }
    let subwords = Subwords {
        ids: vec![1; spans.len()],
        spans,
        token: None,
        model: ModelRef { id: "test".into(), revision: "1".into(), sha256: "0".repeat(64) },
    };
    let bounds = Boundaries { cost: vec![0], reason: vec![Cut::DocumentStart] };
    let (chunks,) = Chunker { budget: Budget { max: 2, target: 2, size_weight: 100, overhead: 0 } }
        .annotate((restored.get::<Sentences>().unwrap(), &subwords, &bounds, None, Some(restored_cuts), None))
        .unwrap();
    assert_eq!(
        chunks.spans.iter().map(|(_, s)| &text[s.range()]).collect::<Vec<_>>(),
        expected,
        "{text}, simple={simple}"
    );
    assert_eq!(chunks.cut, [Cut::DocumentStart, Cut::Clause]);
}

#[test]
fn quoted_coordinators_have_the_same_clause_cost_in_both_token_layouts() {
    for text in ["one two, “and more”", r#"one two, "and more""#, "one two, (and more)"] {
        for simple in [false, true] {
            let row = cuts(text, simple);
            let at = row.breaks.iter().position(|b| matches!(b, ClauseBreak::Clause(_)));
            assert_eq!(
                at.map(|k| row.breaks[k]),
                Some(ClauseBreak::Clause(turbo_chunker::ClauseCosts::default().subordinate)),
                "{text}, simple={simple}"
            );
        }
    }
}

#[test]
fn omitted_marks_use_document_offsets_and_stop_at_sentence_edges() {
    let text = "déjà.\n甲乙：丙丁";
    let doc = Document::new(text);
    let view = doc.get::<View>().unwrap();
    let start = text.find('甲').unwrap() as u32;
    let right = text.find('丙').unwrap() as u32;
    let mut spans = Spans::new(ViewId::SOURCE);
    spans.push(Span::new(0, start - 1));
    spans.push(Span::new(start, text.len() as u32));
    let sentences = Sentences { spans };
    let (tokens,) = UntypedWordTokenizer::default().annotate((view, Some(&sentences))).unwrap();
    let (cuts,) =
        ClauseBoundaries::default().annotate((&sentences, &tokens, None, None, None, None, Some(view))).unwrap();
    assert!(cuts.sentences[0].cut_gaps.is_empty());
    assert_eq!(cuts.sentences[1].cut_gaps, [(1, Span::new(right, right))]);
    assert!(matches!(cuts.sentences[1].breaks[1], ClauseBreak::Clause(_)));
}

fn character_subwords(text: &str) -> Subwords {
    let mut spans = Spans::new(ViewId::SOURCE);
    for (start, c) in text.char_indices().filter(|(_, c)| !c.is_whitespace()) {
        spans.push(Span::new(start as u32, (start + c.len_utf8()) as u32));
    }
    Subwords {
        ids: vec![1; spans.len()],
        spans,
        token: None,
        model: ModelRef { id: "test".into(), revision: "1".into(), sha256: "0".repeat(64) },
    }
}

fn check_operator_chunks(text: &str, max: u32, expected: &[&str], counts: &[u32]) {
    let (view, sentences, tokens) = inputs(text, false);
    let (cuts,) =
        ClauseBoundaries::default().annotate((&sentences, &tokens, None, None, None, None, Some(&view))).unwrap();
    let subwords = character_subwords(text);
    let bounds = Boundaries { cost: vec![0], reason: vec![Cut::DocumentStart] };
    let (chunks,) = Chunker { budget: Budget { max, target: max, size_weight: 100, overhead: 0 } }
        .annotate((&sentences, &subwords, &bounds, None, Some(&cuts), None))
        .unwrap();
    assert_eq!(chunks.spans.iter().map(|(_, s)| &text[s.range()]).collect::<Vec<_>>(), expected);
    assert_eq!(chunks.model_tokens, counts);
    assert_eq!(chunks.over_budget, vec![false; expected.len()]);
}

#[test]
fn operator_moves_right_when_left_attachment_exceeds_the_budget() {
    check_operator_chunks("ab + c", 2, &["ab", "+ c"], &[2, 2]);
}

#[test]
fn a_budget_repair_uses_the_same_alternate_cut_after_graph_round_trip() {
    let text = "ab + c";
    let (view, sentences, tokens) = inputs(text, false);
    let (cuts,) =
        ClauseBoundaries::default().annotate((&sentences, &tokens, None, None, None, None, Some(&view))).unwrap();
    let mut doc = Document::new(text);
    let by = Provenance::by("test");
    doc.add(&Key::DEFAULT, sentences, by.clone()).unwrap();
    doc.add(&Key::DEFAULT, character_subwords(text), by.clone()).unwrap();
    doc.add(&Key::DEFAULT, Boundaries { cost: vec![0], reason: vec![Cut::DocumentStart] }, by.clone()).unwrap();
    doc.add(&Key::DEFAULT, cuts, by).unwrap();

    let check = |doc: &Document| {
        let cuts = doc.get::<ClauseCuts>().unwrap();
        assert_eq!(cuts.sentences[0].cut_gaps, [(0, Span::new(4, 5))]);
        assert_eq!(cuts.sentences[0].alternate_gaps, [(0, Span::new(2, 3))]);
        let (chunks,) = Chunker { budget: Budget { max: 2, target: 2, size_weight: 100, overhead: 0 } }
            .annotate((
                doc.get::<Sentences>().unwrap(),
                doc.get::<Subwords>().unwrap(),
                doc.get::<Boundaries>().unwrap(),
                None,
                Some(cuts),
                None,
            ))
            .unwrap();
        assert_eq!(chunks.spans.iter().map(|(_, span)| span).collect::<Vec<_>>(), [Span::new(0, 2), Span::new(3, 6)]);
        assert_eq!(chunks.model_tokens, [2, 2]);
        assert_eq!(chunks.over_budget, [false, false]);
    };
    check(&doc);
    check(&round_trip(&doc));
}

#[test]
fn an_operator_attached_to_the_next_word_stays_with_it() {
    check_operator_chunks("abc +de", 3, &["abc", "+de"], &[3, 3]);
}

#[test]
fn only_the_operator_that_would_overflow_moves_right() {
    check_operator_chunks("abc + d ef × g", 3, &["abc", "+ d", "ef ×", "g"], &[3, 2, 3, 1]);
}

#[test]
fn an_operator_attached_to_the_previous_word_has_no_alternate_cut() {
    assert!(cuts("abc+ de", false).alternate_gaps.is_empty());
}

/// U+000B is Unicode white space, though not ASCII white space to
/// `u8::is_ascii_whitespace`, so a token's edges trim it like a space.
#[test]
fn a_vertical_tab_at_a_token_edge_is_trimmed_like_a_space() {
    use turbo_analysis::{Tag, TagSet};
    use turbo_analysis_layers::PosTags;
    use turbo_chunker::{ClauseCosts, clause_cuts};
    let tokens_of = |spans: &[(u32, u32)]| {
        let mut t = Spans::new(ViewId::SOURCE);
        for &(a, b) in spans {
            t.push(Span::new(a, b));
        }
        Tokens { spans: t, sentence: None }
    };
    let run = |text: &str, spans: &[(u32, u32)], pos: Option<&PosTags>| {
        let doc = Document::new(text);
        let view = doc.get::<View>().unwrap();
        let mut s = Spans::new(ViewId::SOURCE);
        s.push(Span::new(0, text.len() as u32));
        let sentences = Sentences { spans: s };
        let cuts =
            clause_cuts(&sentences, &tokens_of(spans), None, None, None, pos, Some(view), ClauseCosts::default());
        cuts.sentences[0].breaks.clone()
    };
    // The comma after the vertical tab is still a comma.
    let breaks = run("a\u{B}, b", &[(0, 1), (1, 3), (4, 5)], None);
    assert!(matches!(breaks[1], ClauseBreak::Phrase(_)), "{breaks:?}");
    // A POS comma whose token starts with one is read inside its own span.
    let pos = PosTags { tagset: TagSet::new("pos", &["NN", ","]), tags: vec![Tag(0), Tag(1), Tag(0)], prob: None };
    let breaks = run("a\u{B},\u{e9}", &[(0, 1), (1, 3), (3, 5)], Some(&pos));
    assert!(matches!(breaks[1], ClauseBreak::Phrase(_)), "{breaks:?}");
}

#[test]
fn a_gap_of_unicode_white_space_alone_is_no_cut_gap() {
    for space in ["\u{a0}", "\u{2003}", "\u{3000}", " \u{a0} "] {
        let text = format!("alpha{space}beta gamma");
        for simple in [false, true] {
            let row = cuts(&text, simple);
            assert_eq!(row.tokens.len(), 3, "{text:?}, simple={simple}");
            assert!(row.cut_gaps.is_empty(), "{text:?}, simple={simple}: {:?}", row.cut_gaps);
            assert!(row.alternate_gaps.is_empty(), "{text:?}, simple={simple}");
        }
    }
}

#[test]
fn multi_sentence_clause_splitting_offsets_windowed_subwords() {
    let s1 = "alpha beta gamma; delta epsilon.";
    let s2 = "one two three; four five.";
    let text = format!("{s1} {s2}");
    let s1_end = s1.len() as u32;
    let s2_start = s1_end + 1;

    let doc = Document::new(text.as_str());
    let view = doc.get::<View>().unwrap();
    let mut sent_spans = Spans::new(ViewId::SOURCE);
    sent_spans.push(Span::new(0, s1_end));
    sent_spans.push(Span::new(s2_start, text.len() as u32));
    let sentences = Sentences { spans: sent_spans };

    let (tokens,) = UntypedWordTokenizer::default().annotate((view, Some(&sentences))).unwrap();
    let (cuts,) =
        ClauseBoundaries::default().annotate((&sentences, &tokens, None, None, None, None, Some(view))).unwrap();
    assert!(cuts.sentences.iter().all(|s| s.alternate_gaps.is_empty()));

    let mut sw_spans = Spans::new(ViewId::SOURCE);
    for (_, sp) in tokens.spans.iter() {
        sw_spans.push(sp);
    }
    let subwords = Subwords {
        ids: vec![1; sw_spans.len()],
        spans: sw_spans,
        token: None,
        model: ModelRef { id: "t".into(), revision: "0".into(), sha256: "0".repeat(64) },
    };
    let bounds = Boundaries { cost: vec![10, 0], reason: vec![Cut::Sentence, Cut::Sentence] };
    let (chunks,) = Chunker { budget: Budget { max: 3, target: 3, size_weight: 100, overhead: 0 } }
        .annotate((&sentences, &subwords, &bounds, None, Some(&cuts), None))
        .unwrap();

    let got: Vec<&str> = chunks.spans.iter().map(|(_, s)| &text[s.range()]).collect();
    assert_eq!(got, ["alpha beta gamma;", "delta epsilon.", "one two three;", "four five."]);
    assert_eq!(chunks.model_tokens, [3, 2, 3, 2]);
    assert_eq!(chunks.over_budget, [false, false, false, false]);
    assert_eq!(chunks.cut, [Cut::DocumentStart, Cut::Clause, Cut::Sentence, Cut::Clause]);
}
