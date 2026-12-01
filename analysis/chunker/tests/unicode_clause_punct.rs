//! Unicode clause punctuation with text only (#877): curly and
//! guillemet quotes close; the semicolons and colons of every script,
//! and the dashes `--` stands for, are hard clause marks; and the
//! commas of every script are commas.

use turbo_analysis::{Document, Span, Spans, View, ViewId};
use turbo_analysis_layers::{Sentences, Tokens};
use turbo_chunker::{ClauseBreak, ClauseCosts, clause_cuts};

/// Every comma, semicolon and colon the clause cuts take, but ASCII.
const COMMAS: [&str; 21] = [
    "\u{055D}",
    "\u{060C}",
    "\u{07F8}",
    "\u{104A}",
    "\u{1363}",
    "\u{1802}",
    "\u{1808}",
    "\u{2E41}",
    "\u{3001}",
    "\u{A4FE}",
    "\u{A60D}",
    "\u{A6F5}",
    "\u{FE10}",
    "\u{FE11}",
    "\u{FE50}",
    "\u{FE51}",
    "\u{FF0C}",
    "\u{FF64}",
    "\u{1144D}",
    "\u{16E97}",
    "\u{1DA87}",
];
const SEMICOLONS: [&str; 11] = [
    "\u{037E}",
    "\u{0387}",
    "\u{061B}",
    "\u{1364}",
    "\u{204F}",
    "\u{2E35}",
    "\u{A6F6}",
    "\u{FE14}",
    "\u{FE54}",
    "\u{FF1B}",
    "\u{1DA89}",
];
const COLONS: [&str; 8] = [":", "\u{1365}", "\u{1804}", "\u{A6F4}", "\u{FE13}", "\u{FE55}", "\u{FF1A}", "\u{1DA8A}"];

fn cuts(text: &str) -> Vec<ClauseBreak> {
    let doc = Document::new(text);
    let view: View = doc.get::<View>().unwrap().clone();
    let mut s_spans = Spans::new(ViewId::SOURCE);
    s_spans.push(Span::new(0, text.len() as u32));
    let sentences = Sentences { spans: s_spans };
    // Whitespace tokens, punctuation attached as written.
    let mut t_spans = Spans::new(ViewId::SOURCE);
    let mut at = None;
    for (i, c) in text.char_indices().chain([(text.len(), ' ')]) {
        match (c.is_whitespace(), at) {
            (false, None) => at = Some(i),
            (true, Some(s)) => {
                t_spans.push(Span::new(s as u32, i as u32));
                at = None;
            }
            _ => {}
        }
    }
    let n = t_spans.len();
    let tokens = Tokens { spans: t_spans, sentence: Some(vec![turbo_analysis::Ix::new(0); n]) };
    clause_cuts(&sentences, &tokens, None, None, None, None, Some(&view), ClauseCosts::default())
        .sentences
        .into_iter()
        .next()
        .unwrap()
        .breaks
}

fn kinds(breaks: &[ClauseBreak]) -> Vec<&'static str> {
    breaks
        .iter()
        .map(|b| match b {
            ClauseBreak::Clause(_) => "clause",
            ClauseBreak::Phrase(_) => "phrase",
            ClauseBreak::Token(_) => "token",
            ClauseBreak::Held => "held",
        })
        .collect()
}

#[test]
fn curly_and_guillemet_quotes_behave_like_ascii_quotes() {
    let ascii = kinds(&cuts("\"He said\" then left"));
    let curly = kinds(&cuts("\u{201C}He said\u{201D} then left"));
    assert_eq!(curly, ascii, "curly quotes differ from ASCII quotes");
    let french = kinds(&cuts("\u{00AB}Il dit\u{00BB} puis parti"));
    assert_eq!(french, ascii, "guillemets differ from ASCII quotes");
}

#[test]
fn fullwidth_and_arabic_semicolons_are_hard_clause_marks() {
    let ascii = kinds(&cuts("yes but ; no more"));
    assert_eq!(kinds(&cuts("yes but \u{FF1B} no more")), ascii);
    assert_eq!(kinds(&cuts("yes but \u{061B} no more")), ascii);
    assert!(ascii.contains(&"clause"), "semicolon is a clause cut: {ascii:?}");
}

#[test]
fn commas_of_other_scripts_are_commas() {
    let ascii = kinds(&cuts("one two , three four"));
    assert!(ascii.contains(&"phrase"), "{ascii:?}");
    let and = kinds(&cuts("one two , and four"));
    assert!(and.contains(&"clause"), "{and:?}");
    for comma in COMMAS {
        assert_eq!(kinds(&cuts(&format!("one two {comma} three four"))), ascii, "{comma}");
        assert_eq!(kinds(&cuts(&format!("one two {comma} and four"))), and, "{comma}");
    }
}

#[test]
fn a_dash_between_clauses_is_the_double_hyphen() {
    let typed = kinds(&cuts("one two -- three four"));
    assert!(typed.contains(&"clause"), "{typed:?}");
    for dash in ["\u{2014}", "\u{2013}", "\u{2015}"] {
        assert_eq!(kinds(&cuts(&format!("one two {dash} three four"))), typed, "{dash}");
    }
}

#[test]
fn semicolons_and_colons_of_other_scripts_are_hard_clause_marks() {
    let ascii = kinds(&cuts("yes but ; no more"));
    for mark in SEMICOLONS.into_iter().chain(COLONS) {
        assert_eq!(kinds(&cuts(&format!("yes but {mark} no more"))), ascii, "{mark}");
    }
}

#[test]
fn an_en_dash_between_numbers_is_a_range_not_a_clause_mark() {
    let hyphen = kinds(&cuts("from 10 - 20 people came"));
    assert!(!hyphen.contains(&"clause"), "{hyphen:?}");
    for range in [
        "from 10 \u{2013} 20 people came",
        "pages 3 \u{2013} 7 and more",
        "cost $10 \u{2013} $20 total here",
        "from 10 \u{2013} $20 people came",
        "about 10% \u{2013} 20% total here",
        "from 10 \u{2013} -5 units here",
        "from 10 \u{FE32} 20 people came",
    ] {
        assert!(!kinds(&cuts(range)).contains(&"clause"), "{range}");
    }
    // Between words the en dash still cuts, as the em dash does.
    let em = kinds(&cuts("yes but \u{2014} no more"));
    assert_eq!(kinds(&cuts("yes but \u{2013} no more")), em);
    assert!(em.contains(&"clause"), "{em:?}");
}

#[test]
fn a_mark_of_any_script_beside_another_cuts_like_its_ascii_form() {
    for (ascii, other) in [
        ("one two , -- three four", "one two , \u{2014} three four"),
        ("one two ; -- three four", "one two ; \u{2014} three four"),
        ("one two -- , three four", "one two \u{2014} \u{055D} three four"),
        ("one two -- -- three four", "one two \u{2014} \u{2014} three four"),
        ("one two , -- three four", "one two \u{A6F5} \u{2015} three four"),
        ("one two ; -- three four", "one two \u{1364} \u{2013} three four"),
        ("one two : , three four", "one two \u{1365} \u{FF0C} three four"),
    ] {
        assert_eq!(kinds(&cuts(other)), kinds(&cuts(ascii)), "{other}");
    }
}

#[test]
fn the_vertical_and_small_dashes_cut_like_the_em_dash() {
    let em = kinds(&cuts("yes but \u{2014} no more"));
    for dash in ["\u{FE31}", "\u{FE32}", "\u{FE58}"] {
        assert_eq!(kinds(&cuts(&format!("yes but {dash} no more"))), em, "{dash}");
    }
}

#[test]
fn a_mark_inside_a_number_is_no_cut() {
    for (with, without) in [
        ("we paid 1,000 for it", "we paid 1000 for it"),
        ("we paid 1.000,50 for it", "we paid 1000 for it"),
        ("we met at 12:30 then", "we met at 1230 then"),
    ] {
        assert_eq!(kinds(&cuts(with)), kinds(&cuts(without)), "{with}");
    }
}
