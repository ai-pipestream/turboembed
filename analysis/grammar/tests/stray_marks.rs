//! A combining mark glued to a numeral, or alone before one, is a word
//! lexeme: the numeral, amount or quantity it touches is not read. Only
//! marks with no base character before a letter are punctuation
//! (`> \u{301}las 15:00`, in `signed_comparisons.rs`).

use turbo_analysis::ViewId;
use turbo_grammar::annotator::GrammarAnnotator;

type Mentions<'a> = Vec<(usize, &'a str)>;
/// Numbers, quantities and money, as [`read`] gives them.
type Want = [&'static [(usize, &'static str)]; 3];

/// The numbers, quantities and money `text` reads as, by start byte and
/// surface.
fn read(text: &str) -> [Mentions<'_>; 3] {
    let found = GrammarAnnotator::english().find(text, ViewId::SOURCE);
    let at = |s: turbo_analysis::Span| (s.range().start, &text[s.range()]);
    [
        found.numbers.spans.iter().map(|(_, s)| at(s)).collect(),
        found.quantities.spans.iter().map(|(_, s)| at(s)).collect(),
        found.money.spans.iter().map(|(_, s)| at(s)).collect(),
    ]
}

#[test]
fn a_numeral_touching_a_stray_mark_is_not_read() {
    let cases: [(&str, Want); 5] = [
        (
            "5\u{301} 1\u{301}234 e\u{301}5 x\u{301}-5 5 \u{301} 12\u{323},5 1,234\u{301} -5\u{300}",
            [&[(20, "5"), (22, "5"), (32, "5")], &[], &[]],
        ),
        (
            "$5\u{301} and e\u{301}$5 and $\u{301}5 and 5\u{301} USD and USD 5\u{301}",
            [&[(13, "5")], &[], &[(12, "$5")]],
        ),
        ("e\u{301}5 kg is joined, \u{301}5 kg starts the text.", [&[], &[], &[]]),
        ("-\u{301}5", [&[], &[], &[]]),
        ("\u{301}5 kg", [&[], &[], &[]]),
    ];
    let mut misses = Vec::new();
    for (text, want) in cases {
        let got = read(text);
        if got.iter().zip(want).any(|(g, w)| g.as_slice() != w) {
            misses.push(format!("{text:?}: got {got:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
