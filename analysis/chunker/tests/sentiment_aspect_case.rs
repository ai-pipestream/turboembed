//! A sentiment aspect is one aspect whatever the case of its mentions,
//! in any script: the key is Unicode case folded, not ASCII lowercased.

use turbo_analysis::*;
use turbo_analysis_layers::*;
use turbo_chunker::{SentimentShift, sentiment_shift};

/// The boundary cost between `<a> good.` and `<b> good.`, each with one
/// positive term aspect on its first token.
fn shift(a: &str, b: &str) -> Vec<i32> {
    let text = format!("{a} good. {b} good.");
    let doc = Document::new(text.as_str());
    let view = doc.get::<View>().unwrap();
    let s2 = a.len() as u32 + 7;
    let mut sents = Spans::new(ViewId::SOURCE);
    sents.push(Span::new(0, a.len() as u32 + 6));
    sents.push(Span::new(s2, text.len() as u32));
    let sents = Sentences { spans: sents };
    let mut toks = Spans::new(ViewId::SOURCE);
    toks.push(Span::new(0, a.len() as u32));
    toks.push(Span::new(s2, s2 + b.len() as u32));
    let toks = Tokens { spans: toks, sentence: Some(vec![Ix::new(0), Ix::new(1)]) };
    let mut aspects = Aspects::new(TagSet::new("aspect", &[]));
    for i in 0..2u32 {
        aspects.push(Aspect {
            target: AspectTarget::Term { tokens: IxRange::new(i, i + 1), sentence: Some(Ix::new(i)) },
            category: None,
            polarity: PolarityScores::new(0.9, 0.05, 0.05),
            opinions: &[],
        });
    }
    sentiment_shift(&sents, Some(view), Some(&toks), None, Some(&aspects), None, SentimentShift::default()).cost
}

#[test]
fn case_does_not_make_a_new_aspect() {
    let same = shift("Service", "Service");
    assert_ne!(shift("Service", "Food"), same, "a different aspect costs a cut");
    for (a, b) in [
        ("Service", "SERVICE"),
        ("Caf\u{e9}", "CAF\u{c9}"),
        ("\u{c4}rzte", "\u{e4}rzte"),
        ("Stra\u{df}e", "STRASSE"),
        ("\u{3a3}\u{3bf}\u{3c6}\u{3af}\u{3b1}", "\u{3c3}\u{3bf}\u{3c6}\u{3af}\u{3b1}"),
        ("Caf\u{e9}", "Cafe\u{301}"),
    ] {
        assert_eq!(shift(a, b), same, "{a} / {b}");
    }
}
