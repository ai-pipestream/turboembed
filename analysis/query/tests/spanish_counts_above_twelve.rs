//! A Spanish number above twelve said in words is a count unless the words
//! around it say it is a clock: `quince y treinta años` keeps its thirty
//! years, and `entre quince y veinte personas` and `las veinte victorias`
//! hold no time at all. The document grammar, the query grammar and a
//! query agree. Reference: 2026-07-14.

use turbo_analysis::ViewId;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, StructuredFilterPayload};

/// A text, the times it holds as surface and TIMEX, and the free text a
/// Spanish query keeps.
type Case = (&'static str, &'static [(&'static str, &'static str)], &'static str);

#[test]
fn counts_above_twelve_are_no_clocks_on_any_path() {
    let date = Date::new(2026, 7, 14).unwrap();
    let grammars = [("document", TimeAnnotator::spanish()), ("query", TimeAnnotator::spanish_for_queries())];
    let analyzer =
        OnePassQueryAnalyzer::builder().with_default_language("es").with_reference_date(date).build().unwrap();
    let cases: [Case; 4] = [
        ("quince y treinta años", &[("treinta años", "P30Y")], "quince"),
        ("entre quince y veinte personas", &[], "quince veinte personas"),
        ("las veinte victorias", &[], "veinte victorias"),
        // The clock beside a part of the day still reads.
        ("a las quince de la tarde", &[("quince de la tarde", "T15")], ""),
    ];
    let mut misses = Vec::new();
    for (text, want, free) in cases {
        for (mode, grammar) in &grammars {
            let times = grammar.find(text, ViewId::SOURCE, Some(DateTime::midnight(date)));
            let got: Vec<_> = times.spans.iter().map(|(ix, span)| (&text[span.range()], times.get(ix).timex)).collect();
            if got != want {
                misses.push(format!("{mode} grammar {text:?}: got {got:?}"));
            }
        }
        let plan = analyzer.analyze(text).unwrap();
        let got: Vec<_> = plan
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{text:?}: {f:?}") };
                (f.surface.as_str(), t.value_text.as_str())
            })
            .collect();
        if got != want || plan.free_text != free {
            misses.push(format!("query {text:?}: got {got:?}, free {:?}", plan.free_text));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
