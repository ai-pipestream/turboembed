//! A spaced meridiem's closing period belongs to the clock on both paths:
//! the query surface of `hoy a las dos p. m.` keeps the final dot, as the
//! document mention does, and unpaced `pm`, dotless `p. m`, and `p m.`
//! forms agree as before. Free prose after the clock, punctuation, a
//! counted noun beside a dot, and the filter's epoch are unchanged.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{Date, DateTime};
use turbo_grammar::TimeAnnotator;
use turbo_query::{OnePassQueryAnalyzer, StructuredFilterPayload};

fn document(text: &str) -> Vec<(String, usize, usize)> {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let times = TimeAnnotator::spanish().find(text, ViewId::SOURCE, Some(reference));
    times.spans.iter().map(|(_, s)| (text[s.range()].to_owned(), s.start as usize, s.end as usize)).collect()
}

fn query(text: &str) -> Vec<(String, usize, usize)> {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    analyzer
        .analyze(text)
        .unwrap()
        .filters
        .iter()
        .map(|f| (f.surface.clone(), f.span.start as usize, f.span.end as usize))
        .collect()
}

#[test]
fn a_spaced_meridiem_keeps_its_closing_period_on_both_paths() {
    for (text, surface, start, end) in [
        ("hoy a las dos p. m. puedes llamarme", "hoy a las dos p. m.", 0, 19),
        ("hoy a las dos a. m. puedes llamarme", "hoy a las dos a. m.", 0, 19),
        ("hoy a las dos P. M. puedes llamarme", "hoy a las dos P. M.", 0, 19),
        ("hoy a las dos p. m.", "hoy a las dos p. m.", 0, 19),
        ("hoy a las dos p. m., puedes llamarme", "hoy a las dos p. m.", 0, 19),
        ("hoy a las dos y cuarto p. m. puedes llamarme", "hoy a las dos y cuarto p. m.", 0, 28),
        // The unpaced and dotless forms agree as before, no dot added.
        ("hoy a las dos pm puedes llamarme", "hoy a las dos pm", 0, 16),
        ("hoy a las dos p. m puedes llamarme", "hoy a las dos p. m", 0, 18),
        ("hoy a las dos p m. puedes llamarme", "hoy a las dos p m", 0, 17),
        // A dot after a non-meridiem word is not swept in.
        ("hoy a las 3 km. desde casa", "hoy a las 3", 0, 11),
    ] {
        let want = vec![(surface.to_owned(), start, end)];
        assert_eq!(document(text), want, "document {text}");
        assert_eq!(query(text), want, "query {text}");
    }
}

#[test]
fn the_clock_keeps_its_epoch_beside_the_period() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let plan = analyzer.analyze("hoy a las dos p. m. puedes llamarme").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{plan:?}") };
    assert_eq!(filter.surface, "hoy a las dos p. m.");
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{filter:?}") };
    assert_eq!(t.value_text, "2026-07-14T14");
    assert!(plan.free_text.contains("puedes llamarme"), "{plan:?}");
}
