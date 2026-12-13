//! A Spanish approximate cue does not rescue a fully invalid ISO date
//! from a coarser-year fallback: `cerca de 2026-13-01` names month 13,
//! which never resolves, so both paths read nothing, as they do without
//! the cue and as English does. Valid dates, a lenient day the calendar
//! rolls (`2026-02-30`, kept as a day), and the plain malformed-date
//! reading (`de 2026-13-01` without the cue) are unchanged.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{Date, DateTime};
use turbo_grammar::TimeAnnotator;
use turbo_query::OnePassQueryAnalyzer;

fn document(text: &str) -> Vec<String> {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let times = TimeAnnotator::spanish().find(text, ViewId::SOURCE, Some(reference));
    times.spans.iter().map(|(_, s)| text[s.range()].to_owned()).collect()
}

fn query(text: &str) -> (Vec<String>, String) {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(text).unwrap();
    (plan.filters.iter().map(|f| f.surface.clone()).collect(), plan.free_text)
}

#[test]
fn an_approximate_cue_does_not_rescue_a_fully_invalid_iso_date() {
    // `de` is a time-context word, so the free text holds the cue and
    // the date pieces, not the connector.
    for (text, free) in [
        ("cerca de 2026-13-01", "cerca 2026 13 01"),
        ("alrededor de 2026-13-01", "alrededor 2026 13 01"),
        ("cerca de 2026-00-01", "cerca 2026 00 01"),
        ("alrededor de 2026-01-32", "alrededor 2026 01 32"),
    ] {
        assert_eq!(document(text), Vec::<String>::new(), "document {text}");
        let (filters, got_free) = query(text);
        assert_eq!(filters, Vec::<String>::new(), "query {text}");
        assert_eq!(got_free, free, "{text}");
    }
}

#[test]
fn approximate_controls_keep_their_readings() {
    for text in [
        "cerca de 2026-12-01",
        "alrededor de 2026-12-01",
        "cerca de 2026-02-30",
        "alrededor del 15 de agosto",
        "cerca de 2026",
    ] {
        let doc = document(text);
        assert_eq!(doc, vec![text.to_owned()], "document {text}");
        let (filters, _) = query(text);
        assert_eq!(filters, vec![text.to_owned()], "query {text}");
    }
    // The plain malformed date keeps its document reading, and the query
    // keeps declining it, cue or not.
    assert_eq!(document("de 2026-13-01"), vec!["de 2026-13-01".to_owned()]);
    assert_eq!(query("de 2026-13-01").0, Vec::<String>::new());
    assert_eq!(query("2026-13-01").0, Vec::<String>::new());
}

#[test]
fn english_around_matches_on_the_same_bytes() {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    for (text, want) in [("around 2026-13-01", Vec::new()), ("around 2026-12-01", vec!["around 2026-12-01".to_owned()])]
    {
        let times = TimeAnnotator::english().find(text, ViewId::SOURCE, Some(reference));
        let got: Vec<_> = times.spans.iter().map(|(_, s)| text[s.range()].to_owned()).collect();
        assert_eq!(got, want, "{text}");
    }
}
