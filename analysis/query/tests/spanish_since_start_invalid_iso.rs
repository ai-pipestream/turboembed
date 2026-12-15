//! A since/start cue does not rescue a fully invalid ISO date: `desde
//! 2026-13-01` and `a partir de 2026-13-01` name month 13, which never
//! resolves, so both paths read nothing, as they do without the cue and
//! as English already does. The look-back reaches the cue through
//! `de`/`del` and the articles. A document can contain an impossible
//! day. Only a resolvable date supplies a query bound.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{Date, DateTime};
use turbo_grammar::TimeAnnotator;
use turbo_query::OnePassQueryAnalyzer;

fn document(text: &str) -> Vec<String> {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let times = TimeAnnotator::spanish().find(text, ViewId::SOURCE, Some(reference));
    times.spans.iter().map(|(_, s)| text[s.range()].to_owned()).collect()
}

fn english_document(text: &str) -> Vec<String> {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let times = TimeAnnotator::english().find(text, ViewId::SOURCE, Some(reference));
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
fn a_since_or_start_cue_does_not_rescue_a_fully_invalid_iso_date() {
    for (text, free) in [
        ("desde 2026-13-01", "2026 13 01"),
        ("a partir de 2026-13-01", "partir 2026 13 01"),
        ("desde el 2026-13-01", "2026 13 01"),
        ("desde la 2026-13-01", "2026 13 01"),
        ("a partir del 2026-13-01", "partir 2026 13 01"),
        ("a partir de la 2026-13-01", "partir 2026 13 01"),
        ("desde 2026-00-10", "2026 00 10"),
        ("desde 2026-12-32", "2026 12 32"),
        ("desde 2026-13-32", "2026 13 32"),
    ] {
        assert_eq!(document(text), Vec::<String>::new(), "document {text}");
        let (filters, got_free) = query(text);
        assert_eq!(filters, Vec::<String>::new(), "query {text}");
        assert_eq!(got_free, free, "{text}");
    }
}

#[test]
fn an_impossible_start_cannot_bind_the_query_but_keeps_a_valid_end() {
    for (text, expected) in
        [("desde 2026-02-30", vec![]), ("desde 2026-02-30 hasta 2026-03-01", vec!["hasta 2026-03-01"])]
    {
        assert_eq!(document(text), [text]);
        let (filters, free) = query(text);
        assert_eq!(filters, expected, "{text}");
        assert_eq!(free, "2026 02 30", "{text}");
    }
}

#[test]
fn since_start_controls_keep_their_readings() {
    for text in [
        "desde 2026-12-01",
        "a partir de 2026-12-01",
        "desde 2026",
        "desde el 15 de agosto",
        "desde las 3",
        "desde 2026-12-01 hasta 2027-01-01",
    ] {
        let doc = document(text);
        assert_eq!(doc, vec![text.to_owned()], "document {text}");
        let (filters, _) = query(text);
        assert_eq!(filters, vec![text.to_owned()], "query {text}");
    }
    // The plain malformed readings without the cue are unchanged: the
    // document keeps its mention and the query keeps declining it.
    assert_eq!(document("de 2026-13-01"), vec!["de 2026-13-01".to_owned()]);
    assert_eq!(query("de 2026-13-01").0, Vec::<String>::new());
    assert_eq!(query("2026-13-01").0, Vec::<String>::new());
    // English parity: since/from already read nothing on the document path.
    assert_eq!(english_document("since 2026-13-01"), Vec::<String>::new());
    assert_eq!(english_document("from 2026-13-01"), Vec::<String>::new());
}
