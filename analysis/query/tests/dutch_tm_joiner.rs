//! `t/m` (tot en met, "up to and including") between two numbers is the
//! Dutch range joiner, not tonnes: `31 t/m 2 juli` and `1 t/m 3` read no
//! quantity `31 t` or `1 t` in any profile. A tonne after a number with
//! no second number after `t/m` (`5 t`, `5 t/m beton`), or glued to one
//! (`2 t/m3`, tonnes per cubic metre), keeps its reading. Reference:
//! 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

const LANGUAGES: [&str; 3] = ["en", "es", "nl"];

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// The surface of each quantity filter in `query`, then the free text.
fn quantities(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<String>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let surfaces = plan
        .filters
        .iter()
        .filter(|f| matches!(f.payload, StructuredFilterPayload::Quantity { .. }))
        .map(|f| f.surface.clone())
        .collect();
    (surfaces, plan.free_text)
}

#[test]
fn tm_between_two_numbers_is_no_tonne() {
    let mut failures = Vec::new();
    for lang in LANGUAGES {
        let analyzer = analyzer(lang);
        for query in ["31 t/m 2 juli", "1 t/m 3 juli", "van 1 t/m 3 juli", "1 t/m 3", "31 t/m 2", "1 T/M 3 juli"] {
            let (got, free) = quantities(&analyzer, query);
            if !got.is_empty() {
                failures.push(format!("{lang} {query:?}: got {got:?}, free {free:?}; want no quantity"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// With no time reading, the whole query stays free text.
#[test]
fn an_unread_tm_range_is_free_text() {
    let mut failures = Vec::new();
    for (lang, query, free) in [
        ("en", "31 t/m 2 juli", "31 t m 2 juli"),
        ("es", "1 t/m 3 juli", "1 t m 3 juli"),
        ("en", "1 t/m 3", "1 t m 3"),
        ("nl", "31 t/m 2", "31 t m 2"),
    ] {
        let plan = analyzer(lang).analyze(query).unwrap();
        if !plan.filters.is_empty() || plan.free_text != free {
            failures.push(format!(
                "{lang} {query:?}: got {:?}, free {:?}; want none, {free:?}",
                plan.filters, plan.free_text
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A tonne with no second number after `t/m`, or with one glued to it,
/// keeps its quantity, and the Dutch range keeps its bounds.
#[test]
fn neighbouring_tonnes_and_ranges_keep_their_readings() {
    let mut failures = Vec::new();
    for lang in LANGUAGES {
        let analyzer = analyzer(lang);
        for (query, want) in
            [("5 t", "5 t"), ("5 t/m", "5 t"), ("5 t/m beton", "5 t"), ("2 t/m3", "2 t"), ("1t/m3", "1t")]
        {
            let (got, free) = quantities(&analyzer, query);
            if got != [want] {
                failures.push(format!("{lang} {query:?}: got {got:?}, free {free:?}; want [{want:?}]"));
            }
        }
    }
    let plan = analyzer("nl").analyze("1 t/m 3 juli").unwrap();
    let got: Vec<_> = plan
        .filters
        .iter()
        .map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => (f.comparison, t.start_epoch_seconds, t.end_epoch_seconds),
            other => panic!("{other:?}"),
        })
        .collect();
    let want = [(QueryComparisonOp::Range, Some(local("2026-07-01T00:00")), Some(local("2026-07-04T00:00")))];
    if got != want {
        failures.push(format!("nl \"1 t/m 3 juli\": got {got:?}; want {want:?}"));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
