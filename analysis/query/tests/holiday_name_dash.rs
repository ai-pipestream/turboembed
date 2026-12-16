//! A dash inside a holiday's name reads as the hyphen does, and the
//! week of a holiday never reads as two filters. Reference date Tuesday
//! 2026-07-14.
//!
//! The dash is a Unicode hyphen (U+2010), an en dash (U+2013) or an em
//! dash (U+2014): each dashed name reads exactly as its hyphen twin in
//! the en, es and nl profiles. An en dash between two weekdays is still
//! a range. The week of a holiday names the holiday alone, with the
//! week word left as free text, wherever the holiday reads at all; a
//! week of a name that reads no filter reads no filter.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn day(s: &str) -> Option<i64> {
    Some(DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds())
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// The temporal filters of `query` with its free text, after checking
/// that no two filters overlap and that each surface is its span's text.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap_or_else(|e| panic!("{query}: {e:?}"));
    for pair in plan.filters.windows(2) {
        assert!(pair[0].span.end <= pair[1].span.start, "{query}: overlapping filters {:?}", plan.filters);
    }
    let rows = plan
        .filters
        .iter()
        .filter_map(|f| {
            assert_eq!(&query[f.span.range()], f.surface, "{query}");
            let StructuredFilterPayload::Temporal(t) = &f.payload else { return None };
            Some((f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
        })
        .collect();
    (rows, plan.free_text)
}

#[test]
fn dash_twins_read_as_the_hyphen_does() {
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for dash in ['\u{2010}', '\u{2013}', '\u{2014}'] {
            for name in [
                "black-friday",
                "good-friday",
                "Black-Friday deals",
                "viernes-negro",
                "viernes-santo",
                "ofertas viernes-negro",
                "goede-vrijdag",
            ] {
                let dashed = name.replace('-', &dash.to_string());
                let (mut got, _) = rows(&analyzer, &dashed);
                // Both spellings used to leave a bare weekday in the query window.
                if got.iter().any(|r| matches!(r.0.to_ascii_lowercase().as_str(), "friday" | "viernes" | "vrijdag")) {
                    misses.push(format!("{lang} {dashed:?}: weekday escaped its holiday name: {got:?}"));
                }
                for row in &mut got {
                    row.0 = row.0.replace(dash, "-");
                }
                let (want, _) = rows(&analyzer, name);
                if got != want {
                    misses.push(format!("{lang} {dashed:?}: got {got:?}, the hyphen reads {want:?}"));
                }
            }
        }
        let week = ("monday\u{2013}friday".to_owned(), QueryComparisonOp::Range, day("2026-07-13"), day("2026-07-18"));
        let (got, _) = rows(&analyzer, "monday\u{2013}friday");
        if got != vec![week] {
            misses.push(format!("{lang} monday to friday: {got:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn a_week_of_a_holiday_is_never_two_filters() {
    let mut misses = Vec::new();
    // A week of a holiday that reads alone reads that same filter, with
    // only the week word left as free text.
    for (lang, week_of, alone, week_word) in [
        ("en", "the week of christmas", "christmas", "week"),
        ("en", "week of easter", "easter", "week"),
        ("es", "la semana de navidad", "navidad", "semana"),
        ("es", "semana de pascua", "pascua", "semana"),
        ("nl", "de week van kerst", "kerst", "week"),
        ("nl", "week van pasen", "pasen", "week"),
        ("nl", "de week van dag van de arbeid", "dag van de arbeid", "week"),
        ("nl", "de week van goede vrijdag", "goede vrijdag", "week"),
    ] {
        let analyzer = analyzer(lang);
        let (got, free) = rows(&analyzer, week_of);
        let (want, _) = rows(&analyzer, alone);
        if got != want || got.len() != 1 {
            misses.push(format!("{lang} {week_of:?}: got {got:?}, the holiday alone reads {want:?}"));
        }
        if free != week_word {
            misses.push(format!("{lang} {week_of:?}: free text {free:?}, want {week_word:?}"));
        }
    }
    // A week of a longer name reads fewer than two temporal filters,
    // whatever the name reads on its own.
    for (lang, query) in [
        ("en", "the week of labor day"),
        ("en", "week of labor day"),
        ("en", "the week of black friday"),
        ("en", "the week of good friday"),
        ("es", "la semana del d\u{ed}a del trabajo"),
        ("es", "semana del d\u{ed}a del trabajo"),
        ("es", "la semana de a\u{f1}o nuevo"),
        ("es", "la semana de viernes santo"),
        ("es", "semana de viernes santo"),
        ("nl", "week van dag van de arbeid"),
    ] {
        let analyzer = analyzer(lang);
        let (got, _) = rows(&analyzer, query);
        if got.len() >= 2 {
            misses.push(format!("{lang} {query:?}: two filters {got:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
