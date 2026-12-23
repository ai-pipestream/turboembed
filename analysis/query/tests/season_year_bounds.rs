//! A season with an explicit or reference-resolved year is a bounded
//! filter (#3931): meteorological Northern-hemisphere bounds documented in
//! docs/grammar.md (spring March to June, summer June to September, fall
//! September to December, winter December to March of the next year). A
//! bare season with no year stays free text, and `FY2026` stays free text
//! too: the grammar has no fiscal-year convention. Reference: 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn one_pass(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn profile(lang: &str) -> QueryAnalysisProfile {
    turbo_query::QueryProfileBuilder::new()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// (language, query, filter surface, timex value, start, end)
const BOUNDED: &[(&str, &str, &str, &str, &str, &str)] = &[
    ("en", "summer 2026", "summer 2026", "2026-SU", "2026-06-01T00:00", "2026-09-01T00:00"),
    ("en", "this summer", "this summer", "2026-SU", "2026-06-01T00:00", "2026-09-01T00:00"),
    ("en", "next summer", "next summer", "2027-SU", "2027-06-01T00:00", "2027-09-01T00:00"),
    ("en", "fall 2025", "fall 2025", "2025-FA", "2025-09-01T00:00", "2025-12-01T00:00"),
    ("en", "autumn 2025", "autumn 2025", "2025-FA", "2025-09-01T00:00", "2025-12-01T00:00"),
    ("en", "spring 2026", "spring 2026", "2026-SP", "2026-03-01T00:00", "2026-06-01T00:00"),
    ("en", "winter 2026", "winter 2026", "2026-WI", "2026-12-01T00:00", "2027-03-01T00:00"),
    ("en", "summer of 2026", "summer of 2026", "2026-SU", "2026-06-01T00:00", "2026-09-01T00:00"),
    ("es", "verano de 2026", "verano de 2026", "2026-SU", "2026-06-01T00:00", "2026-09-01T00:00"),
    ("es", "oto\u{f1}o de 2025", "oto\u{f1}o de 2025", "2025-FA", "2025-09-01T00:00", "2025-12-01T00:00"),
    ("es", "este verano", "este verano", "2026-SU", "2026-06-01T00:00", "2026-09-01T00:00"),
    ("nl", "zomer van 2026", "zomer van 2026", "2026-SU", "2026-06-01T00:00", "2026-09-01T00:00"),
];

#[test]
fn a_season_with_a_year_is_a_bounded_filter_in_both_query_apis() {
    let mut misses = Vec::new();
    for &(lang, query, surface, timex, start, end) in BOUNDED {
        let want = (Some(local(start)), Some(local(end)));
        let plan = one_pass(lang).analyze(query).unwrap();
        match plan.filters.as_slice() {
            [f] if plan.free_text.is_empty() => {
                let StructuredFilterPayload::Temporal(t) = &f.payload else {
                    misses.push(format!("{lang} {query:?}: not temporal"));
                    continue;
                };
                if f.surface != surface || t.value_text != timex || (t.start_epoch_seconds, t.end_epoch_seconds) != want
                {
                    misses.push(format!(
                        "{lang} {query:?}: {:?}",
                        (&f.surface, &t.value_text, t.start_epoch_seconds, t.end_epoch_seconds)
                    ));
                }
            }
            _ => misses.push(format!("{lang} {query:?}: filters {:?} free {:?}", plan.filters, plan.free_text)),
        }
        let analysis = profile(lang).analyze(query).unwrap();
        let mut filters = analysis.temporal_filters();
        match (filters.next(), filters.next()) {
            (Some((f, t)), None) if analysis.free_text.is_empty() && f.surface == surface && t.value_text == timex => {
                if (t.start_epoch_seconds, t.end_epoch_seconds) != want {
                    misses
                        .push(format!("{lang} {query:?} profile: {:?}", (t.start_epoch_seconds, t.end_epoch_seconds)));
                }
            }
            _ => misses.push(format!("{lang} {query:?} profile: {:?}", analysis.filters)),
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A range whose ends are seasons with years is one bounded range over the
/// whole phrase, from the first season's start to where the last season
/// starts, as `to 2018` ends where 2018 starts.
#[test]
fn a_range_between_seasons_with_years_is_one_bounded_range() {
    let rows: &[(&str, &str, &str, &str)] = &[
        ("en", "from summer 2025 to fall 2025", "2025-06-01T00:00", "2025-09-01T00:00"),
        ("en", "between spring 2025 and fall 2025", "2025-03-01T00:00", "2025-09-01T00:00"),
        ("es", "desde el verano de 2025 hasta el oto\u{f1}o de 2025", "2025-06-01T00:00", "2025-09-01T00:00"),
        ("nl", "van zomer 2025 tot herfst 2025", "2025-06-01T00:00", "2025-09-01T00:00"),
    ];
    let mut misses = Vec::new();
    for &(lang, query, start, end) in rows {
        let want = (Some(local(start)), Some(local(end)));
        let plan = one_pass(lang).analyze(query).unwrap();
        let ok = plan.filters.len() == 1
            && plan.free_text.is_empty()
            && plan.filters[0].surface == query
            && matches!(&plan.filters[0].payload, StructuredFilterPayload::Temporal(t)
                if (t.start_epoch_seconds, t.end_epoch_seconds) == want);
        if !ok {
            misses.push(format!("{lang} {query:?}: {:?}", plan.filters));
        }
        let analysis = profile(lang).analyze(query).unwrap();
        let mut temporal = analysis.temporal_filters();
        let ok = analysis.filters.len() == 1
            && analysis.free_text.is_empty()
            && temporal
                .next()
                .is_some_and(|(f, t)| f.surface == query && (t.start_epoch_seconds, t.end_epoch_seconds) == want);
        if !ok {
            misses.push(format!("{lang} {query:?} profile: {:?}", analysis.filters));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A bare season names no year, so it has no bounds and stays free text;
/// `FY2026` names a fiscal year, which the grammar bounds for no one, so
/// it stays free text as well (#3931).
#[test]
fn a_bare_season_and_a_fiscal_year_stay_free_text() {
    let mut misses = Vec::new();
    for (lang, query, words) in [
        ("en", "summer", 1),
        ("en", "from summer to fall", 2),
        ("es", "verano", 1),
        ("es", "desde el verano hasta el oto\u{303}o", 2),
        ("nl", "zomer", 1),
        ("en", "FY2026", 1),
        ("en", "in FY2026", 1),
    ] {
        let plan = one_pass(lang).analyze(query).unwrap();
        if !plan.filters.is_empty() || plan.free_text.split_whitespace().count() < words {
            misses.push(format!("{lang} {query:?}: {:?} free {:?}", plan.filters, plan.free_text));
        }
        let analysis = profile(lang).analyze(query).unwrap();
        if !analysis.filters.is_empty() || analysis.free_text.split_whitespace().count() < words {
            misses.push(format!("{lang} {query:?} profile: {:?} free {:?}", analysis.filters, analysis.free_text));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
