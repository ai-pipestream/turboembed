//! `this day a year ago` is one day: a pointing word (`this`, `that`,
//! `same`) before `day`, `date` or `time` names the day the offset lands
//! on, with one stressing word in between (`this very day`) or
//! punctuation after the day word (`this day; a year ago`). A noun in
//! between leaves the offset its period (`this release date 2 years
//! ago`). Read on Tuesday 2026-07-14.

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryProfileBuilder, StructuredFilterPayload, TimeGrain, TimeKind,
};

fn local(day: &str) -> Option<i64> {
    Some(DateTime::parse(&format!("{day}T00:00")).unwrap().local_seconds())
}

fn reference() -> Date {
    Date::new(2026, 7, 14).unwrap()
}

/// The kind, bounds and grain of the filter with this surface, through
/// the one-pass analyzer and, for English, the query profile.
fn offset(language: &str, query: &str, surface: &str) -> (TimeKind, Option<i64>, Option<i64>, TimeGrain) {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_reference_date(reference())
        .with_default_language(language)
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let found = plan
        .filters
        .iter()
        .find_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) if f.surface == surface => {
                Some((t.kind, t.start_epoch_seconds, t.end_epoch_seconds, t.grain))
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("{language} {query}: no {surface}"));
    if language == "en" {
        let profile = QueryProfileBuilder::new().with_reference_date(reference()).build().unwrap();
        let analysis = profile.analyze(query).unwrap();
        let listed = analysis
            .temporal_filters()
            .find(|(f, _)| f.surface == surface)
            .map(|(_, t)| (t.start_epoch_seconds, t.end_epoch_seconds, t.grain))
            .unwrap_or_else(|| panic!("profile {query}: no {surface}"));
        assert_eq!(listed, (found.1, found.2, found.3), "profile {query}");
    }
    found
}

#[test]
fn a_stressed_or_punctuated_day_word_keeps_the_day() {
    for (query, surface, day) in [
        ("this very day a year ago", "a year ago", "2025-07-14"),
        ("that very day a year ago", "a year ago", "2025-07-14"),
        ("this exact date a year ago", "a year ago", "2025-07-14"),
        ("this particular day a year ago", "a year ago", "2025-07-14"),
        ("this precise time a year ago", "a year ago", "2025-07-14"),
        ("on this very day 2 years ago", "2 years ago", "2024-07-14"),
        ("this exact day 2 years ago", "2 years ago", "2024-07-14"),
        ("the very same day a year ago", "a year ago", "2025-07-14"),
        ("the exact same day a year ago", "a year ago", "2025-07-14"),
        ("this day... a year ago", "a year ago", "2025-07-14"),
        ("this day; a year ago", "a year ago", "2025-07-14"),
        ("this day, a year ago", "a year ago", "2025-07-14"),
        ("this “day” a year ago", "a year ago", "2025-07-14"),
        ("this \"day\" a year ago", "a year ago", "2025-07-14"),
        ("This Very Day three months ago", "three months ago", "2026-04-14"),
    ] {
        let end = local(day).map(|s| s + 86_400);
        assert_eq!(offset("en", query, surface), (TimeKind::Date, local(day), end, TimeGrain::Day), "{query}");
    }
}

#[test]
fn a_noun_between_the_pointing_word_and_the_day_word_leaves_the_period() {
    for (query, surface, start, end) in [
        ("this release date 2 years ago", "2 years ago", "2024-01-01", "2025-01-01"),
        ("that response time 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("this very release date a year ago", "a year ago", "2025-01-01", "2026-01-01"),
        ("very day a year ago", "a year ago", "2025-01-01", "2026-01-01"),
        ("exact date 3 months ago", "3 months ago", "2026-04-01", "2026-05-01"),
        ("this very long day a year ago", "a year ago", "2025-01-01", "2026-01-01"),
    ] {
        let found = offset("en", query, surface);
        assert_eq!((found.0, found.1, found.2), (TimeKind::DateRange, local(start), local(end)), "{query}");
    }
}
