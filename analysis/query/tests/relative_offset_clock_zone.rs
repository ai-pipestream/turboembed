//! A clock before an offset is read on the day the offset lands on, and
//! words that belong to the clock do not part the two: a time zone (`at
//! 5pm EST a week ago`), `local time` or a region before `time`, or
//! `sharp`. Another word in between leaves the offset its period. Read
//! on Tuesday 2026-07-14.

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
fn a_zone_after_the_clock_keeps_the_day_of_the_offset() {
    for (language, query, surface, day) in [
        ("en", "at 5pm EST a week ago", "a week ago", "2026-07-07"),
        ("en", "5pm UTC a month ago", "a month ago", "2026-06-14"),
        ("en", "at 17:00 GMT a month ago", "a month ago", "2026-06-14"),
        ("en", "at 9am Pacific time a week ago", "a week ago", "2026-07-07"),
        ("en", "at 5pm local time a week ago", "a week ago", "2026-07-07"),
        ("en", "at 5pm sharp a week ago", "a week ago", "2026-07-07"),
        ("en", "at 5pm EST 3 weeks ago", "3 weeks ago", "2026-06-23"),
        ("en", "5pm UTC 3 months ago", "3 months ago", "2026-04-14"),
        ("en", "at 5pm local time 3 weeks ago", "3 weeks ago", "2026-06-23"),
        ("es", "a las 17:00 UTC hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 5 CET hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 17:00 UTC hace 3 meses", "hace 3 meses", "2026-04-14"),
        ("nl", "om 17:00 UTC een maand geleden", "een maand geleden", "2026-06-14"),
        ("nl", "om 5 uur CET een maand geleden", "een maand geleden", "2026-06-14"),
        ("nl", "om 17:00 UTC 3 maanden geleden", "3 maanden geleden", "2026-04-14"),
    ] {
        let end = local(day).map(|s| s + 86_400);
        let found = offset(language, query, surface);
        assert_eq!(found, (TimeKind::Date, local(day), end, TimeGrain::Day), "{language} {query}");
    }
}

#[test]
fn another_word_after_the_clock_leaves_the_period() {
    for (query, surface, start, end) in [
        ("at 5pm meeting 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("at 5pm response time 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("at 5pm EST meeting 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("at 5pm est. sales 3 months ago", "3 months ago", "2026-04-01", "2026-05-01"),
        ("5pm or EST 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
    ] {
        let found = offset("en", query, surface);
        assert_eq!((found.0, found.1, found.2), (TimeKind::DateRange, local(start), local(end)), "{query}");
    }
}
