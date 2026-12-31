//! `this day a year ago` is one day: a pointing word (`this`, `that`,
//! `same`) before `day`, `date` or `time` names the day the offset lands
//! on, with one stressing word in between (`this very day`) or
//! punctuation after the day word (`this day; a year ago`). A noun in
//! between leaves the offset its period (`this release date 2 years
//! ago`). The words may stand on either side of the offset and name any
//! moment (`a year ago at this hour`), in every query language. Read on
//! Tuesday 2026-07-14.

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

/// Words that point at a moment name the day on either side of the
/// offset, in every query language and after any count.
#[test]
fn a_pointed_moment_on_either_side_keeps_the_day() {
    type Row = (&'static str, &'static [&'static str], &'static [(&'static str, &'static str)]);
    let grid: [Row; 3] = [
        (
            "en",
            &[
                "on this day",
                "on this date",
                "at this time",
                "this time",
                "at this hour",
                "at the same hour",
                "this hour",
                "at this moment",
                "at this very moment",
                "at this point",
                "at this time of day",
                "around that date",
                "today",
                "exactly",
            ],
            &[
                ("a year ago", "2025-07-14"),
                ("two years ago", "2024-07-14"),
                ("2 years ago", "2024-07-14"),
                ("a month ago", "2026-06-14"),
                ("a week ago", "2026-07-07"),
            ],
        ),
        (
            "es",
            &[
                "a esta hora",
                "a esa hora",
                "a la misma hora",
                "a esta misma hora",
                "a estas horas",
                "en este momento",
                "en el mismo momento",
                "por estas fechas",
                "en esas fechas",
                "en esta época",
                "a estas alturas",
                "en este día",
                "en esta fecha",
                "este día",
                "tal día como hoy",
                "hoy",
                "exactamente",
            ],
            &[
                ("hace un año", "2025-07-14"),
                ("hace 2 años", "2024-07-14"),
                ("hace un mes", "2026-06-14"),
                ("hace 3 meses", "2026-04-14"),
                ("hace una semana", "2026-07-07"),
            ],
        ),
        (
            "nl",
            &[
                "rond deze tijd",
                "om deze tijd",
                "deze tijd",
                "rond dezelfde tijd",
                "op dat moment",
                "op hetzelfde moment",
                "dit moment",
                "op dit uur",
                "op dit tijdstip",
                "deze dag",
                "vandaag",
                "precies",
            ],
            &[
                ("een jaar geleden", "2025-07-14"),
                ("2 jaar geleden", "2024-07-14"),
                ("een maand geleden", "2026-06-14"),
                ("3 maanden geleden", "2026-04-14"),
                ("een week geleden", "2026-07-07"),
            ],
        ),
    ];
    for (language, moments, offsets) in grid {
        for (moment, (surface, day)) in moments.iter().flat_map(|m| offsets.iter().map(move |o| (m, o))) {
            for query in [format!("{moment} {surface}"), format!("{surface} {moment}")] {
                let end = local(day).map(|s| s + 86_400);
                let found = offset(language, &query, surface);
                assert_eq!(found, (TimeKind::Date, local(day), end, TimeGrain::Day), "{language} {query}");
            }
        }
    }
    for (language, query, surface) in [
        ("en", "the same time as a year ago", "a year ago"),
        ("en", "a year ago at this time we met", "a year ago"),
        ("en", "at this point in time a year ago", "a year ago"),
        ("en", "a year ago at this point in time", "a year ago"),
        ("en", "a year ago to this day", "a year ago"),
        ("en", "at this hour of the night a year ago", "a year ago"),
        ("en", "a year ago on a day like today", "a year ago"),
        ("es", "hace un año más o menos a estas alturas", "hace un año"),
        ("es", "a esta hora de la mañana hace un año", "hace un año"),
        ("es", "a estas horas de la tarde hace un año", "hace un año"),
        ("es", "en este momento preciso hace un año", "hace un año"),
        ("es", "hace un año en este momento exacto", "hace un año"),
        ("es", "en este preciso momento hace un año", "hace un año"),
        ("es", "hace un año en este preciso momento", "hace un año"),
        ("es", "a esta precisa hora hace un año", "hace un año"),
        ("es", "en este mismísimo instante hace un año", "hace un año"),
        ("es", "hace un año exacto", "hace un año"),
        ("es", "un día como hoy, hace un año", "hace un año"),
        ("es", "el día de hace un año", "hace un año"),
        ("nl", "om dit uur van de nacht een jaar geleden", "een jaar geleden"),
        ("nl", "op de kop af een jaar geleden", "een jaar geleden"),
        ("en", "yesterday a year ago", "a year ago"),
        ("es", "ayer hace un año", "hace un año"),
        ("nl", "gisteren een jaar geleden", "een jaar geleden"),
        ("nl", "een jaar geleden op de kop af", "een jaar geleden"),
        ("nl", "een jaar geleden op een dag als vandaag", "een jaar geleden"),
        ("es", "el mismo día de hace un año", "hace un año"),
        ("es", "a la misma hora que hace un año", "hace un año"),
        ("nl", "op de dag af een jaar geleden", "een jaar geleden"),
    ] {
        let found = offset(language, query, surface);
        assert_eq!((found.0, found.1), (TimeKind::Date, local("2025-07-14")), "{language} {query}");
    }
}

/// A noun that points at no moment, a day word alone, a season and a
/// listed day leave the offset its period, on either side.
#[test]
fn words_that_point_at_no_moment_leave_the_period() {
    for (language, query, surface) in [
        ("en", "a year ago at this conference", "a year ago"),
        ("en", "this conference a year ago", "a year ago"),
        ("en", "a year ago release date", "a year ago"),
        ("en", "response time a year ago", "a year ago"),
        ("en", "at this time of year a year ago", "a year ago"),
        ("en", "sales today and a year ago", "a year ago"),
        ("en", "these days a year ago", "a year ago"),
        ("en", "in those days a year ago", "a year ago"),
        ("en", "a year ago in those days", "a year ago"),
        ("en", "these hours a year ago", "a year ago"),
        ("es", "en esta empresa hace un año", "hace un año"),
        ("es", "hace un año en esta empresa", "hace un año"),
        ("es", "la fecha hace un año", "hace un año"),
        ("nl", "in deze winkel een jaar geleden", "een jaar geleden"),
        ("nl", "een jaar geleden in deze winkel", "een jaar geleden"),
    ] {
        let found = offset(language, query, surface);
        let year = (TimeKind::DateRange, local("2025-01-01"), local("2026-01-01"), TimeGrain::Year);
        assert_eq!(found, year, "{language} {query}");
    }
    // A count in digits takes only words that end the query.
    for query in [
        "calls 2 years ago in the same time zone",
        "those days 2 years ago",
        "in those days, 2 years ago",
        "photos from those days 2 years ago",
        "those times 2 years ago",
        "on these dates 2 years ago",
        "at these hours 2 years ago",
        "in those days 2 years ago",
        "2 years ago in those days",
    ] {
        let found = offset("en", query, "2 years ago");
        assert_eq!((found.0, found.1), (TimeKind::DateRange, local("2024-01-01")), "{query}");
    }
}
