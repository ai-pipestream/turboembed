//! `N <unit> after <point>`, `before <point>` and `from <point>`, bare or
//! with `more than` or `less than`, read the same way for every point in
//! both default profiles, as do the Spanish `a partir de` and `desde` and
//! the Dutch `na`, `voor` and `vanaf`. A move in hours, minutes or seconds from a day
//! (`today`, `tomorrow`, `christmas`, `july 20`, `2 days ago`) starts at
//! that day's 00:00; a move from a clock (`5pm`, `17:00`, `las 5`) starts
//! at the clock and stays a time of day. A move in days from a clock with
//! no date names no day, so it is not read as one mention.
//!
//! The reference here is 2026-07-14 at 00:00, where a move from today,
//! which counts from now, and a move from today's 00:00 coincide;
//! `sub_day_move_from_today.rs` sets them apart.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

use QueryComparisonOp::{Eq, Gt, Gte, Lt, Range};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// A time of day as the seconds after midnight its bounds carry.
fn time(s: &str) -> i64 {
    local(&format!("1970-01-01T{s}"))
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each filter of `query` as its surface, comparison and bounds, with the
/// free text left over. A filter that is not temporal says so in its
/// surface and has no bounds.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                return (format!("{} (not temporal)", filter.surface), filter.comparison, None, None);
            };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

/// Each query gives the filters wanted and no free text, in both profiles.
fn check(want: &[(&str, Vec<Row>)]) {
    check_in(&["en", "es"], want);
}

/// Each query gives the filters wanted and no free text in each profile.
fn check_in(languages: &[&str], want: &[(&str, Vec<Row>)]) {
    let mut failures = Vec::new();
    for &language in languages {
        let analyzer = analyzer(language);
        for (query, filters) in want {
            let want = (filters.clone(), String::new());
            let got = rows(&analyzer, query);
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// One filter over the whole query.
fn one(query: &str, op: QueryComparisonOp, start: Option<i64>, end: Option<i64>) -> (&str, Vec<Row>) {
    (query, vec![(query.to_owned(), op, start, end)])
}

fn at(s: &str) -> Option<i64> {
    Some(local(s))
}

fn tod(s: &str) -> Option<i64> {
    Some(time(s))
}

#[test]
fn a_clock_move_from_a_day_starts_at_its_midnight() {
    check(&[
        one("3 hours after today", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")),
        one("3 Hours After Today", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")),
        one("3 minutes after today", Range, at("2026-07-14T00:03"), at("2026-07-14T00:04")),
        one("3 hours after tomorrow", Range, at("2026-07-15T03:00"), at("2026-07-15T04:00")),
        one("3 hours after christmas", Range, at("2026-12-25T03:00"), at("2026-12-25T04:00")),
        one("3 hours after july 20", Range, at("2026-07-20T03:00"), at("2026-07-20T04:00")),
        one("3 hours after monday", Range, at("2026-07-20T03:00"), at("2026-07-20T04:00")),
        one("3 hours before today", Range, at("2026-07-13T21:00"), at("2026-07-13T22:00")),
        one("3 hours before tomorrow", Range, at("2026-07-14T21:00"), at("2026-07-14T22:00")),
        one("3 horas después de hoy", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")),
        one("3 Horas Después De Hoy", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")),
        one("3 minutos después de hoy", Range, at("2026-07-14T00:03"), at("2026-07-14T00:04")),
        one("3 horas después de mañana", Range, at("2026-07-15T03:00"), at("2026-07-15T04:00")),
        one("3 horas después de navidad", Range, at("2026-12-25T03:00"), at("2026-12-25T04:00")),
        one("3 horas después del 20 de julio", Range, at("2026-07-20T03:00"), at("2026-07-20T04:00")),
        one("3 horas antes de hoy", Range, at("2026-07-13T21:00"), at("2026-07-13T22:00")),
    ]);
}

/// `2 days ago` is a day, so it moves as `today` does. With `less than`
/// and a length in days it reads the days between the two, neither
/// included, as `less than 3 days after tomorrow` does: July 13 and 14
/// from July 12.
#[test]
fn a_day_already_moved_is_a_day() {
    check(&[
        one("3 days after 2 days ago", Range, at("2026-07-15T00:00"), at("2026-07-16T00:00")),
        one("3 hours after 2 days ago", Range, at("2026-07-12T03:00"), at("2026-07-12T04:00")),
        one("3 hours before 2 days ago", Range, at("2026-07-11T21:00"), at("2026-07-11T22:00")),
        one("3 días después de hace 2 días", Range, at("2026-07-15T00:00"), at("2026-07-16T00:00")),
        one("3 horas después de hace 2 días", Range, at("2026-07-12T03:00"), at("2026-07-12T04:00")),
        one("more than 3 days after 2 days ago", Gte, at("2026-07-16T00:00"), None),
        one("more than 3 hours after 2 days ago", Gt, at("2026-07-12T03:00"), None),
        one("more than 3 hours before 2 days ago", Lt, None, at("2026-07-11T21:00")),
        one("less than 3 hours after 2 days ago", Range, at("2026-07-12T00:00"), at("2026-07-12T03:00")),
        one("less than 3 days after 2 days ago", Range, at("2026-07-13T00:00"), at("2026-07-15T00:00")),
        one("más de 3 días después de hace 2 días", Gte, at("2026-07-16T00:00"), None),
        one("más de 3 horas antes de hace 2 días", Lt, None, at("2026-07-11T21:00")),
        one("menos de 3 horas después de hace 2 días", Range, at("2026-07-12T00:00"), at("2026-07-12T03:00")),
    ]);
}

/// A clock moves from itself and stays a time of day, past midnight too.
/// A bare Spanish `las 5` is 05:00, as `después de las 5` is.
#[test]
fn a_move_from_a_clock_starts_at_the_clock() {
    check(&[
        one("3 hours after 5pm", Range, tod("20:00"), tod("21:00")),
        one("3 hours after 5 pm", Range, tod("20:00"), tod("21:00")),
        one("3 hours after 17:00", Range, tod("20:00"), tod("21:00")),
        one("30 minutes after 5pm", Range, tod("17:30"), tod("17:31")),
        one("3 hours before 5pm", Range, tod("14:00"), tod("15:00")),
        one("3 hours after 10pm", Range, tod("01:00"), tod("02:00")),
        one("3 hours before 1am", Range, tod("22:00"), tod("23:00")),
        one("more than 3 hours after 5pm", Gt, tod("20:00"), None),
        one("more than 3 hours before 5pm", Lt, None, tod("14:00")),
        one("less than 3 hours after 5pm", Range, tod("17:00"), tod("20:00")),
        one("3 horas después de las 5", Range, tod("08:00"), tod("09:00")),
        one("3 horas después de las 5 pm", Range, tod("20:00"), tod("21:00")),
        one("3 horas después de las 17:00", Range, tod("20:00"), tod("21:00")),
        one("30 minutos después de las 5", Range, tod("05:30"), tod("05:31")),
        one("3 horas antes de las 5", Range, tod("02:00"), tod("03:00")),
        one("más de 3 horas después de las 5", Gt, tod("08:00"), None),
        one("más de 3 horas antes de las 5 pm", Lt, None, tod("14:00")),
        one("menos de 3 horas después de las 5", Range, tod("05:00"), tod("08:00")),
        one("3 hours after tomorrow at 5pm", Range, at("2026-07-15T20:00"), at("2026-07-15T21:00")),
        one("3 days after tomorrow at 5pm", Range, at("2026-07-18T17:00"), at("2026-07-18T18:00")),
        one("3 horas después de mañana a las 5 pm", Range, at("2026-07-15T20:00"), at("2026-07-15T21:00")),
    ]);
}

/// Days from a clock with no date name no day: the length and the bound
/// stay two filters in both languages.
#[test]
fn a_day_move_from_a_clock_is_not_one_mention() {
    let length = |s: &str, op| (s.to_owned(), op, None, None);
    check(&[
        ("3 days after 5pm", vec![length("3 days", Eq), ("after 5pm".to_owned(), Gt, tod("17:00"), None)]),
        (
            "more than 3 days after 5pm",
            vec![length("more than 3 days", Gt), ("after 5pm".to_owned(), Gt, tod("17:00"), None)],
        ),
        (
            "3 días después de las 5",
            vec![length("3 días", Eq), ("después de las 5".to_owned(), Gt, tod("05:00"), None)],
        ),
    ]);
}

/// Spanish `más de 3 días después de las 5` keeps the reading it has
/// without this rule, by the owner's call on the pull request: `más de 3
/// días después` counts from today, July 18 and later, and the hour is a
/// filter of its own. `menos de` has no call of its own and is pinned as
/// it reads beside it: the days after today up to July 17. The English
/// profile leaves `de las` as free text.
#[test]
fn spanish_days_after_a_clock_count_from_today() {
    let five = |s: &str| (s.to_owned(), Range, tod("05:00"), tod("06:00"));
    let more = |s: &str| (s.to_owned(), Gte, at("2026-07-18T00:00"), None);
    let less = |s: &str| (s.to_owned(), Range, at("2026-07-14T00:00"), at("2026-07-17T00:00"));
    let want = [
        ("más de 3 días después de las 5", vec![more("más de 3 días después"), five("5")]),
        ("mas de 3 dias despues de las 5", vec![more("mas de 3 dias despues"), five("5")]),
        ("más de 3 días después de las cinco", vec![more("más de 3 días después"), five("cinco")]),
        ("menos de 3 días después de las 5", vec![less("menos de 3 días después"), five("5")]),
    ];
    for (language, free) in [("es", ""), ("en", "de las")] {
        let analyzer = analyzer(language);
        for (query, filters) in &want {
            assert_eq!(rows(&analyzer, query), (filters.clone(), free.to_owned()), "{language} {query:?}");
        }
    }
}

/// Day lengths from a plain day keep their reading.
#[test]
fn a_day_move_from_a_day_is_unchanged() {
    check(&[
        one("3 days after today", Range, at("2026-07-17T00:00"), at("2026-07-18T00:00")),
        one("3 días después de hoy", Range, at("2026-07-17T00:00"), at("2026-07-18T00:00")),
        one("more than 3 hours after today", Gt, at("2026-07-14T03:00"), None),
        one("less than 3 hours after today", Range, at("2026-07-14T00:00"), at("2026-07-14T03:00")),
    ]);
}

/// No two filters of these share a word, whatever the separator.
#[test]
fn no_two_filters_share_a_word() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for query in [
            "3 hours after today",
            "3 hours, after today",
            "3 hours\nafter today",
            "3 hours after today.",
            "3 horas después de hoy",
            "3 horas, después de hoy",
            "3 horas\ndespués de hoy",
            "3 days after 5pm",
            "3 hours after 5pm",
            "3 horas después de las 5",
            "3 días después de las 5",
            "más de 3 días después de las 5",
            "más de 3 días después de hace 2 días",
            "3 hours after 2 days ago",
            "3 hours from today",
            "3 hours, from today",
            "3 hours\nfrom today",
            "3 hours from today.",
            "3 hours from 5pm",
            "3 days from 5pm",
            "3 horas a partir de hoy",
            "3 horas desde hoy",
            "3 horas, desde hoy",
            "en 3 horas desde hoy",
        ] {
            assert_no_shared_word(&analyzer, language, query);
        }
    }
    let analyzer = analyzer("nl");
    for query in [
        "3 uur na vandaag",
        "3 uur, na vandaag",
        "3 uur\nna vandaag",
        "3 uur na vandaag.",
        "3 minuten vanaf vandaag",
        "3 uur voor 17:00",
        "3 dagen na 17:00",
        "voor 3 uur na vandaag",
    ] {
        assert_no_shared_word(&analyzer, "nl", query);
    }
}

fn assert_no_shared_word(analyzer: &OnePassQueryAnalyzer, language: &str, query: &str) {
    let plan = analyzer.analyze(query).unwrap();
    for (i, a) in plan.filters.iter().enumerate() {
        for b in &plan.filters[i + 1..] {
            let (a, b) = (a.span.range(), b.span.range());
            assert!(a.end <= b.start || b.end <= a.start, "{language} {query:?}: {:?}", plan.filters);
        }
    }
}

/// Dutch shares the `meer dan` and `minder dan` rules, so they move from a
/// clock and from a moved day too.
#[test]
fn dutch_more_and_less_than_move_the_same_way() {
    let analyzer = analyzer("nl");
    let mut failures = Vec::new();
    for (query, op, start, end) in [
        ("meer dan 3 uur na vandaag", Gt, at("2026-07-14T03:00"), None),
        ("meer dan 3 uur na 17:00", Gt, tod("20:00"), None),
        ("minder dan 3 uur na 17:00", Range, tod("17:00"), tod("20:00")),
        ("meer dan 3 dagen na 2 dagen geleden", Gte, at("2026-07-16T00:00"), None),
    ] {
        let want = (vec![(query.to_owned(), op, start, end)], String::new());
        let got = rows(&analyzer, query);
        if got != want {
            failures.push(format!("nl {query:?}:\n   got {got:?}\n  want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `from` moves as `after` does: hours, minutes and seconds from a day
/// start at its 00:00, from a clock at the clock. Spanish `a partir de`
/// and `desde` read the same way.
#[test]
fn a_move_from_a_point_reads_as_after() {
    check(&[
        one("3 hours from today", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")),
        one("3 Hours From Today", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")),
        one("3 minutes from today", Range, at("2026-07-14T00:03"), at("2026-07-14T00:04")),
        one("30 seconds from today", Range, at("2026-07-14T00:00:30"), at("2026-07-14T00:00:31")),
        one("3 hours from tomorrow", Range, at("2026-07-15T03:00"), at("2026-07-15T04:00")),
        one("3 hours from christmas", Range, at("2026-12-25T03:00"), at("2026-12-25T04:00")),
        one("3 hours from july 20", Range, at("2026-07-20T03:00"), at("2026-07-20T04:00")),
        one("3 hours from 2 days ago", Range, at("2026-07-12T03:00"), at("2026-07-12T04:00")),
        one("3 days from 2 days ago", Range, at("2026-07-15T00:00"), at("2026-07-16T00:00")),
        one("3 hours from 5pm", Range, tod("20:00"), tod("21:00")),
        one("3 hours from 17:00", Range, tod("20:00"), tod("21:00")),
        one("30 minutes from 5pm", Range, tod("17:30"), tod("17:31")),
        one("3 hours from 10pm", Range, tod("01:00"), tod("02:00")),
        one("3 hours from tomorrow at 5pm", Range, at("2026-07-15T20:00"), at("2026-07-15T21:00")),
        one("3 days from today", Range, at("2026-07-17T00:00"), at("2026-07-18T00:00")),
        one("3 hours from now", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")),
        one("for 3 hours from today", Range, at("2026-07-14T00:00"), at("2026-07-14T03:00")),
        one("for 3 hours from 10pm", Range, tod("22:00"), tod("01:00")),
        one("3 horas a partir de hoy", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")),
        one("3 minutos a partir de hoy", Range, at("2026-07-14T00:03"), at("2026-07-14T00:04")),
        one("30 segundos a partir de hoy", Range, at("2026-07-14T00:00:30"), at("2026-07-14T00:00:31")),
        one("3 horas a partir de mañana", Range, at("2026-07-15T03:00"), at("2026-07-15T04:00")),
        one("3 horas a partir de las 5", Range, tod("08:00"), tod("09:00")),
        one("3 horas a partir de hace 2 días", Range, at("2026-07-12T03:00"), at("2026-07-12T04:00")),
        one("3 días a partir de hoy", Range, at("2026-07-17T00:00"), at("2026-07-18T00:00")),
        one("3 horas desde hoy", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")),
        one("3 Horas Desde Hoy", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")),
        one("3 minutos desde hoy", Range, at("2026-07-14T00:03"), at("2026-07-14T00:04")),
        one("3 horas desde mañana", Range, at("2026-07-15T03:00"), at("2026-07-15T04:00")),
        one("3 horas desde las 5", Range, tod("08:00"), tod("09:00")),
        one("3 días desde hoy", Range, at("2026-07-17T00:00"), at("2026-07-18T00:00")),
        one("en 3 horas desde hoy", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")),
    ]);
}

/// Days from a clock with no date name no day after `from` either.
#[test]
fn a_day_move_from_a_clock_stays_two_mentions_after_from() {
    check(&[(
        "3 days from 5pm",
        vec![("3 days".to_owned(), Eq, None, None), ("from 5pm".to_owned(), Gte, tod("17:00"), None)],
    )]);
}

/// Dutch `na`, `voor` and `vanaf` move as `after`, `before` and `from` do.
#[test]
fn dutch_bare_moves_read_as_after() {
    check_in(
        &["nl"],
        &[
            one("3 uur na vandaag", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")),
            one("3 Uur Na Vandaag", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")),
            one("3 minuten na vandaag", Range, at("2026-07-14T00:03"), at("2026-07-14T00:04")),
            one("30 seconden na vandaag", Range, at("2026-07-14T00:00:30"), at("2026-07-14T00:00:31")),
            one("3 uur na morgen", Range, at("2026-07-15T03:00"), at("2026-07-15T04:00")),
            one("3 uur na kerstmis", Range, at("2026-12-25T03:00"), at("2026-12-25T04:00")),
            one("3 uur voor morgen", Range, at("2026-07-14T21:00"), at("2026-07-14T22:00")),
            one("15 minuten voor volgende maandag", Range, at("2026-07-19T23:45"), at("2026-07-19T23:46")),
            one("3 minuten vanaf vandaag", Range, at("2026-07-14T00:03"), at("2026-07-14T00:04")),
            one("3 uur vanaf morgen", Range, at("2026-07-15T03:00"), at("2026-07-15T04:00")),
            one("3 uur gerekend vanaf vandaag", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")),
            one("3 uur na 17:00", Range, tod("20:00"), tod("21:00")),
            one("3 uur voor 17:00", Range, tod("14:00"), tod("15:00")),
            one("30 minuten na 17:00", Range, tod("17:30"), tod("17:31")),
            one("3 uur vanaf 17:00", Range, tod("20:00"), tod("21:00")),
            one("3 uur na 2 dagen geleden", Range, at("2026-07-12T03:00"), at("2026-07-12T04:00")),
            one("3 dagen na 2 dagen geleden", Range, at("2026-07-15T00:00"), at("2026-07-16T00:00")),
            one("3 dagen na vandaag", Range, at("2026-07-17T00:00"), at("2026-07-18T00:00")),
            one("3 dagen voor vandaag", Range, at("2026-07-11T00:00"), at("2026-07-12T00:00")),
            one("meer dan 3 uur voor morgen", Lt, None, at("2026-07-14T21:00")),
            one("minder dan 3 minuten na vandaag", Range, at("2026-07-14T00:00"), at("2026-07-14T00:03")),
            one("3 uur vanaf nu", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")),
            (
                "3 dagen na 17:00",
                vec![("3 dagen".to_owned(), Eq, None, None), ("na 17:00".to_owned(), Gt, tod("17:00"), None)],
            ),
        ],
    );
}

/// `from` before a range connector opens the range, and hours from a day
/// with a part of it (`tomorrow morning`) start at no 00:00, so both stay
/// a length and a bound.
#[test]
fn a_range_or_a_part_after_the_point_is_not_moved_from() {
    let length = |s: &str| (s.to_owned(), Eq, None, None);
    let bound = |s: &str, op, start, end| (s.to_owned(), op, start, end);
    check(&[
        (
            "3 hours from 5pm to 7pm",
            vec![length("3 hours"), bound("from 5pm to 7pm", Range, tod("17:00"), tod("19:00"))],
        ),
        ("3 hours from 5pm - 7pm", vec![length("3 hours"), bound("from 5pm - 7pm", Range, tod("17:00"), tod("19:00"))]),
        (
            "3 hours from tomorrow morning",
            vec![length("3 hours"), bound("from tomorrow morning", Gte, at("2026-07-15T08:00"), None)],
        ),
        (
            "3 hours after tomorrow morning",
            vec![length("3 hours"), bound("after tomorrow morning", Gte, at("2026-07-15T12:00"), None)],
        ),
        (
            "3 horas desde las 5 hasta las 7",
            vec![
                length("3 horas"),
                bound("desde las 5", Gte, tod("05:00"), None),
                bound("hasta las 7", Lt, None, tod("07:00")),
            ],
        ),
    ]);
    let got = rows(&analyzer("nl"), "3 uur vanaf 17:00 tot 19:00");
    let want = (vec![length("3 uur"), bound("17:00 tot 19:00", Range, tod("17:00"), tod("19:00"))], "vanaf".to_owned());
    assert_eq!(got, want);
}
