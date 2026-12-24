//! A fractional day range never cuts a longer reading of its second
//! bound (#4555). Where the chart reads a longer time from the word
//! the second bound starts at, a clock or a part of the day on it, the
//! day a bare move counts from, a comparison after it or a range of
//! its own, the range declines and both mentions read as they do with
//! no range around them. The clock words of every language come from
//! the chart, not from a list of English ones.

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

fn at(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// The temporal rows of the one-pass plan, checked against the
/// profile's own rows for the same query.
fn rows(language: &str, query: &str) -> Vec<Row> {
    let reference = Date::new(2026, 7, 14).unwrap();
    let one =
        OnePassQueryAnalyzer::builder().with_default_language(language).with_reference_date(reference).build().unwrap();
    let plan = one.analyze(query).unwrap();
    let got: Vec<Row> = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                return (format!("{} (not temporal)", filter.surface), filter.comparison, None, None);
            };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    let profile =
        QueryAnalysisProfile::builder().with_default_language(language).with_reference_date(reference).build().unwrap();
    let result = profile.analyze(query).unwrap();
    let prof: Vec<(String, Option<i64>, Option<i64>)> = result
        .temporal_filters()
        .map(|(f, t)| (f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
        .collect();
    let want: Vec<_> = got.iter().map(|(s, _, a, b)| (s.clone(), *a, *b)).collect();
    assert_eq!(prof, want, "{language} {query:?} profile disagrees with one pass");
    got
}

fn hour(surface: &str, start: &str) -> Row {
    (surface.to_owned(), QueryComparisonOp::Range, Some(at(start)), Some(at(start) + 3_600))
}

fn span(surface: &str, start: &str, end: &str) -> Row {
    (surface.to_owned(), QueryComparisonOp::Range, Some(at(start)), Some(at(end)))
}

fn check(cases: &[(&str, &str, Vec<Row>)]) {
    let mut failures = Vec::new();
    for (language, query, want) in cases {
        let got = rows(language, query);
        if got != *want {
            failures.push(format!("{language} {query:?}\n   got {got:?}\n  want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A part of the day or a clock on the moved second bound keeps the
/// whole move, in Spanish and Dutch as in English.
#[test]
fn a_part_of_the_day_on_the_moved_bound_keeps_the_whole_move() {
    let monday = |surface: &str| span(surface, "2026-07-20T00:00:00", "2026-07-21T00:00:00");
    check(&[
        (
            "es",
            "entre el lunes y 1,5 días después de hoy por la mañana",
            vec![monday("lunes"), hour("1,5 días después de hoy por la mañana", "2026-07-15T20:00:00")],
        ),
        (
            "es",
            "entre el lunes y 1,5 días después de hoy por la tarde",
            vec![monday("lunes"), hour("1,5 días después de hoy por la tarde", "2026-07-16T04:00:00")],
        ),
        (
            "es",
            "entre el lunes y 1,5 días después de hoy mediodía",
            vec![monday("lunes"), hour("1,5 días después de hoy mediodía", "2026-07-16T00:00:00")],
        ),
        (
            "nl",
            "tussen maandag en 1,5 dagen na vandaag 's ochtends",
            vec![monday("maandag"), hour("1,5 dagen na vandaag 's ochtends", "2026-07-15T20:00:00")],
        ),
        (
            "nl",
            "tussen maandag en 1,5 dagen na vandaag in de middag",
            vec![monday("maandag"), hour("1,5 dagen na vandaag in de middag", "2026-07-16T00:00:00")],
        ),
        (
            "nl",
            "tussen maandag en 1,5 dagen na vandaag rond 9 uur",
            vec![monday("maandag"), hour("1,5 dagen na vandaag rond 9 uur", "2026-07-15T21:00:00")],
        ),
    ]);
}

/// A bare Spanish move (`1,5 días después`) is no bound where the day
/// it counts from and a clock go on: the range does not stop inside
/// the move and leave `hoy a las 9` as today at nine.
#[test]
fn a_bare_move_is_no_bound_inside_a_longer_move() {
    let monday = span("lunes", "2026-07-20T00:00:00", "2026-07-21T00:00:00");
    check(&[
        (
            "es",
            "entre el lunes y 1,5 días después de hoy a las 9",
            vec![monday.clone(), hour("1,5 días después de hoy a las 9", "2026-07-15T21:00:00")],
        ),
        (
            "es",
            "entre el lunes y 1,5 días después de hoy, a las 9",
            vec![monday.clone(), hour("1,5 días después de hoy, a las 9", "2026-07-15T21:00:00")],
        ),
        (
            "es",
            "entre el lunes y 1,5 días después de hoy a la 1",
            vec![monday, hour("1,5 días después de hoy a la 1", "2026-07-15T13:00:00")],
        ),
    ]);
}

/// A clock or a part of the day on a plain day that closes the range
/// keeps that day's own reading, dated, beside the fractional move.
#[test]
fn a_clock_on_the_closing_day_keeps_both_mentions() {
    let ago = |surface: &str| hour(surface, "2026-07-12T12:00:00");
    check(&[
        (
            "en",
            "between 1.5 days ago and today at noon",
            vec![ago("1.5 days ago"), hour("today at noon", "2026-07-14T12:00:00")],
        ),
        (
            "en",
            "between 1.5 days after today and Friday morning",
            vec![
                hour("1.5 days after today", "2026-07-15T12:00:00"),
                span("Friday morning", "2026-07-17T08:00:00", "2026-07-17T12:00:00"),
            ],
        ),
        (
            "es",
            "entre hace 1,5 días y hoy a las 9",
            vec![ago("hace 1,5 días"), hour("hoy a las 9", "2026-07-14T09:00:00")],
        ),
        (
            "nl",
            "tussen 1,5 dagen geleden en vandaag 's ochtends",
            vec![ago("1,5 dagen geleden"), span("vandaag 's ochtends", "2026-07-14T08:00:00", "2026-07-14T12:00:00")],
        ),
    ]);
}

/// A comparison after the second bound stays on that bound, as the
/// heads before the range do, instead of opening the range from its
/// first day.
#[test]
fn a_comparison_after_the_second_bound_stays_on_it() {
    use QueryComparisonOp::Gte;
    let monday = |surface: &str| span(surface, "2026-07-20T00:00:00", "2026-07-21T00:00:00");
    check(&[
        (
            "en",
            "between Monday and 1.5 days after today or later",
            vec![
                monday("Monday"),
                ("1.5 days after today or later".into(), Gte, Some(at("2026-07-15T12:00:00")), None),
            ],
        ),
        (
            "es",
            "entre el lunes y 1,5 días después de hoy o más tarde",
            vec![
                monday("lunes"),
                ("1,5 días después de hoy o más tarde".into(), Gte, Some(at("2026-07-15T12:00:00")), None),
            ],
        ),
    ]);
}

/// A range of its own from the second bound stands whole beside the
/// fractional move, instead of losing its end to the day range.
#[test]
fn a_range_from_the_second_bound_stands_whole() {
    let ago = hour("1.5 days ago", "2026-07-12T12:00:00");
    check(&[
        (
            "en",
            "between 1.5 days ago and Friday to Sunday",
            vec![ago.clone(), span("Friday to Sunday", "2026-07-17T00:00:00", "2026-07-20T00:00:00")],
        ),
        (
            "en",
            "between 1.5 days ago and July 20 to 25",
            vec![ago, span("July 20 to 25", "2026-07-20T00:00:00", "2026-07-26T00:00:00")],
        ),
    ]);
}

/// A clock, a part of the day or a counted move before a range that
/// does not run forward keeps both bounds, as on main. The clock is
/// already a mention when the range declines, so writing the longer
/// bound after it must replace it, never overlap it: an answer with
/// two bounds, never a planner error. The Spanish longer span
/// keeps its article (`el lunes por la mañana`); its reading is
/// main's.
#[test]
fn a_clock_before_a_declined_range_keeps_both_bounds() {
    use QueryComparisonOp::Lte;
    let up_to = |surface: &str, end: &str| (surface.to_owned(), Lte, None, Some(at(end)));
    check(&[
        (
            "en",
            "9am tomorrow until 0.5 days after today",
            vec![
                hour("9am tomorrow", "2026-07-15T09:00:00"),
                up_to("until 0.5 days after today", "2026-07-14T12:00:00"),
            ],
        ),
        (
            "en",
            "9am tomorrow until 1.5 days ago",
            vec![hour("9am tomorrow", "2026-07-15T09:00:00"), up_to("until 1.5 days ago", "2026-07-12T12:00:00")],
        ),
        (
            "en",
            "noon today until 1.5 days ago",
            vec![hour("noon today", "2026-07-14T12:00:00"), up_to("until 1.5 days ago", "2026-07-12T12:00:00")],
        ),
        (
            "en",
            "the morning of tomorrow to 1.5 days ago",
            vec![
                span("morning of tomorrow", "2026-07-15T08:00:00", "2026-07-15T12:00:00"),
                hour("1.5 days ago", "2026-07-12T12:00:00"),
            ],
        ),
        (
            "en",
            "a week from tomorrow until 1.5 days ago",
            vec![
                span("a week from tomorrow", "2026-07-22T00:00:00", "2026-07-23T00:00:00"),
                up_to("until 1.5 days ago", "2026-07-12T12:00:00"),
            ],
        ),
        (
            "es",
            "mañana por la mañana hasta 1,5 días antes de hoy",
            vec![
                span("mañana por la mañana", "2026-07-15T08:00:00", "2026-07-15T12:00:00"),
                up_to("hasta 1,5 días antes de hoy", "2026-07-12T12:00:00"),
            ],
        ),
        (
            "es",
            "el lunes por la mañana hasta 1,5 días antes de hoy",
            vec![
                span("el lunes por la mañana", "2026-07-20T08:00:00", "2026-07-20T12:00:00"),
                up_to("hasta 1,5 días antes de hoy", "2026-07-12T12:00:00"),
            ],
        ),
        (
            "es",
            "a las 9 de la mañana hasta 0,5 días después de hoy",
            vec![
                span("las 9 de la mañana", "1970-01-01T09:00:00", "1970-01-01T10:00:00"),
                up_to("hasta 0,5 días después de hoy", "2026-07-14T12:00:00"),
            ],
        ),
        (
            "es",
            "el lunes próximo hasta 1,5 días después de hoy",
            vec![
                span("lunes próximo", "2026-07-20T00:00:00", "2026-07-21T00:00:00"),
                up_to("hasta 1,5 días después de hoy", "2026-07-15T12:00:00"),
            ],
        ),
        (
            "nl",
            "om 9 uur morgen tot 0,5 dagen na vandaag",
            vec![hour("9 uur morgen", "2026-07-15T09:00:00"), up_to("tot 0,5 dagen na vandaag", "2026-07-14T12:00:00")],
        ),
    ]);
}

/// A range that does run forward still never cuts a longer first
/// time apart: where its first bound only closes a longer time, the
/// two bounds read as on main instead. The whole-day twin and a
/// paragraph break before the range keep their readings.
#[test]
fn a_forward_range_never_cuts_a_longer_first_time() {
    use QueryComparisonOp::{Eq, Lte};
    let up_to = |surface: &str, end: &str| (surface.to_owned(), Lte, None, Some(at(end)));
    let moved = || hour("1.5 days after today", "2026-07-15T12:00:00");
    check(&[
        ("en", "9am tomorrow to 1.5 days after today", vec![hour("9am tomorrow", "2026-07-15T09:00:00"), moved()]),
        ("en", "noon on Friday to 1.5 days after today", vec![hour("noon on Friday", "2026-07-17T12:00:00"), moved()]),
        (
            "en",
            "a week from Monday to 1.5 days after today",
            vec![span("a week from Monday", "2026-07-27T00:00:00", "2026-07-28T00:00:00"), moved()],
        ),
        ("en", "every Friday to 1.5 days after today", vec![("every Friday".into(), Eq, None, None), moved()]),
        (
            "en",
            "late Friday to 1.5 days after today",
            vec![span("late Friday", "2026-07-17T12:00:00", "2026-07-18T00:00:00"), moved()],
        ),
        (
            "es",
            "el lunes por la mañana hasta 1,5 días después de hoy",
            vec![
                span("el lunes por la mañana", "2026-07-20T08:00:00", "2026-07-20T12:00:00"),
                up_to("hasta 1,5 días después de hoy", "2026-07-15T12:00:00"),
            ],
        ),
        (
            "es",
            "por la mañana hasta 1,5 días después de hoy",
            vec![
                span("por la mañana", "1970-01-01T08:00:00", "1970-01-01T12:00:00"),
                up_to("hasta 1,5 días después de hoy", "2026-07-15T12:00:00"),
            ],
        ),
        (
            "es",
            "esta mañana hasta 1,5 días después de hoy",
            vec![
                span("esta mañana", "2026-07-14T08:00:00", "2026-07-14T12:00:00"),
                up_to("hasta 1,5 días después de hoy", "2026-07-15T12:00:00"),
            ],
        ),
        (
            "nl",
            "vanmorgen tot 1,5 dagen na vandaag",
            vec![
                span("vanmorgen", "2026-07-14T08:00:00", "2026-07-14T12:00:00"),
                up_to("tot 1,5 dagen na vandaag", "2026-07-15T12:00:00"),
            ],
        ),
        (
            "nl",
            "vanmorgen tot 0,5 dagen voor vandaag",
            vec![
                span("vanmorgen", "2026-07-14T08:00:00", "2026-07-14T12:00:00"),
                up_to("tot 0,5 dagen voor vandaag", "2026-07-13T12:00:00"),
            ],
        ),
        // Controls: the whole-day twin splits as on main, and a
        // paragraph break keeps the clock its own mention while the
        // fractional range after it still forms.
        (
            "en",
            "9am tomorrow to 2 days after today",
            vec![
                span("9am", "1970-01-01T09:00:00", "1970-01-01T10:00:00"),
                span("tomorrow to 2 days after today", "2026-07-15T00:00:00", "2026-07-17T00:00:00"),
            ],
        ),
        (
            "en",
            "9am\n\ntomorrow to 1.5 days after today",
            vec![
                span("9am", "1970-01-01T09:00:00", "1970-01-01T10:00:00"),
                span("tomorrow to 1.5 days after today", "2026-07-15T00:00:00", "2026-07-15T13:00:00"),
            ],
        ),
    ]);
}

/// Controls: with no longer reading of the second bound the range
/// still forms, a bare move bounds it, and a sentence break or a word
/// that is no time after it cuts nothing.
#[test]
fn a_bound_with_no_longer_reading_still_bounds_the_range() {
    let range = |surface: &str| span(surface, "2026-07-13T00:00:00", "2026-07-15T13:00:00");
    check(&[
        ("en", "between Monday and 1.5 days after today", vec![range("between Monday and 1.5 days after today")]),
        ("es", "entre el lunes y 1,5 días después", vec![range("entre el lunes y 1,5 días después")]),
        ("es", "entre el lunes y 1,5 días después de hoy", vec![range("entre el lunes y 1,5 días después de hoy")]),
        ("nl", "tussen maandag en 1,5 dagen later", vec![range("tussen maandag en 1,5 dagen later")]),
        (
            "en",
            "between 1.5 days ago and today",
            vec![span("between 1.5 days ago and today", "2026-07-12T12:00:00", "2026-07-15T00:00:00")],
        ),
        (
            "en",
            "between 1.5 days ago and July 20, 2027",
            vec![span("between 1.5 days ago and July 20, 2027", "2026-07-12T12:00:00", "2027-07-21T00:00:00")],
        ),
        (
            "es",
            "entre hace 1,5 días y el viernes 17 de julio",
            vec![span("entre hace 1,5 días y el viernes 17 de julio", "2026-07-12T12:00:00", "2026-07-18T00:00:00")],
        ),
        (
            "en",
            "reports between Monday and 1.5 days after today about tax",
            vec![range("between Monday and 1.5 days after today")],
        ),
        (
            "es",
            "entre el lunes y 1,5 días después de hoy\n\npor la mañana salimos",
            vec![
                range("entre el lunes y 1,5 días después de hoy"),
                span("por la mañana", "1970-01-01T08:00:00", "1970-01-01T12:00:00"),
            ],
        ),
        (
            "en",
            "between Monday and 1.5 days after today. At noon we meet",
            vec![
                range("between Monday and 1.5 days after today"),
                span("noon", "1970-01-01T12:00:00", "1970-01-01T13:00:00"),
            ],
        ),
    ]);
}

/// A range of its own before the fractional range stands whole, as
/// on main: its first half is no free text beside the closing clock
/// or day, and a day range there keeps its inclusive end day. A
/// counted window before it (`less than ...`) keeps both filters.
#[test]
fn a_range_before_a_fractional_range_keeps_its_first_half() {
    use QueryComparisonOp::{Lt, Lte};
    let up_to = |surface: &str, end: &str| (surface.to_owned(), Lte, None, Some(at(end)));
    let moved = || hour("1.5 days after today", "2026-07-15T12:00:00");
    check(&[
        (
            "en",
            "from 8am to 9am tomorrow to 1.5 days after today",
            vec![span("from 8am to 9am tomorrow", "2026-07-15T08:00:00", "2026-07-15T09:00:00"), moved()],
        ),
        (
            "nl",
            "van 8 tot 9 uur morgen tot 1,5 dagen na vandaag",
            vec![
                span("van 8 tot 9 uur morgen", "2026-07-15T08:00:00", "2026-07-15T09:00:00"),
                up_to("tot 1,5 dagen na vandaag", "2026-07-15T12:00:00"),
            ],
        ),
        (
            "es",
            "el lunes de 8 a 9 de la mañana hasta 1,5 días después de hoy",
            vec![
                span("lunes de 8 a 9 de la mañana", "2026-07-20T08:00:00", "2026-07-20T09:00:00"),
                up_to("hasta 1,5 días después de hoy", "2026-07-15T12:00:00"),
            ],
        ),
        (
            "en",
            "less than 1.5 days after today until Friday",
            vec![
                span("less than 1.5 days after today", "2026-07-14T00:00:00", "2026-07-15T12:00:00"),
                ("until Friday".into(), Lt, None, Some(at("2026-07-18T00:00:00"))),
            ],
        ),
        (
            "en",
            "Monday to Friday to 1.5 days after today",
            vec![span("Monday to Friday", "2026-07-13T00:00:00", "2026-07-18T00:00:00"), moved()],
        ),
        (
            "en",
            "from Monday to Friday to 1.5 days after today",
            vec![span("from Monday to Friday", "2026-07-13T00:00:00", "2026-07-18T00:00:00"), moved()],
        ),
    ]);
}
