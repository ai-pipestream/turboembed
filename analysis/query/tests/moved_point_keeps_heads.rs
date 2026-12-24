//! A move from a point never takes the words out from under a head that
//! no rule reads with it. `less than 3 hours before tomorrow at 9`,
//! `within 3 hours after today`, `less than 3 hours after now` and `no
//! less than 3 days before 2 days ago` keep the length with its head and
//! the point with its bound, as they read before a move in hours started
//! at a clock or at a day's 00:00. A dated clock that starts a range is
//! not moved either.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

use QueryComparisonOp::{Eq, Gt, Gte, Lt, Lte, Range};

fn at(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

/// A time of day as the seconds after midnight its bounds carry.
fn tod(s: &str) -> Option<i64> {
    at(&format!("1970-01-01T{s}"))
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each filter of `query` as its surface, comparison and bounds, with the
/// free text left over.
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

/// Each query gives the filters wanted and no free text in the profile
/// named, with 2026-07-14 as today.
fn check(language: &str, want: &[(&str, Vec<Row>)]) {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let mut failures = Vec::new();
    for (query, filters) in want {
        let want = (filters.clone(), String::new());
        let got = rows(&analyzer, query);
        if got != want {
            failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn row(surface: &str, op: QueryComparisonOp, start: Option<i64>, end: Option<i64>) -> Row {
    (surface.to_owned(), op, start, end)
}

/// One filter over the whole query.
fn one(query: &str, op: QueryComparisonOp, start: Option<i64>, end: Option<i64>) -> (&str, Vec<Row>) {
    (query, vec![row(query, op, start, end)])
}

/// No rule reads `less than N hours before <day at a clock>` as one
/// window, so the move does not take `3 hours before tomorrow at 9` and
/// leave `less than` behind. The forms a rule does read stay one filter.
#[test]
fn less_than_before_a_dated_clock_keeps_its_comparison() {
    let nine = at("2026-07-15T09:00");
    check(
        "en",
        &[
            (
                "less than 3 hours before tomorrow at 9",
                vec![row("less than 3 hours", Lt, None, None), row("before tomorrow at 9", Lt, None, nine)],
            ),
            (
                "less than 3 hours before july 4 at 5pm",
                vec![
                    row("less than 3 hours", Lt, None, None),
                    row("before july 4 at 5pm", Lt, None, at("2027-07-04T17:00")),
                ],
            ),
            one("less than 3 hours after tomorrow at 9", Range, nine, at("2026-07-15T12:00")),
            one("more than 3 hours before tomorrow at 9", Lt, None, at("2026-07-15T06:00")),
            one("3 hours before tomorrow at 9", Range, at("2026-07-15T06:00"), at("2026-07-15T07:00")),
            // `no less than` has a rule that bounds the moved point.
            one("no less than 3 hours before tomorrow at 9", Lte, None, at("2026-07-15T06:00")),
        ],
    );
    check(
        "es",
        &[
            (
                "menos de 3 horas antes de mañana a las 9",
                vec![row("menos de 3 horas", Lt, None, None), row("antes de mañana a las 9", Lt, None, nine)],
            ),
            one("más de 3 horas antes de mañana a las 9", Lt, None, at("2026-07-15T06:00")),
        ],
    );
}

/// `within N` is a window of its own, counted from today. A move in
/// hours, or a move from a clock or a day already moved, does not take
/// the length out of it.
#[test]
fn within_keeps_its_window_before_a_move() {
    let (today, three) = (at("2026-07-14T00:00"), at("2026-07-14T03:00"));
    let days = at("2026-07-17T00:00");
    check(
        "en",
        &[
            (
                "within 3 hours after today",
                vec![row("within 3 hours", Range, today, three), row("after today", Gte, at("2026-07-15T00:00"), None)],
            ),
            (
                "within 3 hours from 5pm",
                vec![row("within 3 hours", Range, today, three), row("from 5pm", Gte, tod("17:00"), None)],
            ),
            (
                "within 3 hours before tomorrow at 9",
                vec![
                    row("within 3 hours", Range, today, three),
                    row("before tomorrow at 9", Lt, None, at("2026-07-15T09:00")),
                ],
            ),
            (
                "within 3 days after 2 days ago",
                vec![
                    row("within 3 days", Range, today, days),
                    row("after 2 days ago", Gte, at("2026-07-13T00:00"), None),
                ],
            ),
        ],
    );
    check(
        "es",
        &[
            (
                "dentro de 3 horas después de hoy",
                vec![
                    row("dentro de 3 horas", Range, today, three),
                    row("después de hoy", Gte, at("2026-07-15T00:00"), None),
                ],
            ),
            (
                "dentro de 3 horas antes de las 5",
                vec![row("dentro de 3 horas", Range, today, three), row("antes de las 5", Lt, None, tod("05:00"))],
            ),
            (
                "dentro de 3 días después de hace 2 días",
                vec![
                    row("dentro de 3 días", Range, today, days),
                    row("después de hace 2 días", Gte, at("2026-07-13T00:00"), None),
                ],
            ),
        ],
    );
}

/// `less than N after now` has no window rule of its own: the length
/// keeps its comparison and `after now` its bound. `from now`, `more
/// than` and `no less than` read as one filter.
#[test]
fn less_than_after_now_keeps_two_readings() {
    let now = at("2026-07-14T00:00");
    check(
        "en",
        &[
            (
                "less than 3 hours after now",
                vec![row("less than 3 hours", Lt, None, None), row("after now", Gt, now, None)],
            ),
            (
                "less than 3 days after now",
                vec![row("less than 3 days", Lt, None, None), row("after now", Gt, now, None)],
            ),
            one("less than 3 hours from now", Range, now, at("2026-07-14T03:00")),
            // A calendar length moves `now` from today, so the day it lands
            // on is not in the bound, as with `more than 3 days from now`.
            one("more than 3 days after now", Gte, at("2026-07-18T00:00"), None),
            one("no less than 3 hours after now", Gte, at("2026-07-14T03:00"), None),
        ],
    );
    check(
        "es",
        &[
            (
                "menos de 3 horas después de ahora",
                vec![
                    row("menos de 3 horas después", Range, now, at("2026-07-14T03:00")),
                    row("ahora", Range, now, at("2026-07-14T00:00:01")),
                ],
            ),
            (
                "menos de 3 días después de ahora",
                vec![
                    row("menos de 3 días después", Range, now, at("2026-07-17T00:00")),
                    row("ahora", Range, now, at("2026-07-14T00:00:01")),
                ],
            ),
        ],
    );
}

/// A window of days before or from a day already moved has no rule that
/// takes `no` or `not` with it, so the negation stays on the length: `no
/// less than 3 days before 2 days ago` is not the three days before.
#[test]
fn no_before_a_window_from_a_moved_day_keeps_its_negation() {
    let (landed, earlier) = (at("2026-07-12T00:00"), at("2026-07-10T00:00"));
    check(
        "en",
        &[
            (
                "no less than 3 days before 2 days ago",
                vec![row("no less than 3 days", Gte, None, None), row("before 2 days ago", Lt, None, landed)],
            ),
            (
                "not less than 3 days before 2 days ago",
                vec![row("not less than 3 days", Gte, None, None), row("before 2 days ago", Lt, None, landed)],
            ),
            (
                "no less than 3 days from 2 days ago",
                vec![row("no less than 3 days", Gte, None, None), row("from 2 days ago", Gte, landed, None)],
            ),
            one("less than 3 days before 2 days ago", Range, earlier, landed),
            one("no less than 3 days after 2 days ago", Gte, at("2026-07-15T00:00"), None),
            // A negated `more than` is one bound the other way, as it is from a named day.
            one("not more than 3 days after 2 days ago", Lt, None, at("2026-07-16T00:00")),
            // The same span in hours bounds the instant, where whole days keep the day.
            one("not more than 72 hours after 2 days ago", Lte, None, at("2026-07-15T00:00")),
            one("no more than 3 days before 2 days ago", Gte, at("2026-07-09T00:00"), None),
            one("no more than 3 days after today", Lt, None, at("2026-07-18T00:00")),
            one("more than 3 days after 2 days ago", Gte, at("2026-07-16T00:00"), None),
            one("more than 72 hours after 2 days ago", Gt, at("2026-07-15T00:00"), None),
            // From a day not moved the negated head has its rule.
            one("no less than 3 days before today", Lt, None, at("2026-07-12T00:00")),
        ],
    );
    check(
        "es",
        &[
            (
                "no menos de 3 días antes de hace 2 días",
                vec![row("no menos de 3 días", Gte, None, None), row("antes de hace 2 días", Lt, None, landed)],
            ),
            one("menos de 3 días antes de hace 2 días", Range, earlier, landed),
        ],
    );
}

/// A day at a clock that starts a range is not moved, as a bare clock is
/// not: the length and the bound on the range stay two readings.
#[test]
fn a_dated_clock_that_starts_a_range_is_not_moved() {
    check(
        "en",
        &[
            (
                "3 hours after tomorrow at 9 to 5pm",
                vec![
                    row("3 hours", Eq, None, None),
                    row("after tomorrow at 9 to 5pm", Gte, at("2026-07-15T17:00"), None),
                ],
            ),
            one("3 hours after tomorrow at 9", Range, at("2026-07-15T12:00"), at("2026-07-15T13:00")),
        ],
    );
}

/// A point that is refused before a range connector is not moved without
/// the word that ends its hour either: `tomorrow at 9 pm` is not cut to
/// `tomorrow at 9`, which would read 09:00 and leave `pm` in the free
/// text. The length and the bounds stay as they read before the move.
#[test]
fn an_hour_is_not_cut_from_the_word_that_ends_it() {
    let friday = row("friday", Range, at("2026-07-17T00:00"), at("2026-07-18T00:00"));
    check(
        "en",
        &[
            (
                "3 days after tomorrow at 9 pm to friday",
                vec![
                    row("3 days", Eq, None, None),
                    row("after tomorrow at 9 pm", Gt, at("2026-07-15T21:00"), None),
                    friday.clone(),
                ],
            ),
            (
                "3 days after tomorrow at 9 oclock to friday",
                vec![
                    row("3 days", Eq, None, None),
                    row("after tomorrow at 9 oclock", Gt, at("2026-07-15T09:00"), None),
                    friday.clone(),
                ],
            ),
            (
                "3 days after tomorrow at 9 p.m. to friday",
                vec![
                    row("3 days", Eq, None, None),
                    row("after tomorrow at 9 p.m.", Gt, at("2026-07-15T21:00"), None),
                    friday.clone(),
                ],
            ),
            (
                "3 hours after tomorrow at 9 pm to 11 pm",
                vec![
                    row("3 hours", Eq, None, None),
                    row("after tomorrow at 9 pm to 11 pm", Gte, at("2026-07-15T23:00"), None),
                ],
            ),
            (
                "3 days after july 4 at 5 pm until july 10",
                vec![
                    row("3 days", Eq, None, None),
                    row("after july 4 at 5 pm", Gt, at("2027-07-04T17:00"), None),
                    row("until july 10", Lt, None, at("2027-07-11T00:00")),
                ],
            ),
            // With nothing after the hour's own words the point is moved,
            // at the end of a sentence too.
            one("3 days after tomorrow at 9 pm", Range, at("2026-07-18T21:00"), at("2026-07-18T22:00")),
            (
                "3 days after tomorrow at 9 pm. friday",
                vec![
                    row("3 days after tomorrow at 9 pm", Range, at("2026-07-18T21:00"), at("2026-07-18T22:00")),
                    friday,
                ],
            ),
            one("3 hours after tomorrow at 9 pm", Range, at("2026-07-16T00:00"), at("2026-07-16T01:00")),
            // A day with no time of day has no hour to be cut from.
            (
                "3 days after christmas am",
                vec![row("3 days after christmas", Range, at("2026-12-28T00:00"), at("2026-12-29T00:00"))],
            ),
        ],
    );
    let viernes = row("hasta el viernes", Lt, None, at("2026-07-18T00:00"));
    check(
        "es",
        &[
            (
                "3 días después de mañana a las 9 pm hasta el viernes",
                vec![
                    row("3 días", Eq, None, None),
                    row("después de mañana a las 9 pm", Gt, at("2026-07-15T21:00"), None),
                    viernes.clone(),
                ],
            ),
            (
                "3 días después de mañana a las 9 horas hasta el viernes",
                vec![
                    row("3 días", Eq, None, None),
                    row("después de mañana a las 9 horas", Gt, at("2026-07-15T09:00"), None),
                    viernes.clone(),
                ],
            ),
            (
                "3 días después de mañana a las 9 h hasta el viernes",
                vec![
                    row("3 días", Eq, None, None),
                    row("después de mañana a las 9 h", Gt, at("2026-07-15T09:00"), None),
                    viernes.clone(),
                ],
            ),
            (
                "3 días después de mañana a la 1 hora hasta el viernes",
                vec![
                    row("3 días", Eq, None, None),
                    row("después de mañana a la 1 hora", Gt, at("2026-07-15T01:00"), None),
                    viernes.clone(),
                ],
            ),
            (
                "3 días después de mañana a las 9 p.m. hasta el viernes",
                vec![
                    row("3 días", Eq, None, None),
                    row("después de mañana a las 9 p.m.", Gt, at("2026-07-15T21:00"), None),
                    viernes,
                ],
            ),
            one("3 días después de mañana a las 9 pm", Range, at("2026-07-18T21:00"), at("2026-07-18T22:00")),
        ],
    );
}

/// A head whose own rule cannot bound the move keeps its length:
/// a strict upper head over a sub-second move, a tail that bounds
/// the point (`or later`, `and later`, `o después`), a sign between
/// head and length, and a `than` head with no cue rule (`longer
/// than`, `no shorter than`) all read as on main, the headed length
/// beside the bound on the day. A head its rule does take still
/// bounds the moved point whole.
#[test]
fn a_head_that_cannot_take_the_move_keeps_its_length() {
    let after_xmas = row("after christmas", Gte, at("2026-12-26T00:00"), None);
    let before_xmas = row("before christmas", Lt, None, at("2026-12-25T00:00"));
    let xmas_later = row("christmas or later", Gte, at("2026-12-25T00:00"), None);
    type Case<'a> = (&'a str, &'a str, Vec<Row>, &'a str, Vec<&'a str>, &'a str);
    let cases: &[Case<'_>] = &[
        (
            "en",
            "under 1.5 seconds after christmas",
            vec![row("under 1.5 seconds", Lt, None, None), after_xmas.clone()],
            "",
            vec!["1.5 seconds", "after christmas"],
            "",
        ),
        (
            "en",
            "below 1.5 seconds before christmas",
            vec![row("below 1.5 seconds", Lt, None, None), before_xmas.clone()],
            "",
            vec!["1.5 seconds", "before christmas"],
            "",
        ),
        (
            "en",
            "under 0.001 hours after christmas",
            vec![row("under 0.001 hours", Lt, None, None), after_xmas.clone()],
            "",
            vec!["0.001 hours", "after christmas"],
            "",
        ),
        (
            "en",
            "under 36 hours after christmas or later",
            vec![row("under 36 hours", Lt, None, None), xmas_later.clone()],
            "",
            vec!["36 hours", "christmas or later"],
            "",
        ),
        (
            "en",
            "at most 36 hours after christmas or later",
            vec![row("at most 36 hours", Lte, None, None), xmas_later.clone()],
            "",
            vec!["at most 36 hours", "christmas or later"],
            "",
        ),
        (
            "en",
            "under 36 hours after christmas or earlier",
            vec![row("under 36 hours", Lt, None, None), after_xmas.clone()],
            "earlier",
            vec!["36 hours", "after christmas"],
            "earlier",
        ),
        (
            "en",
            "under -36 hours after christmas",
            vec![row("under -36 hours (not temporal)", Lt, None, None), after_xmas.clone()],
            "",
            vec!["after christmas"],
            "",
        ),
        (
            "en",
            "at most -36 hours after christmas",
            vec![row("at most -36 hours (not temporal)", Lte, None, None), after_xmas.clone()],
            "",
            vec!["after christmas"],
            "",
        ),
        (
            "en",
            "no longer than 36 hours after christmas",
            vec![row("no longer than 36 hours", Lte, None, None), after_xmas.clone()],
            "",
            vec!["36 hours", "after christmas"],
            "no longer",
        ),
        (
            "en",
            "not longer than 36 hours after christmas",
            vec![row("not longer than 36 hours", Lte, None, None), after_xmas.clone()],
            "",
            vec!["36 hours", "after christmas"],
            "not longer",
        ),
        (
            "en",
            "longer than 36 hours after christmas",
            vec![row("longer than 36 hours", Gt, None, None), after_xmas.clone()],
            "",
            vec!["36 hours", "after christmas"],
            "longer",
        ),
        (
            "en",
            "shorter than 36 hours before christmas",
            vec![row("shorter than 36 hours", Lt, None, None), before_xmas.clone()],
            "",
            vec!["36 hours", "before christmas"],
            "shorter",
        ),
        (
            "en",
            "no shorter than 36 hours before christmas",
            vec![row("no shorter than 36 hours", Gte, None, None), before_xmas.clone()],
            "",
            vec!["36 hours", "before christmas"],
            "no shorter",
        ),
        (
            "en",
            "under 36 hours after christmas and later",
            vec![row("under 36 hours", Lt, None, None), row("christmas and later", Gte, at("2026-12-25T00:00"), None)],
            "",
            vec!["36 hours", "christmas and later"],
            "",
        ),
        (
            "en",
            "under 36 hours after christmas or after",
            vec![row("under 36 hours", Lt, None, None), row("christmas or after", Gte, at("2026-12-25T00:00"), None)],
            "",
            vec!["36 hours", "christmas or after"],
            "",
        ),
        (
            "es",
            "no más de 36 horas después de navidad o después",
            vec![row("no más de 36 horas después de navidad", Lte, None, at("2026-12-26T12:00"))],
            "después",
            vec!["no más de 36 horas después de navidad"],
            "después",
        ),
        (
            "es",
            "no más de 36 horas después de navidad o más tarde",
            vec![row("no más de 36 horas después de navidad", Lte, None, at("2026-12-26T12:00"))],
            "tarde",
            vec!["no más de 36 horas después de navidad"],
            "tarde",
        ),
        (
            "nl",
            "maximaal 36 uur na kerstmis of later",
            vec![row("maximaal 36 uur", Lte, None, None), row("kerstmis of later", Gte, at("2026-12-25T00:00"), None)],
            "",
            vec!["maximaal 36 uur", "kerstmis of later"],
            "",
        ),
    ];
    let mut failures = Vec::new();
    for &(language, query, ref want, free, ref prof_surfaces, prof_free) in cases {
        let analyzer = OnePassQueryAnalyzer::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let got = rows(&analyzer, query);
        if got != (want.clone(), free.to_string()) {
            failures.push(format!("{language} {query:?} one pass:\n   got {got:?}\n  want {:?}", (want, free)));
        }
        let profile = turbo_query::QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let result = profile.analyze(query).unwrap();
        let surfaces: Vec<&str> = result.temporal_filters().map(|(f, _)| f.surface.as_str()).collect();
        if surfaces != *prof_surfaces || result.free_text != prof_free {
            failures.push(format!(
                "{language} {query:?} profile:\n   got {surfaces:?} free {:?}\n  want {prof_surfaces:?} free {prof_free:?}",
                result.free_text
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    // Controls: a head its rule takes still bounds the moved point,
    // as shipped by this change.
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("en")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    assert_eq!(
        rows(&analyzer, "under 36 hours after christmas"),
        (vec![row("under 36 hours after christmas", Lt, None, at("2026-12-26T12:00"))], String::new())
    );
    assert_eq!(
        rows(&analyzer, "at most 1.5 seconds after christmas").0.len(),
        1,
        "at most 1.5 seconds after christmas reads one bound"
    );
}
