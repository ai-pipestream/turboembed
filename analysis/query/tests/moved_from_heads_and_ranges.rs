//! A comparison before `N from <point>` and a range connector after the
//! point, in English, Spanish and Dutch. A comparison head keeps its
//! comparison on the moved point, as it does before `after`: `more than 3
//! hours from today` is after 03:00. Where no rule reads the comparison
//! on the moved point, the length keeps it and the point keeps its
//! bound. No head word is left in the free text. A point that starts a
//! range (`17:00 tot 19:00`, `from 5pm til 7pm`) is not moved.
//! Reference: Tuesday 2026-07-14.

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

/// Each query gives the filters wanted and the free text wanted in the
/// profile named.
fn check(language: &str, want: &[(&str, Vec<Row>, &str)]) {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let mut failures = Vec::new();
    for (query, filters, free) in want {
        let want = (filters.clone(), (*free).to_owned());
        let got = rows(&analyzer, query);
        if got != want {
            failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// One filter over the whole query and no free text.
fn one(query: &str, op: QueryComparisonOp, start: Option<i64>, end: Option<i64>) -> (&str, Vec<Row>, &str) {
    (query, vec![(query.to_owned(), op, start, end)], "")
}

fn row(surface: &str, op: QueryComparisonOp, start: Option<i64>, end: Option<i64>) -> Row {
    (surface.to_owned(), op, start, end)
}

fn length(surface: &str, op: QueryComparisonOp) -> Row {
    (surface.to_owned(), op, None, None)
}

#[test]
fn an_english_head_before_from_bounds_the_moved_point() {
    let three = at("2026-07-14T03:00");
    check(
        "en",
        &[
            one("more than 3 hours from today", Gt, three, None),
            one("over 3 hours from today", Gt, three, None),
            one("at least 3 hours from today", Gte, three, None),
            one("no less than 3 hours from today", Gte, three, None),
            one("no more than 3 hours from today", Lte, None, three),
            one("not more than 3 hours from today", Lte, None, three),
            // An upper head bounds only the far end of a move, so the
            // length keeps it and the day its bound, as after `after`.
            (
                "at most 3 hours from today",
                vec![length("at most 3 hours", Lte), row("from today", Gte, at("2026-07-14T00:00"), None)],
                "",
            ),
            one("less than 3 hours from today", Range, at("2026-07-14T00:00"), three),
            one("more than 3 hours from 5pm", Gt, tod("20:00"), None),
            one("less than 3 hours from 5pm", Range, tod("17:00"), tod("20:00")),
            one("no less than 3 hours from 5pm", Gte, tod("20:00"), None),
            one("more than 3 days from christmas", Gte, at("2026-12-29T00:00"), None),
            one("less than 3 days from christmas", Range, at("2026-12-26T00:00"), at("2026-12-28T00:00")),
            // The same heads before `after` and `before`.
            one("no less than 3 hours after today", Gte, three, None),
            one("at least 3 hours after today", Gte, three, None),
            one("over 3 hours after today", Gt, three, None),
            (
                "less than 3 hours before today",
                vec![length("less than 3 hours", Lt), row("before today", Lt, None, at("2026-07-14T00:00"))],
                "",
            ),
        ],
    );
}

#[test]
fn a_spanish_head_before_desde_bounds_the_moved_point() {
    let three = at("2026-07-14T03:00");
    check(
        "es",
        &[
            one("más de 3 horas desde hoy", Gt, three, None),
            one("más de 3 horas a partir de hoy", Gt, three, None),
            one("más de 3 horas después de hoy", Gt, three, None),
            one("menos de 3 horas desde hoy", Range, at("2026-07-14T00:00"), three),
            one("menos de 3 horas a partir de hoy", Range, at("2026-07-14T00:00"), three),
            one("no menos de 3 horas desde hoy", Gte, three, None),
            one("no menos de 3 horas a partir de hoy", Gte, three, None),
            one("al menos 3 horas desde hoy", Gte, three, None),
            one("más de 3 horas desde las 5", Gt, tod("08:00"), None),
            one("menos de 3 horas desde las 5", Range, tod("05:00"), tod("08:00")),
            one("más de 3 días desde navidad", Gte, at("2026-12-29T00:00"), None),
            one("más de 3 días a partir de navidad", Gte, at("2026-12-29T00:00"), None),
            one("menos de 3 días desde navidad", Range, at("2026-12-26T00:00"), at("2026-12-28T00:00")),
            one("más de 3 horas desde hace 2 días", Gt, at("2026-07-12T03:00"), None),
            // Days from a clock with no date name no day.
            (
                "más de 3 días desde las 5",
                vec![length("más de 3 días", Gt), row("desde las 5", Gte, tod("05:00"), None)],
                "",
            ),
        ],
    );
}

#[test]
fn a_dutch_head_keeps_its_comparison() {
    let three = at("2026-07-14T03:00");
    check(
        "nl",
        &[
            one("meer dan 3 uur vanaf vandaag", Gt, three, None),
            one("meer dan 3 uur na vandaag", Gt, three, None),
            one("minder dan 3 uur vanaf vandaag", Range, at("2026-07-14T00:00"), three),
            one("minder dan 3 uur na vandaag", Range, at("2026-07-14T00:00"), three),
            one("niet minder dan 3 uur vanaf vandaag", Gte, three, None),
            one("meer dan 3 uur vanaf 17:00", Gt, tod("20:00"), None),
            one("minder dan 3 uur vanaf 17:00", Range, tod("17:00"), tod("20:00")),
            one("meer dan 3 dagen vanaf morgen", Gte, at("2026-07-19T00:00"), None),
            one("minder dan 3 dagen vanaf morgen", Range, at("2026-07-16T00:00"), at("2026-07-18T00:00")),
            // No rule reads `minder dan` on a point moved into the past:
            // the length keeps the comparison and the point its bound.
            (
                "minder dan 3 uur voor vandaag",
                vec![length("minder dan 3 uur", Lt), row("voor vandaag", Lt, None, at("2026-07-14T00:00"))],
                "",
            ),
            (
                "minder dan 3 uur voor 17:00",
                vec![length("minder dan 3 uur", Lt), row("voor 17:00", Lt, None, tod("17:00"))],
                "",
            ),
        ],
    );
}

#[test]
fn a_dutch_point_that_starts_a_range_is_not_moved() {
    let clocks = |s: &str| row(s, Range, tod("17:00"), tod("19:00"));
    check(
        "nl",
        &[
            ("3 uur voor 17:00 tot 19:00", vec![length("3 uur", Eq), clocks("17:00 tot 19:00")], ""),
            ("3 uur voor 17:00 t/m 19:00", vec![length("3 uur", Eq), clocks("17:00 t/m 19:00")], ""),
            ("3 uur na 17:00 tot 19:00", vec![length("3 uur", Eq), clocks("17:00 tot 19:00")], ""),
            ("30 minuten na 17:00 tot 19:00", vec![length("30 minuten", Eq), clocks("17:00 tot 19:00")], ""),
            // A day that anchors a move starts no range (#4558): the
            // moved point and the end bound read on their own. A
            // clock that starts one still does, as the rows above do.
            (
                "3 uur voor vandaag tot morgen",
                vec![
                    row("3 uur voor vandaag", Range, at("2026-07-13T21:00"), at("2026-07-13T22:00")),
                    row("tot morgen", Lt, None, at("2026-07-16T00:00")),
                ],
                "",
            ),
            (
                "3 uur na vandaag tot morgen",
                vec![
                    row("3 uur na vandaag", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")),
                    row("tot morgen", Lt, None, at("2026-07-16T00:00")),
                ],
                "",
            ),
            // No connector follows: the move stands.
            one("3 uur na 17:00", Range, tod("20:00"), tod("21:00")),
            one("3 uur voor 17:00", Range, tod("14:00"), tod("15:00")),
            one("30 minuten na 17:00", Range, tod("17:30"), tod("17:31")),
            one("3 dagen na kerstmis", Range, at("2026-12-28T00:00"), at("2026-12-29T00:00")),
        ],
    );
}

/// `til` and `thru` join a range as `till` and `through` do, so a point
/// before them is the start of that range.
#[test]
fn til_and_thru_keep_the_range_after_from() {
    let clocks = |s: &str| row(s, Range, tod("17:00"), tod("19:00"));
    check(
        "en",
        &[
            ("3 hours from 5pm til 7pm", vec![length("3 hours", Eq), clocks("from 5pm til 7pm")], ""),
            ("3 hours from 5pm till 7pm", vec![length("3 hours", Eq), clocks("from 5pm till 7pm")], ""),
            ("3 hours from 5pm thru 7pm", vec![length("3 hours", Eq), clocks("from 5pm thru 7pm")], ""),
            ("3 hours from 5pm through 7pm", vec![length("3 hours", Eq), clocks("from 5pm through 7pm")], ""),
            // A day range after `from` is the move anchor shape of
            // #4558 with every connector, so the moved point and the
            // end bound read on their own, as with `to`. (Changed pin:
            // these rows once kept the range from the anchor day.)
            (
                "3 hours from today til tomorrow",
                vec![
                    row("3 hours from today", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")),
                    row("tomorrow", Range, at("2026-07-15T00:00"), at("2026-07-16T00:00")),
                ],
                "til",
            ),
            (
                "3 hours from today thru tomorrow",
                vec![
                    row("3 hours from today", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")),
                    row("thru tomorrow", Lt, None, at("2026-07-16T00:00")),
                ],
                "",
            ),
            // A trailing connector still keeps the point from moving.
            ("3 hours from 5pm til", vec![length("3 hours", Eq), row("from 5pm", Gte, tod("17:00"), None)], "til"),
            ("3 hours from 5pm till", vec![length("3 hours", Eq), row("from 5pm", Gte, tod("17:00"), None)], "till"),
            one("3 hours from 5pm", Range, tod("20:00"), tod("21:00")),
        ],
    );
    for language in ["en", "es", "nl"] {
        check(
            language,
            &[
                one("monday til friday", Range, at("2026-07-13T00:00"), at("2026-07-18T00:00")),
                one("Monday TIL Friday", Range, at("2026-07-13T00:00"), at("2026-07-18T00:00")),
                one("july 1 til july 5", Range, at("2026-07-01T00:00"), at("2026-07-06T00:00")),
                one("from july 1 til next week", Range, at("2026-07-01T00:00"), at("2026-07-27T00:00")),
                one("2020 til 2022", Range, at("2020-01-01T00:00"), at("2023-01-01T00:00")),
                one("9am til 5pm", Range, tod("09:00"), tod("17:00")),
            ],
        );
    }
}

/// A move in whole days from a day was one point before these readings,
/// and it still starts a range: `2 weeks from today until august 15`
/// runs from 2026-07-28. Spanish `desde` opens a range itself, so `3 días
/// desde hoy hasta el viernes` is a length and that range.
#[test]
fn a_whole_day_move_from_a_day_still_starts_a_range() {
    let friday = (at("2026-07-17T00:00"), at("2026-07-18T00:00"));
    check(
        "en",
        &[
            one("3 days from today to friday", Range, friday.0, friday.1),
            one("2 weeks from today until august 15", Range, at("2026-07-28T00:00"), at("2026-08-16T00:00")),
            one("3 days after christmas to january 5", Range, at("2026-12-28T00:00"), at("2027-01-06T00:00")),
        ],
    );
    check(
        "es",
        &[
            one("3 días a partir de hoy hasta el viernes", Range, friday.0, friday.1),
            (
                "3 días desde hoy hasta el viernes",
                vec![length("3 días", Eq), row("desde hoy hasta el viernes", Range, at("2026-07-14T00:00"), friday.1)],
                "",
            ),
            (
                "3 días desde navidad hasta el 5 de enero",
                vec![
                    length("3 días", Eq),
                    row("desde navidad hasta el 5 de enero", Range, at("2026-12-25T00:00"), at("2027-01-06T00:00")),
                ],
                "",
            ),
        ],
    );
    check(
        "nl",
        &[
            one("3 dagen vanaf vandaag tot vrijdag", Range, friday.0, friday.1),
            one("3 dagen na kerstmis tot 5 januari", Range, at("2026-12-28T00:00"), at("2027-01-06T00:00")),
        ],
    );
}

/// `binnen` and `dentro de` make a window of the length alone, counted
/// from today. A move that is new with these rules (in hours, from a
/// clock or a day at a clock, and `vanaf <feestdag>`, `desde <día>`)
/// does not take the length out of it and leave the word behind.
#[test]
fn binnen_and_dentro_de_keep_their_window() {
    let hours = row("binnen 3 uur", Range, at("2026-07-14T00:00"), at("2026-07-14T03:00"));
    let days = row("binnen 3 dagen", Range, at("2026-07-14T00:00"), at("2026-07-17T00:00"));
    check(
        "nl",
        &[
            ("binnen 3 uur na vandaag", vec![hours.clone(), row("na vandaag", Gte, at("2026-07-15T00:00"), None)], ""),
            ("binnen 3 uur voor 17:00", vec![hours, row("voor 17:00", Lt, None, tod("17:00"))], ""),
            (
                "binnen 3 dagen na morgen om 9 uur",
                vec![days.clone(), row("na morgen om 9 uur", Gt, at("2026-07-15T09:00"), None)],
                "",
            ),
            ("binnen 3 dagen vanaf kerstmis", vec![days, row("vanaf kerstmis", Gte, at("2026-12-25T00:00"), None)], ""),
            one("3 dagen vanaf kerstmis", Range, at("2026-12-28T00:00"), at("2026-12-29T00:00")),
            one("3 uur na vandaag", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")),
        ],
    );
    let dias = row("dentro de 3 días", Range, at("2026-07-14T00:00"), at("2026-07-17T00:00"));
    check(
        "es",
        &[
            (
                "dentro de 3 días desde mañana",
                vec![dias.clone(), row("desde mañana", Gte, at("2026-07-15T00:00"), None)],
                "",
            ),
            ("dentro de 3 días desde navidad", vec![dias, row("desde navidad", Gte, at("2026-12-25T00:00"), None)], ""),
            one("3 días desde navidad", Range, at("2026-12-28T00:00"), at("2026-12-29T00:00")),
            // `de` alone is no window head: `no menos de` has its rule.
            one("no menos de 3 horas antes de mañana a las 9", Lte, None, at("2026-07-15T06:00")),
        ],
    );
}

/// Dutch `niet minder dan N voor` bounds the moved point as `na` does,
/// a day continued by a clock included, so the move does not take `3 uur
/// voor morgen om 9 uur` and leave the whole head behind. `niet korter
/// dan` has no such rule, so there the length keeps its comparison and
/// the point its bound (`niet` was not read there).
#[test]
fn a_negated_dutch_head_is_not_left_behind() {
    let nine = at("2026-07-15T09:00");
    check(
        "nl",
        &[
            one("niet minder dan 3 uur voor morgen om 9 uur", Lte, None, at("2026-07-15T06:00")),
            (
                "niet korter dan 3 uur voor morgen om 9 uur",
                vec![length("korter dan 3 uur", Lt), row("voor morgen om 9 uur", Lt, None, nine)],
                "niet",
            ),
            one("niet minder dan 3 uur na morgen om 9 uur", Gte, at("2026-07-15T12:00"), None),
            one("3 uur voor morgen om 9 uur", Range, at("2026-07-15T06:00"), at("2026-07-15T07:00")),
        ],
    );
}

/// A Dutch point that starts a range is not moved without `uur` either:
/// `morgen om 9 uur tot vrijdag` is not cut to `morgen om 9`.
#[test]
fn a_dutch_hour_is_not_cut_from_uur() {
    let nine = at("2026-07-15T09:00");
    // `tot vrijdag` runs through the Friday it names.
    let friday = row("tot vrijdag", Lt, None, at("2026-07-18T00:00"));
    check(
        "nl",
        &[
            (
                "3 dagen na morgen om 9 uur tot vrijdag",
                vec![length("3 dagen", Eq), row("na morgen om 9 uur", Gt, nine, None), friday.clone()],
                "",
            ),
            (
                "3 dagen vanaf morgen om 9 uur tot vrijdag",
                vec![length("3 dagen", Eq), row("vanaf morgen om 9 uur", Gte, nine, None), friday],
                "",
            ),
            one("3 dagen na morgen om 9 uur", Range, at("2026-07-18T09:00"), at("2026-07-18T10:00")),
        ],
    );
}

/// A move that lands nowhere or that no rule reads under its head does
/// not take the length from its head: Spanish `1,5 meses` has no span
/// from a day, and Dutch has no rule for a point moved after `langer
/// dan` or `korter dan` but its own `langer dan N voor`. The length keeps
/// its comparison and the point its bound, so no head is left behind.
#[test]
fn a_length_head_with_no_moved_reading_keeps_its_length() {
    let july = row("desde 2026-07-01", Gte, at("2026-07-01T00:00"), None);
    check(
        "es",
        &[
            ("menos de 1,5 meses desde 2026-07-01", vec![length("menos de 1,5 meses", Lt), july.clone()], ""),
            ("más de 1,5 meses desde 2026-07-01", vec![length("más de 1,5 meses", Gt), july.clone()], ""),
            ("1,5 meses desde 2026-07-01", vec![length("1,5 meses", Eq), july], ""),
            one("menos de 1,5 días desde 2026-07-01", Range, at("2026-07-01T00:00"), at("2026-07-02T12:00")),
        ],
    );
    let christmas = |s: &str| row(s, Gte, at("2026-12-25T00:00"), None);
    check(
        "nl",
        &[
            (
                "langer dan 3 maanden vanaf kerstmis",
                vec![length("langer dan 3 maanden", Gt), christmas("vanaf kerstmis")],
                "",
            ),
            (
                "korter dan 3 maanden vanaf kerstmis",
                vec![length("korter dan 3 maanden", Lt), christmas("vanaf kerstmis")],
                "",
            ),
            (
                "langer dan 3 maanden na kerstmis",
                vec![length("langer dan 3 maanden", Gt), row("na kerstmis", Gte, at("2026-12-26T00:00"), None)],
                "",
            ),
            (
                "korter dan 3 maanden voor kerstmis",
                vec![length("korter dan 3 maanden", Lt), row("voor kerstmis", Lt, None, at("2026-12-25T00:00"))],
                "",
            ),
            (
                "langer dan 3 dagen vanaf vandaag",
                vec![length("langer dan 3 dagen", Gt), row("vanaf vandaag", Gte, at("2026-07-14T00:00"), None)],
                "",
            ),
            // Its own rule reads the move before the day.
            one("langer dan 3 maanden voor kerstmis", Lt, None, at("2026-09-25T00:00")),
        ],
    );
}
