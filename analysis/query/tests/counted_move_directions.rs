//! Counted moves beyond whole days forward: a move back (`3 to 5 days
//! before today`, `3 to 5 days ago`, `de 3 a 5 días antes de hoy`, `hace
//! de 3 a 5 días`) is the mirror window, a move in clock units counts
//! from the day's 00:00 or from the clock (`3 to 5 hours from tomorrow`,
//! `3 to 5 hours from 5pm`), and from now when the day is today (`3 to 5
//! hours from today`), a reversed pair reads as the ordered one and
//! a fraction of a day moves by its exact length. Each window ends at the
//! end of the unit the farther count lands in, as a whole-day window ends
//! at the end of its last day.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

const HOUR: i64 = 3_600;

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn at(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let mut last_end = 0;
    let rows = plan
        .filters
        .iter()
        .map(|f| {
            assert!(f.span.start >= last_end, "{query}: overlapping filters {:?}", plan.filters);
            last_end = f.span.end;
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
            (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

fn check(cases: &[(&str, i64, i64)]) {
    check_with(analyzer, cases);
}

/// The analyzer at 2026-07-14T15:20, where now and today's 00:00 differ.
fn mid_day(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_datetime(DateTime::parse("2026-07-14T15:20:00").unwrap())
        .build()
        .unwrap()
}

fn check_with(analyzer: fn(&str) -> OnePassQueryAnalyzer, cases: &[(&str, i64, i64)]) {
    let mut wrong = Vec::new();
    for lang in ["en", "es"] {
        let analyzer = analyzer(lang);
        for &(query, start, end) in cases {
            let got = rows(&analyzer, query);
            let want = (vec![(query.to_owned(), QueryComparisonOp::Range, Some(start), Some(end))], String::new());
            if got != want {
                wrong.push(format!("{lang} {query:?}\n  got:  {got:?}\n  want: {want:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn a_counted_move_back_is_the_mirror_window() {
    let (nine, twelve) = (at("2026-07-09T00:00"), at("2026-07-12T00:00"));
    check(&[
        ("3 to 5 days before today", nine, twelve),
        ("3 to 5 days ago", nine, twelve),
        ("between 3 and 5 days ago", nine, twelve),
        ("de 3 a 5 días antes de hoy", nine, twelve),
        ("hace de 3 a 5 días", nine, twelve),
        ("hace 3 a 5 días", nine, twelve),
        ("hace entre 3 y 5 días", nine, twelve),
        ("between 3 and 5 days before christmas", at("2026-12-20T00:00"), at("2026-12-23T00:00")),
        ("entre 3 y 5 días antes de navidad", at("2026-12-20T00:00"), at("2026-12-23T00:00")),
        ("2 to 3 weeks before today", at("2026-06-23T00:00"), at("2026-07-01T00:00")),
        ("de 3 a 5 días hábiles antes de hoy", at("2026-07-07T00:00"), at("2026-07-10T00:00")),
    ]);
}

#[test]
fn a_counted_move_in_clock_units_counts_from_the_day_start_or_the_clock() {
    let (three, six) = (at("2026-07-14T03:00"), at("2026-07-14T06:00"));
    check(&[
        ("3 to 5 hours from today", three, six),
        ("3 to 5 hours after today", three, six),
        ("between 3 and 5 hours from today", three, six),
        ("de 3 a 5 horas después de hoy", three, six),
        ("entre 3 y 5 horas después de hoy", three, six),
        ("3 to 5 minutes from today", at("2026-07-14T00:03"), at("2026-07-14T00:06")),
        ("3 to 5 hours from tomorrow at 5pm", at("2026-07-15T20:00"), at("2026-07-15T23:00")),
        ("3 to 5 hours from 5pm", 20 * HOUR, 23 * HOUR),
        ("3 to 5 hours after 5pm", 20 * HOUR, 23 * HOUR),
        ("de 3 a 5 horas después de las 5 de la tarde", 20 * HOUR, 23 * HOUR),
        ("3 to 5 hours before 5pm", 12 * HOUR, 15 * HOUR),
        ("3 to 5 hours ago", at("2026-07-13T19:00"), at("2026-07-13T22:00")),
        ("hace de 3 a 5 horas", at("2026-07-13T19:00"), at("2026-07-13T22:00")),
    ]);
}

/// From today a move in clock units counts from now, as `3 to 5 hours
/// ago` does, while any other day and a move in days keep their 00:00.
#[test]
fn a_counted_move_in_clock_units_from_today_counts_from_now() {
    let (from_now, back) =
        ((at("2026-07-14T18:20"), at("2026-07-14T21:20")), (at("2026-07-14T10:20"), at("2026-07-14T13:20")));
    check_with(
        mid_day,
        &[
            ("3 to 5 hours from today", from_now.0, from_now.1),
            ("3 to 5 hours after today", from_now.0, from_now.1),
            ("between 3 and 5 hours from today", from_now.0, from_now.1),
            ("5 to 3 hours from today", from_now.0, from_now.1),
            ("de 3 a 5 horas después de hoy", from_now.0, from_now.1),
            ("entre 3 y 5 horas después de hoy", from_now.0, from_now.1),
            ("3 to 5 minutes from today", at("2026-07-14T15:23"), at("2026-07-14T15:26")),
            ("3 to 5 hours before today", back.0, back.1),
            ("3 to 5 hours ago", back.0, back.1),
            ("3 to 5 hours from tomorrow", at("2026-07-15T03:00"), at("2026-07-15T06:00")),
            ("3 to 5 days from today", at("2026-07-17T00:00"), at("2026-07-20T00:00")),
            ("1.5 to 3 days from today", at("2026-07-15T12:00"), at("2026-07-18T00:00")),
        ],
    );
}

#[test]
fn a_reversed_or_fractional_count_reads_as_its_window() {
    let (seventeen, twenty) = (at("2026-07-17T00:00"), at("2026-07-20T00:00"));
    check(&[
        ("5 to 3 days from today", seventeen, twenty),
        ("de 5 a 3 días después de hoy", seventeen, twenty),
        ("5 to 3 days before today", at("2026-07-09T00:00"), at("2026-07-12T00:00")),
        ("1.5 to 3 days from today", at("2026-07-15T12:00"), at("2026-07-18T00:00")),
        ("de 1.5 a 3 días después de hoy", at("2026-07-15T12:00"), at("2026-07-18T00:00")),
        ("de 3 a 5 días hábiles después de hoy", seventeen, at("2026-07-22T00:00")),
    ]);
}

/// Clock units from a day followed by a part of it (`tomorrow morning`)
/// do not start at its 00:00: the part belongs to the point. No counted
/// window is read and the part is no filter of its own, as with one such
/// move (`3 hours after tomorrow morning`).
#[test]
fn a_counted_move_in_clock_units_stops_before_a_part_of_the_day() {
    use QueryComparisonOp::Range;
    let analyzer = analyzer("en");
    let single = |surface: &str, start: &str, end: &str| {
        (vec![(surface.to_owned(), Range, Some(at(start)), Some(at(end)))], "3".to_owned())
    };
    for (query, want) in [
        (
            "3 to 5 hours from tomorrow morning",
            single("5 hours from tomorrow morning", "2026-07-15T13:00", "2026-07-15T14:00"),
        ),
        (
            "3 to 5 hours after tomorrow morning",
            single("5 hours after tomorrow morning", "2026-07-15T13:00", "2026-07-15T14:00"),
        ),
        (
            "3 to 5 hours from today morning",
            single("5 hours from today morning", "2026-07-14T13:00", "2026-07-14T14:00"),
        ),
        (
            "3 to 5 hours before tomorrow evening",
            single("5 hours before tomorrow evening", "2026-07-15T11:00", "2026-07-15T12:00"),
        ),
        (
            "3 to 5 minutes from monday at night",
            single("5 minutes from monday at night", "2026-07-20T20:05", "2026-07-20T20:06"),
        ),
        (
            "between 3 and 5 hours from tomorrow morning",
            single("5 hours from tomorrow morning", "2026-07-15T13:00", "2026-07-15T14:00"),
        ),
        (
            "between 3 and 5 hours from tomorrow in the morning",
            single("5 hours from tomorrow in the morning", "2026-07-15T13:00", "2026-07-15T14:00"),
        ),
    ] {
        let got = rows(&analyzer, query);
        assert_eq!(got, want, "{query:?}");
    }
}

/// A count in days from a clock forms no window: the clock moves by
/// clock units only, so the count splits and the nearer count stays free.
#[test]
fn a_day_count_from_a_clock_forms_no_window() {
    use QueryComparisonOp::{Eq, Gte, Range};
    let analyzer = analyzer("en");
    let (got, free) = rows(&analyzer, "1.5 to 2.5 days from 5pm");
    assert_eq!(
        (got, free),
        (
            vec![("2.5 days".to_owned(), Eq, None, None), ("from 5pm".to_owned(), Gte, Some(17 * HOUR), None)],
            "1.5".to_owned(),
        ),
    );
    let (got, free) = rows(&analyzer, "1.5 to 2.5 days from tomorrow at 5pm");
    assert_eq!(
        (got, free),
        (
            vec![(
                "2.5 days from tomorrow at 5pm".to_owned(),
                Range,
                Some(at("2026-07-18T05:00")),
                Some(at("2026-07-18T06:00")),
            )],
            "1.5".to_owned(),
        ),
    );
}

#[test]
fn a_counted_move_in_clock_units_from_now_counts_from_the_reference_instant() {
    check_with(
        mid_day,
        &[
            ("3 to 5 hours from now", at("2026-07-14T18:20"), at("2026-07-14T21:20")),
            ("3 to 5 hours after now", at("2026-07-14T18:20"), at("2026-07-14T21:20")),
            ("3 to 5 hours before now", at("2026-07-14T10:20"), at("2026-07-14T13:20")),
            ("between 3 and 5 hours from now", at("2026-07-14T18:20"), at("2026-07-14T21:20")),
        ],
    );
}
