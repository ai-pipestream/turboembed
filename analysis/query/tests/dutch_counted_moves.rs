//! Dutch counted moves read as the English and Spanish ones do: a move
//! forward (`3 tot 5 dagen na vandaag`, `tussen 3 en 5 dagen vanaf
//! vandaag`) is the window from the day the lower count lands on to the
//! end of the day the upper one lands on, a move back (`3 tot 5 dagen voor
//! vandaag`, `3 tot 5 dagen geleden`) is the mirror window, a reversed
//! pair reads as the ordered one and a fraction of a day moves by its
//! exact length. A move in hours counts from the day's 00:00, from the
//! clock, or from now when the day is today or the move is `geleden`, and
//! the window ends at the end of the hour the farther count lands in.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

const HOUR: i64 = 3_600;

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("nl")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// The analyzer at 2026-07-14T15:20, where now and today's 00:00 differ.
fn mid_day() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("nl")
        .with_reference_datetime(DateTime::parse("2026-07-14T15:20:00").unwrap())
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

/// Each query is one range over all of it, from `start` to `end`.
fn check_with(analyzer: OnePassQueryAnalyzer, cases: &[(&str, i64, i64)]) {
    let mut wrong = Vec::new();
    for &(query, start, end) in cases {
        let got = rows(&analyzer, query);
        let want = (vec![(query.to_owned(), QueryComparisonOp::Range, Some(start), Some(end))], String::new());
        if got != want {
            wrong.push(format!("nl {query:?}\n  got:  {got:?}\n  want: {want:?}"));
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn a_counted_move_forward_is_the_window_of_its_days() {
    let (seventeen, twenty) = (at("2026-07-17T00:00"), at("2026-07-20T00:00"));
    check_with(
        analyzer(),
        &[
            ("3 tot 5 dagen na vandaag", seventeen, twenty),
            ("3 tot 5 dagen vanaf vandaag", seventeen, twenty),
            ("tussen 3 en 5 dagen na vandaag", seventeen, twenty),
            ("tussen 3 en 5 dagen vanaf vandaag", seventeen, twenty),
            ("3 tot 5 dagen gerekend vanaf vandaag", seventeen, twenty),
            ("3-5 dagen na vandaag", seventeen, twenty),
            ("3 - 5 dagen na vandaag", seventeen, twenty),
            ("drie tot vijf dagen na vandaag", seventeen, twenty),
            ("3 Tot 5 Dagen Na Vandaag", seventeen, twenty),
            ("3 tot 5 dagen na morgen", at("2026-07-18T00:00"), at("2026-07-21T00:00")),
            ("2 tot 3 weken na vandaag", at("2026-07-28T00:00"), at("2026-08-05T00:00")),
        ],
    );
}

#[test]
fn a_counted_move_back_is_the_mirror_window() {
    let (nine, twelve) = (at("2026-07-09T00:00"), at("2026-07-12T00:00"));
    check_with(
        analyzer(),
        &[
            ("3 tot 5 dagen voor vandaag", nine, twelve),
            ("tussen 3 en 5 dagen voor vandaag", nine, twelve),
            ("3 tot 5 dagen geleden", nine, twelve),
            ("tussen 3 en 5 dagen geleden", nine, twelve),
            ("drie tot vijf dagen geleden", nine, twelve),
            ("tussen 3 en 5 dagen voor kerstmis", at("2026-12-20T00:00"), at("2026-12-23T00:00")),
            ("2 tot 3 weken voor vandaag", at("2026-06-23T00:00"), at("2026-07-01T00:00")),
        ],
    );
}

#[test]
fn a_reversed_or_fractional_count_reads_as_its_window() {
    check_with(
        analyzer(),
        &[
            ("5 tot 3 dagen na vandaag", at("2026-07-17T00:00"), at("2026-07-20T00:00")),
            ("5 tot 3 dagen geleden", at("2026-07-09T00:00"), at("2026-07-12T00:00")),
            ("1,5 tot 3 dagen na vandaag", at("2026-07-15T12:00"), at("2026-07-18T00:00")),
        ],
    );
}

#[test]
fn a_counted_move_in_hours_counts_from_the_day_start_the_clock_or_now() {
    check_with(
        analyzer(),
        &[
            ("3 tot 5 uur na morgen", at("2026-07-15T03:00"), at("2026-07-15T06:00")),
            ("3 tot 5 uur na 17:00", 20 * HOUR, 23 * HOUR),
            ("3 tot 5 uur voor 17:00", 12 * HOUR, 15 * HOUR),
            ("3 tot 5 uur geleden", at("2026-07-13T19:00"), at("2026-07-13T22:00")),
            ("tussen 3 en 5 uur geleden", at("2026-07-13T19:00"), at("2026-07-13T22:00")),
        ],
    );
    check_with(
        mid_day(),
        &[
            ("3 tot 5 uur na vandaag", at("2026-07-14T18:20"), at("2026-07-14T21:20")),
            ("3 tot 5 uur voor vandaag", at("2026-07-14T10:20"), at("2026-07-14T13:20")),
            ("3 tot 5 uur geleden", at("2026-07-14T10:20"), at("2026-07-14T13:20")),
            ("3 tot 5 uur na morgen", at("2026-07-15T03:00"), at("2026-07-15T06:00")),
            ("3 tot 5 dagen na vandaag", at("2026-07-17T00:00"), at("2026-07-20T00:00")),
        ],
    );
}

/// A single move, a clock range and a bound with `tot` keep their
/// readings.
#[test]
fn neighbouring_forms_are_unchanged() {
    check_with(
        analyzer(),
        &[
            ("3 dagen geleden", at("2026-07-11T00:00"), at("2026-07-12T00:00")),
            ("5 dagen na vandaag", at("2026-07-19T00:00"), at("2026-07-20T00:00")),
            ("tussen 3 en 5 uur", 3 * HOUR, 5 * HOUR),
            ("van 1 juli tot 5 juli", at("2026-07-01T00:00"), at("2026-07-06T00:00")),
        ],
    );
}

/// `van N tot M uur` and `tussen N en M uur` are the Dutch clock range, so
/// before a moved day bound they are no move by that many hours. `tussen`
/// keeps main's reading, the clock range and the bound. The `van` form
/// reads as it does on the base branch, where `van` is already cut off the
/// clock range; it only must not join the bound as a counted move.
#[test]
fn a_clock_range_in_uur_before_a_day_bound_is_no_counted_move() {
    use QueryComparisonOp::{Gte, Range};
    let day = |s: &str| Some(at(&format!("{s}T00:00")));
    let clock = |surface: &str, a: i64, b: i64| (surface.to_owned(), Range, Some(a * HOUR), Some(b * HOUR));
    let cases: [(&str, Vec<Row>); 2] = [
        (
            "tussen 15 en 17 uur na maandag",
            vec![clock("tussen 15 en 17 uur", 15, 17), ("na maandag".to_owned(), Gte, day("2026-07-21"), None)],
        ),
        (
            "tussen 3 en 5 uur na vandaag",
            vec![clock("tussen 3 en 5 uur", 3, 5), ("na vandaag".to_owned(), Gte, day("2026-07-15"), None)],
        ),
    ];
    let mut wrong = Vec::new();
    for (query, want) in cases {
        let got = rows(&analyzer(), query);
        if got != (want.clone(), String::new()) {
            wrong.push(format!("nl {query:?}\n  got:  {got:?}\n  want: {want:?}"));
        }
    }
    for (query, bound) in [
        ("van 15 tot 17 uur voor vrijdag", "voor vrijdag"),
        ("van 9 tot 17 uur vanaf maandag", "vanaf maandag"),
        ("van 3 tot 5 uur vanaf morgen", "vanaf morgen"),
    ] {
        let (got, free) = rows(&analyzer(), query);
        if got.iter().any(|r| r.1 == Range && r.0.contains(" uur ") && r.0.ends_with(bound)) {
            wrong.push(format!("nl {query:?}: a counted move {got:?} free {free:?}"));
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}
