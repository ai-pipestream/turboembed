//! A move in hours, minutes or seconds from the deictic today (`today`,
//! `hoy`, `vandaag`) counts from the reference instant: `3 hours from
//! today` is three hours from now, as `3 hours from now` is. Every other
//! day (`tomorrow`, `christmas`, `2 days ago`) still moves from its 00:00,
//! a move in days from today still lands on a day, and today as the named
//! side of a window or a range keeps its 00:00 (docs/grammar.md, rule B).
//!
//! The reference is 2026-07-14T15:20, so now and today's 00:00 differ.

use turbo_query::{DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

use QueryComparisonOp::{Gt, Gte, Lt, Range};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn at(s: &str) -> Option<i64> {
    Some(local(s))
}

/// A time of day as the seconds after midnight its bounds carry.
fn time(s: &str) -> Option<i64> {
    at(&format!("1970-01-01T{s}"))
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_datetime(DateTime::parse("2026-07-14T15:20:00").unwrap())
        .build()
        .unwrap()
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

#[test]
fn a_clock_move_from_today_counts_from_now() {
    let three_hours_on = (at("2026-07-14T18:20"), at("2026-07-14T19:20"));
    let three_hours_back = (at("2026-07-14T12:20"), at("2026-07-14T13:20"));
    let three_minutes_on = (at("2026-07-14T15:23"), at("2026-07-14T15:24"));
    let mut want = Vec::new();
    for query in [
        "3 hours from now",
        "3 hours from today",
        "3 Hours From Today",
        "3 hours\nfrom today",
        "3 hours after today",
        "3 horas a partir de hoy",
        "3 horas desde hoy",
        "3 Horas Desde Hoy",
        "3 horas después de hoy",
        "en 3 horas desde hoy",
    ] {
        want.push(one(query, Range, three_hours_on.0, three_hours_on.1));
    }
    for query in ["3 hours before today", "3 horas antes de hoy"] {
        want.push(one(query, Range, three_hours_back.0, three_hours_back.1));
    }
    for query in ["3 minutes from today", "3 minutes after today", "3 minutos desde hoy", "3 minutos después de hoy"] {
        want.push(one(query, Range, three_minutes_on.0, three_minutes_on.1));
    }
    want.push(one("30 minutes from today", Range, at("2026-07-14T15:50"), at("2026-07-14T15:51")));
    want.push(one("30 seconds from today", Range, at("2026-07-14T15:20:30"), at("2026-07-14T15:20:31")));
    want.push(one("10 hours after today", Range, at("2026-07-15T01:20"), at("2026-07-15T02:20")));
    check_in(&["en", "es"], &want);
}

#[test]
fn dutch_clock_moves_from_vandaag_count_from_now() {
    check_in(
        &["nl"],
        &[
            one("3 uur na vandaag", Range, at("2026-07-14T18:20"), at("2026-07-14T19:20")),
            one("3 Uur Na Vandaag", Range, at("2026-07-14T18:20"), at("2026-07-14T19:20")),
            one("3 uur\nna vandaag", Range, at("2026-07-14T18:20"), at("2026-07-14T19:20")),
            one("3 uur voor vandaag", Range, at("2026-07-14T12:20"), at("2026-07-14T13:20")),
            one("3 minuten vanaf vandaag", Range, at("2026-07-14T15:23"), at("2026-07-14T15:24")),
            one("3 uur gerekend vanaf vandaag", Range, at("2026-07-14T18:20"), at("2026-07-14T19:20")),
            one("3 uur vanaf nu", Range, at("2026-07-14T18:20"), at("2026-07-14T19:20")),
            one("meer dan 3 uur na vandaag", Gt, at("2026-07-14T18:20"), None),
            one("niet minder dan 3 uur na vandaag", Gte, at("2026-07-14T18:20"), None),
            one("minder dan 3 minuten na vandaag", Range, at("2026-07-14T00:00"), at("2026-07-14T15:23")),
            one("3 dagen na vandaag", Range, at("2026-07-17T00:00"), at("2026-07-18T00:00")),
            one("3 uur na morgen", Range, at("2026-07-15T03:00"), at("2026-07-15T04:00")),
            one("3 uur na 17:00", Range, time("20:00:00"), time("21:00:00")),
        ],
    );
}

/// `more than` moves from now; `less than` is the window from today's
/// 00:00 to now moved, so the two meet at the moved instant and nothing
/// earlier in the day falls out of both.
#[test]
fn comparator_windows_on_today_move_from_now() {
    check_in(
        &["en", "es"],
        &[
            one("more than 3 hours after today", Gt, at("2026-07-14T18:20"), None),
            one("no less than 3 hours after today", Gte, at("2026-07-14T18:20"), None),
            one("more than 3 hours before today", Lt, None, at("2026-07-14T12:20")),
            one("less than 3 hours after today", Range, at("2026-07-14T00:00"), at("2026-07-14T18:20")),
            one("less than 30 minutes after today", Range, at("2026-07-14T00:00"), at("2026-07-14T15:50")),
            one("más de 3 horas después de hoy", Gt, at("2026-07-14T18:20"), None),
            one("no menos de 3 horas después de hoy", Gte, at("2026-07-14T18:20"), None),
            one("menos de 3 horas después de hoy", Range, at("2026-07-14T00:00"), at("2026-07-14T18:20")),
        ],
    );
}

/// A fraction of a day or a week is written in days, so it is no move in
/// clock units: from today it counts the exact hours from today's 00:00,
/// as from any other day, whatever the time now. A length written in
/// hours, alone or after days, still counts from now.
#[test]
fn a_fraction_of_a_day_or_a_week_from_today_keeps_its_midnight() {
    let day_and_half = at("2026-07-15T12:00");
    let half_day = at("2026-07-14T12:00");
    let today = at("2026-07-14T00:00");
    check_in(
        &["en", "es", "nl"],
        &[
            one("more than 1.5 days after today", Gt, day_and_half, None),
            one("less than 1.5 days after today", Range, today, day_and_half),
            one("no-less than 1.5 days after today", Gte, day_and_half, None),
            one("no-less-than 1.5 days after today", Gte, day_and_half, None),
            one("more than 0.5 days after today", Gt, half_day, None),
            one("less than half a day after today", Range, today, half_day),
            one("more than 2.5 weeks after today", Gt, at("2026-07-31T12:00"), None),
            one("more than 1 week and 1.5 days after today", Gt, at("2026-07-22T12:00"), None),
            one("less than 1 week and 1.5 days after today", Range, today, at("2026-07-22T12:00")),
            one("more than 1.5 days before today", Lt, None, at("2026-07-12T12:00")),
            one("more than 36 hours after today", Gt, at("2026-07-16T03:20"), None),
            one("more than 1.5 days and 2 hours after today", Gt, at("2026-07-16T05:20"), None),
        ],
    );
    check_in(
        &["es"],
        &[
            one("más de 1,5 días después de hoy", Gt, day_and_half, None),
            one("menos de 1,5 días después de hoy", Range, today, day_and_half),
            one("más de 1,5 días antes de hoy", Lt, None, at("2026-07-12T12:00")),
            one("más de medio día después de hoy", Gt, half_day, None),
            one("más de 2,5 semanas después de hoy", Gt, at("2026-07-31T12:00"), None),
        ],
    );
    check_in(
        &["nl"],
        &[
            one("meer dan 1,5 dag na vandaag", Gt, day_and_half, None),
            one("minder dan 1,5 dag na vandaag", Range, today, day_and_half),
            one("meer dan 1,5 dagen na vandaag", Gt, day_and_half, None),
            one("meer dan 2,5 week na vandaag", Gt, at("2026-07-31T12:00"), None),
            one("meer dan 1,5 dag voor vandaag", Lt, None, at("2026-07-12T12:00")),
        ],
    );
}

/// Other days keep rule B, a move in days still lands on a day, and
/// today as a range bound or as the start of a length keeps its 00:00.
#[test]
fn other_days_and_windows_keep_their_start() {
    check_in(
        &["en", "es"],
        &[
            one("3 hours from tomorrow", Range, at("2026-07-15T03:00"), at("2026-07-15T04:00")),
            one("3 hours after christmas", Range, at("2026-12-25T03:00"), at("2026-12-25T04:00")),
            one("3 hours after 2 days ago", Range, at("2026-07-12T03:00"), at("2026-07-12T04:00")),
            one("3 hours after 0 days ago", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")),
            one("more than 3 hours after 0 days ago", Gt, at("2026-07-14T03:00"), None),
            one("less than 3 hours after 0 days ago", Range, at("2026-07-14T00:00"), at("2026-07-14T03:00")),
            one("3 hours after 1 day after yesterday", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")),
            one("more than 3 hours after 1 day after yesterday", Gt, at("2026-07-14T03:00"), None),
            one("less than 3 hours after 1 day after yesterday", Range, at("2026-07-14T00:00"), at("2026-07-14T03:00")),
            one("no less than 3 hours after 1 day after yesterday", Gte, at("2026-07-14T03:00"), None),
            (
                "less than 3 days and 2 hours after today",
                vec![
                    ("less than 3 days and 2 hours".to_owned(), Lt, None, None),
                    ("after today".to_owned(), Gte, at("2026-07-15T00:00"), None),
                ],
            ),
            one("3 horas después de mañana", Range, at("2026-07-15T03:00"), at("2026-07-15T04:00")),
            one("more than 3 hours after tomorrow", Gt, at("2026-07-15T03:00"), None),
            one("less than 3 hours after tomorrow", Range, at("2026-07-15T00:00"), at("2026-07-15T03:00")),
            one("3 days from today", Range, at("2026-07-17T00:00"), at("2026-07-18T00:00")),
            one("3 días desde hoy", Range, at("2026-07-17T00:00"), at("2026-07-18T00:00")),
            one("3 hours from 5pm", Range, time("20:00:00"), time("21:00:00")),
            one("for 3 hours from today", Range, at("2026-07-14T00:00"), at("2026-07-14T03:00")),
            one("from today until friday", Range, at("2026-07-14T00:00"), at("2026-07-18T00:00")),
            one("3 hours after tomorrow morning", Range, at("2026-07-15T11:00"), at("2026-07-15T12:00")),
            (
                "hoy en 30 minutos",
                vec![
                    ("hoy".to_owned(), Range, at("2026-07-14T00:00"), at("2026-07-15T00:00")),
                    ("en 30 minutos".to_owned(), Range, at("2026-07-14T15:50"), at("2026-07-14T15:51")),
                ],
            ),
        ],
    );
}

/// A day range after `from` would start at the move anchor (#4558),
/// so the moved point (counted from now, as above) and tomorrow read
/// on their own. Changed pin: this row once kept `from today to
/// tomorrow` beside a bare `3 hours`.
#[test]
fn a_from_range_at_a_move_anchor_splits() {
    let want = vec![
        ("3 hours from today".to_owned(), Range, at("2026-07-14T18:20"), at("2026-07-14T19:20")),
        ("tomorrow".to_owned(), Range, at("2026-07-15T00:00"), at("2026-07-16T00:00")),
    ];
    assert_eq!(rows(&analyzer("en"), "3 hours from today to tomorrow"), (want.clone(), String::new()));
    // In the Spanish profile the English connector stays free text.
    assert_eq!(rows(&analyzer("es"), "3 hours from today to tomorrow"), (want, "to".to_owned()));
}
