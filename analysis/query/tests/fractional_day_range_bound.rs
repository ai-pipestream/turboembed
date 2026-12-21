//! A fractional day move as the end of a day range (#4555):
//! `between Monday and 1.5 days after today` reads the range from
//! Monday to the end of the hour the move lands in, as the whole-day
//! twin reads its range to the end of its day. A fraction that is no
//! whole number of hours, and a move in clock units, still make no
//! range: both mentions keep their own readings.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn at(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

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

#[test]
fn a_fractional_day_move_bounds_the_range() {
    use QueryComparisonOp::Range;
    let cases: &[(&str, &str, &str, &str)] = &[
        ("en", "between Monday and 1.5 days after today", "2026-07-13T00:00:00", "2026-07-15T13:00:00"),
        ("en", "from Monday to 1.5 days after today", "2026-07-13T00:00:00", "2026-07-15T13:00:00"),
        ("en", "between today and 1.5 days after today", "2026-07-14T00:00:00", "2026-07-15T13:00:00"),
        ("en", "between Monday and 0.5 days after today", "2026-07-13T00:00:00", "2026-07-14T13:00:00"),
        ("en", "between Monday and 2.5 days after today", "2026-07-13T00:00:00", "2026-07-16T13:00:00"),
        ("en", "between Monday and 1.25 days after today", "2026-07-13T00:00:00", "2026-07-15T07:00:00"),
        ("en", "between Monday and 0.5 weeks after today", "2026-07-13T00:00:00", "2026-07-17T13:00:00"),
        ("en", "between 1.5 days after today and Monday", "2026-07-15T12:00:00", "2026-07-21T00:00:00"),
        ("es", "entre el lunes y 1,5 días después de hoy", "2026-07-13T00:00:00", "2026-07-15T13:00:00"),
        ("es", "del lunes a 1,5 días después de hoy", "2026-07-13T00:00:00", "2026-07-15T13:00:00"),
        ("nl", "tussen maandag en 1,5 dagen na vandaag", "2026-07-13T00:00:00", "2026-07-15T13:00:00"),
        ("nl", "van maandag tot 1,5 dag na vandaag", "2026-07-13T00:00:00", "2026-07-15T13:00:00"),
    ];
    let mut failures = Vec::new();
    for &(language, query, start, end) in cases {
        let want = (vec![(query.to_owned(), Range, Some(at(start)), Some(at(end)))], String::new());
        let got = rows(&analyzer(language), query);
        if got != want {
            failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The working twins keep their readings: a whole-day move reads the
/// day range, and without `between` both mentions stand on their own.
#[test]
fn the_working_twins_keep_their_readings() {
    use QueryComparisonOp::Range;
    let analyzer = analyzer("en");
    assert_eq!(
        rows(&analyzer, "between Monday and 2 days after today"),
        (
            vec![(
                "between Monday and 2 days after today".to_owned(),
                Range,
                Some(at("2026-07-13T00:00:00")),
                Some(at("2026-07-17T00:00:00"))
            )],
            String::new()
        )
    );
    assert_eq!(
        rows(&analyzer, "Monday and 1.5 days after today"),
        (
            vec![
                ("Monday".to_owned(), Range, Some(at("2026-07-20T00:00:00")), Some(at("2026-07-21T00:00:00"))),
                (
                    "1.5 days after today".to_owned(),
                    Range,
                    Some(at("2026-07-15T12:00:00")),
                    Some(at("2026-07-15T13:00:00"))
                ),
            ],
            String::new()
        )
    );
}

/// A bound the range cannot take (a fraction of a day that is no
/// whole number of hours, a move in clock units) declines the range
/// reading and both mentions survive on their own.
#[test]
fn a_bound_the_range_cannot_take_leaves_both_mentions() {
    let analyzer = analyzer("en");
    for query in [
        "between Monday and 1.1 days after today",
        "between Monday and 36 hours after today",
        "between Monday and 90 minutes after today",
        "between Monday and 3 hours after today",
    ] {
        let (got, _) = rows(&analyzer, query);
        assert_eq!(got.len(), 2, "{query}: {got:?}");
        assert!(got.iter().all(|(surface, ..)| surface != query), "{query}: read as one range {got:?}");
        assert!(got.iter().any(|(surface, ..)| surface == "Monday"), "{query}: Monday lost in {got:?}");
    }
}

/// An inverted fractional range candidate declines to its two
/// standalone filters, as on main under #4007, instead of the built
/// span shadowing both when the resolver rejects it.
#[test]
fn an_inverted_fractional_bound_keeps_both_filters() {
    let cases: &[(&str, &str, &str, &str)] = &[
        ("en", "between tomorrow and 0.5 days after today", "tomorrow", "0.5 days after today"),
        ("en", "between Monday and 1.5 days ago", "Monday", "1.5 days ago"),
        ("en", "between Monday and 1.5 days before today", "Monday", "1.5 days before today"),
        ("en", "between 1.5 days after today and last Monday", "1.5 days after today", "last Monday"),
        ("en", "between next Monday and 1.5 days after today", "next Monday", "1.5 days after today"),
        ("en", "between 1.5 days after today and today", "1.5 days after today", "today"),
        ("en", "between 1.5 days after today and yesterday", "1.5 days after today", "yesterday"),
        ("en", "between 1.5 days after today and 2026-07-10", "1.5 days after today", "2026-07-10"),
        ("es", "entre mañana y 0,5 días después de hoy", "mañana", "0,5 días después de hoy"),
        ("nl", "tussen morgen en 0,5 dagen na vandaag", "morgen", "0,5 dagen na vandaag"),
        ("es", "entre el próximo lunes y 1,5 días después de hoy", "próximo lunes", "1,5 días después de hoy"),
        ("nl", "tussen volgende maandag en 1,5 dagen na vandaag", "volgende maandag", "1,5 dagen na vandaag"),
    ];
    let mut failures = Vec::new();
    for &(language, query, plain, moved) in cases {
        let (got, _) = rows(&analyzer(language), query);
        let temporal: Vec<_> = got.iter().filter(|(surface, ..)| !surface.ends_with("(not temporal)")).collect();
        if temporal.len() != 2
            || got.iter().any(|(surface, ..)| surface == query)
            || !got.iter().any(|(surface, ..)| surface.contains(plain))
            || !got.iter().any(|(surface, ..)| surface.contains(moved))
        {
            failures.push(format!("{language} {query:?}: got {got:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    // The tomorrow row keeps the July 14 12:00-13:00 filter main preserves.
    use QueryComparisonOp::Range as R;
    let (got, _) = rows(&analyzer("en"), "between tomorrow and 0.5 days after today");
    assert!(
        got.contains(&(
            "0.5 days after today".to_owned(),
            R,
            Some(at("2026-07-14T12:00:00")),
            Some(at("2026-07-14T13:00:00"))
        )),
        "{got:?}"
    );
    assert!(
        got.contains(&("tomorrow".to_owned(), R, Some(at("2026-07-15T00:00:00")), Some(at("2026-07-16T00:00:00")))),
        "{got:?}"
    );
}

/// `now` at a non-midnight reference is no plain day bound, and an
/// unrelated filter beside a declined range still survives.
#[test]
fn a_now_bound_and_a_price_control_survive() {
    let dated = OnePassQueryAnalyzer::builder()
        .with_default_language("en")
        .with_reference_datetime(DateTime::parse("2026-07-14T17:51:43").unwrap())
        .build()
        .unwrap();
    for query in [
        "between now and 0.5 days after today",
        "between 0.5 days after today and now",
        "between 1.5 days after today and now",
    ] {
        let (got, _) = rows(&dated, query);
        assert_eq!(got.len(), 2, "{query}: {got:?}");
        assert!(got.iter().all(|(surface, ..)| surface != query), "{query}: read as one range {got:?}");
        assert!(got.iter().any(|(surface, ..)| surface == "now"), "{query}: now lost in {got:?}");
    }
    let (got, _) = rows(&analyzer("en"), "from tomorrow to 0.5 days after today price above $100");
    assert!(got.iter().any(|(surface, ..)| surface.contains("$100") || surface.contains("100")), "price lost: {got:?}");
    assert!(got.iter().any(|(surface, ..)| surface.contains("0.5 days after today")), "moved bound lost: {got:?}");
    assert!(got.iter().any(|(surface, ..)| surface.contains("tomorrow")), "plain bound lost: {got:?}");
}
