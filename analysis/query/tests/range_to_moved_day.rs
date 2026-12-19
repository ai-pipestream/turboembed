//! A day range whose end is a day moved by a duration (`9 días a partir
//! de hoy`, `9 days from today`) is one range from the start to the end of
//! the moved day, with no bare duration and no stray bound, in both
//! default profiles.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn day(s: &str) -> i64 {
    DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds()
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each temporal filter as (surface, comparison, start, end), after
/// checking that no two filter spans overlap, with the free text.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    for (i, a) in plan.filters.iter().enumerate() {
        for b in &plan.filters[i + 1..] {
            assert!(a.span.end <= b.span.start || b.span.end <= a.span.start, "{query}: {a:?} overlaps {b:?}");
        }
    }
    let rows = plan
        .filters
        .iter()
        .map(|f| {
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
            (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

/// Each query is one range filter over the whole query with no free text.
fn check(want: &[(&str, &str, &str)]) {
    let mut wrong = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for &(query, start, end) in want {
            let row = (query.to_owned(), QueryComparisonOp::Range, Some(day(start)), Some(day(end)));
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], String::new()) {
                wrong.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: [{row:?}]"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// The reference is Tuesday 2026-07-14: nine days on is 2026-07-23, so
/// the range ends at the midnight after it.
#[test]
fn a_range_to_a_moved_day_ends_with_that_day() {
    check(&[
        ("de hoy a 9 días a partir de hoy", "2026-07-14", "2026-07-24"),
        ("de hoy a 9 días después de hoy", "2026-07-14", "2026-07-24"),
        ("desde hoy hasta 9 días a partir de hoy", "2026-07-14", "2026-07-24"),
        ("desde hoy hasta 9 días después de hoy", "2026-07-14", "2026-07-24"),
        ("DE HOY A 9 DÍAS A PARTIR DE HOY", "2026-07-14", "2026-07-24"),
        ("desde mañana hasta 2 semanas a partir de hoy", "2026-07-15", "2026-07-29"),
        ("from today to 9 days from today", "2026-07-14", "2026-07-24"),
        ("from today to 9 days after today", "2026-07-14", "2026-07-24"),
        ("from today until 9 days after today", "2026-07-14", "2026-07-24"),
        ("From Today To 9 Days From Today", "2026-07-14", "2026-07-24"),
        ("from tomorrow to 2 weeks from today", "2026-07-15", "2026-07-29"),
    ]);
}

/// A day range before a cue still splits from it: the cut is for a cue
/// after a day, not for a cue that moves a duration.
#[test]
fn a_day_range_before_a_cue_still_splits() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        let (got, _) = rows(&analyzer, "del lunes al viernes después de las 3");
        let surfaces: Vec<&str> = got.iter().map(|r| r.0.as_str()).collect();
        assert_eq!(surfaces, ["del lunes al viernes", "después de las 3"], "{language}");
        assert_eq!((got[0].2, got[0].3), (Some(day("2026-07-13")), Some(day("2026-07-18"))), "{language}");
    }
}

/// A decimal amount before a duration unit is a count, never a month and
/// day, also as the lower end of a counted range: `1.5 to 3 days from
/// today` does not start on January 5. It is either left as free text or
/// read as the count it is, 36 hours after today's 00:00. A dotted date
/// with no unit after it still is one.
#[test]
fn a_decimal_count_before_a_unit_is_no_date() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for query in [
            "1.5 to 3 days from today",
            "from 1.5 to 3 days from today",
            "1.5 - 3 days from today",
            "between 1.5 and 3 days from today",
            "1.5 to three days from today",
        ] {
            let (got, free) = rows(&analyzer, query);
            let dated = got.iter().any(|r| r.2.is_some_and(|s| s < day("2026-07-14")));
            let counted = got.iter().any(|r| r.0.contains("1.5") && r.2 == Some(day("2026-07-15") + 12 * 3600));
            assert!(!dated && (free.contains("1.5") || counted), "{language} {query:?}: {got:?}, free {free:?}");
        }
        let (got, free) = rows(&analyzer, "1.5 days from today");
        let noon = day("2026-07-15") + 12 * 3600;
        assert_eq!(got.len(), 1, "{language}: {got:?}");
        assert_eq!((got[0].2, got[0].3, free.as_str()), (Some(noon), Some(noon + 3600), ""), "{language}: {got:?}");
        let (got, _) = rows(&analyzer, "from 1.5 to 1.10");
        assert_eq!(got.len(), 1, "{language}: {got:?}");
        assert_eq!(got[0].2, Some(day("2026-01-05")), "{language}: {got:?}");
    }
}
