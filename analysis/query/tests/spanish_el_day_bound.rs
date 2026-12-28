//! A Spanish bound on `el` and a bare number (`desde el 15`, `hasta el
//! 15`) names a day of the month, not an hour: Spanish names an hour with
//! `la` or `las`. A day with no month is no reading, as `antes del 15` and
//! `a partir del 15` are not, so the words stay in free text. `las` still
//! names the hour.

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

fn clock(hour: u8) -> i64 {
    DateTime::new(Date::new(1970, 1, 1).unwrap(), hour, 0, 0).unwrap().local_seconds()
}

#[test]
fn dia_with_a_weekday_names_that_day_not_today() {
    use QueryComparisonOp::{Gte, Range};
    let monday = Some(day("2026-07-20"));
    let tuesday = Some(day("2026-07-21"));
    for language in ["es", "en", "nl"] {
        let analyzer = analyzer(language);
        for (query, op, start, end) in [
            ("el día lunes", Range, monday, tuesday),
            ("del día lunes", Range, monday, tuesday),
            ("desde el día lunes", Gte, monday, None),
            ("comenzando el día lunes", Gte, monday, None),
            ("empezando el día lunes", Gte, monday, None),
            ("a partir del día lunes", Gte, monday, None),
            ("desde el di\u{301}a miércoles", Gte, Some(day("2026-07-15")), None),
            ("el día", Range, Some(day("2026-07-14")), Some(day("2026-07-15"))),
        ] {
            let want = vec![(query.to_owned(), op, start, end)];
            assert_eq!(rows(&analyzer, query), (want, String::new()), "{language}: {query}");
        }
        assert_eq!(rows(&analyzer, "el día\n\nlunes").0.len(), 2);
    }
}

#[test]
fn el_and_a_bare_number_is_no_clock() {
    let mut wrong = Vec::new();
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for query in [
            "desde el 15",
            "hasta el 15",
            "desde el 1",
            "Desde El 15",
            "desde el quince",
            "desde el 15 hasta el 20",
            "desde el 15 hasta 20",
            "el 15 hasta 20",
            "del 15 hasta 20",
            "entre el 15 y el 20",
            "de el 15 a el 20",
        ] {
            let (rows, _) = rows(&analyzer, query);
            if !rows.is_empty() {
                wrong.push(format!("{language} {query:?}: {rows:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn la_and_las_still_name_the_hour() {
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (query, op, start, end) in [
            ("desde las 15", QueryComparisonOp::Gte, Some(clock(15)), None),
            ("desde la 1", QueryComparisonOp::Gte, Some(clock(1)), None),
            ("hasta las 15", QueryComparisonOp::Lt, None, Some(clock(15))),
            ("15 hasta las 20", QueryComparisonOp::Range, Some(clock(15)), Some(clock(20))),
            ("desde las 15 hasta las 20", QueryComparisonOp::Range, Some(clock(15)), Some(clock(20))),
        ] {
            let (rows, free) = rows(&analyzer, query);
            assert_eq!((rows, free.as_str()), (vec![(query.to_owned(), op, start, end)], ""), "{language} {query}");
        }
    }
}

/// A day with its month still reads: `desde el 15 de julio`.
#[test]
fn a_day_with_its_month_is_a_bound() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        let (rows, free) = rows(&analyzer, "desde el 15 de julio");
        assert_eq!(
            (rows, free.as_str()),
            (vec![("desde el 15 de julio".to_owned(), QueryComparisonOp::Gte, Some(day("2026-07-15")), None)], ""),
            "{language}"
        );
    }
}

#[test]
fn noon_with_el_is_a_clock_range_endpoint() {
    for language in ["es", "en", "nl"] {
        let analyzer = analyzer(language);
        for (query, start, end) in
            [("desde el mediodía hasta las 15", 12, 15), ("desde las 9 hasta el mediodía", 9, 12)]
        {
            let (rows, free) = rows(&analyzer, query);
            assert_eq!(
                (rows, free.as_str()),
                (vec![(query.to_owned(), QueryComparisonOp::Range, Some(clock(start)), Some(clock(end)))], ""),
                "{language} {query}"
            );
        }
    }
}

#[test]
fn a_mixed_range_keeps_only_the_explicit_clock_bound() {
    for language in ["es", "en", "nl"] {
        let analyzer = analyzer(language);
        for query in ["el 15 hasta las 20", "desde el 15 hasta las 20", "los 15 hasta las 20", "del 15 hasta las 20"] {
            let (filters, free) = rows(&analyzer, query);
            let upper = ("hasta las 20".to_owned(), QueryComparisonOp::Lt, None, Some(clock(20)));
            assert_eq!(filters, [upper], "{language} {query}");
            assert!(free.split_whitespace().any(|word| word == "15"), "{language} {query}: {free}");
        }
    }
}
