//! `más de` and `menos de` before a day moved forward with `a partir de`
//! or `desde` read as they do with `después de`: `más de 3 días a partir
//! de hoy` is after the day it lands on, as `more than 3 days from today`
//! is, and `menos de 3 días a partir de hoy` is the days between. The head
//! stays inside the filter in both default profiles.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each temporal filter of `query` as its surface, value span,
/// comparison and bounds, with the free text left over.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
            (
                filter.surface.clone(),
                query[filter.value_span.range()].to_owned(),
                filter.comparison,
                t.start_epoch_seconds,
                t.end_epoch_seconds,
            )
        })
        .collect();
    (rows, plan.free_text)
}

/// Each query is one filter over the whole query, with the comparison
/// and bounds given and no free text, in both profiles.
fn check(want: &[(&str, QueryComparisonOp, Option<&str>, Option<&str>)]) {
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for &(query, op, start, end) in want {
            let row = (query.to_owned(), query.to_owned(), op, start.map(local), end.map(local));
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], String::new()) {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want [{row:?}]"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn more_than_a_move_from_a_day_is_after_the_day_it_lands_on() {
    use QueryComparisonOp::Gte;
    // The reference is Tuesday 2026-07-14: three days on is 2026-07-17,
    // so more than three days on starts 2026-07-18.
    check(&[
        ("más de 3 días a partir de hoy", Gte, Some("2026-07-18T00:00"), None),
        ("mas de 3 dias a partir de hoy", Gte, Some("2026-07-18T00:00"), None),
        ("MÁS DE 3 DÍAS A PARTIR DE HOY", Gte, Some("2026-07-18T00:00"), None),
        ("más de tres días a partir de hoy", Gte, Some("2026-07-18T00:00"), None),
        ("más de 3 días a partir de mañana", Gte, Some("2026-07-19T00:00"), None),
        ("más de 2 semanas a partir de hoy", Gte, Some("2026-07-29T00:00"), None),
        ("más de 3 días a partir del lunes", Gte, Some("2026-07-24T00:00"), None),
        ("más de 3 días a partir de navidad", Gte, Some("2026-12-29T00:00"), None),
    ]);
}

/// With a head, `desde` can only measure the days since the point, so it
/// moves the point forward as `a partir de` does.
#[test]
fn more_than_a_move_since_a_day_is_after_the_day_it_lands_on() {
    use QueryComparisonOp::Gte;
    check(&[
        ("más de 3 días desde hoy", Gte, Some("2026-07-18T00:00"), None),
        ("mas de 3 dias desde hoy", Gte, Some("2026-07-18T00:00"), None),
        ("más de 3 días desde mañana", Gte, Some("2026-07-19T00:00"), None),
        ("más de 3 días desde el lunes", Gte, Some("2026-07-24T00:00"), None),
    ]);
}

#[test]
fn less_than_a_move_from_a_day_is_the_days_between() {
    use QueryComparisonOp::Range;
    check(&[
        ("menos de 3 días a partir de hoy", Range, Some("2026-07-14T00:00"), Some("2026-07-17T00:00")),
        ("MENOS DE 3 DÍAS A PARTIR DE HOY", Range, Some("2026-07-14T00:00"), Some("2026-07-17T00:00")),
        ("menos de 2 semanas a partir de mañana", Range, Some("2026-07-15T00:00"), Some("2026-07-29T00:00")),
        ("menos de 3 días desde hoy", Range, Some("2026-07-14T00:00"), Some("2026-07-17T00:00")),
    ]);
}

/// Words before the head stay free text, and the head stays in the filter.
#[test]
fn words_before_the_head_stay_free_text() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        let query = "documentos más de 3 días a partir de hoy";
        let value = "más de 3 días a partir de hoy";
        let want = (
            vec![(value.to_owned(), value.to_owned(), QueryComparisonOp::Gte, Some(local("2026-07-18T00:00")), None)],
            "documentos".to_owned(),
        );
        assert_eq!(rows(&analyzer, query), want, "{language} {query:?}");
    }
}

/// `a partir de`, `desde` and `después de` read the same bound.
#[test]
fn from_and_since_read_as_after_does() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (from, after) in [
            ("más de 3 días a partir de hoy", "más de 3 días después de hoy"),
            ("más de 3 días desde hoy", "más de 3 días después de hoy"),
            ("menos de 3 días a partir de hoy", "menos de 3 días después de hoy"),
            ("menos de 3 días desde hoy", "menos de 3 días después de hoy"),
            ("más de 2 semanas a partir de mañana", "más de 2 semanas después de mañana"),
            ("más de 3 días a partir de hoy.", "más de 3 días después de hoy."),
        ] {
            let bounds = |query| {
                let (rows, free) = rows(&analyzer, query);
                (rows.into_iter().map(|r| (r.2, r.3, r.4)).collect::<Vec<_>>(), free)
            };
            assert_eq!(bounds(from), bounds(after), "{language} {from:?}");
        }
    }
}

/// A negated head keeps the whole mention and turns the bound around.
#[test]
fn a_negated_head_bounds_the_moved_point_the_other_way() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        let query = "no más de 3 días a partir de hoy";
        let want = (
            vec![(
                query.to_owned(),
                "más de 3 días a partir de hoy".to_owned(),
                QueryComparisonOp::Lt,
                None,
                Some(local("2026-07-18T00:00")),
            )],
            String::new(),
        );
        assert_eq!(rows(&analyzer, query), want, "{language} {query:?}");
    }
}

/// Without a head the readings are unchanged: `a partir de` lands on a
/// day, and a bare duration before `desde` is not a move.
#[test]
fn readings_without_a_head_are_unchanged() {
    use QueryComparisonOp::{Eq, Gt, Gte, Range};
    let day = |s: &str, e: &str| (Range, Some(local(s)), Some(local(e)));
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, want) in [
            ("3 días a partir de hoy", vec![day("2026-07-17T00:00", "2026-07-18T00:00")]),
            ("3 días desde hoy", vec![(Eq, None, None), (Gte, Some(local("2026-07-14T00:00")), None)]),
            ("más de 3 días", vec![(Gt, None, None)]),
            ("más de 3 días a partir de ahora", vec![(Gte, Some(local("2026-07-18T00:00")), None)]),
        ] {
            let got: Vec<_> = rows(&analyzer, query).0.into_iter().map(|r| (r.2, r.3, r.4)).collect();
            assert_eq!(got, want, "{language} {query:?}");
        }
    }
}

/// No two filters of these share a word, whatever the separator or the
/// unit.
#[test]
fn no_two_filters_share_a_word() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for query in [
            "más de 3 días a partir de hoy",
            "más de 3 días, a partir de hoy",
            "más de 3 días\na partir de hoy",
            "más de 3 días desde hoy",
            "más de 3 días, desde hoy",
            "más de 3 horas a partir de hoy",
            "menos de 3 días a partir de hoy",
            "más de 3 días a partir del lunes",
        ] {
            let plan = analyzer.analyze(query).unwrap();
            for (i, a) in plan.filters.iter().enumerate() {
                for b in &plan.filters[i + 1..] {
                    let (a, b) = (a.span.range(), b.span.range());
                    assert!(a.end <= b.start || b.end <= a.start, "{language} {query:?}: {:?}", plan.filters);
                }
            }
        }
    }
}
