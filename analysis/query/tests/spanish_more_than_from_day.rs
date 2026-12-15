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

/// The days between the point and the day the move lands on, neither of
/// them in it, as `menos de 3 días después de hoy` reads.
#[test]
fn less_than_a_move_from_a_day_is_the_days_between() {
    use QueryComparisonOp::Range;
    check(&[
        ("menos de 3 días a partir de hoy", Range, Some("2026-07-15T00:00"), Some("2026-07-17T00:00")),
        ("MENOS DE 3 DÍAS A PARTIR DE HOY", Range, Some("2026-07-15T00:00"), Some("2026-07-17T00:00")),
        ("menos de 2 semanas a partir de mañana", Range, Some("2026-07-16T00:00"), Some("2026-07-29T00:00")),
        ("menos de 3 días desde hoy", Range, Some("2026-07-15T00:00"), Some("2026-07-17T00:00")),
    ]);
}

/// `desde` also opens a range, so a head before `desde <día> hasta
/// <día>` stays a duration beside the whole range, as it is without the
/// head, and never takes the start of the range for a move.
#[test]
fn a_range_after_desde_stays_a_range() {
    use QueryComparisonOp::{Gt, Lt, Range};
    let monday_to_friday = (Range, Some(local("2026-07-13T00:00")), Some(local("2026-07-18T00:00")));
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, head, op, range) in [
            ("menos de 3 días desde el lunes hasta el viernes", "3 días", Lt, "desde el lunes hasta el viernes"),
            ("más de 3 días desde el lunes hasta el viernes", "3 días", Gt, "desde el lunes hasta el viernes"),
            ("menos de 2 semanas desde el lunes hasta el viernes", "2 semanas", Lt, "desde el lunes hasta el viernes"),
            ("menos de 3 días desde el lunes ~ el viernes", "3 días", Lt, "desde el lunes ~ el viernes"),
            ("más de 3 días desde el lunes ~ el viernes", "3 días", Gt, "desde el lunes ~ el viernes"),
            ("menos de 3 días desde el lunes - el viernes", "3 días", Lt, "desde el lunes - el viernes"),
            ("menos de 3 días desde el lunes a el viernes", "3 días", Lt, "desde el lunes a el viernes"),
            ("menos de 3 días desde el lunes al viernes", "3 días", Lt, "desde el lunes al viernes"),
            (
                "no menos de 3 días desde el lunes hasta el viernes",
                "3 días",
                QueryComparisonOp::Gte,
                "desde el lunes hasta el viernes",
            ),
        ] {
            let got: Vec<_> = rows(&analyzer, query).0.into_iter().map(|r| (r.1, r.2, r.3, r.4)).collect();
            let (op_r, start, end) = monday_to_friday;
            let want = vec![(head.to_owned(), op, None, None), (range.to_owned(), op_r, start, end)];
            assert_eq!(got, want, "{language} {query:?}");
        }
    }
}

/// An elapsed clock window starts at midnight, including when the
/// length reaches the next day or the anchor names a weekday.
#[test]
fn clock_lengths_start_at_midnight() {
    use QueryComparisonOp::Range;
    check(&[
        ("menos de 3 horas a partir de hoy", Range, Some("2026-07-14T00:00"), Some("2026-07-14T03:00")),
        ("menos de 3 horas desde hoy", Range, Some("2026-07-14T00:00"), Some("2026-07-14T03:00")),
        ("menos de 30 minutos desde hoy", Range, Some("2026-07-14T00:00"), Some("2026-07-14T00:30")),
        ("menos de 90 segundos desde hoy", Range, Some("2026-07-14T00:00"), Some("2026-07-14T00:01:30")),
        ("menos de 24 horas desde hoy", Range, Some("2026-07-14T00:00"), Some("2026-07-15T00:00")),
        ("menos de 60 horas desde el lunes", Range, Some("2026-07-20T00:00"), Some("2026-07-22T12:00")),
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
            ("no menos de 3 días a partir de hoy", "no menos de 3 días después de hoy"),
            ("no menos de 3 días desde hoy", "no menos de 3 días después de hoy"),
            ("más de 2 semanas a partir de mañana", "más de 2 semanas después de mañana"),
            ("más de 3 días a partir de hoy.", "más de 3 días después de hoy."),
            ("menos de 3 horas a partir de hoy", "menos de 3 horas después de hoy"),
            ("menos de 3 horas desde hoy", "menos de 3 horas después de hoy"),
            ("menos de 30 minutos desde hoy", "menos de 30 minutos después de hoy"),
            ("menos de 90 segundos desde hoy", "menos de 90 segundos después de hoy"),
            ("menos de 24 horas desde hoy", "menos de 24 horas después de hoy"),
            ("menos de 60 horas desde el lunes", "menos de 60 horas después del lunes"),
        ] {
            let bounds = |query| {
                let (rows, free) = rows(&analyzer, query);
                (rows.into_iter().map(|r| (r.2, r.3, r.4)).collect::<Vec<_>>(), free)
            };
            assert_eq!(bounds(from), bounds(after), "{language} {from:?}");
        }
    }
}

/// A negated head keeps the whole mention and turns the bound around:
/// `no más de` ends before the day after the move, and `no menos de`
/// starts on the day the move lands on.
#[test]
fn a_negated_head_bounds_the_moved_point_the_other_way() {
    use QueryComparisonOp::{Gte, Lt};
    let (before_18, from_17) =
        ((Lt, None, Some(local("2026-07-18T00:00"))), (Gte, Some(local("2026-07-17T00:00")), None));
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, value, (op, start, end)) in [
            ("no más de 3 días a partir de hoy", "más de 3 días a partir de hoy", before_18),
            ("no más de 3 días desde hoy", "más de 3 días desde hoy", before_18),
            ("no menos de 3 días a partir de hoy", "no menos de 3 días a partir de hoy", from_17),
            ("no menos de 3 días desde hoy", "no menos de 3 días desde hoy", from_17),
        ] {
            let want = (vec![(query.to_owned(), value.to_owned(), op, start, end)], String::new());
            assert_eq!(rows(&analyzer, query), want, "{language} {query:?}");
        }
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

#[test]
fn a_connector_in_another_paragraph_cannot_start_a_range() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for first in ["menos de 3 días desde hoy", "más de 3 días desde hoy", "no menos de 3 días desde hoy"] {
            let (expected, _) = rows(&analyzer, first);
            assert_eq!(expected.len(), 1);
            for gap in ["\n\n", "\r\n\r\n", "\u{2029}"] {
                let query = format!("{first}{gap}Hasta el viernes");
                let (got, _) = rows(&analyzer, &query);
                assert_eq!(got.first(), expected.first(), "{language} {query:?}");
            }
        }
    }
}

/// Non-range prepositions and separators after `desde <day>` do not split
/// the move: `a la venta`, `al cliente`, `a los usuarios`, `a todos`,
/// `hasta aquí`, and `- urgente` all match `a partir de` and `después de`.
#[test]
fn non_range_prepositions_after_desde_keep_one_moved_filter() {
    use QueryComparisonOp::{Gte, Range};
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, value, op, start, end) in [
            ("más de 3 días desde hoy a la venta", "más de 3 días desde hoy", Gte, Some("2026-07-18T00:00"), None),
            ("más de 3 días desde hoy al cliente", "más de 3 días desde hoy", Gte, Some("2026-07-18T00:00"), None),
            (
                "menos de 3 días desde hoy a los usuarios",
                "menos de 3 días desde hoy",
                Range,
                Some("2026-07-15T00:00"),
                Some("2026-07-17T00:00"),
            ),
            (
                "no menos de 3 días desde hoy a todos",
                "no menos de 3 días desde hoy",
                Gte,
                Some("2026-07-17T00:00"),
                None,
            ),
            ("más de 3 días desde hoy hasta aquí", "más de 3 días desde hoy", Gte, Some("2026-07-18T00:00"), None),
            ("más de 3 días desde ayer - urgente", "más de 3 días desde ayer", Gte, Some("2026-07-17T00:00"), None),
        ] {
            let (got, _) = rows(&analyzer, query);
            let want = vec![(value.to_owned(), value.to_owned(), op, start.map(local), end.map(local))];
            assert_eq!(got, want, "{language} {query:?}");
        }
        for (since, after) in [
            ("más de 3 días desde hoy a la venta", "más de 3 días a partir de hoy a la venta"),
            ("más de 3 días desde hoy a la venta", "más de 3 días después de hoy a la venta"),
            ("más de 3 días desde hoy al cliente", "más de 3 días a partir de hoy al cliente"),
            ("menos de 3 días desde hoy a los usuarios", "menos de 3 días a partir de hoy a los usuarios"),
            ("no menos de 3 días desde hoy a todos", "no menos de 3 días a partir de hoy a todos"),
        ] {
            let bounds = |q| {
                let (r, free) = rows(&analyzer, q);
                (r.into_iter().map(|x| (x.2, x.3, x.4)).collect::<Vec<_>>(), free)
            };
            assert_eq!(bounds(since), bounds(after), "{language} {since:?}");
        }
    }
}
