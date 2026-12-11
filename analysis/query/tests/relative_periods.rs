//! Relative forward periods (`the month after next`, `el mes que viene`)
//! and relational bounds over them, while bare `the week after` does not
//! resolve to the current week.

use turbo_analysis_layers::Relation;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

fn row(
    analyzer: &OnePassQueryAnalyzer,
    query: &str,
) -> (String, QueryComparisonOp, Option<i64>, Option<i64>, Relation) {
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
    assert_eq!(&query[filter.span.range()], filter.surface, "{query}");
    (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation)
}

#[test]
fn after_next_and_que_viene_queries_resolve_expected_periods() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte, Range};
    use Relation::{After, Before, None as RelNone, Since, Until};
    let analyzer = analyzer();
    let mut misses = Vec::new();
    for (query, want_surface, want_op, want_start, want_end, want_rel) in [
        (
            "the month after next",
            "the month after next",
            Range,
            local("2026-09-01T00:00"),
            local("2026-10-01T00:00"),
            RelNone,
        ),
        (
            "the year after next",
            "the year after next",
            Range,
            local("2028-01-01T00:00"),
            local("2029-01-01T00:00"),
            RelNone,
        ),
        (
            "the week after next",
            "the week after next",
            Range,
            local("2026-07-27T00:00"),
            local("2026-08-03T00:00"),
            RelNone,
        ),
        ("el mes que viene", "el mes que viene", Range, local("2026-08-01T00:00"), local("2026-09-01T00:00"), RelNone),
        ("el año que viene", "el año que viene", Range, local("2027-01-01T00:00"), local("2028-01-01T00:00"), RelNone),
        (
            "la semana que viene",
            "la semana que viene",
            Range,
            local("2026-07-20T00:00"),
            local("2026-07-27T00:00"),
            RelNone,
        ),
        (
            "the day after next",
            "the day after next",
            Range,
            local("2026-07-16T00:00"),
            local("2026-07-17T00:00"),
            RelNone,
        ),
        ("day after next", "day after next", Range, local("2026-07-16T00:00"), local("2026-07-17T00:00"), RelNone),
        ("updates before day after next", "before day after next", Lt, None, local("2026-07-16T00:00"), Before),
        ("the day after", "the day after", Range, local("2026-07-15T00:00"), local("2026-07-16T00:00"), RelNone),
        ("< the month after next", "< the month after next", Lt, None, local("2026-09-01T00:00"), Before),
        ("<= the month after next", "<= the month after next", Lt, None, local("2026-10-01T00:00"), Until),
        ("> the month after next", "> the month after next", Gte, local("2026-10-01T00:00"), None, After),
        (">= the month after next", ">= the month after next", Gte, local("2026-09-01T00:00"), None, Since),
        ("updates (<= the month after next)", "<= the month after next", Lt, None, local("2026-10-01T00:00"), Until),
        ("<= the week after next", "<= the week after next", Lt, None, local("2026-08-03T00:00"), Until),
        (
            "as late as the month after next",
            "as late as the month after next",
            Lt,
            None,
            local("2026-10-01T00:00"),
            Until,
        ),
        ("before the month after next", "before the month after next", Lt, None, local("2026-09-01T00:00"), Before),
        ("< el mes que viene", "< el mes que viene", Lt, None, local("2026-08-01T00:00"), Before),
        ("<= el mes que viene", "<= el mes que viene", Lt, None, local("2026-09-01T00:00"), Until),
        ("> el mes que viene", "> el mes que viene", Gte, local("2026-09-01T00:00"), None, After),
        (">= el mes que viene", ">= el mes que viene", Gte, local("2026-08-01T00:00"), None, Since),
        ("actualizaciones (<= el mes que viene)", "<= el mes que viene", Lt, None, local("2026-09-01T00:00"), Until),
        ("< 3pm", "< 3pm", Lt, None, Some(15 * 3600), Before),
        ("> 3pm", "> 3pm", Gt, Some(15 * 3600), None, After),
        (">= 3pm", ">= 3pm", Gte, Some(15 * 3600), None, Since),
        ("<= 3pm", "<= 3pm", Lte, None, Some(15 * 3600), Until),
        ("hasta el mes que viene", "hasta el mes que viene", Lt, None, local("2026-08-01T00:00"), Before),
        ("antes del mes que viene", "antes del mes que viene", Lt, None, local("2026-08-01T00:00"), Before),
    ] {
        let got = row(&analyzer, query);
        let want = (want_surface.to_owned(), want_op, want_start, want_end, want_rel);
        if got != want {
            misses.push(format!("{query}: got {got:?}, want {want:?}"));
        }
    }

    assert!(misses.is_empty(), "{}", misses.join("\n"));

    let plan = analyzer.analyze("the week after").unwrap();
    assert!(
        !plan.filters.iter().any(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))),
        "bare `the week after` should not produce a temporal filter: {:?}",
        plan.filters
    );
}

type Want = (&'static str, &'static str, QueryComparisonOp, Option<i64>, Option<i64>, Relation);

fn check(analyzer: &OnePassQueryAnalyzer, rows: &[Want]) {
    let misses: Vec<String> = rows
        .iter()
        .filter_map(|&(query, surface, op, start, end, rel)| {
            let (got, want) = (row(analyzer, query), (surface.to_owned(), op, start, end, rel));
            (got != want).then(|| format!("{query}: got {got:?}, want {want:?}"))
        })
        .collect();
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// `<=` or `as late as` a whole day takes the whole day in: the bound is
/// the next midnight, left out. A clock keeps its own instant.
#[test]
fn a_whole_day_upper_bound_ends_at_the_next_midnight() {
    use QueryComparisonOp::{Lt, Lte};
    use Relation::Until;
    let en = analyzer();
    check(
        &en,
        &[
            ("<= today", "<= today", Lt, None, local("2026-07-15T00:00"), Until),
            ("<= tomorrow", "<= tomorrow", Lt, None, local("2026-07-16T00:00"), Until),
            ("as late as tomorrow", "as late as tomorrow", Lt, None, local("2026-07-16T00:00"), Until),
            ("<= monday", "<= monday", Lt, None, local("2026-07-21T00:00"), Until),
            ("as late as july 20", "as late as july 20", Lt, None, local("2026-07-21T00:00"), Until),
            ("<= the day after next", "<= the day after next", Lt, None, local("2026-07-17T00:00"), Until),
            ("<= dec 31", "<= dec 31", Lt, None, local("2027-01-01T00:00"), Until),
            ("<= tomorrow 3pm", "<= tomorrow 3pm", Lte, None, local("2026-07-15T15:00"), Until),
        ],
    );
    let es = OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language("es")
        .build()
        .unwrap();
    check(&es, &[("<= mañana", "<= mañana", Lt, None, local("2026-07-16T00:00"), Until)]);
}

/// `fin de semana` is the weekend: with `que viene` in the window it is
/// next week's Saturday and Sunday, never the five weekdays around them.
#[test]
fn fin_de_semana_que_viene_is_next_weekend() {
    use QueryComparisonOp::{Lt, Range};
    use Relation::{None as RelNone, Until};
    let es = OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language("es")
        .build()
        .unwrap();
    let (sat, mon) = (local("2026-07-25T00:00"), local("2026-07-27T00:00"));
    let (this_sat, this_mon) = (local("2026-07-18T00:00"), local("2026-07-20T00:00"));
    check(
        &es,
        &[
            ("fin de semana que viene", "fin de semana que viene", Range, sat, mon, RelNone),
            ("el fin de semana que viene", "el fin de semana que viene", Range, sat, mon, RelNone),
            ("<= el fin de semana que viene", "<= el fin de semana que viene", Lt, None, mon, Until),
            ("el próximo fin de semana", "el próximo fin de semana", Range, sat, mon, RelNone),
            ("fin de semana", "fin de semana", Range, this_sat, this_mon, RelNone),
            ("el fin de semana", "el fin de semana", Range, this_sat, this_mon, RelNone),
            ("<= el fin de semana", "<= el fin de semana", Lt, None, this_mon, Until),
            ("este fin de semana", "este fin de semana", Range, this_sat, this_mon, RelNone),
            ("la semana que viene", "la semana que viene", Range, this_mon, mon, RelNone),
        ],
    );
    // A plural weekend cannot supply the singular unit in `que viene`.
    for query in ["fines de semana que viene", "fines de semana"] {
        let plan = es.analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
    }
}

#[test]
fn adjacent_days_produce_a_single_query_filter() {
    use QueryComparisonOp::{Lt, Range};
    let analyzer = analyzer();
    for (text, op, start, end) in [
        ("the day after next monday", Range, local("2026-07-21T00:00"), local("2026-07-22T00:00")),
        ("the day after christmas", Range, local("2026-12-26T00:00"), local("2026-12-27T00:00")),
        ("the day after next monday at 3pm", Range, local("2026-07-21T15:00"), local("2026-07-21T16:00")),
        ("the day before next monday", Range, local("2026-07-19T00:00"), local("2026-07-20T00:00")),
        ("on the day after next week", Range, local("2026-07-27T00:00"), local("2026-07-28T00:00")),
        ("by the day after next month", Lt, None, local("2026-09-01T00:00")),
        ("the day before March 1 2028", Range, local("2028-02-29T00:00"), local("2028-03-01T00:00")),
    ] {
        let (surface, comparison, lower, upper, _) = row(&analyzer, &format!("📅 {text}"));
        assert_eq!((surface.as_str(), comparison, lower, upper), (text, op, start, end), "{text}");
    }
    for gap in ["\n", "\u{2029}", " https://example.org/ "] {
        let text = format!("the day after{gap}next Monday");
        let plan = analyzer.analyze(&text).unwrap();
        let rows: Vec<_> = plan.filters.iter().map(|f| (f.surface.as_str(), f.comparison)).collect();
        assert_eq!(rows, [("the day after", Range), ("next Monday", Range)], "{text}");
    }
}
