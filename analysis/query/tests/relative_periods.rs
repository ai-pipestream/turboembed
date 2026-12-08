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
