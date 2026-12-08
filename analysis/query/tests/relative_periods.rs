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

fn row(query: &str) -> (String, QueryComparisonOp, Option<i64>, Option<i64>, Relation) {
    let plan = analyzer().analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
    (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation)
}

#[test]
fn after_next_and_que_viene_queries_resolve_expected_periods() {
    use QueryComparisonOp::{Lt, Lte, Range};
    use Relation::{Before, None as RelNone, Until};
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
        ("<= the month after next", "<= the month after next", Lte, None, local("2026-10-01T00:00"), Until),
        (
            "as late as the month after next",
            "as late as the month after next",
            Lte,
            None,
            local("2026-10-01T00:00"),
            Until,
        ),
        ("before the month after next", "before the month after next", Lt, None, local("2026-09-01T00:00"), Before),
        ("<= el mes que viene", "<= el mes que viene", Lte, None, local("2026-09-01T00:00"), Until),
        ("hasta el mes que viene", "hasta el mes que viene", Lt, None, local("2026-08-01T00:00"), Before),
        ("antes del mes que viene", "antes del mes que viene", Lt, None, local("2026-08-01T00:00"), Before),
    ] {
        assert_eq!(row(query), (want_surface.to_owned(), want_op, want_start, want_end, want_rel), "{query}");
    }

    let plan = analyzer().analyze("the week after").unwrap();
    assert!(
        !plan.filters.iter().any(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))),
        "bare `the week after` should not produce a temporal filter: {:?}",
        plan.filters
    );
}
