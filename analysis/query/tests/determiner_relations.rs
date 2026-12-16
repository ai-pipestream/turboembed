//! Relation words and signs before a determiner-prefixed period (`before
//! the 1990s`, `<= the next 3 days`, `antes de los próximos 3 días`) keep
//! their one-sided bound, as they do before the bare period.

use turbo_analysis_layers::{DAY_SECONDS, Relation, TimeKind};
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

const DAY_MS: i64 = DAY_SECONDS * 1_000;
const HOUR_MS: i64 = 3_600 * 1_000;

/// The surface, comparison, bounds and relation of a temporal filter.
type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>, Relation);

fn local(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

fn on_2026_07_14() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

/// The query's one temporal filter.
fn row(analyzer: &OnePassQueryAnalyzer, query: &str) -> Row {
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
    assert_eq!(&query[filter.span.range()], filter.surface, "{query:?}");
    (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation)
}

type Case = (&'static str, QueryComparisonOp, Option<i64>, Option<i64>, Relation);

/// Each query must be one filter over the whole query; every miss is
/// listed.
fn check(cases: &[Case]) {
    let analyzer = on_2026_07_14();
    let misses: Vec<String> = cases
        .iter()
        .filter_map(|&(query, comparison, start, end, relation)| {
            let got = row(&analyzer, query);
            let want = (query.to_owned(), comparison, start, end, relation);
            (got != want).then(|| format!("{query}: got {got:?}, want {want:?}"))
        })
        .collect();
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

const THREE_PM: Option<i64> = Some(54_000);

#[test]
fn relations_before_determiner_prefixed_periods_keep_their_bound() {
    use QueryComparisonOp::{Gte, Lt};
    use Relation::{After, Before, Since, Until};
    check(&[
        ("<= the 1990s", Lt, None, local("2000-01-01T00:00"), Until),
        (">= the 1990s", Gte, local("1990-01-01T00:00"), None, Since),
        ("before the 1990s", Lt, None, local("1990-01-01T00:00"), Before),
        ("after the 1990s", Gte, local("2000-01-01T00:00"), None, After),
        // `until` takes in the period it names, as `to` does (#4211).
        ("until the 1990s", Lt, None, local("2000-01-01T00:00"), Until),
        ("until 1990s", Lt, None, local("2000-01-01T00:00"), Until),
        ("<= the next 3 days", Lt, None, local("2026-07-18T00:00"), Until),
        ("<= next 3 days", Lt, None, local("2026-07-18T00:00"), Until),
        ("before the next 3 days", Lt, None, local("2026-07-15T00:00"), Before),
        ("after the next 3 days", Gte, local("2026-07-18T00:00"), None, After),
        ("<= the next year", Lt, None, local("2028-01-01T00:00"), Until),
        (">= the next year", Gte, local("2027-01-01T00:00"), None, Since),
        ("before the next year", Lt, None, local("2027-01-01T00:00"), Before),
        ("<= the following week", Lt, None, local("2026-07-27T00:00"), Until),
        ("before the following week", Lt, None, local("2026-07-20T00:00"), Before),
        ("<= the past week", Lt, None, local("2026-07-13T00:00"), Until),
        ("before the past week", Lt, None, local("2026-07-06T00:00"), Before),
        ("as late as the first half of 2026", Lt, None, local("2026-07-01T00:00"), Until),
        ("before the first half of 2026", Lt, None, local("2026-01-01T00:00"), Before),
        ("after the first half of 2026", Gte, local("2026-07-01T00:00"), None, After),
        ("no later than the end of 2026", Lt, None, local("2027-01-01T00:00"), Before),
        ("antes de los próximos 3 días", Lt, None, local("2026-07-15T00:00"), Before),
        ("después de los próximos 3 días", Gte, local("2026-07-18T00:00"), None, After),
        ("hasta los próximos 3 días", Lt, None, local("2026-07-18T00:00"), Until),
        ("<= los próximos 3 días", Lt, None, local("2026-07-18T00:00"), Until),
    ]);
}

#[test]
fn symbolic_comparisons_keep_their_operator_and_boundary() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    use Relation::{After, Before, Since, Until};
    let year_start = local("2026-01-01T00:00");
    let year_end = local("2027-01-01T00:00");
    check(&[
        ("< 2026", Lt, None, year_start, Before),
        ("<= 2026", Lt, None, year_end, Until),
        ("> 2026", Gte, year_end, None, After),
        (">= 2026", Gte, year_start, None, Since),
        ("< 3pm", Lt, None, THREE_PM, Before),
        ("<= 3pm", Lte, None, THREE_PM, Until),
        ("> 3pm", Gt, THREE_PM, None, After),
        (">= 3pm", Gte, THREE_PM, None, Since),
        ("<= the 3pm", Lte, None, THREE_PM, Until),
        ("> the 3pm", Gt, THREE_PM, None, After),
        ("<= tomorrow", Lt, None, local("2026-07-16T00:00"), Until),
        ("as late as tomorrow", Lt, None, local("2026-07-16T00:00"), Until),
        ("< the end of 2026", Lt, None, year_end, Before),
        ("> the end of 2026", Gte, year_end, None, After),
        ("< the 1990s", Lt, None, local("1990-01-01T00:00"), Before),
        ("> the 1990s", Gte, local("2000-01-01T00:00"), None, After),
    ]);
}

/// A duration has no period end to leave out, so `<=` keeps the duration
/// itself in, as `<= 3pm` keeps 3pm in, and each sign keeps its own
/// comparison and duration threshold (#3510).
#[test]
fn signs_before_a_duration_keep_their_comparison() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    let analyzer = on_2026_07_14();
    for (query, want_op, want_ms) in [
        ("<= 2 hours", Lte, 2 * HOUR_MS),
        ("<=2 hours", Lte, 2 * HOUR_MS),
        ("<= 3 days", Lte, 3 * DAY_MS),
        ("< 2 hours", Lt, 2 * HOUR_MS),
        (">= 3 days", Gte, 3 * DAY_MS),
        ("> 2 hours", Gt, 2 * HOUR_MS),
        ("> the 3 hours", Gt, 3 * HOUR_MS),
        (">= the 3 days", Gte, 3 * DAY_MS),
        ("< the 3 hours", Lt, 3 * HOUR_MS),
        ("<= the 3 days", Lte, 3 * DAY_MS),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
        assert_eq!(&query[filter.span.range()], filter.surface, "{query:?}");
        if let Some((_, amount)) = query.split_once("the ") {
            assert_eq!(&query[filter.value_span.range()], amount, "{query}");
            let relation = match want_op {
                Gt => Relation::More,
                Gte => Relation::Since,
                Lt => Relation::Less,
                Lte => Relation::Until,
                _ => unreachable!(),
            };
            assert_eq!(t.modifier.relation, relation, "{query}");
            assert_eq!((t.start_inclusive, t.end_inclusive), (want_op != Gt, want_op == Lte), "{query}");
        }
        assert_eq!(
            (
                filter.surface.as_str(),
                filter.comparison,
                t.kind,
                t.duration_ms,
                t.start_epoch_seconds,
                t.end_epoch_seconds
            ),
            (query, want_op, TimeKind::Duration, Some(want_ms), None, None),
            "{query}"
        );
    }
}

/// A sign the grammar reads as no comparison stays no comparison before a
/// determiner too: the `>` closing a markup tag, or a sign glued after
/// another operator (`->`, `<>`).
#[test]
fn a_tag_or_operator_sign_before_a_determiner_is_no_bound() {
    use QueryComparisonOp::{Lt, Range};
    use Relation::{Before, None as Plain};
    let (s1990, s2000) = (local("1990-01-01T00:00"), local("2000-01-01T00:00"));
    let analyzer = on_2026_07_14();
    for (query, want) in [
        ("<td>the 1990s</td>", ("1990s", Range, s1990, s2000, Plain)),
        ("a -> the 1990s", ("1990s", Range, s1990, s2000, Plain)),
        ("a <> the 1990s", ("1990s", Range, s1990, s2000, Plain)),
        ("<td> < the 1990s", ("< the 1990s", Lt, None, s1990, Before)),
    ] {
        let (surface, comparison, start, end, relation) = want;
        assert_eq!(row(&analyzer, query), (surface.to_owned(), comparison, start, end, relation), "{query}");
    }
}
