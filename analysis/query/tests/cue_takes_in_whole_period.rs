//! `until`, `till`, `by` and `hasta` before a target the grammar left
//! without its cue: after a determiner (`until the next friday`), a
//! range operand (`until next 3 days`) or an extractor period (`hasta
//! Q3 2024`). The cue takes in a whole day, period or range target, as
//! `<=` and `to` do; `by` takes in one day only. Clocks, timestamps
//! and portions stay strictly before their point.

use turbo_analysis_layers::Relation;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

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

#[test]
fn until_till_and_hasta_take_in_a_left_period() {
    use QueryComparisonOp::Lt;
    use Relation::Until;
    check(&[
        ("until the next friday", Lt, None, local("2026-07-25T00:00"), Until),
        ("till the next friday", Lt, None, local("2026-07-25T00:00"), Until),
        ("until the next week", Lt, None, local("2026-07-27T00:00"), Until),
        ("till the next week", Lt, None, local("2026-07-27T00:00"), Until),
        ("until next 3 days", Lt, None, local("2026-07-18T00:00"), Until),
        ("till next 3 days", Lt, None, local("2026-07-18T00:00"), Until),
        ("hasta dentro de 3 días", Lt, None, local("2026-07-17T00:00"), Until),
        ("hasta Q3 2024", Lt, None, local("2024-10-01T00:00"), Until),
        ("hasta el Q3 2024", Lt, None, local("2024-10-01T00:00"), Until),
    ]);
}

#[test]
fn by_takes_in_one_day_only() {
    use QueryComparisonOp::Lt;
    use Relation::{Before, Until};
    check(&[
        ("by the next friday", Lt, None, local("2026-07-25T00:00"), Until),
        ("by the next week", Lt, None, local("2026-07-20T00:00"), Before),
        ("by the next 3 days", Lt, None, local("2026-07-15T00:00"), Before),
    ]);
}

#[test]
fn clocks_and_day_parts_before_a_determiner_stay_before() {
    use QueryComparisonOp::Lt;
    use Relation::Before;
    check(&[
        ("until the 3pm", Lt, None, Some(54_000), Before),
        ("by the 3pm", Lt, None, Some(54_000), Before),
        ("until the morning", Lt, None, Some(28_800), Before),
    ]);
}

#[test]
fn cues_the_grammar_took_keep_their_bound() {
    use QueryComparisonOp::Lt;
    use Relation::Before;
    check(&[
        ("till tomorrow 3pm", Lt, None, local("2026-07-15T15:00"), Before),
        ("until the start of next week", Lt, None, local("2026-07-20T00:00"), Before),
        ("until the mid 1990s", Lt, None, local("1994-01-01T00:00"), Before),
    ]);
}
