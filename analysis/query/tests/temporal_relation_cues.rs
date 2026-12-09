//! Relation words in `is_time_ctx` and `is_time_modifier` (`starting`,
//! `greater`, `around`, `circa`, Spanish `tan ... como`, `y mas tarde`,
//! `comenzando`/`empezando`, and `no mas tarde que`) keep their relation in
//! query temporal filters.

use turbo_analysis_layers::{Date, DateTime, Relation};
use turbo_query::{OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>, Relation);
type Case = (&'static str, QueryComparisonOp, Option<i64>, Option<i64>, Relation);

const THREE_PM: Option<i64> = Some(54_000);
const FOUR_PM: Option<i64> = Some(57_600);

fn local(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

fn on_2026_07_14() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

fn row(analyzer: &OnePassQueryAnalyzer, query: &str) -> Row {
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query:?}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query:?}: {filter:?}") };
    assert_eq!(&query[filter.span.range()], filter.surface, "{query:?}");
    (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation)
}

fn check(cases: &[Case]) {
    let analyzer = on_2026_07_14();
    let misses: Vec<String> = cases
        .iter()
        .filter_map(|&(query, comparison, start, end, relation)| {
            let got = row(&analyzer, query);
            let want = (query.to_owned(), comparison, start, end, relation);
            (got != want).then(|| format!("{query:?}: got {got:?}, want {want:?}"))
        })
        .collect();
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn english_relation_and_approx_cues_reach_temporal_filters() {
    use QueryComparisonOp::{Gte, Range};
    use Relation::{After, Approx, Since};

    check(&[
        ("starting 3pm", Gte, THREE_PM, None, Since),
        ("greater than 2016", Gte, local("2017-01-01T00:00"), None, After),
        ("2016 and greater", Gte, local("2016-01-01T00:00"), None, Since),
        ("around 3pm", Range, THREE_PM, FOUR_PM, Approx),
        ("circa 2016", Range, local("2016-01-01T00:00"), local("2017-01-01T00:00"), Approx),
    ]);
}

#[test]
fn spanish_relation_cues_reach_temporal_filters() {
    use QueryComparisonOp::{Gte, Lt, Lte};
    use Relation::{After, Before, Since, Until};

    check(&[
        ("tan tarde como las 3 de la tarde", Lte, None, THREE_PM, Until),
        ("tan pronto como mañana", Gte, local("2026-07-15T00:00"), None, Since),
        ("tan temprano como el lunes", Gte, local("2026-07-20T00:00"), None, Since),
        ("2016 y mas tarde", Gte, local("2016-01-01T00:00"), None, Since),
        ("2016 y más tarde", Gte, local("2016-01-01T00:00"), None, Since),
        ("mas tarde que mañana", Gte, local("2026-07-16T00:00"), None, After),
        ("no mas tarde que mañana", Lt, None, local("2026-07-16T00:00"), Before),
        ("no más tarde que las 3 de la tarde", Lte, None, THREE_PM, Until),
    ]);
}

#[test]
fn spanish_starting_includes_the_start_of_the_named_time() {
    use QueryComparisonOp::Gte;
    use Relation::Since;

    check(&[
        ("comenzando el lunes", Gte, local("2026-07-20T00:00"), None, Since),
        ("Empezando el lunes", Gte, local("2026-07-20T00:00"), None, Since),
        ("comenzando mañana", Gte, local("2026-07-15T00:00"), None, Since),
        ("empezando mañana", Gte, local("2026-07-15T00:00"), None, Since),
        ("comenzando el 7-ene", Gte, local("2027-01-07T00:00"), None, Since),
        ("empezando el próximo mes", Gte, local("2026-08-01T00:00"), None, Since),
        ("comenzando las 3 de la tarde", Gte, THREE_PM, None, Since),
    ]);
}

#[test]
fn approx_and_non_adjacent_negation_keep_expected_bounds() {
    let analyzer = on_2026_07_14();
    // `around` stays a Range, never flipped into a one-sided bound by `not`.
    assert_eq!(
        row(&analyzer, "not around 3pm"),
        ("around 3pm".into(), QueryComparisonOp::Range, THREE_PM, FOUR_PM, Relation::Approx)
    );
}
