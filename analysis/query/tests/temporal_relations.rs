//! Relational phrases around a temporal filter. Each keeps its
//! relation as the filter's comparison, and a `no` or `not` right before
//! one keeps its bound and flips the comparison, so the named time itself
//! is in: `not before 3pm` is from 3pm on, `no later than 3pm` up to and
//! at 3pm. A clock time is an instant, as for `after 3pm` and `before 3pm`.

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
fn negation_accepts_whitespace_between_adjacent_tokens() {
    check(&[
        ("no     later than 3pm", QueryComparisonOp::Lte, None, THREE_PM, Relation::Until),
        ("no\u{2003}\u{2003}later than 3pm", QueryComparisonOp::Lte, None, THREE_PM, Relation::Until),
        ("not     before 3pm", QueryComparisonOp::Gte, THREE_PM, None, Relation::Since),
    ]);
}

const THREE_PM: Option<i64> = Some(54_000);

#[test]
fn english_relations_at_a_clock_time() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    use Relation::{After, Before, Since, Until};
    check(&[
        // As before: the plain relations.
        ("after 3pm", Gt, THREE_PM, None, After),
        ("before 3pm", Lt, None, THREE_PM, Before),
        ("since 3pm", Gte, THREE_PM, None, Since),
        // `later than` is `after`, `earlier than` is `before`.
        ("later than 3pm", Gt, THREE_PM, None, After),
        ("earlier than 3pm", Lt, None, THREE_PM, Before),
        // At or before 3pm: 3pm itself is in.
        ("no later than 3pm", Lte, None, THREE_PM, Until),
        ("not later than 3pm", Lte, None, THREE_PM, Until),
        ("not after 3pm", Lte, None, THREE_PM, Until),
        // At or after 3pm.
        ("no earlier than 3pm", Gte, THREE_PM, None, Since),
        ("not earlier than 3pm", Gte, THREE_PM, None, Since),
        ("not before 3pm", Gte, THREE_PM, None, Since),
        ("not until 3pm", Gte, THREE_PM, None, Since),
        ("3pm or later", Gte, THREE_PM, None, Since),
    ]);
}

#[test]
fn spanish_relations() {
    use QueryComparisonOp::{Gt, Gte, Lt};
    use Relation::{After, Before, Since};
    check(&[
        ("antes de las 3 de la tarde", Lt, None, THREE_PM, Before),
        ("después de las 3 de la tarde", Gt, THREE_PM, None, After),
        ("antes del lunes", Lt, None, local("2026-07-20T00:00"), Before),
        // `después de` a year is after its end, as `after 2016` is.
        ("después de 2016", Gte, local("2017-01-01T00:00"), None, After),
        ("despues de 2016", Gte, local("2017-01-01T00:00"), None, After),
        ("desde 2016", Gte, local("2016-01-01T00:00"), None, Since),
        ("hasta 2016", Lt, None, local("2016-01-01T00:00"), Before),
        ("no antes de las 3 de la tarde", Gte, THREE_PM, None, Since),
    ]);
}

/// A day or a year: the negated phrase has the plain phrase's bound with
/// the other comparison, so the two split the time line between them.
#[test]
fn a_negated_bound_keeps_the_plain_bound() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    let analyzer = on_2026_07_14();
    for (plain, negated) in [
        ("later than tomorrow", "no later than tomorrow"),
        ("after tomorrow", "not after tomorrow"),
        ("earlier than tomorrow", "no earlier than tomorrow"),
        ("before tomorrow", "not before tomorrow"),
        ("later than 2016", "no later than 2016"),
        ("before Monday", "not before Monday"),
        ("después de 2016", "no después de 2016"),
    ] {
        let (surface, op, start, end, _) = row(&analyzer, plain);
        assert_eq!(surface, plain);
        let flipped = match op {
            Gt => Lte,
            Gte => Lt,
            Lt => Gte,
            Lte => Gt,
            other => panic!("{plain}: {other:?}"),
        };
        let (surface, op, start_n, end_n, _) = row(&analyzer, negated);
        assert_eq!((surface.as_str(), op, start_n, end_n), (negated, flipped, end, start), "{negated}");
    }
    // The bounds that do not depend on where an `after` day ends.
    check(&[
        ("no earlier than tomorrow", Gte, local("2026-07-15T00:00"), None, Relation::Since),
        ("no later than 2016", Lt, None, local("2017-01-01T00:00"), Relation::Before),
    ]);
}

/// `earlier` reaches the grammar now, so `earlier today` is the first
/// part of today, as `later today` is its second, and not all of today.
#[test]
fn earlier_today_is_the_first_part_of_today() {
    use QueryComparisonOp::Range;
    check(&[
        ("earlier today", Range, local("2026-07-14T00:00"), local("2026-07-14T12:00"), Relation::None),
        ("later today", Range, local("2026-07-14T12:00"), local("2026-07-15T00:00"), Relation::None),
        // This week up to the reference.
        ("earlier this week", Range, local("2026-07-13T00:00"), local("2026-07-14T00:00"), Relation::None),
    ]);
}

#[test]
fn a_no_that_is_not_next_to_the_relation_changes_nothing() {
    let analyzer = on_2026_07_14();
    let plan = analyzer.analyze("no meetings before 3pm").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!((filter.surface.as_str(), filter.comparison), ("before 3pm", QueryComparisonOp::Lt));
    // A Spanish relation word with no time after it is no filter.
    let plan = analyzer.analyze("vuelos desde Madrid").unwrap();
    assert!(!plan.filters.iter().any(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))), "{plan:?}");
}

#[test]
fn relations_before_determiner_prefixed_periods_keep_their_bound() {
    use QueryComparisonOp::{Gte, Lt};
    use Relation::{After, Before, Since};
    check(&[
        ("<= the 1990s", Lt, None, local("2000-01-01T00:00"), Before),
        (">= the 1990s", Gte, local("1990-01-01T00:00"), None, Since),
        ("before the 1990s", Lt, None, local("1990-01-01T00:00"), Before),
        ("after the 1990s", Gte, local("2000-01-01T00:00"), None, After),
        ("until the 1990s", Lt, None, local("1990-01-01T00:00"), Before),
        ("<= the next 3 days", Lt, None, local("2026-07-18T00:00"), Before),
        ("<= next 3 days", Lt, None, local("2026-07-18T00:00"), Before),
        ("before the next 3 days", Lt, None, local("2026-07-15T00:00"), Before),
        ("after the next 3 days", Gte, local("2026-07-18T00:00"), None, After),
        ("<= the next year", Lt, None, local("2028-01-01T00:00"), Before),
        (">= the next year", Gte, local("2027-01-01T00:00"), None, Since),
        ("before the next year", Lt, None, local("2027-01-01T00:00"), Before),
        ("<= the following week", Lt, None, local("2026-07-27T00:00"), Before),
        ("before the following week", Lt, None, local("2026-07-20T00:00"), Before),
        ("<= the past week", Lt, None, local("2026-07-13T00:00"), Before),
        ("before the past week", Lt, None, local("2026-07-06T00:00"), Before),
        ("as late as the first half of 2026", Lt, None, local("2026-07-01T00:00"), Before),
        ("before the first half of 2026", Lt, None, local("2026-01-01T00:00"), Before),
        ("after the first half of 2026", Gte, local("2026-07-01T00:00"), None, After),
        ("no later than the end of 2026", Lt, None, local("2027-01-01T00:00"), Before),
        ("antes de los próximos 3 días", Lt, None, local("2026-07-15T00:00"), Before),
        ("después de los próximos 3 días", Gte, local("2026-07-18T00:00"), None, After),
        ("hasta los próximos 3 días", Lt, None, local("2026-07-15T00:00"), Before),
        ("<= los próximos 3 días", Lt, None, local("2026-07-18T00:00"), Before),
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
        ("<= 2026", Lt, None, year_end, Before),
        ("> 2026", Gte, year_end, None, After),
        (">= 2026", Gte, year_start, None, Since),
        ("< 3pm", Lt, None, THREE_PM, Before),
        ("<= 3pm", Lte, None, THREE_PM, Until),
        ("> 3pm", Gt, THREE_PM, None, After),
        (">= 3pm", Gte, THREE_PM, None, Since),
        ("<= the 3pm", Lte, None, THREE_PM, Until),
        ("> the 3pm", Gt, THREE_PM, None, After),
        ("<= tomorrow", Lt, None, local("2026-07-16T00:00"), Before),
        ("as late as tomorrow", Lt, None, local("2026-07-16T00:00"), Before),
        ("< the end of 2026", Lt, None, year_end, Before),
        ("> the end of 2026", Gte, year_end, None, After),
        ("< the 1990s", Lt, None, local("1990-01-01T00:00"), Before),
        ("> the 1990s", Gte, local("2000-01-01T00:00"), None, After),
    ]);
}

/// A duration has no period end to leave out, so `<=` keeps the duration
/// itself in, as `<= 3pm` keeps 3pm in, and each sign keeps its own
/// comparison (#3510).
#[test]
fn signs_before_a_duration_keep_their_comparison() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    let analyzer = on_2026_07_14();
    for (query, want) in [
        ("<= 2 hours", Lte),
        ("<=2 hours", Lte),
        ("<= 3 days", Lte),
        ("< 2 hours", Lt),
        (">= 3 days", Gte),
        ("> 2 hours", Gt),
    ] {
        let (surface, op, start, end, _) = row(&analyzer, query);
        assert_eq!((surface.as_str(), op, start, end), (query, want, None, None), "{query}");
    }
}
