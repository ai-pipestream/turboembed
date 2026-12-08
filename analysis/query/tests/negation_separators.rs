//! A `no` or `not` joined to a temporal relation by a separator other
//! than a plain space: a hyphen, a ZERO WIDTH SPACE, a WORD JOINER or a
//! BOM. Each reads as the spaced form; punctuation still separates.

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

const THREE_PM: Option<i64> = Some(54_000);

#[test]
fn negation_joins_a_temporal_relation_across_word_separators() {
    check(&[
        ("no\u{200b}later than 3pm", QueryComparisonOp::Lte, None, THREE_PM, Relation::Until),
        ("no \u{2060} later than 3pm", QueryComparisonOp::Lte, None, THREE_PM, Relation::Until),
        ("no \u{feff} later than 3pm", QueryComparisonOp::Lte, None, THREE_PM, Relation::Until),
        ("not \u{2060} before 3pm", QueryComparisonOp::Gte, THREE_PM, None, Relation::Since),
        ("not \u{feff} before 3pm", QueryComparisonOp::Gte, THREE_PM, None, Relation::Since),
        ("not-before 3pm", QueryComparisonOp::Gte, THREE_PM, None, Relation::Since),
        ("no-later than 3pm", QueryComparisonOp::Lte, None, THREE_PM, Relation::Until),
        // The word tokenizer keeps a WORD JOINER or BOM right after the cue
        // in the cue's token.
        ("no\u{2060} later than 3pm", QueryComparisonOp::Lte, None, THREE_PM, Relation::Until),
        ("not\u{feff} before 3pm", QueryComparisonOp::Gte, THREE_PM, None, Relation::Since),
    ]);
}

#[test]
fn punctuation_still_separates_a_negation_from_the_clock_relation() {
    let analyzer = on_2026_07_14();
    for gap in [", ", "; ", ": ", ". ", " - ", "- ", " -", "--", "\u{2014}", ",\u{200b}", "\u{2060}, "] {
        let query = format!("café: not{gap}before 3pm");
        assert_eq!(
            row(&analyzer, &query),
            ("before 3pm".into(), QueryComparisonOp::Lt, None, THREE_PM, Relation::Before),
            "{query:?}"
        );
    }
    // A hyphen before a digit does not join the cue to a trailing relation.
    assert_eq!(
        row(&analyzer, "not-3pm or later"),
        ("3pm or later".into(), QueryComparisonOp::Gte, THREE_PM, None, Relation::Since)
    );
}

#[test]
fn hyphen_does_not_attach_negation_to_a_temporal_operand() {
    let analyzer = on_2026_07_14();
    for (query, surface, bound) in [
        ("not-Monday or later", "Monday or later", local("2026-07-20T00:00")),
        ("not-noon or later", "noon or later", Some(43_200)),
    ] {
        assert_eq!(
            row(&analyzer, query),
            (surface.into(), QueryComparisonOp::Gte, bound, None, Relation::Since),
            "{query:?}"
        );
    }
}

/// A hyphen joins the cue to each leading relation word as a space does,
/// in any letter case.
#[test]
fn a_hyphen_joins_the_cue_to_each_leading_relation_word() {
    let analyzer = on_2026_07_14();
    for spaced in [
        "not after 3pm",
        "not before 3pm",
        "not by 3pm",
        "no earlier than 3pm",
        "not from 3pm",
        "no later than 3pm",
        "not prior to 3pm",
        "not since 3pm",
        "not till 3pm",
        "not until 3pm",
        "NOT BEFORE 3PM",
        "No Later than 3pm",
        "no antes de las 3 de la tarde",
        "no anterior a 2016",
        "no desde 2016",
        "no después de 2016",
        "no DESPUÉS de 2016",
        "no despues de 2016",
        "no hasta 2016",
    ] {
        let (surface, op, start, end, relation) = row(&analyzer, spaced);
        assert_eq!(surface, spaced);
        let hyphenated = spaced.replacen(' ', "-", 1);
        assert_eq!(row(&analyzer, &hyphenated), (hyphenated.clone(), op, start, end, relation), "{hyphenated:?}");
    }
}
