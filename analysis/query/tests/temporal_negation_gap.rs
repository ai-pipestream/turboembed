//! Boundaries of the gap in `joins_temporal_negation`.
//!
//! Spaces and tabs on one line join `no` or `not` to the relation and flip
//! it. A gap with a line or paragraph break (a newline, a blank line,
//! U+2028 or U+2029) does not join, so the relation stays as written.
//! The same rule holds between a negation and a duration, money or
//! quantity cue word, and between a negation and a comparison sign.
//! A combining accent in that gap is not whitespace, so the relation stays.
//! English and Spanish share that check. The mark on `no` itself stays in
//! the cue token, which is then not `no`.

use turbo_analysis_layers::Relation;
use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>, Relation);

fn on_2026_07_14() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

/// The query's one temporal filter, including its relation.
fn row(analyzer: &OnePassQueryAnalyzer, query: &str) -> Row {
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
    assert_eq!(&query[filter.span.range()], filter.surface, "{query:?}");
    (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation)
}

const THREE_PM: Option<i64> = Some(54_000);

type Case = (&'static str, QueryComparisonOp, Option<i64>, Option<i64>, Relation);

/// Each query is one filter over the whole query.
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
fn same_line_whitespace_still_flips_the_relation() {
    use QueryComparisonOp::Lte;
    use Relation::Until;
    check(&[
        ("no later than 3pm", Lte, None, THREE_PM, Until),
        ("no\tlater than 3pm", Lte, None, THREE_PM, Until),
        ("no \t later than 3pm", Lte, None, THREE_PM, Until),
    ]);
}

#[test]
fn a_line_or_paragraph_break_does_not_flip_the_relation() {
    let analyzer = on_2026_07_14();
    for query in [
        "no\nlater than 3pm",
        "no\r\nlater than 3pm",
        "no\n\nlater than 3pm",
        "no\u{2028}later than 3pm",
        "no\u{2029}later than 3pm",
        "no\u{2029}\u{2029}later than 3pm",
        "no\t\nlater than 3pm",
    ] {
        assert_eq!(
            row(&analyzer, query),
            ("later than 3pm".into(), QueryComparisonOp::Gt, THREE_PM, None, Relation::After),
            "{query:?}"
        );
    }
    assert_eq!(
        row(&analyzer, "not\nbefore 3pm"),
        ("before 3pm".into(), QueryComparisonOp::Lt, None, THREE_PM, Relation::Before)
    );
}

#[test]
fn a_combining_accent_does_not_join_the_negation() {
    let analyzer = on_2026_07_14();
    for (query, surface, op, start, end, relation) in [
        // The accent sits in the gap, so the cue is still `no`.
        ("no \u{0301}later than 3pm", "later than 3pm", QueryComparisonOp::Gt, THREE_PM, None, Relation::After),
        (
            "no \u{0301}antes de las 3 de la tarde",
            "antes de las 3 de la tarde",
            QueryComparisonOp::Lt,
            None,
            THREE_PM,
            Relation::Before,
        ),
        // The accent stays on the cue token, so the token is not `no`.
        (
            "no\u{0301} antes de las 3 de la tarde",
            "antes de las 3 de la tarde",
            QueryComparisonOp::Lt,
            None,
            THREE_PM,
            Relation::Before,
        ),
        // A comma keeps the relation unflipped when a newline follows it.
        ("no,\nlater than 3pm", "later than 3pm", QueryComparisonOp::Gt, THREE_PM, None, Relation::After),
    ] {
        assert_eq!(row(&analyzer, query), (surface.to_owned(), op, start, end, relation), "{query:?}");
    }
}

/// The surface and comparison of the query's one filter of any kind.
fn plain_row(analyzer: &OnePassQueryAnalyzer, query: &str) -> (String, QueryComparisonOp) {
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    assert_eq!(&query[filter.span.range()], filter.surface, "{query:?}");
    (filter.surface.clone(), filter.comparison)
}

fn check_plain(cases: &[(&str, &str, QueryComparisonOp)]) {
    let analyzer = on_2026_07_14();
    let misses: Vec<String> = cases
        .iter()
        .filter_map(|&(query, surface, comparison)| {
            let got = plain_row(&analyzer, query);
            let want = (surface.to_owned(), comparison);
            (got != want).then(|| format!("{query:?}: got {got:?}, want {want:?}"))
        })
        .collect();
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn a_line_or_paragraph_break_does_not_flip_a_duration_cue() {
    use QueryComparisonOp::{Eq, Gt, Lt};
    check_plain(&[
        ("not\nover 2 weeks", "over 2 weeks", Gt),
        ("not\r\nover 2 weeks", "over 2 weeks", Gt),
        ("not\n\nover 2 weeks", "over 2 weeks", Gt),
        ("not\u{2028}over 2 weeks", "over 2 weeks", Gt),
        ("not\u{2029}over 2 weeks", "over 2 weeks", Gt),
        ("not\nunder 2 weeks", "under 2 weeks", Lt),
        ("not\u{2029}under 2 weeks", "under 2 weeks", Lt),
        ("not\nabove 2 weeks", "above 2 weeks", Gt),
        ("not\nbelow 2 weeks", "below 2 weeks", Lt),
        ("not\nexceeding 2 weeks", "exceeding 2 weeks", Gt),
        ("not\n\nexceeding 2 weeks", "exceeding 2 weeks", Gt),
        ("no\nmore 5 days", "5 days", Eq),
        ("no\nless 5 days", "5 days", Eq),
        ("no\nfewer than 3 hours", "fewer than 3 hours", Lt),
        ("not\ngreater than 4 days", "greater than 4 days", Gt),
        ("not\nhigher than 4 days", "higher than 4 days", Gt),
        ("not\nlower than 4 days", "lower than 4 days", Lt),
        ("not\u{2029}\u{2029}greater than 4 days", "greater than 4 days", Gt),
        ("no\nmore than 4 days", "more than 4 days", Gt),
    ]);
}

#[test]
fn a_line_or_paragraph_break_does_not_flip_a_money_or_quantity_cue() {
    use QueryComparisonOp::{Eq, Gt, Lt};
    check_plain(&[
        ("laptops no\nmore than $50", "more than $50", Gt),
        ("laptops no\n\nmore than $50", "more than $50", Gt),
        ("laptops no\u{2029}more than $50", "more than $50", Gt),
        ("laptops not\nover $50", "over $50", Gt),
        ("laptops not\nunder $50", "under $50", Lt),
        ("laptops no\nmore $50", "$50", Eq),
        ("laptops no\nless $50", "$50", Eq),
        ("not\nover 10 kg", "over 10 kg", Gt),
        ("no\nmore than 10 kg", "more than 10 kg", Gt),
        ("not\n< $50", "< $50", Lt),
        ("not\n\n< $50", "< $50", Lt),
    ]);
}

#[test]
fn same_line_duration_and_money_cues_still_flip() {
    use QueryComparisonOp::{Eq, Gte, Lte};
    check_plain(&[
        ("not over 2 weeks", "not over 2 weeks", Lte),
        ("not\tover 2 weeks", "not\tover 2 weeks", Lte),
        ("not-over 2 weeks", "not-over 2 weeks", Lte),
        ("not\u{200b}over 2 weeks", "not\u{200b}over 2 weeks", Lte),
        ("not\u{2060}over 2 weeks", "not\u{2060}over 2 weeks", Lte),
        ("not under 2 weeks", "not under 2 weeks", Gte),
        ("no more than 4 days", "no more than 4 days", Lte),
        ("laptops no more than $50", "no more than $50", Lte),
        ("laptops no\tmore than $50", "no\tmore than $50", Lte),
        ("laptops no-more than $50", "no-more than $50", Lte),
        ("laptops no\u{200b}more than $50", "no\u{200b}more than $50", Lte),
        ("laptops no\u{2060}more than $50", "no\u{2060}more than $50", Lte),
        ("laptops no \u{2060} more than $50", "no \u{2060} more than $50", Lte),
        ("not < $50", "$50", Eq),
        ("not\t< $50", "$50", Eq),
    ]);
}
