//! The article after an English relation word or sign (#3736) takes a
//! point only where the point is a time. A word with another common
//! sense (`the sun`, `the March on Washington`, `the may fair`), a dotted
//! number (`the 3.5 release`, `the 2.2% reduction`) and a number that a
//! unit word follows (`the 1500 meters`, `the 1/2 inch`) are bounded by
//! nothing, as without the relation word. Real times after the article
//! keep their bound. Each row is held on both paths: the document
//! annotator's surface and relation, and the query filter's surface and
//! comparison. Reference: 2026-07-14.

use turbo_analysis::ViewId;
use turbo_analysis_layers::Relation;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

/// A text, its document readings and its query filters.
type Row = (&'static str, &'static [(&'static str, Relation)], &'static [(&'static str, QueryComparisonOp)]);

fn query() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("en")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Each row reads its document readings in a document and its temporal
/// filters in a query; every miss is listed.
fn check(rows: &[Row]) {
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let (document, query) = (TimeAnnotator::english(), query());
    let mut misses = Vec::new();
    for &(text, want_doc, want_query) in rows {
        let times = document.find(text, ViewId::SOURCE, Some(reference));
        let doc: Vec<(&str, Relation)> =
            times.spans.iter().map(|(i, span)| (&text[span.range()], times.get(i).modifier.relation)).collect();
        let plan = query.analyze(text).unwrap();
        let filters: Vec<(&str, QueryComparisonOp)> = plan
            .filters
            .iter()
            .filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_)))
            .map(|f| (f.surface.as_str(), f.comparison))
            .collect();
        if doc != want_doc || filters != want_query {
            misses.push(format!("{text:?}: document {doc:?}, query {filters:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A word with another common sense after the article is no date: `the
/// sun` is no Sunday, `the March on Washington` and `the march to the
/// sea` are no March, `the may fair` is no May. The query plan reads a
/// bare `may` as the month by itself, as it does without the relation
/// word, and keeps that reading.
#[test]
fn the_before_a_homograph_bounds_nothing() {
    use QueryComparisonOp::Lt;
    check(&[
        ("We arrived before the sun came up", &[], &[]),
        ("it rained until the sun came out", &[], &[]),
        ("since the sun is out", &[], &[]),
        ("not before the sun", &[], &[]),
        ("After the March on Washington, King spoke", &[], &[]),
        ("after the march on washington", &[], &[]),
        ("starting the march to the sea", &[], &[]),
        ("until the may fair", &[], &[("until the may", Lt)]),
    ]);
}

/// A dotted number after the article is an amount or a version, as a
/// dotted date stands only after `on` (`on 5.12`).
#[test]
fn the_before_a_dotted_number_bounds_nothing() {
    check(&[
        ("driven by the 2.2% absolute reduction", &[], &[]),
        ("before the 12.04 lts release", &[], &[]),
        ("after the 3.5 release", &[], &[]),
        ("after the 10.5 update", &[], &[]),
        ("by the 3.5 million people", &[], &[]),
        (">= the 2.5 threshold", &[], &[]),
        ("not later than the 3.5 cutoff", &[], &[]),
    ]);
}

/// A number that a unit word follows after the article is a quantity:
/// the document keeps the plain number, and the query keeps its quantity
/// filter (`1500 meters`, `1/2 inch`, `2.2%`) and no temporal one.
#[test]
fn the_before_a_number_and_a_unit_keeps_the_quantity() {
    use Relation::None as Plain;
    check(&[("after the 1500 meters", &[("1500", Plain)], &[]), ("by the 1/2 inch", &[("1/2", Plain)], &[])]);
    let query = query();
    for (text, quantity) in [
        ("after the 1500 meters", "1500 meters"),
        ("by the 1/2 inch", "1/2 inch"),
        ("driven by the 2.2% absolute reduction", "2.2%"),
    ] {
        let plan = query.analyze(text).unwrap();
        assert!(
            plan.filters
                .iter()
                .any(|f| !matches!(f.payload, StructuredFilterPayload::Temporal(_)) && f.surface == quantity),
            "{text:?}: no {quantity:?} filter in {:?}",
            plan.filters.iter().map(|f| &f.surface).collect::<Vec<_>>()
        );
    }
}

/// Real times after the article keep their bound on both paths, and so
/// do the same words without the article.
#[test]
fn the_before_a_time_keeps_its_bound() {
    use QueryComparisonOp::{Gt, Gte, Lt};
    use Relation::{After, Before, Since};
    check(&[
        ("after the july", &[("after the july", After)], &[("after the july", Gte)]),
        ("since the sunday", &[("since the sunday", Since)], &[("since the sunday", Gte)]),
        ("before the 7/20", &[("before the 7/20", Before)], &[("before the 7/20", Lt)]),
        ("after the monday at 3pm", &[("after the monday at 3pm", After)], &[("after the monday at 3pm", Gt)]),
        ("before the 1500 deadline", &[("before the 1500", Before)], &[("before the 1500", Lt)]),
        ("since the 1997 incident", &[("since the 1997", Since)], &[("since the 1997", Gte)]),
        ("after the Sept. 11 terrorist attack", &[("after the Sept. 11", After)], &[("after the Sept. 11", Gte)]),
        ("after the 1500", &[("after the 1500", After)], &[("after the 1500", Gte)]),
        ("before 12.04", &[("before 12.04", Before)], &[("before 12.04", Lt)]),
        ("before sun rises", &[("before sun", Before)], &[("before sun", Lt)]),
    ]);
}
