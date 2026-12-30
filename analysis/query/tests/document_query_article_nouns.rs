//! The article after an English relation word or sign (#3736) takes a
//! point only where the point is a time. A word with another common
//! sense (`the sun`, `the March on Washington`, `the may fair`), a dotted
//! number (`the 3.5 release`, `the 2.2% reduction`) and a number that a
//! unit follows, as a word or a sign (`the 1500 meters`, `the 1/2 inch`,
//! `the 1500 m race`, `the 2000€ limit`, `the 2000 hour mark`),
//! read as without the relation word. Real times after the article
//! keep their bound. Each row is held on both paths: the document
//! annotator's surface and relation, and the query filter's surface and
//! comparison. Reference: 2026-07-14.

use turbo_analysis::ViewId;
use turbo_analysis_layers::Relation;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

/// A text, its document readings and its query filters.
type Row<'a> = (&'a str, &'a [(&'a str, Relation)], &'a [(&'a str, QueryComparisonOp)]);

fn query() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("en")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Each row reads its document readings in a document and its temporal
/// filters in a query; every miss is listed.
fn check(rows: &[Row<'_>]) {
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

/// Each text keeps its quantity filter in the query plan; every miss is
/// listed.
fn keeps_quantity(rows: &[(&str, &str)]) {
    let query = query();
    let mut misses = Vec::new();
    for &(text, quantity) in rows {
        let plan = query.analyze(text).unwrap();
        let surfaces: Vec<&str> = plan
            .filters
            .iter()
            .filter(|f| !matches!(f.payload, StructuredFilterPayload::Temporal(_)))
            .map(|f| f.surface.as_str())
            .collect();
        if !surfaces.contains(&quantity) {
            misses.push(format!("{text:?}: no {quantity:?} filter in {surfaces:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A number that a unit word follows after the article is a quantity:
/// the document keeps the plain number, and the query keeps its quantity
/// filter (`1500 meters`, `1/2 inch`, `2.2%`) and no temporal one.
#[test]
fn the_before_a_number_and_a_unit_keeps_the_quantity() {
    use Relation::None as Plain;
    check(&[("after the 1500 meters", &[("1500", Plain)], &[]), ("by the 1/2 inch", &[("1/2", Plain)], &[])]);
    keeps_quantity(&[
        ("after the 1500 meters", "1500 meters"),
        ("by the 1/2 inch", "1/2 inch"),
        ("driven by the 2.2% absolute reduction", "2.2%"),
    ]);
}

/// Every kind of unit the unit grammar reads after a number declines the
/// article's bound, written as a word or a sign, glued or after a space:
/// a one-letter unit, a currency code or sign, a percent sign or word, a
/// degree or a temperature scale. Each text reads as without the
/// relation word, and the query keeps its quantity.
#[test]
fn the_before_a_number_and_any_unit_keeps_the_quantity() {
    use Relation::None as Plain;
    let rows: &[(&str, &str, &str)] = &[
        ("before the 1500 m race", "1500", "1500 m"),
        ("until the 1500 m mark", "1500", "1500 m"),
        ("before the 1/2 l bottle", "1/2", "1/2 l"),
        ("before the 1500 g bag", "1500", "1500 g"),
        ("before the 2000 usd limit", "2000", "2000 usd"),
        ("before the 2000 gbp limit", "2000", "2000 gbp"),
        ("before the 2000\u{20ac} limit", "2000", "2000\u{20ac}"),
        ("before the 2000$ limit", "2000", "2000$"),
        ("before the 2000\u{a3} limit", "2000", "2000\u{a3}"),
        ("before the 1500% rise", "1500", "1500%"),
        ("before the 1500 % rise", "1500", "1500 %"),
        ("before the 1500 percent rise", "1500", "1500 percent"),
        ("before the 1500%", "1500", "1500%"),
        ("before the 2000\u{b0} mark", "2000", "2000\u{b0}"),
        ("before the 2000 degrees mark", "2000", "2000 degrees"),
        ("before the 2000 celsius mark", "2000", "2000 celsius"),
        // Codes the money reader knows and the unit grammar does not list.
        ("before the 2000 sek limit", "2000", "2000 sek"),
        ("after the 1500 XCD fee", "1500", "1500 XCD"),
        ("before the 2000 XAU cap", "2000", "2000 XAU"),
        ("after the 2000 LVL bond", "2000", "2000 LVL"),
    ];
    let plain: Vec<[(&str, Relation); 1]> = rows.iter().map(|&(_, number, _)| [(number, Plain)]).collect();
    let readings: Vec<Row<'_>> =
        rows.iter().zip(&plain).map(|(&(text, _, _), number)| (text, &number[..], &[][..])).collect();
    check(&readings);
    keeps_quantity(&rows.iter().map(|&(text, _, quantity)| (text, quantity)).collect::<Vec<_>>());
}

/// A time unit after the article makes the number a length, as without
/// the article: the document reads the plain length and the query bounds
/// it, as both paths read it on main.
#[test]
fn the_before_a_number_and_a_time_unit_reads_a_length() {
    use QueryComparisonOp::{Gt, Gte, Lt};
    use Relation::None as Plain;
    check(&[
        ("before the 2000 hour mark", &[("2000 hour", Plain)], &[("before the 2000 hour", Lt)]),
        ("after the 1500 days", &[("1500 days", Plain)], &[("after the 1500 days", Gt)]),
        ("since the 2000 weeks", &[("2000 weeks", Plain)], &[("since the 2000 weeks", Gte)]),
        ("before the 2000 minutes", &[("2000 minutes", Plain)], &[("before the 2000 minutes", Lt)]),
        // The units the unit grammar does not list are lengths as well
        // (#4959).
        ("before the 2000 mins mark", &[("2000 mins", Plain)], &[("before the 2000 mins", Lt)]),
        ("after the 1500 hrs", &[("1500 hrs", Plain)], &[("after the 1500 hrs", Gt)]),
        ("since the 2000 fortnight", &[("2000 fortnight", Plain)], &[("since the 2000 fortnight", Gte)]),
        // Time units the time lexicon spells and the unit grammar does not.
        ("before the 2000 mins", &[("2000 mins", Plain)], &[("before the 2000 mins", Lt)]),
        ("since the 1500 secs", &[("1500 secs", Plain)], &[("since the 1500 secs", Gte)]),
        ("before the 2000 hrs", &[("2000 hrs", Plain)], &[("before the 2000 hrs", Lt)]),
        ("after the 1500 wks", &[("1500 wks", Plain)], &[("after the 1500 wks", Gt)]),
        ("after the 1500 nights", &[("1500 nights", Plain)], &[("after the 1500 nights", Gt)]),
        ("after the 1500 weekdays", &[("1500 weekdays", Plain)], &[("after the 1500 weekdays", Gt)]),
        ("after the 2000 weekends", &[("2000 weekends", Plain)], &[("after the 2000 weekends", Gt)]),
        ("before the 1500 quarters", &[("1500 quarters", Plain)], &[("before the 1500 quarters", Lt)]),
        ("before the 1500 decades", &[("1500 decades", Plain)], &[("before the 1500 decades", Lt)]),
    ]);
}

/// One weekend or quarter, or capitals with another common sense, after a
/// year or a date is no unit: the date keeps its bound on both paths.
#[test]
fn the_before_a_date_and_a_noun_keeps_its_bound() {
    use QueryComparisonOp::{Gte, Lt};
    use Relation::{After, Before};
    check(&[
        ("after the 2016 quarter results", &[("after the 2016", After)], &[("after the 2016", Gte)]),
        (
            "before the 2000 weekend",
            &[("before the 2000", Before), ("weekend", Relation::None)],
            &[("before the 2000", Lt), ("weekend", QueryComparisonOp::Range)],
        ),
        (
            "tickets before the 2025 weekend sale",
            &[("before the 2025", Before), ("weekend", Relation::None)],
            &[("before the 2025", Lt), ("weekend", QueryComparisonOp::Range)],
        ),
        ("after the 7/4 weekend", &[("after the 7/4", After), ("weekend", Relation::None)], &[("after the 7/4", Gte)]),
        // Three capitals that are a word or a short form before they are a code.
        ("since the 2020 TOP 10 list", &[("since the 2020", Relation::Since)], &[("since the 2020", Gte)]),
        ("after the 2021 STD report", &[("after the 2021", After)], &[("after the 2021", Gte)]),
        ("after the 2020 SIT exam", &[("after the 2020", After)], &[("after the 2020", Gte)]),
        ("after the 2020 XTS paper", &[("after the 2020", After)], &[("after the 2020", Gte)]),
        ("after the 2020 ron award", &[("after the 2020", After)], &[("after the 2020", Gte)]),
    ]);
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
