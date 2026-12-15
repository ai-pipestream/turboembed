//! A unit word that is also a comparator head (`min`) belongs to one
//! filter. After an article it heads the duration that follows (`a min 3
//! days` is at least three days), and after a count it stays the unit of
//! that count (`3 min 3 days` is two durations). Alone it is still the
//! unit (`a min`, `wait a min`).

use turbo_analysis_layers::{DAY_SECONDS, TimeKind};
use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

const DAY_MS: i64 = DAY_SECONDS * 1_000;
const MINUTE_MS: i64 = 60 * 1_000;

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language(language)
        .build()
        .unwrap()
}

/// Each filter as its surface, comparison, duration and the text its
/// value span slices back to, after checking that no two filters cover
/// the same bytes.
fn durations(a: &OnePassQueryAnalyzer, query: &str) -> Vec<(String, QueryComparisonOp, Option<i64>, String)> {
    let plan = a.analyze(query).unwrap();
    for pair in plan.filters.windows(2) {
        assert!(pair[0].span.end <= pair[1].span.start, "{query}: overlapping filters {:?}", plan.filters);
    }
    plan.filters
        .iter()
        .map(|f| {
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
            assert_eq!(t.kind, TimeKind::Duration, "{query}: {t:?}");
            (f.surface.clone(), f.comparison, t.duration_ms, query[f.value_span.range()].to_owned())
        })
        .collect()
}

fn row(surface: &str, op: QueryComparisonOp, ms: i64, value: &str) -> (String, QueryComparisonOp, Option<i64>, String) {
    (surface.to_owned(), op, Some(ms), value.to_owned())
}

#[test]
fn an_article_unit_yields_to_the_comparator_head_it_shares() {
    use QueryComparisonOp::Gte;
    for language in ["en", "es"] {
        let a = analyzer(language);
        for (query, surface, value) in [
            ("a min 3 days", "min 3 days", "3 days"),
            ("a min of 3 days", "min of 3 days", "3 days"),
            ("a min three days", "min three days", "three days"),
            ("A Min 3 Days", "Min 3 Days", "3 Days"),
            ("wait a min 3 days", "min 3 days", "3 days"),
            ("un min 3 días", "min 3 días", "3 días"),
        ] {
            assert_eq!(durations(&a, query), [row(surface, Gte, 3 * DAY_MS, value)], "{language} {query}");
        }
    }
}

#[test]
fn a_counted_unit_keeps_its_word() {
    use QueryComparisonOp::Eq;
    for language in ["en", "es"] {
        let a = analyzer(language);
        for (query, first, ms) in [("3 min 3 days", "3 min", 3 * MINUTE_MS), ("one min 3 days", "one min", MINUTE_MS)] {
            assert_eq!(
                durations(&a, query),
                [row(first, Eq, ms, first), row("3 days", Eq, 3 * DAY_MS, "3 days")],
                "{language} {query}"
            );
        }
    }
}

#[test]
fn the_unit_alone_is_still_one_minute() {
    use QueryComparisonOp::{Eq, Gte};
    for language in ["en", "es"] {
        let a = analyzer(language);
        assert_eq!(durations(&a, "a min"), [row("a min", Eq, MINUTE_MS, "a min")], "{language}");
        assert_eq!(durations(&a, "wait a min"), [row("a min", Eq, MINUTE_MS, "a min")], "{language}");
        assert_eq!(durations(&a, "min 3 days"), [row("min 3 days", Gte, 3 * DAY_MS, "3 days")], "{language}");
        let plan = a.analyze("a min ago").unwrap();
        let [ago] = plan.filters.as_slice() else { panic!("{language}: {:?}", plan.filters) };
        assert_eq!(ago.surface, "a min ago", "{language}");
    }
}

/// The same yield reaches quantities and money, where the article unit
/// also precedes the shared head.
#[test]
fn an_article_unit_yields_for_quantities_and_money_too() {
    let a = analyzer("en");
    for (query, surface, value) in [("a min 5 kg", "min 5 kg", "5 kg"), ("a min $5", "min $5", "$5")] {
        let plan = a.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        assert_eq!(
            (f.surface.as_str(), f.comparison, &query[f.value_span.range()]),
            (surface, QueryComparisonOp::Gte, value),
            "{query}"
        );
    }
}
