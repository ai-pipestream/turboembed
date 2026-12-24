//! The extended ISO timestamp reader takes a resolved calendar literal
//! whole, so the chart no longer seeds or builds nodes in its clock part,
//! from the `T` on (#4878): that span is left unseeded and rule-free, as
//! the literal is the reading selection keeps. The calendar date stays on
//! the chart, where readings that start before the literal need it. The rows
//! below hold what the chart used to supply on both paths across the
//! optimization: minute, seconds, fraction and zone timestamps, counted
//! moves, relation words, dashed year-month and date forms, invalid
//! dates, partial windows, and ordinary numbers and clocks. Each path
//! keeps the readings it had: Spanish bounds `antes de` in a document,
//! English binds `before`, `after`, `since`, `until` and `no later
//! than`, and Dutch leaves its stamps plain, as each did when the chart
//! read the words. Reference: 2026-07-14.

use turbo_analysis::ViewId;
use turbo_analysis_layers::Relation;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

/// A document mention's surface and relation.
type DocWant = (&'static str, Relation);
/// A query filter's surface and comparison.
type QueryWant = (&'static str, QueryComparisonOp);

fn document(lang: &str) -> TimeAnnotator {
    match lang {
        "es" => TimeAnnotator::spanish(),
        "nl" => TimeAnnotator::dutch(),
        _ => TimeAnnotator::english(),
    }
}

fn query(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Every row must read its document and query wants; every miss is listed.
fn check(lang: &str, rows: &[(&str, &[DocWant], &[QueryWant])]) {
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let (document, query) = (document(lang), query(lang));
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
            misses.push(format!(
                "{lang} {text:?}: document {doc:?}, query {filters:?}, want {want_doc:?} {want_query:?}"
            ));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn resolved_timestamp_windows_read_the_same_on_both_paths() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte, Range};
    use Relation::{After, Before, None as Plain, Since};
    let stamp = "2026-07-01T00:00:00+02:00";
    check(
        "es",
        &[
            (
                "logs antes de 2026-07-14T15:00 en prod",
                &[("antes de 2026-07-14T15:00", Before)],
                &[("antes de 2026-07-14T15:00", Lt)],
            ),
            (
                "errores después de 2026-07-01T00:00:00+02:00",
                &[(stamp, Plain)],
                &[("después de 2026-07-01T00:00:00+02:00", Gt)],
            ),
            (
                "avisos desde 2026-07-10T09:00 en prod",
                &[("2026-07-10T09:00", Plain)],
                &[("desde 2026-07-10T09:00", Gte)],
            ),
            ("métricas hasta 2026-07-20T18:30", &[("2026-07-20T18:30", Plain)], &[("hasta 2026-07-20T18:30", Lt)]),
            (
                "reportes a partir de 2026-07-05T08:00:00Z",
                &[("2026-07-05T08:00:00Z", Plain)],
                &[("a partir de 2026-07-05T08:00:00Z", Gte)],
            ),
            (
                "anterior a 2026-07-14T15:00:30.5",
                &[("2026-07-14T15:00:30.5", Plain)],
                &[("anterior a 2026-07-14T15:00:30.5", Lt)],
            ),
            (
                "posterior a 2026-07-14T15:00-03:30",
                &[("2026-07-14T15:00-03:30", Plain)],
                &[("posterior a 2026-07-14T15:00-03:30", Gt)],
            ),
            (
                "tan tarde como 2026-07-14T15:00",
                &[("2026-07-14T15:00", Plain)],
                &[("tan tarde como 2026-07-14T15:00", Lte)],
            ),
            ("no antes de 2026-07-14T15:00", &[("2026-07-14T15:00", Plain)], &[("no antes de 2026-07-14T15:00", Gte)]),
            (
                "no después de 2026-07-14T15:00",
                &[("2026-07-14T15:00", Plain)],
                &[("no después de 2026-07-14T15:00", Lte)],
            ),
            (
                "errores desde 2026-07-01T00:00:00,5 hasta 2026-07-14T15:00Z",
                &[("2026-07-01T00:00:00,5", Plain), ("2026-07-14T15:00Z", Plain)],
                &[("desde 2026-07-01T00:00:00,5", Gte), ("hasta 2026-07-14T15:00Z", Lt)],
            ),
            (
                "entre 2026-07-14T15:00 y 2026-07-15T16:00",
                &[("2026-07-14T15:00", Plain), ("2026-07-15T16:00", Plain)],
                &[("2026-07-14T15:00", Range), ("2026-07-15T16:00", Range)],
            ),
        ],
    );
    check(
        "en",
        &[
            (
                "logs before 2026-07-14T15:00 in prod",
                &[("before 2026-07-14T15:00", Before)],
                &[("before 2026-07-14T15:00", Lt)],
            ),
            (
                "errors after 2026-07-01T00:00:00+02:00",
                &[("after 2026-07-01T00:00:00+02:00", After)],
                &[("after 2026-07-01T00:00:00+02:00", Gt)],
            ),
            (
                "notices since 2026-07-10T09:00 in prod",
                &[("since 2026-07-10T09:00", Since)],
                &[("since 2026-07-10T09:00", Gte)],
            ),
            (
                "metrics until 2026-07-20T18:30",
                &[("until 2026-07-20T18:30", Before)],
                &[("until 2026-07-20T18:30", Lt)],
            ),
            (
                "reports starting from 2026-07-05T08:00:00Z",
                &[("2026-07-05T08:00:00Z", Plain)],
                &[("from 2026-07-05T08:00:00Z", Gte)],
            ),
            (
                "no earlier than 2026-07-14T15:00",
                &[("2026-07-14T15:00", Plain)],
                &[("no earlier than 2026-07-14T15:00", Gte)],
            ),
            (
                "no later than 2026-07-14T15:00",
                &[("no later than 2026-07-14T15:00", Before)],
                &[("no later than 2026-07-14T15:00", Lte)],
            ),
        ],
    );
    check(
        "nl",
        &[
            ("logs voor 2026-07-14T15:00 in prod", &[("2026-07-14T15:00", Plain)], &[("2026-07-14T15:00", Range)]),
            ("fouten na 2026-07-01T00:00:00+02:00", &[(stamp, Plain)], &[(stamp, Range)]),
            ("notities vanaf 2026-07-10T09:00", &[("2026-07-10T09:00", Plain)], &[("2026-07-10T09:00", Range)]),
        ],
    );
}

#[test]
fn counted_moves_before_timestamps_read_the_same_on_both_paths() {
    use QueryComparisonOp::{Eq, Lt, Range};
    use Relation::{Before, None as Plain};
    check(
        "es",
        &[
            (
                "3 días antes de 2026-07-14T15:00",
                &[("3 días antes de 2026-07-14T15:00", Plain)],
                &[("3 días antes de 2026-07-14T15:00", Range)],
            ),
            (
                "1 día y 12 horas antes de 2026-12-25T15:00",
                &[("1 día y 12 horas", Plain), ("antes de 2026-12-25T15:00", Before)],
                &[("1 día y 12 horas", Eq), ("antes de 2026-12-25T15:00", Lt)],
            ),
        ],
    );
    for lang in ["en", "nl"] {
        check(
            lang,
            &[
                (
                    "3 días antes de 2026-07-14T15:00",
                    &[("2026-07-14T15:00", Plain)],
                    &[("3 días antes de 2026-07-14T15:00", Range)],
                ),
                (
                    "1 día y 12 horas antes de 2026-12-25T15:00",
                    &[("2026-12-25T15:00", Plain)],
                    &[("1 día y 12 horas", Eq), ("antes de 2026-12-25T15:00", Lt)],
                ),
            ],
        );
    }
}

#[test]
fn dashed_forms_keep_their_chart_readings() {
    use QueryComparisonOp::Range;
    use Relation::None as Plain;
    for lang in ["es", "en", "nl"] {
        check(
            lang,
            &[
                ("2026-07", &[("2026-07", Plain)], &[("2026-07", Range)]),
                ("2026-07-14", &[("2026-07-14", Plain)], &[("2026-07-14", Range)]),
                ("2015-12", &[("2015-12", Plain)], &[("2015-12", Range)]),
                ("2024-01-2024-06", &[("2024-01-2024-06", Plain)], &[("2024-01-2024-06", Range)]),
                ("2015-12-2016-01", &[("2015-12-2016-01", Plain)], &[("2015-12-2016-01", Range)]),
            ],
        );
    }
}

#[test]
fn invalid_and_partial_timestamps_keep_their_chart_readings() {
    // An invalid field, an out-of-range field, an impossible month, a
    // malformed offset and an embedded token stay reserved: neither path
    // reads anything from them.
    for lang in ["es", "en", "nl"] {
        check(
            lang,
            &[
                ("2026-02-30T12:00:00", &[], &[]),
                ("2026-07-14T25:00", &[], &[]),
                ("2026-13-01T15:00", &[], &[]),
                ("2026-07-14T15:00+14:30", &[], &[]),
                ("id2026-07-14T15:00", &[], &[]),
                ("antes de 2026-07-14T15", &[], &[]),
                ("antes de 2026-07-14T", &[], &[]),
            ],
        );
    }
}

/// A window stopped on the month of an ISO date takes the day as well, so
/// `despues de el 2026-02-30` is not read as February 2026. The document
/// keeps the relation word's bound in Spanish and the bare day elsewhere;
/// the query filter refuses the impossible day on every path.
#[test]
fn an_invalid_iso_day_keeps_its_refusal_on_both_paths() {
    use Relation::{After, None as Plain};
    let text = "despues de el 2026-02-30";
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    for (lang, relation) in [("es", After), ("en", Plain), ("nl", Plain)] {
        let times = document(lang).find(text, ViewId::SOURCE, Some(reference));
        let doc: Vec<(&str, Relation)> =
            times.spans.iter().map(|(i, span)| (&text[span.range()], times.get(i).modifier.relation)).collect();
        let surface = if relation == After { text } else { "2026-02-30" };
        assert_eq!(doc, [(surface, relation)], "{lang}");
        let plan = query(lang).analyze(text).unwrap();
        let filters: Vec<_> =
            plan.filters.iter().filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))).collect();
        assert!(filters.is_empty(), "{lang}: {filters:?}");
    }
}

#[test]
fn ordinary_numbers_and_clocks_read_the_same_on_both_paths() {
    use QueryComparisonOp::Range;
    use Relation::None as Plain;
    for lang in ["es", "en", "nl"] {
        check(
            lang,
            &[
                ("15:00", &[("15:00", Plain)], &[("15:00", Range)]),
                ("15:00+02:00", &[("15:00+02:00", Plain)], &[("15:00+02:00", Range)]),
                ("15:00Z", &[("15:00Z", Plain)], &[("15:00Z", Range)]),
                ("15:00-16:00", &[("15:00-16:00", Plain)], &[("15:00-16:00", Range)]),
                (
                    "15:00 and 2026-07-14T15:00 same line",
                    &[("15:00", Plain), ("2026-07-14T15:00", Plain)],
                    &[("15:00", Range), ("2026-07-14T15:00", Range)],
                ),
                (
                    "2025-09-07T06:15-03:30,18:45",
                    &[("2025-09-07T06:15-03:30", Plain), ("18:45", Plain)],
                    &[("2025-09-07T06:15-03:30", Range), ("18:45", Range)],
                ),
            ],
        );
    }
}

/// A count before a timestamp stays with its unit when the move declines:
/// the chart reading that ends at the literal's date keeps `the week` from
/// taking the count as a week number.
#[test]
fn a_declined_count_before_a_timestamp_is_no_week_number() {
    use QueryComparisonOp::{Eq, Gte, Lt, Range};
    use Relation::{Before, None as Plain};
    check(
        "en",
        &[
            (
                "the week 3 hours before 2026-12-25T15:00",
                &[("the week", Plain), ("3 hours", Plain), ("before 2026-12-25T15:00", Before)],
                &[("the week", Range), ("3 hours", Eq), ("before 2026-12-25T15:00", Lt)],
            ),
            (
                "the week 30 days from 2026-12-25T15:00",
                &[("the week", Plain), ("30 days", Plain), ("2026-12-25T15:00", Plain)],
                &[("the week", Range), ("30 days", Eq), ("from 2026-12-25T15:00", Gte)],
            ),
            (
                "week 12 days before 2026-12-25T15:00",
                &[("12 days", Plain), ("before 2026-12-25T15:00", Before)],
                &[("12 days", Eq), ("before 2026-12-25T15:00", Lt)],
            ),
        ],
    );
    check(
        "es",
        &[(
            "la semana 14 días antes de 2026-12-25T15:00",
            &[("semana", Plain), ("14 días", Plain), ("antes de 2026-12-25T15:00", Before)],
            &[("semana", Range), ("14 días", Eq), ("antes de 2026-12-25T15:00", Lt)],
        )],
    );
    check(
        "nl",
        &[(
            "de week 30 dagen na 2026-12-25T15:00",
            &[("de week", Plain), ("30 dagen", Plain), ("2026-12-25T15:00", Plain)],
            &[("de week", Range), ("30 dagen", Eq), ("2026-12-25T15:00", Range)],
        )],
    );
}
