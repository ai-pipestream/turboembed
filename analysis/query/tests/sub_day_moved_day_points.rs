//! `less than N hours after <day>` is the span from the start of that
//! day, the same instant `more than N hours after <day>` moves from, and
//! `menos de N horas después de <día>` reads the same way. Both default
//! profiles read them as one range over the whole query.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each filter of `query` as its surface, comparison and bounds, with
/// the free text left over. A filter that is not temporal says so in its
/// surface and has no bounds.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                return (format!("{} (not temporal)", filter.surface), filter.comparison, None, None);
            };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

/// Each query is one filter over the whole query, with the comparison
/// and bounds given, in both profiles.
fn check(want: &[(&str, QueryComparisonOp, Option<&str>, Option<&str>)]) {
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for &(query, op, start, end) in want {
            let row = (query.to_owned(), op, start.map(local), end.map(local));
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], String::new()) {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want [{row:?}]"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The instant these move from: the start of the day.
#[test]
fn more_than_hours_after_a_day_moves_from_its_start() {
    use QueryComparisonOp::Gt;
    check(&[
        ("more than 3 hours after today", Gt, Some("2026-07-14T03:00"), None),
        ("more than 3 hours after tomorrow", Gt, Some("2026-07-15T03:00"), None),
        ("más de 3 horas después de hoy", Gt, Some("2026-07-14T03:00"), None),
    ]);
}

#[test]
fn less_than_hours_after_a_day_is_the_span_from_its_start() {
    use QueryComparisonOp::Range;
    check(&[
        ("less than 3 hours after today", Range, Some("2026-07-14T00:00"), Some("2026-07-14T03:00")),
        ("less than 30 minutes after today", Range, Some("2026-07-14T00:00"), Some("2026-07-14T00:30")),
        ("less than 90 seconds after today", Range, Some("2026-07-14T00:00"), Some("2026-07-14T00:01:30")),
        ("less than 36 hours after today", Range, Some("2026-07-14T00:00"), Some("2026-07-15T12:00")),
        ("less than 3 hours after tomorrow", Range, Some("2026-07-15T00:00"), Some("2026-07-15T03:00")),
        ("less than 3 hours after christmas", Range, Some("2026-12-25T00:00"), Some("2026-12-25T03:00")),
        ("menos de 3 horas después de hoy", Range, Some("2026-07-14T00:00"), Some("2026-07-14T03:00")),
        ("menos de 30 minutos después de hoy", Range, Some("2026-07-14T00:00"), Some("2026-07-14T00:30")),
        ("menos de 90 segundos después de hoy", Range, Some("2026-07-14T00:00"), Some("2026-07-14T00:01:30")),
        ("menos de 3 horas después de mañana", Range, Some("2026-07-15T00:00"), Some("2026-07-15T03:00")),
    ]);
}

/// A length in days still ends on a day boundary.
#[test]
fn less_than_days_after_a_day_stays_whole_days() {
    use QueryComparisonOp::Range;
    check(&[
        ("less than 1 day after today", Range, Some("2026-07-14T00:00"), Some("2026-07-15T00:00")),
        ("menos de 3 días después de hoy", Range, Some("2026-07-14T00:00"), Some("2026-07-17T00:00")),
    ]);
}

/// A hyphen or an invisible separator inside the head reads like the
/// whitespace it replaces, for the plain head too (`less-than`,
/// `menos-de`, in either joining).
#[test]
fn joined_heads_read_like_the_spaced_forms() {
    use QueryComparisonOp::Range;
    check(&[
        ("less-than 3 hours after today", Range, Some("2026-07-14T00:00"), Some("2026-07-14T03:00")),
        ("less\u{2060}than 3 hours after today", Range, Some("2026-07-14T00:00"), Some("2026-07-14T03:00")),
        ("menos-de 3 horas después de hoy", Range, Some("2026-07-14T00:00"), Some("2026-07-14T03:00")),
        ("menos\u{2060}de 3 horas después de hoy", Range, Some("2026-07-14T00:00"), Some("2026-07-14T03:00")),
    ]);
}

/// A spelled count fills the look-back window, so a joined negation
/// (`no-less`, `no<U+2060>less`, `no-menos`, `no<U+2060>menos`) must
/// still reach the grammar: without it the plain head reads the
/// opposite bound.
#[test]
fn joined_negations_reach_the_grammar_with_spelled_counts() {
    use QueryComparisonOp::Gte;
    check(&[
        ("no-less than twenty five hours after today", Gte, Some("2026-07-15T01:00"), None),
        ("no\u{2060}less than twenty five hours after today", Gte, Some("2026-07-15T01:00"), None),
        ("no less-than twenty five hours after today", Gte, Some("2026-07-15T01:00"), None),
        ("no-less-than twenty five hours after today", Gte, Some("2026-07-15T01:00"), None),
        ("no\u{2060}less\u{2060}than twenty five hours after today", Gte, Some("2026-07-15T01:00"), None),
        ("no-less\u{2060}than twenty five hours after today", Gte, Some("2026-07-15T01:00"), None),
        ("no\u{2060}less-than twenty five hours after today", Gte, Some("2026-07-15T01:00"), None),
        ("not-less-than twenty five hours after today", Gte, Some("2026-07-15T01:00"), None),
        ("not\u{2060}less than twenty five hours after today", Gte, Some("2026-07-15T01:00"), None),
        ("no-menos de tres horas después de hoy", Gte, Some("2026-07-14T03:00"), None),
        ("no\u{2060}menos de tres horas después de hoy", Gte, Some("2026-07-14T03:00"), None),
        ("no menos-de tres horas después de hoy", Gte, Some("2026-07-14T03:00"), None),
        ("no-menos-de tres horas después de hoy", Gte, Some("2026-07-14T03:00"), None),
        ("no\u{2060}menos\u{2060}de tres horas después de hoy", Gte, Some("2026-07-14T03:00"), None),
        ("no-menos\u{2060}de tres horas después de hoy", Gte, Some("2026-07-14T03:00"), None),
        ("no\u{2060}menos-de tres horas después de hoy", Gte, Some("2026-07-14T03:00"), None),
    ]);
}

#[test]
fn negated_less_than_includes_the_shifted_instant_and_later_times() {
    use QueryComparisonOp::Gte;
    check(&[
        ("no less than 3 hours after today", Gte, Some("2026-07-14T03:00"), None),
        ("no less than twenty five hours after today", Gte, Some("2026-07-15T01:00"), None),
        ("no less than 3 business days after today", Gte, Some("2026-07-17T00:00"), None),
        ("not less than 30 minutes after tomorrow", Gte, Some("2026-07-15T00:30"), None),
        ("no-less than 90 seconds after today", Gte, Some("2026-07-14T00:01:30"), None),
        // A WORD JOINER, BOM or ZERO WIDTH SPACE between the negation
        // and `less` reads like the space it replaces.
        ("no\u{2060}less than 3 hours after today", Gte, Some("2026-07-14T03:00"), None),
        ("no\u{feff}less than 3 hours after today", Gte, Some("2026-07-14T03:00"), None),
        ("no\u{200b}less than 3 hours after today", Gte, Some("2026-07-14T03:00"), None),
        ("not\u{2060}less than 3 hours after today", Gte, Some("2026-07-14T03:00"), None),
        ("not\u{200b}less than 3 hours after today", Gte, Some("2026-07-14T03:00"), None),
        // A hyphen in the second gap, as in the first: `no less-than`,
        // `no-less-than`.
        ("no less-than 3 hours after today", Gte, Some("2026-07-14T03:00"), None),
        ("no-less-than 3 hours after today", Gte, Some("2026-07-14T03:00"), None),
        ("not less-than 3 hours after today", Gte, Some("2026-07-14T03:00"), None),
        ("not-less-than 3 hours after today", Gte, Some("2026-07-14T03:00"), None),
        ("no less-than 3 days after today", Gte, Some("2026-07-17T00:00"), None),
        // A separator in the comparator gap too, alone or beside the
        // hyphen of the other gap: `no less<U+2060>than`,
        // `no-less<U+2060>than`.
        ("no\u{2060}less\u{2060}than 3 hours after today", Gte, Some("2026-07-14T03:00"), None),
        ("no\u{feff}less\u{feff}than 3 hours after today", Gte, Some("2026-07-14T03:00"), None),
        ("no\u{200b}less\u{200b}than 3 hours after today", Gte, Some("2026-07-14T03:00"), None),
        ("not\u{2060}less\u{2060}than 3 hours after today", Gte, Some("2026-07-14T03:00"), None),
        ("no-less\u{2060}than 3 hours after today", Gte, Some("2026-07-14T03:00"), None),
        ("not-less\u{2060}than 3 hours after today", Gte, Some("2026-07-14T03:00"), None),
        ("no\u{2060}less-than 3 hours after today", Gte, Some("2026-07-14T03:00"), None),
        ("no menos de 3 horas después de hoy", Gte, Some("2026-07-14T03:00"), None),
        ("no menos de tres horas después de hoy", Gte, Some("2026-07-14T03:00"), None),
        ("no menos de 3 horas después de navidad", Gte, Some("2026-12-25T03:00"), None),
        // The same joinings in Spanish: separators and the second hyphen.
        ("no\u{2060}menos de 3 horas después de hoy", Gte, Some("2026-07-14T03:00"), None),
        ("no\u{feff}menos de 3 horas después de hoy", Gte, Some("2026-07-14T03:00"), None),
        ("no\u{200b}menos de 3 horas después de hoy", Gte, Some("2026-07-14T03:00"), None),
        ("no menos-de 3 horas después de hoy", Gte, Some("2026-07-14T03:00"), None),
        ("no-menos-de 3 horas después de hoy", Gte, Some("2026-07-14T03:00"), None),
        ("no menos-de tres horas después de hoy", Gte, Some("2026-07-14T03:00"), None),
        // A separator in the comparator gap too, alone or beside the
        // hyphen of the other gap: `no menos<U+2060>de`,
        // `no menos-de` joined at the negation.
        ("no\u{2060}menos\u{2060}de 3 horas después de hoy", Gte, Some("2026-07-14T03:00"), None),
        ("no\u{feff}menos\u{feff}de 3 horas después de hoy", Gte, Some("2026-07-14T03:00"), None),
        ("no\u{200b}menos\u{200b}de 3 horas después de hoy", Gte, Some("2026-07-14T03:00"), None),
        ("no\u{2060}menos-de 3 horas después de hoy", Gte, Some("2026-07-14T03:00"), None),
        ("no-menos\u{2060}de 3 horas después de hoy", Gte, Some("2026-07-14T03:00"), None),
    ]);
}

/// The Dutch reading takes no separator or hyphen joinings; it stays
/// the spaced lower bound it was.
#[test]
fn dutch_negated_less_than_keeps_its_lower_bound() {
    use QueryComparisonOp::Gte;
    let analyzer = analyzer("nl");
    assert_eq!(
        rows(&analyzer, "niet minder dan 3 uur na vandaag"),
        (
            vec![("niet minder dan 3 uur na vandaag".to_owned(), Gte, Some(local("2026-07-14T03:00")), None)],
            String::new()
        )
    );
}

/// The profile API runs the same pipeline: each comparator-gap joining
/// is one Since-bound filter over the whole query there too, and the
/// spaced and hyphen-only controls read the same.
#[test]
fn profile_reads_comparator_gap_joinings() {
    use turbo_analysis_layers::Relation;
    use turbo_query::QueryAnalysisProfile;

    let profile = QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap());
    for (query, start) in [
        ("no\u{2060}less\u{2060}than 3 hours after today", "2026-07-14T03:00"),
        ("no-less\u{2060}than 3 hours after today", "2026-07-14T03:00"),
        ("not-less\u{2060}than 3 hours after today", "2026-07-14T03:00"),
        ("no\u{2060}menos\u{2060}de 3 horas después de hoy", "2026-07-14T03:00"),
        ("no\u{2060}menos-de 3 horas después de hoy", "2026-07-14T03:00"),
        ("no-menos\u{2060}de 3 horas después de hoy", "2026-07-14T03:00"),
        // Controls: spaced heads and the single-gap joinings.
        ("no less than 3 hours after today", "2026-07-14T03:00"),
        ("no-less-than 3 hours after today", "2026-07-14T03:00"),
        ("no menos de 3 horas después de hoy", "2026-07-14T03:00"),
    ] {
        let analysis = profile.analyze(query).unwrap();
        let temporals: Vec<_> = analysis.temporal_filters().collect();
        let [(filter, t)] = temporals.as_slice() else { panic!("{query}: {temporals:?}") };
        assert_eq!(&query[filter.span.range()], query, "{query:?}");
        assert_eq!(filter.surface, query, "{query:?}");
        assert_eq!(t.start_epoch_seconds, Some(local(start)), "{query:?}");
        assert_eq!(t.end_epoch_seconds, None, "{query:?}");
        assert_eq!(t.modifier.relation, Relation::Since, "{query:?}");
    }
}
