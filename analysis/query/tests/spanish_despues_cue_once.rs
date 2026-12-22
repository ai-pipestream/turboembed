//! A `después` that ends one Spanish mention (`3 horas después`, `más de
//! 3 días después`) belongs to it, and the point after it (`de hoy`, `de
//! las 5`, `de hace 2 días`) is read without it, so no two filters share
//! a word. Both default profiles read them the same way.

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

type Row = (String, String, QueryComparisonOp, Option<i64>, Option<i64>);
type Want<'a> = (&'a str, &'a str, QueryComparisonOp, Option<&'a str>, Option<&'a str>);

/// Each temporal filter of `query` as its surface, value, comparison and
/// bounds.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<Row> {
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
            (
                filter.surface.clone(),
                query[filter.value_span.range()].to_owned(),
                filter.comparison,
                t.start_epoch_seconds,
                t.end_epoch_seconds,
            )
        })
        .collect()
}

fn check(want: &[(&str, &[Want<'_>])]) {
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for &(query, filters) in want {
            let want: Vec<Row> = filters
                .iter()
                .map(|&(surface, value, op, start, end)| {
                    (surface.to_owned(), value.to_owned(), op, start.map(local), end.map(local))
                })
                .collect();
            let got = rows(&analyzer, query);
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn the_point_after_a_mention_ending_in_despues_is_read_on_its_own() {
    use QueryComparisonOp::{Gt, Gte, Range};
    const LAS_5: Want<'static> = ("5", "5", Range, Some("1970-01-01T05:00"), Some("1970-01-01T06:00"));
    // A length of hours after a day is one moved point: the despues is part
    // of it, not the cue of a second mention.
    let moved = |surface| (surface, surface, Range, Some("2026-07-14T03:00"), Some("2026-07-14T04:00"));
    // Days after a clock name no day to move from, so `más de 3 días
    // después` counts from today and the hour is read on its own.
    let more_than_3_days = |surface, value| (surface, value, Gte, Some("2026-07-18T00:00"), None);
    let hace_2 = "más de 3 días después de hace 2 días";
    check(&[
        ("3 horas después de hoy", &[moved("3 horas después de hoy")]),
        ("3 horas despues de hoy", &[moved("3 horas despues de hoy")]),
        ("3 horas después\nde hoy", &[moved("3 horas después\nde hoy")]),
        ("más de 3 días después de las 5", &[more_than_3_days("más de 3 días después", "3 días"), LAS_5]),
        ("mas de 3 dias despues de las 5", &[more_than_3_days("mas de 3 dias despues", "3 dias"), LAS_5]),
        (hace_2, &[(hace_2, hace_2, Gt, Some("2026-07-15T00:00"), None)]),
    ]);
}

/// No two filters of these share a byte, whatever the unit, the point,
/// the accents, the case or the separator, and the English forms keep
/// their filters apart too.
#[test]
fn no_two_filters_share_a_byte() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for query in [
            "3 horas después de hoy",
            "3 minutos después de hoy",
            "3 HORAS DESPUÉS DE HOY",
            "3 horas después, de hoy",
            "3 horas después\nde hoy",
            "3 horas despue\u{0301}s de hoy",
            "más de 3 días después de las 5",
            "más de 3 días después de las 5 pm",
            "más de 2 semanas después de las 15:00",
            "MAS DE 3 DIAS DESPUES DE LAS 5",
            "más de 3 días después, de las 5",
            "más de 3 días después\nde las 5",
            "menos de 3 días después de las 5",
            "más de 3 días después de hace 2 días",
            "más de 3 horas después de hace 2 días",
            "3 horas después de 2026-07-20",
            "more than 3 days after 5 pm",
            "more than 3 days after 2 days ago",
            "3 hours after today",
        ] {
            let plan = analyzer.analyze(query).unwrap();
            for (i, a) in plan.filters.iter().enumerate() {
                for b in &plan.filters[i + 1..] {
                    let (a, b) = (a.span.range(), b.span.range());
                    assert!(a.end <= b.start || b.end <= a.start, "{language} {query:?}: {:?}", plan.filters);
                }
            }
        }
    }
}
