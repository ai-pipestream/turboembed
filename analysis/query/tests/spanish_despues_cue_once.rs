//! A `después` belongs to one Spanish mention: the move it makes with
//! the point after it (`3 horas después de hoy`, `más de 3 días después
//! de hace 2 días`), or the bound at a point the length does not move
//! (`después de las 5`). No two filters share a word. Both default
//! profiles read them the same way.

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
    // A move in hours from today is one mention from now, and a day
    // already moved (`hace 2 días`) is moved again, so `después` there
    // cues nothing after it. Days from a clock with no date name no day,
    // so the length and the bound read apart.
    let from_today = |surface| (surface, surface, Range, Some("2026-07-14T03:00"), Some("2026-07-14T04:00"));
    let length = |surface, value| (surface, value, Gt, None, None);
    let after_5 = |surface| (surface, surface, Gt, Some("1970-01-01T05:00"), None);
    let moved = |surface| (surface, surface, Gte, Some("2026-07-16T00:00"), None);
    check(&[
        ("3 horas después de hoy", &[from_today("3 horas después de hoy")]),
        ("3 horas despues de hoy", &[from_today("3 horas despues de hoy")]),
        ("3 horas después\nde hoy", &[from_today("3 horas después\nde hoy")]),
        ("más de 3 días después de las 5", &[length("más de 3 días", "3 días"), after_5("después de las 5")]),
        ("mas de 3 dias despues de las 5", &[length("mas de 3 dias", "3 dias"), after_5("despues de las 5")]),
        ("más de 3 días después de hace 2 días", &[moved("más de 3 días después de hace 2 días")]),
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
