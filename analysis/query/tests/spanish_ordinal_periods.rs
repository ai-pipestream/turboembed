//! A Spanish quarter or half named by an ordinal word (`el primer
//! trimestre de 2020`) reads whole in a query, alone, after a cue and as
//! either end of a range. Reference: Tuesday 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, OnePassQueryPlan, QueryComparisonOp, StructuredFilterPayload};

use QueryComparisonOp::{Gte, Lt, Range};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// The one temporal filter of a plan with no free text left, as surface,
/// comparison, start and end.
fn read(plan: &OnePassQueryPlan) -> Option<(&str, QueryComparisonOp, Option<i64>, Option<i64>)> {
    let [f] = plan.filters.as_slice() else { return None };
    let StructuredFilterPayload::Temporal(t) = &f.payload else { return None };
    plan.free_text.is_empty().then_some((f.surface.as_str(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
}

fn shown(plan: &OnePassQueryPlan) -> String {
    let filters: Vec<_> = plan.filters.iter().map(|f| (f.surface.as_str(), f.comparison)).collect();
    format!("{filters:?} free {:?}", plan.free_text)
}

const PROFILES: [&str; 3] = ["es", "en", "nl"];

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

#[test]
fn an_ordinal_quarter_or_half_reads_whole() {
    let rows: &[(&str, QueryComparisonOp, Option<&str>, Option<&str>)] = &[
        ("el primer trimestre de 2020", Range, Some("2020-01-01T00:00"), Some("2020-04-01T00:00")),
        ("primer trimestre de 2020", Range, Some("2020-01-01T00:00"), Some("2020-04-01T00:00")),
        ("el tercer trimestre de 2020", Range, Some("2020-07-01T00:00"), Some("2020-10-01T00:00")),
        ("Primer Trimestre de 2020", Range, Some("2020-01-01T00:00"), Some("2020-04-01T00:00")),
        ("desde el primer trimestre de 2020", Gte, Some("2020-01-01T00:00"), None),
        // `hasta` takes in the period it names, as `until` does (#4211).
        ("hasta el tercer trimestre de 2020", Lt, None, Some("2020-10-01T00:00")),
    ];
    let mut misses = Vec::new();
    for lang in PROFILES {
        let analyzer = analyzer(lang);
        for &(query, op, start, end) in rows {
            let plan = analyzer.analyze(query).unwrap();
            if read(&plan) != Some((query, op, start.map(local), end.map(local))) {
                misses.push(format!("{lang} {query:?}: {}", shown(&plan)));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A range between two ordinal quarters or halves is one range over the
/// whole phrase from the start of the first. It ends where the same range
/// written in English ends, so the two languages share one end rule.
#[test]
fn a_range_between_ordinal_quarters_is_one_range() {
    let rows: &[(&str, &str, &str)] = &[
        (
            "desde el primer trimestre de 2020 hasta el segundo trimestre de 2020",
            "2020-01-01T00:00",
            "from the first quarter of 2020 to the second quarter of 2020",
        ),
        (
            "desde el segundo trimestre de 2020 hasta el tercer trimestre de 2020",
            "2020-04-01T00:00",
            "from the second quarter of 2020 to the third quarter of 2020",
        ),
        (
            "entre el primer trimestre de 2020 y el segundo trimestre de 2020",
            "2020-01-01T00:00",
            "between the first quarter of 2020 and the second quarter of 2020",
        ),
        (
            "desde el primer semestre de 2020 hasta el segundo semestre de 2020",
            "2020-01-01T00:00",
            "from the first half of 2020 to the second half of 2020",
        ),
        (
            "desde el primer trimestre de 2020\nhasta el segundo trimestre de 2020",
            "2020-01-01T00:00",
            "from the first quarter of 2020 to the second quarter of 2020",
        ),
    ];
    let mut misses = Vec::new();
    for lang in PROFILES {
        let analyzer = analyzer(lang);
        for &(query, start, english) in rows {
            let twin = analyzer.analyze(english).unwrap();
            let Some((_, Range, Some(_), Some(end))) = read(&twin) else {
                misses.push(format!("{lang} {english:?}: {}", shown(&twin)));
                continue;
            };
            let plan = analyzer.analyze(query).unwrap();
            if read(&plan) != Some((query, Range, Some(local(start)), Some(end))) {
                misses.push(format!("{lang} {query:?}: {}", shown(&plan)));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
