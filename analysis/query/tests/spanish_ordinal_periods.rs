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

/// The one temporal filter of a single-filter plan, as surface,
/// comparison, start, end and free text.
type Reading<'a> = (&'a str, QueryComparisonOp, Option<i64>, Option<i64>, &'a str);

fn read_free(plan: &OnePassQueryPlan) -> Option<Reading<'_>> {
    let [f] = plan.filters.as_slice() else { return None };
    let StructuredFilterPayload::Temporal(t) = &f.payload else { return None };
    Some((f.surface.as_str(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds, plan.free_text.as_str()))
}

/// A feminine ordinal before `de <month>` is an ellipsis (`la primera
/// [semana] de julio`), not the day: the month reads as the bare month
/// does and the ordinal stays free text.
#[test]
fn a_feminine_ordinal_before_de_month_is_no_day() {
    let rows: &[(&str, &str, &str)] = &[
        ("la primera de julio", "julio", "primera"),
        ("la tercera de mayo", "mayo", "tercera"),
        ("tercera de julio", "julio", "tercera"),
    ];
    let mut misses = Vec::new();
    for lang in PROFILES {
        let analyzer = analyzer(lang);
        for &(query, month, ordinal) in rows {
            let twin = analyzer.analyze(month).unwrap();
            let plan = analyzer.analyze(query).unwrap();
            let same = match (read_free(&plan), read_free(&twin)) {
                (Some((ps, pop, pst, pen, _)), Some((ts, top, tst, ten, _))) => {
                    ps == ts && pop == top && pst == tst && pen == ten
                }
                _ => false,
            };
            let kept = plan.free_text.split_whitespace().any(|w| w == ordinal);
            if !same || !kept {
                misses.push(format!("{lang} {query:?}: {}", shown(&plan)));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// `el primero de julio` reads as `el 1 de julio` does: the first day.
#[test]
fn el_primero_de_month_reads_the_first_day() {
    let rows: &[(&str, &str)] = &[("el primero de julio", "el 1 de julio"), ("primero de julio", "1 de julio")];
    let mut misses = Vec::new();
    for lang in PROFILES {
        let analyzer = analyzer(lang);
        for &(query, twin_query) in rows {
            let plan = analyzer.analyze(query).unwrap();
            let twin = analyzer.analyze(twin_query).unwrap();
            let day = (Range, Some(local("2027-07-01T00:00")), Some(local("2027-07-02T00:00")));
            let twin_ok = matches!(read_free(&twin), Some((_, op, s, e, _)) if (op, s, e) == day);
            let ok = twin_ok
                && matches!(read_free(&plan), Some((surface, op, s, e, free)) if {
                    surface == "primero de julio" && (op, s, e) == day && free == twin.free_text
                });
            if !ok {
                misses.push(format!("{lang} {query:?}: {} twin {}", shown(&plan), shown(&twin)));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A bare ordinal quarter reads like a bare ordinal half: the quarter
/// of the ordinal, with or without its article.
#[test]
fn a_bare_ordinal_quarter_reads_like_a_bare_half() {
    let rows: &[(&str, &str, &str)] = &[
        ("primer trimestre", "2027-01-01T00:00", "2027-04-01T00:00"),
        ("segundo trimestre", "2027-04-01T00:00", "2027-07-01T00:00"),
        ("tercer trimestre", "2026-07-01T00:00", "2026-10-01T00:00"),
    ];
    let mut misses = Vec::new();
    for lang in PROFILES {
        let analyzer = analyzer(lang);
        for &(query, start, end) in rows {
            let plan = analyzer.analyze(query).unwrap();
            if read(&plan) != Some((query, Range, Some(local(start)), Some(local(end)))) {
                misses.push(format!("{lang} {query:?}: {}", shown(&plan)));
            }
        }
        // With its article, as `el primer semestre` reads: the same
        // quarter, and whatever free text the twin article leaves.
        let twin = analyzer.analyze("el primer semestre").unwrap();
        let plan = analyzer.analyze("el primer trimestre").unwrap();
        let want = Some(local("2027-01-01T00:00"));
        let end = Some(local("2027-04-01T00:00"));
        if read_free(&plan) != Some(("primer trimestre", Range, want, end, twin.free_text.as_str())) {
            misses.push(format!("{lang} \"el primer trimestre\": {}", shown(&plan)));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
