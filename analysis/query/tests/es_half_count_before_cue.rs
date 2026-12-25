//! A Spanish length whose count carries a half, right before a relation
//! cue: `1 y media semanas después de hoy`, `1 y media horas después de
//! las 3`, `1 hora y media después de las 3`, `media hora después de las
//! 3`. The cue moves that length as it moves `3 semanas` or `3 horas`,
//! so the query reads the phrase in one time window. Cut before the cue,
//! the day forms read as a length plus a bound on the day, unlike their
//! decimal forms, and the hour forms gave two overlapping time mentions,
//! which the analyzer returned as an error.

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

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

fn profile(language: &str) -> QueryAnalysisProfile {
    QueryAnalysisProfile::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each filter of `query` as its surface, comparison and bounds, with
/// the free text left over.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap_or_else(|e| panic!("{query:?}: {e:?}"));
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

/// A count and a half of weeks or fortnights before a cue reads as its
/// decimal form does: the same comparisons and bounds, and either no
/// filter or the decimal form's filters, the one holding the count
/// running with its cue to the end of the query. That is one filter over
/// the whole query, including in a range from another day by a fraction
/// of a week: a whole-hour fraction bounds the day range at its instant
/// (#4555), so `de hoy a 1 y media semanas después de ayer` reads the
/// full range to the end of the hour it lands in, as `de hoy a 1,5
/// semanas después de ayer` does, while one and a half fortnights are
/// three whole weeks and bound the range to the end of their day.
#[test]
fn a_count_and_a_half_before_a_cue_reads_as_its_decimal() {
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for template in [
            "{} semanas después de hoy",
            "{} semana después de hoy",
            "{} semanas antes de ayer",
            "{} semanas a partir de hoy",
            "de hoy a {} semanas después de ayer",
            "{} quincenas después de hoy",
            "{} quincenas antes de ayer",
            "de hoy a {} quincenas después de ayer",
        ] {
            let (query, twin) = (template.replace("{}", "1 y media"), template.replace("{}", "1,5"));
            let (got, free) = rows(&analyzer, &query);
            let (want, twin_free) = rows(&analyzer, &twin);
            let bounds = |r: &[Row]| r.iter().map(|&(_, op, s, e)| (op, s, e)).collect::<Vec<_>>();
            let surfaces = |r: &[Row]| r.iter().map(|row| row.0.replace("1,5", "1 y media")).collect::<Vec<_>>();
            let whole = got.is_empty()
                || (surfaces(&got) == surfaces(&want)
                    && free == twin_free
                    && got.iter().any(|row| row.0.contains("1 y media") && query.ends_with(row.0.as_str())));
            if bounds(&got) != bounds(&want) || !whole {
                failures.push(format!(
                    "{language} {query:?}:\n   got {got:?}, free {free:?}\n  want the bounds of {twin:?}: {want:?}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A fortnight is two weeks, so one and a half of them move a day by
/// three weeks: 2026-08-04 from 2026-07-14.
#[test]
fn a_fortnight_and_a_half_after_today_is_three_weeks_later() {
    for language in ["en", "es"] {
        let query = "1 y media quincenas después de hoy";
        let want = (
            query.to_owned(),
            QueryComparisonOp::Range,
            Some(local("2026-08-04T00:00")),
            Some(local("2026-08-05T00:00")),
        );
        assert_eq!(rows(&analyzer(language), query), (vec![want], String::new()), "{language}");
    }
}

/// An hour length with a half before a cue analyzes in every profile and
/// both analyzers. Each of these returned `time mentions in text order,
/// not overlapping` in a profile that reads Spanish.
#[test]
fn an_hour_length_with_a_half_before_a_cue_is_no_error() {
    let mut failures = Vec::new();
    for language in ["en", "es", "nl"] {
        let (one, profile) = (analyzer(language), profile(language));
        for query in [
            "1 hora y media después de las 3",
            "una hora y media después de las 3",
            "3 horas y media después de las 3",
            "1 y media horas después de las 3",
            "1 y media horas después de hoy",
            "lunes a viernes media hora después de las 3",
            "del lunes al viernes media hora después de las 3",
            "del lunes al viernes y media hora después de las 3",
            "del lunes al viernes 1 hora y media después de las 3",
            "hoy y media hora después de las 3",
            "lunes y martes media hora después de las 3",
            "de 1 a 3 y media horas después de las 3",
        ] {
            if let Err(e) = one.analyze(query) {
                failures.push(format!("{language} one pass {query:?}: {e:?}"));
            }
            if let Err(e) = profile.analyze(query) {
                failures.push(format!("{language} profile {query:?}: {e:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A length in hours with `después de`, `antes de` or `a partir de` a
/// clock moves the clock, as `1 hora después de las 3` does: `1 hora y
/// media después de las 3` is 04:30, in every spelling of the hour and a
/// half, and no length reads from now beside a clock of its own. A day
/// range before the length keeps its filter.
#[test]
fn an_hour_and_a_half_before_a_cue_reads_in_one_window() {
    let analyzer = analyzer("es");
    let hour_from = |seconds: i64| (Some(seconds), Some(seconds + 3600));
    for (query, want) in [
        ("1 hora y media después de las 3", vec![("1 hora y media después de las 3", hour_from(16_200))]),
        ("1 y media horas después de las 3", vec![("1 y media horas después de las 3", hour_from(16_200))]),
        ("una y media horas después de las 3", vec![("una y media horas después de las 3", hour_from(16_200))]),
        ("1 hora y media antes de las 3", vec![("1 hora y media antes de las 3", hour_from(5_400))]),
        (
            "lunes a viernes media hora después de las 3",
            vec![
                ("lunes a viernes", (Some(local("2026-07-13T00:00")), Some(local("2026-07-18T00:00")))),
                ("media hora después de las 3", hour_from(12_600)),
            ],
        ),
    ] {
        let (got, free) = rows(&analyzer, query);
        let want =
            want.into_iter().map(|(s, (a, b))| (s.to_owned(), QueryComparisonOp::Range, a, b)).collect::<Vec<_>>();
        assert_eq!((got, free), (want, String::new()), "{query:?}");
    }
    // `a partir de` moves the clock too, as `1 hora a partir de las 3` does.
    let (got, free) = rows(&analyzer, "1 y media horas a partir de las 3");
    let (start, end) = hour_from(16_200);
    let want = vec![("1 y media horas a partir de las 3".to_owned(), QueryComparisonOp::Range, start, end)];
    assert_eq!((got, free), (want, String::new()));
}
