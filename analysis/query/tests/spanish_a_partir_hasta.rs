//! Spanish `a partir de <día> hasta <día>` reads as `desde <día> hasta
//! <día>` does: one range from the start day to the end of the end day,
//! with the whole phrase as the surface and nothing left in free text, in
//! both default profiles.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn day(s: &str) -> i64 {
    DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds()
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each temporal filter as (surface, comparison, start, end), after
/// checking that no two filter spans overlap, with the free text.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    for (i, a) in plan.filters.iter().enumerate() {
        for b in &plan.filters[i + 1..] {
            assert!(a.span.end <= b.span.start || b.span.end <= a.span.start, "{query}: {a:?} overlaps {b:?}");
        }
    }
    let rows = plan
        .filters
        .iter()
        .map(|f| {
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
            (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

/// The reference is Tuesday 2026-07-14: `el viernes` is 2026-07-17 and
/// `el lunes`, in the reference week, 2026-07-13. May is past, so `mayo
/// hasta junio` is next year's, as `desde mayo hasta junio` is.
#[test]
fn a_partir_de_a_day_until_a_day_is_one_range() {
    let cases = [
        ("a partir de hoy hasta el viernes", "2026-07-14", "2026-07-18"),
        ("a partir del lunes hasta el viernes", "2026-07-13", "2026-07-18"),
        ("A PARTIR DE HOY HASTA EL VIERNES", "2026-07-14", "2026-07-18"),
        ("a partir de mañana hasta el viernes", "2026-07-15", "2026-07-18"),
        ("a partir de hoy hasta mañana", "2026-07-14", "2026-07-16"),
        ("a partir del 1 de agosto hasta el 15 de agosto", "2026-08-01", "2026-08-16"),
        ("a partir de mayo hasta junio", "2027-05-01", "2027-07-01"),
    ];
    let mut wrong = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, start, end) in cases {
            let row = (query.to_owned(), QueryComparisonOp::Range, Some(day(start)), Some(day(end)));
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], String::new()) {
                wrong.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: [{row:?}]"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// `a partir de` and `desde` give the same bounds, and the words around
/// the range stay free text.
#[test]
fn a_partir_reads_as_desde_does() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (from, since) in [
            ("a partir de hoy hasta el viernes", "desde hoy hasta el viernes"),
            ("a partir del lunes hasta el viernes", "desde el lunes hasta el viernes"),
            ("informes a partir de hoy hasta el viernes", "informes desde hoy hasta el viernes"),
        ] {
            let bounds = |query| {
                let (rows, free) = rows(&analyzer, query);
                (rows.into_iter().map(|r| (r.1, r.2, r.3)).collect::<Vec<_>>(), free)
            };
            assert_eq!(bounds(from), bounds(since), "{language} {from:?}");
        }
    }
}

/// A full-date range with a clock after it stays whole: the surface starts
/// at `a partir`, `partir` stays out of free text, and the bounds and free
/// text match the `desde` reading.
#[test]
fn a_partir_de_a_date_until_a_date_with_a_clock_reads_as_desde_does() {
    let mut wrong = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (from, since) in [
            (
                "a partir del 1 de julio hasta el 3 de julio de 2027 a las 5",
                "desde el 1 de julio hasta el 3 de julio de 2027 a las 5",
            ),
            (
                "a partir del 1 de julio hasta el 3 de julio de 2027 a las 17h",
                "desde el 1 de julio hasta el 3 de julio de 2027 a las 17h",
            ),
            (
                "a partir del 30 de diciembre hasta el 2 de enero de 2027 a las 5",
                "desde el 30 de diciembre hasta el 2 de enero de 2027 a las 5",
            ),
        ] {
            let bounds = |query| {
                let (rows, free) = rows(&analyzer, query);
                (rows.iter().map(|r| (r.1, r.2, r.3)).collect::<Vec<_>>(), free, rows)
            };
            let (got, free, rows) = bounds(from);
            let (want, want_free, _) = bounds(since);
            if (&got, &free) != (&want, &want_free) || !rows.iter().any(|r| r.0.starts_with("a partir del")) {
                wrong.push(format!(
                    "{language} {from:?}\n  got:  {rows:?} free {free:?}\n  want: {want:?} free {want_free:?}"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}
