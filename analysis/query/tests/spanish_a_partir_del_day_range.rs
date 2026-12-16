//! Spanish `a partir del <día> al <día> de <mes>` reads as `desde <día> a
//! <día> de <mes>` does: one range from the first day to the end of the
//! last day, with the whole phrase as the surface and no `partir` left in
//! free text, in every default profile.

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

/// The reference is 2026-07-14. A yearless day range keeps the reference
/// year, as `desde 1 a 3 de julio` does.
#[test]
fn a_partir_del_a_day_to_a_day_of_a_month_is_one_range() {
    let cases = [
        ("a partir del 1 al 3 de julio", "a partir del 1 al 3 de julio", "", "2026-07-01", "2026-07-04"),
        ("a partir de 1 a 3 de julio", "a partir de 1 a 3 de julio", "", "2026-07-01", "2026-07-04"),
        ("a partir del 1 hasta el 3 de julio", "a partir del 1 hasta el 3 de julio", "", "2026-07-01", "2026-07-04"),
        ("a partir del 1 hasta 3 de julio", "a partir del 1 hasta 3 de julio", "", "2026-07-01", "2026-07-04"),
        ("A Partir Del 10 Al 15 De Agosto", "A Partir Del 10 Al 15 De Agosto", "", "2026-08-10", "2026-08-16"),
        ("a partir del uno al tres de julio", "a partir del uno al tres de julio", "", "2026-07-01", "2026-07-04"),
        (
            "informes a partir del 1 al 3 de julio",
            "a partir del 1 al 3 de julio",
            "informes",
            "2026-07-01",
            "2026-07-04",
        ),
    ];
    let mut wrong = Vec::new();
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (query, surface, free, start, end) in cases {
            let row = (surface.to_owned(), QueryComparisonOp::Range, Some(day(start)), Some(day(end)));
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], free.to_owned()) {
                wrong.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: [{row:?}] free {free:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// `a partir del` and `desde` give the same bounds.
#[test]
fn a_partir_del_reads_as_desde_does() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (a_partir, desde) in [
            ("a partir del 1 al 3 de julio", "desde 1 a 3 de julio"),
            ("a partir del 20 al 25 de diciembre", "desde 20 a 25 de diciembre"),
        ] {
            let bounds = |query| {
                let (rows, free) = rows(&analyzer, query);
                (rows.into_iter().map(|r| (r.1, r.2, r.3)).collect::<Vec<_>>(), free)
            };
            assert_eq!(bounds(a_partir), bounds(desde), "{language} {a_partir:?}");
        }
    }
}

/// A clock after the range leaves the range whole: the surface starts at
/// `a partir`, `partir` stays out of free text, and the bounds and free
/// text match the `desde` reading.
#[test]
fn a_partir_del_a_day_range_with_a_clock_reads_as_desde_does() {
    let mut wrong = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (a_partir, desde) in [
            ("a partir del 1 al 3 de julio a las 5", "desde 1 a 3 de julio a las 5"),
            ("a partir del 1 al 3 de enero a las 17h", "desde 1 a 3 de enero a las 17h"),
        ] {
            let bounds = |query| {
                let (rows, free) = rows(&analyzer, query);
                (rows.iter().map(|r| (r.1, r.2, r.3)).collect::<Vec<_>>(), free, rows)
            };
            let (got, free, rows) = bounds(a_partir);
            let (want, want_free, _) = bounds(desde);
            if (&got, &free) != (&want, &want_free) || !rows.iter().any(|r| r.0.starts_with("a partir del")) {
                wrong.push(format!(
                    "{language} {a_partir:?}\n  got:  {rows:?} free {free:?}\n  want: {want:?} free {want_free:?}"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}
