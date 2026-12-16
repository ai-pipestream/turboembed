//! Spanish `del <día> hasta el <día> de <mes>` reads as `del <día> al <día>
//! de <mes>` does: one range from the first day to the end of the last
//! day, in the same year, with the whole phrase as the surface and neither
//! `del` nor the first day left in free text, in every default profile.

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
/// year, as `del 1 al 3 de julio` does, although `hasta el 3 de julio`
/// alone is a bound in 2027.
#[test]
fn a_day_until_el_a_day_of_a_month_is_one_range() {
    let cases = [
        ("del 1 hasta el 3 de julio", "del 1 hasta el 3 de julio", "", "2026-07-01", "2026-07-04"),
        ("de 1 hasta el 3 de julio", "de 1 hasta el 3 de julio", "", "2026-07-01", "2026-07-04"),
        ("desde 1 hasta el 3 de julio", "desde 1 hasta el 3 de julio", "", "2026-07-01", "2026-07-04"),
        ("1 hasta el 3 de julio", "1 hasta el 3 de julio", "", "2026-07-01", "2026-07-04"),
        ("DEL 1 HASTA EL 3 DE JULIO", "DEL 1 HASTA EL 3 DE JULIO", "", "2026-07-01", "2026-07-04"),
        ("del uno hasta el tres de julio", "del uno hasta el tres de julio", "", "2026-07-01", "2026-07-04"),
        ("del 1 hasta el 3 de julio de 2025", "del 1 hasta el 3 de julio de 2025", "", "2025-07-01", "2025-07-04"),
        ("reunión del 1 hasta el 3 de julio", "del 1 hasta el 3 de julio", "reunión", "2026-07-01", "2026-07-04"),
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

/// `hasta el` and `al` give the same bounds.
#[test]
fn hasta_el_reads_as_al_does() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (until, to) in [
            ("del 1 hasta el 3 de julio", "del 1 al 3 de julio"),
            ("de 20 hasta el 25 de diciembre", "de 20 a 25 de diciembre"),
        ] {
            let bounds = |query| {
                let (rows, free) = rows(&analyzer, query);
                (rows.into_iter().map(|r| (r.1, r.2, r.3)).collect::<Vec<_>>(), free)
            };
            assert_eq!(bounds(until), bounds(to), "{language} {until:?}");
        }
    }
}

/// Only `hasta` takes the article `el` before the second day; `a el`,
/// `al el`, `- el` and `~ el` do not form a day range.
#[test]
fn other_connectors_do_not_take_el() {
    let queries = [
        "desde 1 a el 3 de julio",
        "del 1 a el 3 de julio",
        "del 1 al el 3 de julio",
        "del 1 - el 3 de julio",
        "del 1 ~ el 3 de julio",
    ];
    let want =
        vec![("3 de julio".to_owned(), QueryComparisonOp::Range, Some(day("2027-07-03")), Some(day("2027-07-04")))];
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for query in queries {
            let (got, _) = rows(&analyzer, query);
            assert_eq!(got, want, "{language} {query:?}");
        }
    }
}
