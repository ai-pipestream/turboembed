//! Spanish `desde el <día> al <día> de <mes>` reads as `desde <día> a <día>
//! de <mes>` does: one range from the first day to the end of the last
//! day, with the whole phrase as the surface and nothing left in free text,
//! in every default profile.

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
/// checking that each span covers its surface and no two spans overlap,
/// with the free text.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    for (i, a) in plan.filters.iter().enumerate() {
        assert_eq!(query.get(a.span.start as usize..a.span.end as usize), Some(a.surface.as_str()), "{query}: {a:?}");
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
/// year, as `del 1 al 3 de julio` does.
#[test]
fn desde_el_a_day_to_a_day_of_a_month_is_one_range() {
    let cases = [
        ("desde el 1 al 3 de julio", "desde el 1 al 3 de julio", "", "2026-07-01", "2026-07-04"),
        ("desde el 1 hasta el 3 de julio", "desde el 1 hasta el 3 de julio", "", "2026-07-01", "2026-07-04"),
        ("desde el 1 a 3 de julio", "desde el 1 a 3 de julio", "", "2026-07-01", "2026-07-04"),
        ("Desde El 10 Al 15 De Agosto", "Desde El 10 Al 15 De Agosto", "", "2026-08-10", "2026-08-16"),
        ("desde el uno al tres de julio", "desde el uno al tres de julio", "", "2026-07-01", "2026-07-04"),
        ("informes desde el 1 al 3 de julio", "desde el 1 al 3 de julio", "informes", "2026-07-01", "2026-07-04"),
        ("desde el 1 al 3 de julio de 2025", "desde el 1 al 3 de julio de 2025", "", "2025-07-01", "2025-07-04"),
        (
            "desde el 1 al treinta y uno de julio",
            "desde el 1 al treinta y uno de julio",
            "",
            "2026-07-01",
            "2026-08-01",
        ),
        ("desde el primero al 3 de julio", "desde el primero al 3 de julio", "", "2026-07-01", "2026-07-04"),
        ("desde el primero a 3 de julio", "desde el primero a 3 de julio", "", "2026-07-01", "2026-07-04"),
        (
            "desde el primero hasta el 3 de julio",
            "desde el primero hasta el 3 de julio",
            "",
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

/// `desde el` and `desde` give the same bounds.
#[test]
fn desde_el_reads_as_desde_does() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (with_article, bare) in [
            ("desde el 1 al 3 de julio", "desde 1 a 3 de julio"),
            ("desde el 20 al 25 de diciembre", "desde 20 a 25 de diciembre"),
        ] {
            let bounds = |query| {
                let (rows, free) = rows(&analyzer, query);
                (rows.into_iter().map(|r| (r.1, r.2, r.3)).collect::<Vec<_>>(), free)
            };
            assert_eq!(bounds(with_article), bounds(bare), "{language} {with_article:?}");
        }
    }
}

/// A last day that does not exist keeps the first day as the open bound
/// `desde` gives alone, whether or not the first day takes its article.
#[test]
fn desde_el_with_an_impossible_last_day_keeps_an_open_bound() {
    use QueryComparisonOp::Gte;
    // (query, surface, Spanish free text, English free text, kept day)
    let cases = [
        (
            "desde el 28 al 30 de febrero de 2028",
            "desde el 28",
            "30 febrero 2028",
            "al 30 de febrero de 2028",
            "2028-02-28",
        ),
        (
            "desde el 28 hasta el 30 de febrero de 2028",
            "desde el 28",
            "30 febrero 2028",
            "hasta el 30 de febrero de 2028",
            "2028-02-28",
        ),
        ("desde el 30 al 31 de junio", "desde el 30", "31 junio", "al 31 de junio", "2027-06-30"),
    ];
    let mut wrong = Vec::new();
    for (language, column) in [("es", 0), ("en", 1)] {
        let analyzer = analyzer(language);
        for (query, surface, es_free, en_free, kept) in cases {
            let free = [es_free, en_free][column];
            let row = (surface.to_owned(), Gte, Some(day(kept)), None);
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], free.to_owned()) {
                wrong.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: [{row:?}] free {free:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}
