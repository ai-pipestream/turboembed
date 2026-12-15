//! A comparison head before `a partir de <día> hasta <día>` stays a
//! duration beside the whole range, as it does before `desde <día> hasta
//! <día>`, and never takes the start of the range for a move. Nothing
//! lands in free text, in both default profiles.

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

/// The reference is Tuesday 2026-07-14, so the Monday to Friday range is
/// 2026-07-13 to 2026-07-18, as the `desde` form reads, whatever the
/// connector between the days.
#[test]
fn a_head_before_an_a_partir_day_range_stays_a_duration_beside_it() {
    use QueryComparisonOp::{Gt, Gte, Lt};
    let mut wrong = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, head, op, range) in [
            ("menos de 3 días a partir del lunes hasta el viernes", "menos de 3 días", Lt, "hasta el viernes"),
            ("más de 3 días a partir del lunes hasta el viernes", "más de 3 días", Gt, "hasta el viernes"),
            ("no menos de 3 días a partir del lunes hasta el viernes", "no menos de 3 días", Gte, "hasta el viernes"),
            ("menos de 3 días a partir del lunes ~ el viernes", "menos de 3 días", Lt, "~ el viernes"),
            ("menos de 3 días a partir del lunes - el viernes", "menos de 3 días", Lt, "- el viernes"),
            ("menos de 3 días a partir del lunes al viernes", "menos de 3 días", Lt, "al viernes"),
            ("menos de 3 días a partir del lunes a el viernes", "menos de 3 días", Lt, "a el viernes"),
        ] {
            let want = vec![
                (head.to_owned(), op, None, None),
                (
                    format!("a partir del lunes {range}"),
                    QueryComparisonOp::Range,
                    Some(day("2026-07-13")),
                    Some(day("2026-07-18")),
                ),
            ];
            let got = rows(&analyzer, query);
            if got != (want.clone(), String::new()) {
                wrong.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: {want:?}"));
            }
        }
        for (query, head, op) in [
            ("menos de 2 semanas a partir del lunes hasta el viernes", "menos de 2 semanas", Lt),
            ("MENOS DE 3 DÍAS A PARTIR DEL LUNES HASTA EL VIERNES", "MENOS DE 3 DÍAS", Lt),
        ] {
            let range = if query.starts_with("MENOS") {
                "A PARTIR DEL LUNES HASTA EL VIERNES".to_owned()
            } else {
                "a partir del lunes hasta el viernes".to_owned()
            };
            let want = vec![
                (head.to_owned(), op, None, None),
                (range, QueryComparisonOp::Range, Some(day("2026-07-13")), Some(day("2026-07-18"))),
            ];
            let got = rows(&analyzer, query);
            if got != (want.clone(), String::new()) {
                wrong.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: {want:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}
