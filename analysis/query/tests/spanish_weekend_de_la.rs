//! A Spanish weekend before `de la` and a name or a period: the weekend
//! is the one of the week or the holiday the name reads as, and never the
//! reference's own weekend. Reference date Tuesday 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn day(s: &str) -> Option<i64> {
    Some(DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds())
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// The temporal filters of `query`, after checking that no two filters
/// overlap and that each surface is its span's text.
fn temporal(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<Row> {
    let plan = analyzer.analyze(query).unwrap_or_else(|e| panic!("{query}: {e:?}"));
    for pair in plan.filters.windows(2) {
        assert!(pair[0].span.end <= pair[1].span.start, "{query}: overlapping filters {:?}", plan.filters);
    }
    plan.filters
        .iter()
        .filter_map(|f| {
            assert_eq!(&query[f.span.range()], f.surface, "{query}");
            let StructuredFilterPayload::Temporal(t) = &f.payload else { return None };
            Some((f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
        })
        .collect()
}

/// `el fin de semana de la <name or period>` (#4300): a name the grammar
/// reads no holiday from leaves no mention, never the reference's own
/// weekend, and `semana santa` reads as Holy Week alone. A relative week
/// after `de la` names its weekend in one mention (`el fin de semana de
/// la semana que viene`, `el fin de semana de la próxima semana`), and
/// so does a past week; a dated week keeps its own reading. Both
/// analyzers agree, as the grammar the query falls back to is the same.
#[test]
fn a_spanish_weekend_before_de_la_refuses_the_reference_weekend() {
    let row = |surface: &str, start: &str, end: &str| {
        vec![(surface.to_owned(), QueryComparisonOp::Range, day(start), day(end))]
    };
    let rows: &[(&str, Vec<Row>)] = &[
        ("el fin de semana de la madre", vec![]),
        ("fin de semana de la independencia", vec![]),
        ("fin de semana del día de la madre", vec![]),
        ("fin de semana de la semana santa", row("semana santa", "2027-03-21", "2027-03-29")),
        (
            "el fin de semana de la semana que viene",
            row("el fin de semana de la semana que viene", "2026-07-25", "2026-07-27"),
        ),
        (
            "el fin de semana de la próxima semana",
            row("el fin de semana de la próxima semana", "2026-07-25", "2026-07-27"),
        ),
        (
            "fin de semana de la semana que viene",
            row("fin de semana de la semana que viene", "2026-07-25", "2026-07-27"),
        ),
        ("fin de semana de la próxima semana", row("fin de semana de la próxima semana", "2026-07-25", "2026-07-27")),
        ("el finde de la semana que viene", row("finde de la semana que viene", "2026-07-25", "2026-07-27")),
        ("fin de semana de la semana pasada", row("fin de semana de la semana pasada", "2026-07-11", "2026-07-13")),
        ("el fin de semana de la semana del 20 de julio", row("la semana del 20 de julio", "2026-07-20", "2026-07-27")),
        // What follows places the week, or the next word names it: the
        // weekend is not the reference's.
        (
            "el fin de semana de la última semana de agosto",
            row("la última semana de agosto", "2026-08-24", "2026-08-31"),
        ),
        ("el fin de semana de la semana anterior a la boda", row("semana", "2026-07-13", "2026-07-20")),
        ("el fin de semana de la semana siguiente al evento", row("semana", "2026-07-13", "2026-07-20")),
        ("el fin de semana de la semana grande de la patrona", row("semana", "2026-07-13", "2026-07-20")),
        (
            "este fin de semana de la semana que viene",
            vec![
                ("este fin de semana".to_owned(), QueryComparisonOp::Range, day("2026-07-18"), day("2026-07-20")),
                ("la semana que viene".to_owned(), QueryComparisonOp::Range, day("2026-07-20"), day("2026-07-27")),
            ],
        ),
        (
            "el próximo fin de semana de la próxima semana",
            vec![
                ("el próximo fin de semana".to_owned(), QueryComparisonOp::Range, day("2026-07-25"), day("2026-07-27")),
                ("la próxima semana".to_owned(), QueryComparisonOp::Range, day("2026-07-20"), day("2026-07-27")),
            ],
        ),
        // Valid complements keep their readings.
        ("el fin de semana de la navidad", row("el fin de semana de la navidad", "2026-12-25", "2026-12-28")),
        (
            "el próximo fin de semana de la navidad",
            row("el próximo fin de semana de la navidad", "2026-12-25", "2026-12-28"),
        ),
    ];
    let mut misses = Vec::new();
    for lang in ["en", "es"] {
        let analyzer = analyzer(lang);
        for (query, want) in rows {
            let got = temporal(&analyzer, query);
            if got != *want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
