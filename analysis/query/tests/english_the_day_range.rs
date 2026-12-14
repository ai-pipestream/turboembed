//! English `from the 1st to the 3rd of july` reads as `from 1st to 3rd of
//! july` does: one range from the first day to the end of the last day,
//! with the whole phrase as the surface and nothing left in free text.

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
/// year, as `from 1st to 3rd of july` does.
#[test]
fn the_day_to_the_day_of_a_month_is_one_range() {
    let cases = [
        ("from the 1st to the 3rd of july", "from the 1st to the 3rd of july", "", "2026-07-01", "2026-07-04"),
        ("the 1st to the 3rd of july", "the 1st to the 3rd of july", "", "2026-07-01", "2026-07-04"),
        ("from the 1st to 3rd of july", "from the 1st to 3rd of july", "", "2026-07-01", "2026-07-04"),
        ("from 1st to the 3rd of july", "from 1st to the 3rd of july", "", "2026-07-01", "2026-07-04"),
        // Each article slot of the day-to-day rules is pinned: a bare
        // first day with `of` and `in`, and `in` with only the leading
        // article or with `from`.
        ("1st to the 3rd of july", "1st to the 3rd of july", "", "2026-07-01", "2026-07-04"),
        ("1st to the 3rd in august", "1st to the 3rd in august", "", "2026-08-01", "2026-08-04"),
        ("the 1st to the 3rd in august", "the 1st to the 3rd in august", "", "2026-08-01", "2026-08-04"),
        ("from the 1st to the 3rd in august", "from the 1st to the 3rd in august", "", "2026-08-01", "2026-08-04"),
        ("From The 10th To The 15th Of August", "From The 10th To The 15th Of August", "", "2026-08-10", "2026-08-16"),
        (
            "from the 1st through the 3rd of july",
            "from the 1st through the 3rd of july",
            "",
            "2026-07-01",
            "2026-07-04",
        ),
        (
            "reports from the 1st to the 3rd of july",
            "from the 1st to the 3rd of july",
            "reports",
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
