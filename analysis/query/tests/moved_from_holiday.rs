//! A bare `N <unidad> a partir de <festivo>` and `N <unit> from
//! <holiday>` move the holiday forward as `después de` and `after` do:
//! `3 días a partir de navidad` is 2026-12-28, one filter over the whole
//! query, in both default profiles.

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

/// Each query is one day filter over the whole query with no free text.
fn check(want: &[(&str, &str, &str)]) {
    let mut wrong = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for &(query, start, end) in want {
            let row = (query.to_owned(), QueryComparisonOp::Range, Some(day(start)), Some(day(end)));
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], String::new()) {
                wrong.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: [{row:?}]"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn a_move_from_a_holiday_is_the_day_it_lands_on() {
    check(&[
        ("3 días a partir de navidad", "2026-12-28", "2026-12-29"),
        ("3 dias a partir de navidad", "2026-12-28", "2026-12-29"),
        ("3 DÍAS A PARTIR DE NAVIDAD", "2026-12-28", "2026-12-29"),
        ("tres días a partir de navidad", "2026-12-28", "2026-12-29"),
        ("2 semanas a partir de navidad", "2027-01-08", "2027-01-09"),
        ("3 days from christmas", "2026-12-28", "2026-12-29"),
        ("3 Days From Christmas", "2026-12-28", "2026-12-29"),
        ("three days from christmas", "2026-12-28", "2026-12-29"),
        ("2 weeks from christmas", "2027-01-08", "2027-01-09"),
    ]);
}

/// `a partir de` and `from` read the same day as `después de` and `after`.
#[test]
fn from_reads_as_after_does() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (from, after) in [
            ("3 días a partir de navidad", "3 días después de navidad"),
            ("3 days from christmas", "3 days after christmas"),
        ] {
            let bounds = |query| {
                let (rows, free) = rows(&analyzer, query);
                (rows.into_iter().map(|r| (r.1, r.2, r.3)).collect::<Vec<_>>(), free)
            };
            assert_eq!(bounds(from), bounds(after), "{language} {from:?}");
        }
    }
}
