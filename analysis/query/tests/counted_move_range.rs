//! A counted range of durations moved from a day (`3 to 5 days from
//! today`, `de 3 a 5 días después de hoy`) is one range from the day the
//! lower count lands on to the end of the day the upper count lands on,
//! with nothing left in free text, in both default profiles.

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

/// Each query is one range filter over the whole query with no free text.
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

/// The reference is Tuesday 2026-07-14: three days on is 2026-07-17 and
/// five days on 2026-07-19, so the range ends at 2026-07-20 00:00.
#[test]
fn a_counted_move_is_the_days_from_the_lower_to_the_upper_count() {
    check(&[
        ("3 to 5 days from today", "2026-07-17", "2026-07-20"),
        ("3 to 5 days after today", "2026-07-17", "2026-07-20"),
        ("between 3 and 5 days from today", "2026-07-17", "2026-07-20"),
        ("between 3 and 5 days after today", "2026-07-17", "2026-07-20"),
        ("3 To 5 Days From Today", "2026-07-17", "2026-07-20"),
        ("2 to 3 weeks from today", "2026-07-28", "2026-08-05"),
        ("3 to 5 days from tomorrow", "2026-07-18", "2026-07-21"),
        ("3 to 5 days after christmas", "2026-12-28", "2026-12-31"),
        ("de 3 a 5 días después de hoy", "2026-07-17", "2026-07-20"),
        ("de 3 a 5 días a partir de hoy", "2026-07-17", "2026-07-20"),
        ("entre 3 y 5 días después de hoy", "2026-07-17", "2026-07-20"),
        ("entre 3 y 5 días a partir de hoy", "2026-07-17", "2026-07-20"),
        ("3 a 5 días después de hoy", "2026-07-17", "2026-07-20"),
        ("DE 3 A 5 DÍAS DESPUÉS DE HOY", "2026-07-17", "2026-07-20"),
        ("de tres a cinco días después de hoy", "2026-07-17", "2026-07-20"),
        ("de dos a tres semanas a partir de mañana", "2026-07-29", "2026-08-06"),
        ("de 3 a 5 días después de navidad", "2026-12-28", "2026-12-31"),
    ]);
}

/// A yearless named date takes its own upcoming occurrence, the one the
/// single move reads, not the reference year judged by the landed start:
/// `5 days after december 30` is 2027-01-04, so the counted range runs
/// 2027-01-02 to 2027-01-05, and a past-occurring date like july 10 rolls
/// to 2027 the same way.
#[test]
fn a_counted_move_from_a_yearless_named_date_uses_its_own_occurrence() {
    check(&[
        ("3 to 5 days after december 30", "2027-01-02", "2027-01-05"),
        ("3 to 5 days from december 30", "2027-01-02", "2027-01-05"),
        ("3 to 5 days after january 10", "2027-01-13", "2027-01-16"),
        ("between 3 and 5 days after january 10", "2027-01-13", "2027-01-16"),
        ("3 to 5 days after february 28", "2027-03-03", "2027-03-06"),
        ("1 to 2 months after december 30", "2027-01-30", "2027-03-01"),
        ("3 to 5 days after july 10", "2027-07-13", "2027-07-16"),
        // An explicit year stays at its date, the control for the roll.
        ("3 to 5 days after december 30 2026", "2027-01-02", "2027-01-05"),
        ("de 3 a 5 días después del 30 de diciembre", "2027-01-02", "2027-01-05"),
        ("de 3 a 5 días después del 10 de enero", "2027-01-13", "2027-01-16"),
    ]);
}

/// Words around the range stay free text, and the counts stay in it.
#[test]
fn words_around_the_range_stay_free_text() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, surface, free) in [
            ("docs 3 to 5 days from today", "3 to 5 days from today", "docs"),
            ("documentos de 3 a 5 días después de hoy", "de 3 a 5 días después de hoy", "documentos"),
        ] {
            let want = (
                vec![(surface.to_owned(), QueryComparisonOp::Range, Some(day("2026-07-17")), Some(day("2026-07-20")))],
                free.to_owned(),
            );
            assert_eq!(rows(&analyzer, query), want, "{language} {query:?}");
        }
    }
}
