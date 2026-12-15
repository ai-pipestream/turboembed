//! A range whose upper bound is a period that already holds its start
//! (`from today to this week`) runs from the start to the end of that
//! period, as the range-end rule (#4191) takes the upper period in whole.
//! It is no longer dropped because the period starts before the start. A
//! period that ends by the start still gives no range. Reference: Tuesday
//! 2026-07-14, ISO weeks from Monday.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

type Want = (&'static str, &'static str, &'static str);

fn day(s: &str) -> i64 {
    DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds()
}

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Every query that does not read as one range over the whole query with
/// the wanted bounds and a duration that matches them.
fn misses(lang: &str, rows: &[Want]) -> Vec<String> {
    let analyzer = analyzer(lang);
    let mut misses = Vec::new();
    for &(query, start, end) in rows {
        let plan = analyzer.analyze(query).unwrap();
        let got: Vec<_> = plan
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
                (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.duration_ms)
            })
            .collect();
        let (s, e) = (day(start), day(end));
        let want = vec![(query.to_owned(), QueryComparisonOp::Range, Some(s), Some(e), Some((e - s) * 1_000))];
        if got != want {
            misses.push(format!("{lang} {query}: got {got:?}, want {want:?}"));
        }
    }
    misses
}

#[test]
fn a_range_to_a_period_that_holds_its_start_ends_with_the_period() {
    let english: &[Want] = &[
        ("from today to this week", "2026-07-14", "2026-07-20"),
        ("from today through this week", "2026-07-14", "2026-07-20"),
        ("between today and this week", "2026-07-14", "2026-07-20"),
        ("From Today To This Week", "2026-07-14", "2026-07-20"),
        ("from today to this month", "2026-07-14", "2026-08-01"),
        ("from today to this year", "2026-07-14", "2027-01-01"),
        ("from july 20 to this month", "2026-07-20", "2026-08-01"),
        ("from wednesday to this week", "2026-07-15", "2026-07-20"),
        ("from 2026-07-14 to this week", "2026-07-14", "2026-07-20"),
        ("from july 20 to Q3", "2026-07-20", "2026-10-01"),
        ("from aug 1 to Q3", "2026-08-01", "2026-10-01"),
        ("from today to Q3 2026", "2026-07-14", "2026-10-01"),
        ("from july 20 to 2026 H2", "2026-07-20", "2027-01-01"),
    ];
    let spanish: &[Want] = &[
        ("desde hoy hasta esta semana", "2026-07-14", "2026-07-20"),
        ("desde hoy hasta el próximo fin de semana", "2026-07-14", "2026-07-27"),
    ];
    let mut wrong = Vec::new();
    for lang in ["en", "es"] {
        wrong.extend(misses(lang, english));
        wrong.extend(misses(lang, spanish));
    }
    wrong.extend(misses("nl", &[("van vandaag tot deze week", "2026-07-14", "2026-07-20")]));
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn the_neighbouring_ranges_keep_their_reading() {
    let rows: &[Want] = &[
        ("from yesterday to this week", "2026-07-13", "2026-07-20"),
        ("from monday to this week", "2026-07-13", "2026-07-20"),
        ("from today to this weekend", "2026-07-14", "2026-07-20"),
        ("from today to next weekend", "2026-07-14", "2026-07-27"),
        ("desde hoy hasta la próxima semana", "2026-07-14", "2026-07-27"),
        ("desde hoy hasta el próximo mes", "2026-07-14", "2026-09-01"),
    ];
    let mut wrong = Vec::new();
    for lang in ["en", "es"] {
        wrong.extend(misses(lang, rows));
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// A period that ends by the start leaves nothing to range over.
#[test]
fn a_period_that_ends_by_the_start_gives_no_range() {
    for lang in ["en", "es"] {
        let analyzer = analyzer(lang);
        for query in ["from today to last week", "from today to yesterday"] {
            let plan = analyzer.analyze(query).unwrap();
            assert!(
                plan.filters.iter().all(|f| f.comparison != QueryComparisonOp::Range),
                "{lang} {query}: {:?}",
                plan.filters
            );
        }
    }
}
