//! A day range written with spelled ordinals after `the` reads as one
//! range over the whole query, as one with digit ordinals does: `between
//! the first and the third of july` is July 1 to 3. Reference: 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

/// A query and the first and last July days of the one range it should read as.
type Case = (&'static str, u8, u8);

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn july(day: u8) -> i64 {
    DateTime::midnight(Date::new(2026, 7, day).unwrap()).local_seconds()
}

/// Every case that does not read as one range over the whole query with
/// the wanted days, nothing left in free text, and a matching duration.
fn misses(lang: &str, cases: &[Case]) -> Vec<String> {
    let analyzer = analyzer(lang);
    let mut misses = Vec::new();
    for &(query, first, last) in cases {
        let plan = analyzer.analyze(query).unwrap();
        let got: Vec<_> = plan
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
                (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.duration_ms)
            })
            .collect();
        let (s, e) = (july(first), july(last + 1));
        let want = vec![(query.to_owned(), QueryComparisonOp::Range, Some(s), Some(e), Some((e - s) * 1_000))];
        if got != want || !plan.free_text.is_empty() {
            misses.push(format!("{lang} {query}: got {got:?} free {:?}, want {want:?}", plan.free_text));
        }
    }
    misses
}

fn check(cases: &[Case]) {
    let mut wrong = Vec::new();
    for lang in ["en", "es"] {
        wrong.extend(misses(lang, cases));
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn a_spelled_ordinal_day_range_after_the_reads_whole() {
    check(&[
        ("between the first and the third of july", 1, 3),
        ("from the first to the third of july", 1, 3),
        ("from the first to the 3rd of july", 1, 3),
        ("Between The First And The Third Of July", 1, 3),
        ("between the first and third of july", 1, 3),
        ("between the fourth and the ninth of july", 4, 9),
        ("from the fifth to the twelfth of july", 5, 12),
        ("between the eleventh and the thirteenth of july", 11, 13),
    ]);
}

#[test]
fn the_other_day_ranges_keep_their_reading() {
    check(&[
        ("between the 1st and the 3rd of july", 1, 3),
        ("from first to third of july", 1, 3),
        ("from the second to the tenth of july", 2, 10),
        ("between the twenty-first and the twenty-third of july", 21, 23),
    ]);
}
