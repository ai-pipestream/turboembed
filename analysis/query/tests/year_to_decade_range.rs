//! A range from a year to a decade ends on the first reading of that
//! decade that ends after the start, taken in whole: `desde 1995 hasta los
//! años 90` runs to 2000, not to the 2090s, because the 1990s still hold
//! 1995. A decade that ends by the start takes its next reading, as before.
//! Reference: 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

/// A query and the start and end years of the one range it should read as.
type Case = (&'static str, i32, i32);

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn year(y: i32) -> i64 {
    DateTime::midnight(Date::new(y, 1, 1).unwrap()).local_seconds()
}

/// Every case that does not read as one range over the whole query with
/// the wanted years, nothing left in free text, and a matching duration.
fn misses(lang: &str, cases: &[Case]) -> Vec<String> {
    let analyzer = analyzer(lang);
    let mut misses = Vec::new();
    for &(query, start, end) in cases {
        let plan = analyzer.analyze(query).unwrap();
        let got: Vec<_> = plan
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
                (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.duration_ms)
            })
            .collect();
        let (s, e) = (year(start), year(end));
        let want = vec![(query.to_owned(), QueryComparisonOp::Range, Some(s), Some(e), Some((e - s) * 1_000))];
        if got != want || !plan.free_text.is_empty() {
            misses.push(format!("{lang} {query}: got {got:?} free {:?}, want {want:?}", plan.free_text));
        }
    }
    misses
}

#[test]
fn a_decade_that_holds_the_start_ends_the_range() {
    let cases: &[Case] = &[
        ("desde 1995 hasta los años 90", 1995, 2000),
        ("desde 1995 hasta los noventa", 1995, 2000),
        ("from 1995 to 90s", 1995, 2000),
        ("from 1995 to the 90s", 1995, 2000),
        ("from 1995 to the nineties", 1995, 2000),
        ("From 1995 To The 90s", 1995, 2000),
        ("between 1995 and the 90s", 1995, 2000),
        ("from 1999 to 90s", 1999, 2000),
        ("from 2005 to 00s", 2005, 2010),
        ("from 2024 to 20s", 2024, 2030),
        ("from 1995 to the 1990s", 1995, 2000),
    ];
    let mut wrong = Vec::new();
    for lang in ["en", "es"] {
        wrong.extend(misses(lang, cases));
    }
    wrong.extend(misses("nl", &[("van 1995 tot de jaren 90", 1995, 2000), ("from 1995 to the 90s", 1995, 2000)]));
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn a_decade_that_ends_by_the_start_and_the_other_ranges_keep_their_reading() {
    let cases: &[Case] = &[
        ("desde 1985 hasta los años 90", 1985, 2000),
        ("from 1990 to 90s", 1990, 2000),
        ("from 2000 to 90s", 2000, 2100),
        ("from the 80s to the 90s", 1980, 2000),
        ("from 1995 to 2000s", 1995, 2010),
    ];
    let mut wrong = Vec::new();
    for lang in ["en", "es"] {
        wrong.extend(misses(lang, cases));
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// The decade named from now (`this decade`) and a decade still to come
/// hold the start the same way: the range ends with that decade.
#[test]
fn this_decade_and_a_future_decade_that_hold_the_start_end_the_range() {
    let mut wrong = Vec::new();
    for lang in ["en", "es", "nl"] {
        wrong.extend(misses(lang, &[("from 2024 to this decade", 2024, 2030), ("from 2085 to the 80s", 2085, 2090)]));
    }
    for lang in ["en", "es"] {
        let cases: &[Case] =
            &[("desde 2024 hasta esta década", 2024, 2030), ("desde 2085 hasta los años 80", 2085, 2090)];
        wrong.extend(misses(lang, cases));
    }
    wrong.extend(misses("nl", &[("van 2024 tot dit decennium", 2024, 2030), ("van 2085 tot de jaren 80", 2085, 2090)]));
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}
