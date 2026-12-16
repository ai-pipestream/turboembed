//! A range that ends on a named quarter or half takes in that whole
//! period, as one that ends on a named month or year does: the filter
//! ends at the start of the following period. `until` before one takes
//! it in too, so `until X` and `to X` agree (the owner's decision on
//! #4211, carried on this branch by #4245). A quarter or half alone and
//! an explicit edge keep their bounds.
//! Reference: Tuesday 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

use QueryComparisonOp::{Lt, Range};

type Want = (&'static str, QueryComparisonOp, Option<&'static str>, Option<&'static str>);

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

/// Every row that does not read as one filter over the whole query with
/// the wanted bounds, and a closed range whose duration disagrees.
fn misses(lang: &str, rows: &[Want]) -> Vec<String> {
    let analyzer = analyzer(lang);
    let mut misses = Vec::new();
    for &(query, op, start, end) in rows {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else {
            misses.push(format!("{lang} {query}: {:?}", plan.filters));
            continue;
        };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else {
            misses.push(format!("{lang} {query}: {filter:?}"));
            continue;
        };
        let got = (filter.surface.as_str(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds);
        let want = (query, op, start.map(day), end.map(day));
        if got != want || !plan.free_text.is_empty() {
            misses.push(format!("{lang} {query}: got {got:?} free {:?}, want {want:?}", plan.free_text));
        }
        if let (Range, Some(s), Some(e)) = (op, start, end)
            && t.duration_ms != Some((day(e) - day(s)) * 1_000)
        {
            misses.push(format!("{lang} {query}: duration {:?}", t.duration_ms));
        }
    }
    misses
}

#[test]
fn a_range_ending_on_a_named_quarter_or_half_takes_it_in_whole() {
    let rows: &[Want] = &[
        ("from Q1 2020 to Q2 2020", Range, Some("2020-01-01"), Some("2020-07-01")),
        ("Q1 2020 to Q2 2020", Range, Some("2020-01-01"), Some("2020-07-01")),
        ("from q1 2020 to q2 2020", Range, Some("2020-01-01"), Some("2020-07-01")),
        ("between Q1 2020 and Q2 2020", Range, Some("2020-01-01"), Some("2020-07-01")),
        ("from Q1 2020 through Q3 2020", Range, Some("2020-01-01"), Some("2020-10-01")),
        ("from Q3 2020 to Q1 2021", Range, Some("2020-07-01"), Some("2021-04-01")),
        ("from the first quarter of 2020 to the second quarter of 2020", Range, Some("2020-01-01"), Some("2020-07-01")),
        ("from 2019 to Q2 2020", Range, Some("2019-01-01"), Some("2020-07-01")),
        ("from January 2020 to Q2 2020", Range, Some("2020-01-01"), Some("2020-07-01")),
        ("from 2019 H2 to 2020 H1", Range, Some("2019-07-01"), Some("2020-07-01")),
    ];
    let mut wrong = Vec::new();
    for lang in ["en", "es", "nl"] {
        wrong.extend(misses(lang, rows));
    }
    wrong.extend(misses("nl", &[("van Q1 2020 tot Q2 2020", Range, Some("2020-01-01"), Some("2020-07-01"))]));
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn until_a_named_quarter_takes_it_in_whole() {
    let rows: &[Want] = &[("until Q2 2020", Lt, None, Some("2020-07-01"))];
    let mut wrong = Vec::new();
    for lang in ["en", "es", "nl"] {
        wrong.extend(misses(lang, rows));
    }
    wrong.extend(misses("nl", &[("tot Q2 2020", Lt, None, Some("2020-07-01"))]));
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn a_quarter_alone_and_an_explicit_end_keep_their_bounds() {
    let rows: &[Want] = &[
        ("Q2 2020", Range, Some("2020-04-01"), Some("2020-07-01")),
        ("from Q1 2020 to the end of Q2 2020", Range, Some("2020-01-01"), Some("2020-07-01")),
        ("from Q1 2020 to 2021", Range, Some("2020-01-01"), Some("2022-01-01")),
        ("from Q1 2020 to June 2020", Range, Some("2020-01-01"), Some("2020-07-01")),
    ];
    let mut wrong = Vec::new();
    for lang in ["en", "es", "nl"] {
        wrong.extend(misses(lang, rows));
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}
