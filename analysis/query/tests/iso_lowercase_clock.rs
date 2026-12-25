//! A query filters on `09:30:00z` as it does on `09:30:00Z`: one time
//! filter over the whole clock, in the one-pass analyzer and in the
//! query profile. The lowercase mark used to leave a filter on the hour
//! or the minute and the rest as free text.

use turbo_query::{
    Date, OnePassQueryAnalyzer, QueryComparisonOp, QueryProfileBuilder, StructuredFilterPayload, TimeKind,
};

type Row = (u32, u32, TimeKind, QueryComparisonOp, Option<i64>, Option<i64>, bool, bool);

fn reference() -> Date {
    Date::new(2026, 7, 14).unwrap()
}

fn one_pass(language: &str, query: &str) -> (Vec<Row>, String) {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_reference_date(reference())
        .with_default_language(language)
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => Some((
                f.span.start,
                f.span.end,
                t.kind,
                f.comparison,
                t.start_epoch_seconds,
                t.end_epoch_seconds,
                t.start_inclusive,
                t.end_inclusive,
            )),
            _ => None,
        })
        .collect();
    (rows, plan.free_text.clone())
}

type ProfileRow = (u32, u32, TimeKind, Option<i64>, Option<i64>);

fn profile(query: &str) -> Vec<ProfileRow> {
    let profile = QueryProfileBuilder::new().with_reference_date(reference()).build().unwrap();
    let analysis = profile.analyze(query).unwrap();
    analysis
        .temporal_filters()
        .map(|(f, t)| (f.span.start, f.span.end, t.kind, t.start_epoch_seconds, t.end_epoch_seconds))
        .collect()
}

fn lower(upper: &str) -> String {
    let b = upper.as_bytes();
    let bytes = (0..b.len()).map(|i| match b[i] {
        b'T' if b.get(i + 1).is_some_and(u8::is_ascii_digit) => b't',
        b'Z' if i > 0 && b[i - 1].is_ascii_digit() => b'z',
        c => c,
    });
    String::from_utf8(bytes.collect()).unwrap()
}

const QUERIES: &[&str] = &[
    "09:30:00Z",
    "09:30Z",
    "T09:30:00Z",
    "T09:30-0500",
    "at 09:30Z",
    "meet at 09:30Z tomorrow",
    "the 09:30Z train",
    "quiz at 10:15Z please",
    "before 09:30Z",
    "after 09:30:00Z",
    ">=09:30Z",
    "<= 09:30Z",
    "from 09:30Z to 10:30Z",
    "09:30Z, 10:30Z",
    "on july 4 at 09:30Z",
    "logs 23:59:59Z errors",
];

#[test]
fn the_one_pass_filter_matches_the_uppercase_clock() {
    for upper in QUERIES {
        let expected = one_pass("en", upper);
        assert!(
            expected.0.iter().any(|row| matches!(row.2, TimeKind::Time | TimeKind::TimeRange)),
            "{upper}: {expected:?}"
        );
        assert_eq!(one_pass("en", &lower(upper)), expected, "{}", lower(upper));
    }
}

#[test]
fn the_profile_filter_matches_the_uppercase_clock() {
    for upper in QUERIES {
        let expected = profile(upper);
        assert!(!expected.is_empty(), "{upper}");
        assert_eq!(profile(&lower(upper)), expected, "{}", lower(upper));
    }
}

#[test]
fn the_filter_covers_the_clock_and_its_second() {
    let at = 9 * 3600 + 30 * 60;
    let range = QueryComparisonOp::Range;
    assert_eq!(
        one_pass("en", "09:30:00z"),
        (vec![(0, 9, TimeKind::Time, range, Some(at), Some(at + 1), true, false)], String::new())
    );
    assert_eq!(
        one_pass("en", "at 09:30z"),
        (vec![(3, 9, TimeKind::Time, range, Some(at), Some(at + 60), true, false)], String::new())
    );
    assert_eq!(
        one_pass("en", "t09:30:00z"),
        (vec![(0, 10, TimeKind::Time, range, Some(at), Some(at + 1), true, false)], String::new())
    );
    assert_eq!(
        one_pass("en", "quiz before 09:30z please"),
        (vec![(5, 18, TimeKind::Time, QueryComparisonOp::Lt, None, Some(at), true, false)], "quiz please".to_owned())
    );
    assert_eq!(profile("09:30:00z"), [(0, 9, TimeKind::Time, Some(at), Some(at + 1))]);
}

#[test]
fn spanish_and_dutch_queries_read_the_lowercase_clock() {
    for (language, upper) in [
        ("es", "09:30:00Z"),
        ("es", "desde 09:30Z"),
        ("es", "hasta T09:30:00Z"),
        ("nl", "09:30:00Z"),
        ("nl", "na 09:30Z"),
        ("nl", "voor T09:30+02:00"),
    ] {
        let expected = one_pass(language, upper);
        assert_eq!(expected.0.len(), 1, "{upper}: {expected:?}");
        assert_eq!(one_pass(language, &lower(upper)), expected, "{language} {}", lower(upper));
    }
}

#[test]
fn a_word_beside_the_clock_adds_no_zone_filter() {
    for upper in ["09:30Zebra", "09:30ZZ", "aT09:30Z", "x 5T09:30Z", "25:30Z", "2026-07-14 09:30Z"] {
        assert_eq!(one_pass("en", &lower(upper)).0, one_pass("en", upper).0, "{upper}");
    }
    for query in ["set09:30z", "at09:30z", "t09:30", "it09:30z"] {
        let (rows, _) = one_pass("en", query);
        assert!(rows.is_empty(), "{query}: {rows:?}");
    }
}
