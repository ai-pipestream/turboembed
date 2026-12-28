//! A query filters on `2026-07-14t09:30:00z` as it does on
//! `2026-07-14T09:30:00Z`: one date-time filter over the whole literal,
//! in the one-pass analyzer and in the query profile. The lowercase
//! forms used to leave a filter on the day alone and the clock as free
//! text.

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, QueryProfileBuilder, StructuredFilterPayload, TimeKind,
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
        b'T' if i > 0 && b[i - 1].is_ascii_digit() && b.get(i + 1).is_some_and(u8::is_ascii_digit) => b't',
        b'Z' if i > 0 && b[i - 1].is_ascii_digit() => b'z',
        c => c,
    });
    String::from_utf8(bytes.collect()).unwrap()
}

const QUERIES: &[&str] = &[
    "2026-07-14T09:30:00Z",
    "2026-07-14T09:30Z",
    "2026-07-14T09:30",
    "2026-07-14T09:30:00",
    "2026-07-14T09:30:00.123Z",
    "2026-07-14T09:30:00,5Z",
    "2026-07-14T09:30:00+02:00",
    "logs after 2026-07-14T09:30:00Z please",
    "errors before 2026-07-14T09:30:00Z",
    "since 2026-07-14T09:30Z",
    "until 2026-07-14T09:30:00Z",
    ">= 2026-07-14T09:30:00Z",
    "<= 2026-07-14T09:30Z",
    "on 2026-07-14T15:00",
    "3 hours before 2026-07-14T09:30:00Z",
    "3 hours after 2026-07-14T09:30:00Z",
    "2026-07-14T09:30:00Z to 2026-07-15T10:00:00Z",
    "2026-07-14T09:30:00Z,2026-07-15T10:00:00Z",
    "deploys 2026-07-14T09:30:00Z rollback",
];

#[test]
fn the_one_pass_filter_matches_the_uppercase_literal() {
    for upper in QUERIES {
        let expected = one_pass("en", upper);
        assert!(
            expected.0.iter().all(|row| matches!(row.2, TimeKind::DateTime | TimeKind::DateTimeRange)),
            "{upper}: {expected:?}"
        );
        assert!(!expected.0.is_empty(), "{upper}");
        assert_eq!(one_pass("en", &lower(upper)), expected, "{}", lower(upper));
    }
}

#[test]
fn the_profile_filter_matches_the_uppercase_literal() {
    for upper in QUERIES {
        let expected = profile(upper);
        assert!(!expected.is_empty(), "{upper}");
        assert_eq!(profile(&lower(upper)), expected, "{}", lower(upper));
    }
}

#[test]
fn the_filter_covers_the_literal_and_its_second() {
    let at = DateTime::parse("2026-07-14T09:30:00").unwrap().local_seconds();
    let range = QueryComparisonOp::Range;
    assert_eq!(
        one_pass("en", "2026-07-14t09:30:00z"),
        (vec![(0, 20, TimeKind::DateTime, range, Some(at), Some(at + 1), true, false)], String::new())
    );
    assert_eq!(
        one_pass("en", "2026-07-14t09:30"),
        (vec![(0, 16, TimeKind::DateTime, range, Some(at), Some(at + 60), true, false)], String::new())
    );
    assert_eq!(
        one_pass("en", "logs after 2026-07-14t09:30:00z please"),
        (
            vec![(5, 31, TimeKind::DateTimeRange, QueryComparisonOp::Gt, Some(at), None, false, false)],
            "logs please".to_owned()
        )
    );
    assert_eq!(profile("2026-07-14t09:30:00z"), [(0, 20, TimeKind::DateTime, Some(at), Some(at + 1))]);
}

#[test]
fn spanish_and_dutch_queries_read_the_lowercase_forms() {
    for (language, upper) in [
        ("es", "2026-07-14T09:30:00Z"),
        ("es", "desde 2026-07-14T09:30:00Z"),
        ("es", "hasta 2026-07-14T09:30Z"),
        ("nl", "2026-07-14T09:30:00Z"),
        ("nl", "na 2026-07-14T09:30:00Z"),
        ("nl", "voor 2026-07-14T09:30:00+02:00"),
    ] {
        let expected = one_pass(language, upper);
        assert_eq!(expected.0.len(), 1, "{upper}: {expected:?}");
        assert_eq!(one_pass(language, &lower(upper)), expected, "{language} {}", lower(upper));
    }
}

#[test]
fn a_refused_literal_adds_no_clock_filter() {
    for upper in ["2026-02-30T09:30:00Z", "2026-07-14T25:30:00Z", "x2026-07-14T09:30:00Z", "2026-07-14T9"] {
        assert_eq!(one_pass("en", &lower(upper)).0, one_pass("en", upper).0, "{upper}");
    }
    let (rows, _) = one_pass("en", "2026-07-14tomorrow");
    assert!(rows.iter().all(|row| row.2 != TimeKind::DateTime), "{rows:?}");
}
