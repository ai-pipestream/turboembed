//! A bare `day before <date>` or `day after <date>`, without `the`, is the
//! single day next to the date, as `the day before christmas` is, not an
//! open bound with `day` left out. Reference date Tuesday 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn day(s: &str) -> Option<i64> {
    (!s.is_empty()).then(|| DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds())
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

use QueryComparisonOp::{Lt, Range};

const ROWS: &[(&str, &str, QueryComparisonOp, &str, &str)] = &[
    ("day before christmas", "day before christmas", Range, "2026-12-24", "2026-12-25"),
    ("Day Before Christmas", "Day Before Christmas", Range, "2026-12-24", "2026-12-25"),
    ("flights day before christmas", "day before christmas", Range, "2026-12-24", "2026-12-25"),
    ("day after christmas", "day after christmas", Range, "2026-12-26", "2026-12-27"),
    ("day before labor day", "day before labor day", Range, "2026-09-06", "2026-09-07"),
    ("day after thanksgiving", "day after thanksgiving", Range, "2026-11-27", "2026-11-28"),
    ("day after black friday", "day after black friday", Range, "2026-11-28", "2026-11-29"),
    ("day before mother's day", "day before mother's day", Range, "2027-05-08", "2027-05-09"),
    ("day before christmas 2027", "day before christmas 2027", Range, "2027-12-24", "2027-12-25"),
    ("day before next christmas", "day before next christmas", Range, "2026-12-24", "2026-12-25"),
    ("day before july 4", "day before july 4", Range, "2027-07-03", "2027-07-04"),
    ("day before monday", "day before monday", Range, "2026-07-19", "2026-07-20"),
    // Neighbours keep their reading.
    ("the day before christmas", "the day before christmas", Range, "2026-12-24", "2026-12-25"),
    ("the day before labor day", "the day before labor day", Range, "2026-09-06", "2026-09-07"),
    ("a day before christmas", "a day before christmas", Range, "2026-12-24", "2026-12-25"),
    ("3 days before christmas", "3 days before christmas", Range, "2026-12-22", "2026-12-23"),
    ("day before yesterday", "day before yesterday", Range, "2026-07-12", "2026-07-13"),
    ("day after tomorrow", "day after tomorrow", Range, "2026-07-16", "2026-07-17"),
    ("day after next", "day after next", Range, "2026-07-16", "2026-07-17"),
    ("a day before yesterday", "a day before yesterday", Range, "2026-07-12", "2026-07-13"),
    ("the day before", "the day before", Range, "2026-07-13", "2026-07-14"),
    ("before christmas", "before christmas", Lt, "", "2026-12-25"),
];

#[test]
fn a_bare_day_before_a_date_is_that_one_day() {
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for &(query, surface, op, start, end) in ROWS {
            let want = vec![(surface.to_owned(), op, day(start), day(end))];
            let got = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A word before `day` that counts or picks it keeps `day` out of the
/// single day next to the date: `every day before christmas` is each day
/// until christmas.
#[test]
fn a_counted_or_picked_day_before_a_date_is_no_single_day() {
    let christmas = day("2026-12-25");
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for set in ["every", "each"] {
            let query = format!("{set} day before christmas");
            let want = vec![
                (format!("{set} day"), QueryComparisonOp::Eq, None, None),
                ("before christmas".to_owned(), Lt, None, christmas),
            ];
            let got = temporal(&analyzer, &query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
        for query in ["the last day before christmas", "business day before christmas", "per day before christmas"] {
            let got = temporal(&analyzer, query);
            if got.iter().any(|row| row.0.contains("day before")) {
                misses.push(format!("{lang} {query:?}: read as one day: {got:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// The picking words the query window used to leave out (`any`, `other`,
/// `which`) reach the grammar too, so `any day before christmas` is any day
/// until christmas, not the one day before it. `any day` is read as `every
/// day` is.
#[test]
fn a_picked_day_outside_the_time_words_is_no_single_day() {
    use QueryComparisonOp::{Eq, Gte};
    let christmas = day("2026-12-25");
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        let mut rows: Vec<(String, Vec<Row>)> = [
            "that", "same", "full", "whole", "entire", "other", "work", "school", "single", "no", "some", "which",
            "what",
        ]
        .iter()
        .map(|w| (format!("{w} day before christmas"), vec![("before christmas".to_owned(), Lt, None, christmas)]))
        .collect();
        for (query, any, rest, op, start, end) in [
            ("any day before christmas", "any day", "before christmas", Lt, "", "2026-12-25"),
            ("Any Day Before Christmas", "Any Day", "Before Christmas", Lt, "", "2026-12-25"),
            ("flights any day before christmas", "any day", "before christmas", Lt, "", "2026-12-25"),
            ("any day after christmas", "any day", "after christmas", Gte, "2026-12-26", ""),
            ("any day before labor day", "any day", "before labor day", Lt, "", "2026-09-07"),
            ("any day before friday", "any day", "before friday", Lt, "", "2026-07-17"),
        ] {
            let want = vec![(any.to_owned(), Eq, None, None), (rest.to_owned(), op, day(start), day(end))];
            rows.push((query.to_owned(), want));
        }
        // `all` and `another` count one day: the day before.
        for query in ["all day before christmas", "another day before christmas"] {
            rows.push((query.to_owned(), vec![(query.to_owned(), Range, day("2026-12-24"), christmas)]));
        }
        for (query, want) in rows {
            let got = temporal(&analyzer, &query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
        let query = "every other day before christmas";
        let got = temporal(&analyzer, query);
        if got.iter().any(|row| row.0.contains("day before")) {
            misses.push(format!("{lang} {query:?}: read as one day: {got:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// The bare `day before yesterday`, `day after tomorrow` and `day after
/// next` refuse a picking word too, and an ordinal (`second`, `2nd`) or
/// `alternate` picks the day as `first` and `other` do: `every second day
/// before christmas` is every second day until christmas.
#[test]
fn a_picked_day_next_to_a_relative_day_or_after_an_ordinal_is_no_single_day() {
    use QueryComparisonOp::{Eq, Gte};
    let (yesterday, tomorrow, christmas) = (day("2026-07-13"), day("2026-07-15"), day("2026-12-25"));
    let bound = |surface: &str, op, start, end| (surface.to_owned(), op, start, end);
    let set = |surface: &str| (surface.to_owned(), Eq, None, None);
    let rows: Vec<(&str, Vec<Row>)> = vec![
        ("any day before yesterday", vec![set("any day"), bound("before yesterday", Lt, None, yesterday)]),
        ("any day after tomorrow", vec![set("any day"), bound("after tomorrow", Gte, day("2026-07-16"), None)]),
        ("every day before yesterday", vec![set("every day"), bound("before yesterday", Lt, None, yesterday)]),
        (
            "every other day before yesterday",
            vec![set("every other day"), bound("before yesterday", Lt, None, yesterday)],
        ),
        ("that day before yesterday", vec![bound("before yesterday", Lt, None, yesterday)]),
        (
            "every second day before christmas",
            vec![set("every second day"), bound("before christmas", Lt, None, christmas)],
        ),
        (
            "every alternate day before christmas",
            vec![set("every alternate day"), bound("before christmas", Lt, None, christmas)],
        ),
        (
            "every alternate day before tomorrow",
            vec![set("every alternate day"), bound("before tomorrow", Lt, None, tomorrow)],
        ),
        ("second day before christmas", vec![bound("before christmas", Lt, None, christmas)]),
        ("third day before christmas", vec![bound("before christmas", Lt, None, christmas)]),
        ("2nd day before christmas", vec![bound("before christmas", Lt, None, christmas)]),
        ("twenty-first day before christmas", vec![bound("before christmas", Lt, None, christmas)]),
    ];
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for (query, want) in &rows {
            let got = temporal(&analyzer, query);
            if &got != want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
        for query in ["any day after next", "that day after next", "every 2nd day before christmas"] {
            let got = temporal(&analyzer, query);
            if got.iter().any(|row| row.0.starts_with("day ")) {
                misses.push(format!("{lang} {query:?}: read as one day: {got:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A hyphen or an invisible separator between a picking word and `day`
/// joins them: `any-day before christmas` is any day until christmas,
/// not the one day before it.
#[test]
fn a_picked_day_glued_to_its_word_is_no_single_day() {
    use QueryComparisonOp::Gte;
    let (yesterday, christmas) = (day("2026-07-13"), day("2026-12-25"));
    let bound = |surface: &str, op, start, end| (surface.to_owned(), op, start, end);
    let rows: Vec<(&str, Vec<Row>)> = vec![
        ("any-day before christmas", vec![bound("before christmas", Lt, None, christmas)]),
        ("any-day after christmas", vec![bound("after christmas", Gte, day("2026-12-26"), None)]),
        ("single-day before christmas", vec![bound("before christmas", Lt, None, christmas)]),
        ("single-day after christmas", vec![bound("after christmas", Gte, day("2026-12-26"), None)]),
        ("every-day before christmas", vec![bound("before christmas", Lt, None, christmas)]),
        ("every-day after christmas", vec![bound("after christmas", Gte, day("2026-12-26"), None)]),
        ("last-day before christmas", vec![bound("before christmas", Lt, None, christmas)]),
        ("last-day after christmas", vec![bound("after christmas", Gte, day("2026-12-26"), None)]),
        ("second-day before christmas", vec![bound("before christmas", Lt, None, christmas)]),
        ("second-day after christmas", vec![bound("after christmas", Gte, day("2026-12-26"), None)]),
        ("2nd-day before christmas", vec![bound("before christmas", Lt, None, christmas)]),
        ("2nd-day after christmas", vec![bound("after christmas", Gte, day("2026-12-26"), None)]),
        ("any-day before yesterday", vec![bound("before yesterday", Lt, None, yesterday)]),
        ("any\u{200b}day before christmas", vec![bound("before christmas", Lt, None, christmas)]),
        ("any - day before christmas", vec![bound("before christmas", Lt, None, christmas)]),
    ];
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for (query, want) in &rows {
            let got = temporal(&analyzer, query);
            if &got != want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A hyphen after a day of the month is a range's: the day next to the
/// date ends the range, and a number or an ordinal before a spaced hyphen
/// does not pick the `day` after it.
#[test]
fn a_hyphen_after_a_day_of_the_month_keeps_its_range() {
    let whole = |query: &str, start, end| (query.to_owned(), vec![(query.to_owned(), Range, day(start), day(end))]);
    let eve = |query: &str| {
        (query.to_owned(), vec![("day before christmas".to_owned(), Range, day("2026-12-24"), day("2026-12-25"))])
    };
    let rows: Vec<(String, Vec<Row>)> = vec![
        whole("december 10 - day before christmas", "2026-12-10", "2026-12-25"),
        whole("december 10-day before christmas", "2026-12-10", "2026-12-25"),
        whole("december 10 -day before christmas", "2026-12-10", "2026-12-25"),
        whole("2026-12-10 - day before christmas", "2026-12-10", "2026-12-25"),
        whole("december 10th - day before christmas", "2026-12-10", "2026-12-25"),
        whole("december 10th-day before christmas", "2026-12-10", "2026-12-25"),
        whole("december tenth - day before christmas", "2026-12-10", "2026-12-25"),
        whole("december tenth-day before christmas", "2026-12-10", "2026-12-25"),
        whole("december first - day before christmas", "2026-12-01", "2026-12-25"),
        whole("december 2nd-day before christmas", "2026-12-02", "2026-12-25"),
        whole("december twenty-first - day before christmas", "2026-12-21", "2026-12-25"),
        whole("december twenty-first-day before christmas", "2026-12-21", "2026-12-25"),
        whole("dec 10 2026-day before christmas", "2026-12-10", "2026-12-25"),
        whole("july fourth - day after labor day", "2026-07-04", "2026-09-09"),
        whole("december 10 - day before yesterday", "2025-12-10", "2026-07-13"),
        whole("dec 10 - day after tomorrow", "2025-12-10", "2026-07-17"),
        eve("the 10th - day before christmas"),
        eve("the 10th -day before christmas"),
        eve("the 10th- day before christmas"),
        eve("the first - day before christmas"),
        eve("second - day before christmas"),
        eve("from the 10th - day before christmas"),
    ];
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for (query, want) in &rows {
            let got = temporal(&analyzer, query);
            if &got != want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
