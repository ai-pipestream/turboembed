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

/// A word that picks one of many days is handed to the grammar with the
/// `day` it picks, so the query reads the open bound the document grammar
/// reads, not the one day next to the date. A word that still means that
/// whole day (`all day before christmas`) keeps the one day.
#[test]
fn a_picked_day_before_a_date_is_an_open_bound_in_a_query() {
    let (christmas, eve) = (day("2026-12-25"), day("2026-12-24"));
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        let mut open = |query: &str, bound: Row| {
            let got = temporal(&analyzer, query);
            if got.iter().any(|row| row.0.contains("day before") || row.0.contains("day after"))
                || !got.contains(&bound)
            {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {bound:?} and no single day"));
            }
        };
        for word in ["any", "other", "no", "which", "what", "school", "work", "single", "every single", "every other"] {
            open(&format!("{word} day before christmas"), ("before christmas".to_owned(), Lt, None, christmas));
        }
        open("school day before monday", ("before monday".to_owned(), Lt, None, day("2026-07-20")));
        open("no day after monday", ("after monday".to_owned(), QueryComparisonOp::Gte, day("2026-07-21"), None));
        open(
            "any day after labor day",
            ("after labor day".to_owned(), QueryComparisonOp::Gte, day("2026-09-08"), None),
        );
        open("no day before christmas under $200", ("before christmas".to_owned(), Lt, None, christmas));
        for word in ["all", "that", "same", "whole"] {
            let query = format!("{word} day before christmas");
            let got = temporal(&analyzer, &query);
            if got != vec![("day before christmas".to_owned(), QueryComparisonOp::Range, eve, christmas)] {
                misses.push(format!("{lang} {query:?}: got {got:?}, want the one day"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
