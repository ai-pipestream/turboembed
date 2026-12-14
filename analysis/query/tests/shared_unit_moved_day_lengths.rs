//! A fraction of a length whose unit one language shares with another
//! (`week` is English and Dutch) moving a day no grammar reads (`1,5 week
//! na vandaag`) is refused as a whole, as `1.5 weeks after today` and
//! `1,5 weken na vandaag` are: the length is not read apart from the day
//! it moves. A length moving a word that is no day, a whole length, and a
//! comparison the grammar reads exactly are unchanged.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each filter of `query` as its surface, comparison and bounds, with
/// the free text left over.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                return (format!("{} (not temporal)", filter.surface), filter.comparison, None, None);
            };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

const LANGUAGES: [&str; 3] = ["en", "es", "nl"];

/// Each query has no filter in any profile, and its free text keeps the
/// length and the day it moves.
#[test]
fn a_shared_unit_length_moving_an_unread_day_is_refused() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, length, day) in [
            ("1,5 week na vandaag", "1,5", "vandaag"),
            ("1,5 WEEK NA VANDAAG", "1,5", "VANDAAG"),
            ("1,5 week  na vandaag", "1,5", "vandaag"),
            ("1.5 week na vandaag", "1.5", "vandaag"),
            ("1,5 week voor vandaag", "1,5", "vandaag"),
            ("1,5 week na morgen", "1,5", "morgen"),
            ("1,5 week vanaf vandaag", "1,5", "vandaag"),
            ("1,5 weken na vandaag", "1,5", "vandaag"),
            ("1,5 maand na vandaag", "1,5", "vandaag"),
            ("1,5 dag na vandaag", "1,5", "vandaag"),
            ("1.5 weeks after today", "1.5", "today"),
        ] {
            let (got, free) = rows(&analyzer, query);
            if !got.is_empty() || !free.contains(length) || !free.contains(day) {
                failures.push(format!("{language} {query:?}: got {got:?}, free {free:?}; want no filter"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A comparison before the length is refused with it in a profile with
/// no Dutch grammar, and read exactly by the Dutch one: `minder dan 1,5
/// week na vandaag` is today from 00:00 to 2026-07-24 at 12:00, 252
/// hours, as `less than 1.5 weeks after today` is.
#[test]
fn a_comparison_before_the_length_is_read_whole_or_refused_whole() {
    let mut failures = Vec::new();
    let query = "minder dan 1,5 week na vandaag";
    let exact =
        (query.to_owned(), QueryComparisonOp::Range, Some(local("2026-07-14T00:00")), Some(local("2026-07-24T12:00")));
    for (language, want) in [("en", vec![]), ("es", vec![]), ("nl", vec![exact])] {
        let (got, free) = rows(&analyzer(language), query);
        let whole = if want.is_empty() { free.contains("1,5") && free.contains("vandaag") } else { free.is_empty() };
        if got != want || !whole {
            failures.push(format!("{language} {query:?}: got {got:?}, free {free:?}; want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A length alone, one moving a word that is no day, one on the line
/// before its relation in a profile with no Dutch grammar, and a whole
/// length read as before.
#[test]
fn a_length_moving_no_unread_day_is_unchanged() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, want) in [
            ("1,5 week", vec![("1,5 week", None, None)]),
            ("1.5 weeks after the meeting", vec![("1.5 weeks", None, None)]),
            ("1,5 week na de vergadering", vec![("1,5 week", None, None)]),
            ("1,5 week\nna vandaag", vec![("1,5 week", None, None)]),
        ] {
            if language == "nl" && query.contains('\n') {
                continue;
            }
            let (got, _) = rows(&analyzer, query);
            let got = got.iter().map(|(s, _, a, b)| (s.as_str(), *a, *b)).collect::<Vec<_>>();
            if got != want {
                failures.push(format!("{language} {query:?}: got {got:?}; want {want:?}"));
            }
        }
        let (got, _) = rows(&analyzer, "1 week na vandaag");
        let want = if language == "nl" {
            vec![(
                "1 week na vandaag".to_owned(),
                QueryComparisonOp::Range,
                Some(local("2026-07-21T00:00")),
                Some(local("2026-07-22T00:00")),
            )]
        } else {
            vec![("1 week".to_owned(), QueryComparisonOp::Eq, None, None)]
        };
        if got != want {
            failures.push(format!("{language} \"1 week na vandaag\": got {got:?}; want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
