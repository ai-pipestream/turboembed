//! A fraction of a length moving a weekend (`1.5 weeks after the
//! weekend`, `1,5 week na het weekend`, `1,5 semanas después del fin de
//! semana`) is refused as a whole, as the same fraction moving a day is
//! (`1.5 weeks after today`): the length is not read apart from the
//! weekend, and the weekend bounds nothing. A comparison before the
//! fraction and one word before a bare weekend (`the long weekend`) are
//! part of the phrase. A whole length (also `1.0 weeks`) or a clock
//! length before a weekend, the end of a weekend, and a fraction on the
//! line before the weekend still read apart.

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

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

fn profile(language: &str) -> QueryAnalysisProfile {
    QueryAnalysisProfile::builder()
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

/// The surface of each filter of `query`.
fn rows_of(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<String> {
    rows(analyzer, query).0.into_iter().map(|(surface, ..)| surface).collect()
}

const LANGUAGES: [&str; 3] = ["en", "es", "nl"];

/// Each query has no filter in any profile, and its free text keeps the
/// length and the weekend.
#[test]
fn a_fraction_moving_a_weekend_is_refused() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, length, weekend) in [
            ("1.5 weeks after the weekend", "1.5", "weekend"),
            ("1.5 Weeks After The Weekend", "1.5", "Weekend"),
            ("1.5 weeks before the weekend", "1.5", "weekend"),
            ("1.5 weeks from the weekend", "1.5", "weekend"),
            ("1.5 weeks after this weekend", "1.5", "weekend"),
            ("1.5 days after the weekend", "1.5", "weekend"),
            ("1.5 months after the weekend", "1.5", "weekend"),
            ("more than 1.5 weeks after the weekend", "1.5", "weekend"),
            ("less than 1.5 weeks after the weekend", "1.5", "weekend"),
            ("1,5 week na het weekend", "1,5", "weekend"),
            ("1,5 week voor het weekend", "1,5", "weekend"),
            ("1,5 weken na het weekend", "1,5", "weekend"),
            ("1,5 maand na het weekend", "1,5", "weekend"),
            ("1,5 semanas después del fin de semana", "1,5", "semana"),
            ("1.50 weeks after the weekend", "1.50", "weekend"),
            ("less than 1.5 weeks before the weekend", "1.5", "weekend"),
            ("less than 1.5 weeks from the weekend", "1.5", "weekend"),
            ("more than 1.5 weeks from the weekend", "1.5", "weekend"),
            ("less than 1 week and 1.5 days from the weekend", "1.5", "weekend"),
            ("minder dan 1,5 week voor het weekend", "1,5", "weekend"),
            ("meer dan 1,5 week vanaf het weekend", "1,5", "weekend"),
            ("menos de 1,5 semanas antes del fin de semana", "1,5", "semana"),
            ("1.5 weeks after the long weekend", "1.5", "weekend"),
            ("1,5 week na het lange weekend", "1,5", "weekend"),
            ("1,5 week na dit weekend", "1,5", "weekend"),
            ("1.5 weeks after weekend", "1.5", "weekend"),
            ("1.5 weeks after the first weekend", "1.5", "weekend"),
            ("1.5 weeks after the 2nd weekend", "1.5", "weekend"),
            ("1,5 week na weekend", "1,5", "weekend"),
            // A half before its unit is a fraction too, as before a day.
            ("half a week after the weekend", "half", "weekend"),
            ("a half week after the weekend", "half", "weekend"),
            ("half week after the weekend", "half", "weekend"),
            ("less than half week after the weekend", "half", "weekend"),
            ("less than half a day after the weekend", "half", "weekend"),
            ("more than half a week before the weekend", "half", "weekend"),
            ("half a month after the long weekend", "half", "weekend"),
            ("media semana después del fin de semana", "media", "semana"),
            ("medio mes antes del fin de semana", "medio", "semana"),
            ("een halve week na het weekend", "halve", "weekend"),
            ("een half jaar na het weekend", "half", "weekend"),
        ] {
            let (got, free) = rows(&analyzer, query);
            if !got.is_empty() || !free.contains(length) || !free.contains(weekend) {
                failures.push(format!("{language} {query:?}: got {got:?}, free {free:?}; want no filter"));
            }
            let filters = profile(language).analyze(query).unwrap().filters;
            if !filters.is_empty() {
                let got: Vec<&str> = filters.iter().map(|filter| filter.surface.as_str()).collect();
                failures.push(format!("{language} profile {query:?}: got {got:?}; want no filter"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A whole length, a clock length, a length before the end of a weekend
/// and a fraction in the paragraph before the weekend read as before: the
/// length apart, and the weekend from Monday 2026-07-20 on.
#[test]
fn neighbouring_forms_keep_their_filters() {
    use QueryComparisonOp::{Eq, Gt, Gte};
    let after_weekend = ("after the weekend".to_owned(), Gte, Some(local("2026-07-20T00:00")), None);
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, want) in [
            ("2 weeks after the weekend", vec![("2 weeks".to_owned(), Eq, None, None), after_weekend.clone()]),
            (
                "more than 2 weeks after the weekend",
                vec![("more than 2 weeks".to_owned(), Gt, None, None), after_weekend.clone()],
            ),
            ("36 hours after the weekend", vec![("36 hours".to_owned(), Eq, None, None), after_weekend.clone()]),
            ("1.5 weeks\n\nafter the weekend", vec![("1.5 weeks".to_owned(), Eq, None, None), after_weekend.clone()]),
            ("1.0 weeks after the weekend", vec![("1.0 weeks".to_owned(), Eq, None, None), after_weekend.clone()]),
            ("2.0 weeks after the weekend", vec![("2.0 weeks".to_owned(), Eq, None, None), after_weekend.clone()]),
            ("after the weekend", vec![after_weekend.clone()]),
        ] {
            let (got, _) = rows(&analyzer, query);
            if got != want {
                failures.push(format!("{language} {query:?}: got {got:?}; want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A whole Dutch length before a weekend reads apart from it, as an
/// English one does, also with a zero after the decimal comma.
#[test]
fn a_whole_dutch_length_before_a_weekend_reads_apart() {
    for (query, length) in [("2 weken na het weekend", "2 weken"), ("1,0 week na het weekend", "1,0 week")] {
        let (got, _) = rows(&analyzer("nl"), query);
        let want = vec![
            (length.to_owned(), QueryComparisonOp::Eq, None, None),
            ("na het weekend".to_owned(), QueryComparisonOp::Gte, Some(local("2026-07-20T00:00")), None),
        ];
        assert_eq!(got, want, "{query:?}");
    }
}

/// A word before a weekend that holds its own determiner, a comma
/// between the word and the weekend, or a paragraph break keeps the
/// fraction apart from the weekend: only a bare weekend takes one more
/// word into the phrase.
#[test]
fn a_word_before_a_weekend_that_is_no_part_of_it_reads_apart() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, want) in [
            ("1.5 weeks after the meeting this weekend", ["1.5 weeks", "this weekend"]),
            ("1.5 weeks after the party, weekend", ["1.5 weeks", "weekend"]),
            ("1.5 weeks\n\nafter the long weekend", ["1.5 weeks", "weekend"]),
        ] {
            let (got, _) = rows(&analyzer, query);
            let got: Vec<&str> = got.iter().map(|(surface, ..)| surface.as_str()).collect();
            if got != want {
                failures.push(format!("{language} {query:?}: got {got:?}; want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A length before the end of a weekend reads apart from it, as one
/// before the end of a day does.
#[test]
fn a_length_before_the_end_of_a_weekend_reads_apart() {
    for language in LANGUAGES {
        for query in ["1.5 weeks after the end of the weekend", "1.5 weeks before the end of this weekend"] {
            let (got, _) = rows(&analyzer(language), query);
            assert_eq!(got.first().map(|(surface, ..)| surface.as_str()), Some("1.5 weeks"), "{language} {query:?}");
        }
    }
}

/// Only the fraction and its comparison are refused with the weekend: a
/// filter written before them keeps its reading. And only a weekend is
/// refused this way: a fraction before a week or a month, which the
/// grammar does not move either, still reads apart from it.
#[test]
fn a_filter_before_the_fraction_and_a_longer_period_keep_their_filters() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        let rows: [(&str, &[&str]); 5] = [
            ("2 days 1.5 weeks after the weekend", &["2 days"]),
            ("in July 1.5 weeks after the weekend", &["in July"]),
            ("last Monday 1.5 weeks after the weekend", &["last Monday"]),
            ("1.5 weeks after next week", &["1.5 weeks", "after next week"]),
            ("1.5 weeks after next month", &["1.5 weeks", "after next month"]),
        ];
        for (query, want) in rows {
            let got = rows_of(&analyzer, query);
            if got != want {
                failures.push(format!("{language} {query:?}: got {got:?}; want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A counted weekend is no weekend a length could move, so the length
/// before it reads apart, with the count written as a word as with
/// digits.
#[test]
fn a_length_before_a_counted_weekend_reads_apart() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, want) in [
            ("1.5 weeks after 2 weekends", ["1.5 weeks", "after 2 weekends"]),
            ("1.5 weeks after two weekends", ["1.5 weeks", "after two weekends"]),
            ("1.5 weeks after a weekend", ["1.5 weeks", "after a weekend"]),
            ("1.5 weeks after one weekend", ["1.5 weeks", "after one weekend"]),
            ("1.5 weeks after each weekend", ["1.5 weeks", "after each weekend"]),
            ("1.5 weeks after every weekend", ["1.5 weeks", "after every weekend"]),
        ] {
            let (got, _) = rows(&analyzer, query);
            let got: Vec<&str> = got.iter().map(|(surface, ..)| surface.as_str()).collect();
            if got != want {
                failures.push(format!("{language} {query:?}: got {got:?}; want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Dutch `een weekend` is one weekend, counted or not: the length before
/// it reads apart in every profile, and `een` is no word that describes
/// a bare weekend as `lange` is. The accented count `één` reads the same.
#[test]
fn a_dutch_length_before_een_weekend_reads_apart() {
    for language in LANGUAGES {
        for (count, dutch_weekend) in [("een", "een weekend"), ("één", "één weekend")] {
            let weekend = if language == "nl" { dutch_weekend } else { "weekend" };
            for query in [format!("1,5 week na {count} weekend"), format!("1,5 week voor {count} weekend")] {
                let (got, _) = rows(&analyzer(language), &query);
                let got: Vec<&str> = got.iter().map(|(surface, ..)| surface.as_str()).collect();
                assert_eq!(got, ["1,5 week", weekend], "{language} {query:?}");
            }
        }
    }
}
