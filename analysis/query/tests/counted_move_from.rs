//! A counted move opened by `from` or `desde` (`from 3 to 5 days from
//! today`, `desde 3 a 5 días después de hoy`) is the same window as the
//! move without it, as `from monday to friday` is the range `monday to
//! friday`, in every profile.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn at(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// The one temporal filter as (surface, comparison, start, end), with the
/// free text.
fn row(analyzer: &OnePassQueryAnalyzer, query: &str) -> (String, QueryComparisonOp, Option<i64>, Option<i64>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
    assert_eq!(&query[f.span.range()], f.surface, "{query}");
    (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds, plan.free_text)
}

#[test]
fn a_counted_move_after_from_is_the_window() {
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (query, start, end) in [
            ("from 3 to 5 days from today", "2026-07-17T00:00", "2026-07-20T00:00"),
            ("from 3 to 5 days after today", "2026-07-17T00:00", "2026-07-20T00:00"),
            ("From 3 To 5 Days From Today", "2026-07-17T00:00", "2026-07-20T00:00"),
            ("from three to five days from today", "2026-07-17T00:00", "2026-07-20T00:00"),
            ("from 3 to 5 weeks from today", "2026-08-04T00:00", "2026-08-19T00:00"),
            ("from 3 to 5 days from monday", "2026-07-23T00:00", "2026-07-26T00:00"),
            ("from 3 to 5 hours from today", "2026-07-14T03:00", "2026-07-14T06:00"),
            ("from 1.5 to 3 days from today", "2026-07-15T12:00", "2026-07-18T00:00"),
            ("from 3 to 5 days before today", "2026-07-09T00:00", "2026-07-12T00:00"),
            ("from 3 to 5 days ago", "2026-07-09T00:00", "2026-07-12T00:00"),
            ("desde 3 a 5 días después de hoy", "2026-07-17T00:00", "2026-07-20T00:00"),
            ("desde 3 a 5 días a partir de hoy", "2026-07-17T00:00", "2026-07-20T00:00"),
            ("desde 3 a 5 días antes de hoy", "2026-07-09T00:00", "2026-07-12T00:00"),
        ] {
            let want = (query.to_owned(), QueryComparisonOp::Range, Some(at(start)), Some(at(end)), String::new());
            assert_eq!(row(&analyzer, query), want, "{language} {query}");
        }
    }
}

/// Before a window that opens with `between` or `entre`, `from` and `desde`
/// keep the reading they have before any such range (`from between monday
/// and friday`): a lower bound at the start of the window, not the window.
#[test]
fn from_before_a_between_window_stays_a_lower_bound() {
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (query, start) in [
            ("from between monday and friday", "2026-07-13T00:00"),
            ("from between 3 and 5 days from today", "2026-07-17T00:00"),
            ("from between 3 and 5 days after today", "2026-07-17T00:00"),
            ("from between 3 and 5 days before today", "2026-07-09T00:00"),
            ("from between 3 and 5 days ago", "2026-07-09T00:00"),
            ("from between 3 and 5 hours from tomorrow", "2026-07-15T03:00"),
            ("desde entre el lunes y el viernes", "2026-07-13T00:00"),
            ("desde entre 3 y 5 días después de hoy", "2026-07-17T00:00"),
            ("desde entre 3 y 5 días a partir de hoy", "2026-07-17T00:00"),
            ("desde entre 3 y 5 días antes de hoy", "2026-07-09T00:00"),
        ] {
            let want = (query.to_owned(), QueryComparisonOp::Gte, Some(at(start)), None, String::new());
            assert_eq!(row(&analyzer, query), want, "{language} {query}");
        }
    }
}
