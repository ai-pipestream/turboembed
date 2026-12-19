//! A negated `less than` head after a day, in the query: a fraction of a
//! day or a week is that many hours, so `no-less than 1.5 days after
//! today` is from tomorrow at 12:00 as on main, and a negation on the
//! line before the comparison word stays free text beside the plain
//! window.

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

#[test]
fn a_negated_day_fraction_is_a_lower_bound_at_its_hours() {
    let mut failures = Vec::new();
    for (languages, query, start) in [
        (&["en", "es", "nl"][..], "no-less than 1.5 days after today", "2026-07-15T12:00"),
        (&["en", "es", "nl"], "no\u{2060}less than 1.5 days after today", "2026-07-15T12:00"),
        (&["en", "es", "nl"], "no\u{200b}less than 1.5 days after today", "2026-07-15T12:00"),
        (&["en", "es", "nl"], "no\u{feff}less than 1.5 days after today", "2026-07-15T12:00"),
        (&["en", "es", "nl"], "not-less than 1.5 days after today", "2026-07-15T12:00"),
        (&["en", "es", "nl"], "no-less than 1.5 days after tomorrow", "2026-07-16T12:00"),
        (&["en", "es", "nl"], "no-less than 1.5 days after monday", "2026-07-21T12:00"),
        (&["en", "es", "nl"], "no-less than 1.5 weeks after today", "2026-07-24T12:00"),
        (&["es"], "no-menos de 1.5 días después de hoy", "2026-07-15T12:00"),
        (&["nl"], "niet minder dan 1,5 dag na vandaag", "2026-07-15T12:00"),
    ] {
        for language in languages {
            let want = (vec![(query.to_owned(), QueryComparisonOp::Gte, Some(local(start)), None)], String::new());
            let got = rows(&analyzer(language), query);
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_negation_on_the_line_before_stays_free_beside_the_window() {
    let mut failures = Vec::new();
    for (languages, query, window, free, start, end) in [
        (
            &["en", "es", "nl"][..],
            "no\nless than 3 hours after today",
            "less than 3 hours after today",
            "no",
            "2026-07-14T00:00",
            "2026-07-14T03:00",
        ),
        (
            &["en", "es", "nl"],
            "not\nless than 30 minutes after tomorrow",
            "less than 30 minutes after tomorrow",
            "not",
            "2026-07-15T00:00",
            "2026-07-15T00:30",
        ),
        (
            &["en", "es"],
            "He said no\nLess than 3 hours after today passed",
            "Less than 3 hours after today",
            "said no passed",
            "2026-07-14T00:00",
            "2026-07-14T03:00",
        ),
        (
            &["es"],
            "no\nmenos de 3 horas después de hoy",
            "menos de 3 horas después de hoy",
            "no",
            "2026-07-14T00:00",
            "2026-07-14T03:00",
        ),
        // Main joined these two Spanish negations across a line break;
        // every sibling (`no` + `más de 3 días después de hoy`, `no` +
        // `menos de 3 días`) already left it free.
        (
            &["es"],
            "no\nmenos de 3 días después de hoy",
            "menos de 3 días después de hoy",
            "no",
            "2026-07-15T00:00",
            "2026-07-17T00:00",
        ),
        (
            &["es"],
            "no\nmenos de 3 días desde hoy",
            "menos de 3 días desde hoy",
            "no",
            "2026-07-15T00:00",
            "2026-07-17T00:00",
        ),
        (
            &["nl"],
            "niet\nminder dan 3 uur na vandaag",
            "minder dan 3 uur na vandaag",
            "niet",
            "2026-07-14T00:00",
            "2026-07-14T03:00",
        ),
    ] {
        for language in languages {
            let row = (window.to_owned(), QueryComparisonOp::Range, Some(local(start)), Some(local(end)));
            let want = (vec![row], free.to_owned());
            let got = rows(&analyzer(language), query);
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
