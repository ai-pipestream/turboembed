//! `thru` joins the dates on either side of it into one range, as
//! `through` does. Reference: Tuesday 2026-07-14, ISO weeks from Monday.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// Each query reads as one range over its whole surface, with these
/// bounds, and leaves no free text.
const ROWS: &[(&str, &str, &str)] = &[
    ("monday thru friday", "2026-07-13T00:00", "2026-07-18T00:00"),
    ("Monday THRU Friday", "2026-07-13T00:00", "2026-07-18T00:00"),
    ("mon thru fri", "2026-07-13T00:00", "2026-07-18T00:00"),
    ("from monday thru friday", "2026-07-13T00:00", "2026-07-18T00:00"),
    ("monday thru\nfriday", "2026-07-13T00:00", "2026-07-18T00:00"),
    ("july 1 thru july 5", "2026-07-01T00:00", "2026-07-06T00:00"),
    ("from july 1 thru next week", "2026-07-01T00:00", "2026-07-27T00:00"),
    ("march thru may", "2027-03-01T00:00", "2027-06-01T00:00"),
    ("2020 thru 2022", "2020-01-01T00:00", "2023-01-01T00:00"),
];

#[test]
fn thru_joins_a_range_in_every_default_profile() {
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = OnePassQueryAnalyzer::builder()
            .with_default_language(lang)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        for &(query, start, end) in ROWS {
            let plan = analyzer.analyze(query).unwrap();
            let got = match plan.filters.as_slice() {
                [f] => match &f.payload {
                    StructuredFilterPayload::Temporal(t) => {
                        Some((f.surface.as_str(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
                    }
                    _ => None,
                },
                _ => None,
            };
            let want = (query, QueryComparisonOp::Range, Some(local(start)), Some(local(end)));
            if got != Some(want) || !plan.free_text.is_empty() {
                let read: Vec<_> = plan.filters.iter().map(|f| (f.surface.as_str(), f.comparison)).collect();
                misses.push(format!("{lang} {query:?}: {read:?} free {:?}", plan.free_text));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A trailing `thru` after an ambiguous month keeps the month filter,
/// exactly as a trailing `through` does.
const AMBIGUOUS_MONTH_ROWS: &[(&str, QueryComparisonOp, Option<&str>, Option<&str>)] = &[
    ("this may thru", QueryComparisonOp::Range, Some("2026-05-01T00:00"), Some("2026-06-01T00:00")),
    ("next may thru", QueryComparisonOp::Range, Some("2027-05-01T00:00"), Some("2027-06-01T00:00")),
    ("last may thru", QueryComparisonOp::Range, Some("2025-05-01T00:00"), Some("2025-06-01T00:00")),
    ("this march thru", QueryComparisonOp::Range, Some("2026-03-01T00:00"), Some("2026-04-01T00:00")),
    ("from this may thru", QueryComparisonOp::Gte, Some("2026-05-01T00:00"), None),
];

#[test]
fn thru_after_an_ambiguous_month_keeps_the_month() {
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = OnePassQueryAnalyzer::builder()
            .with_default_language(lang)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        for &(query, op, start, end) in AMBIGUOUS_MONTH_ROWS {
            let through = query.replace("thru", "through");
            let surface = through.strip_suffix(" through").unwrap();
            let want = (surface, op, start.map(local), end.map(local));
            for form in [query, through.as_str()] {
                let plan = analyzer.analyze(form).unwrap();
                let got = match plan.filters.as_slice() {
                    [f] => match &f.payload {
                        StructuredFilterPayload::Temporal(t) => {
                            Some((f.surface.as_str(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
                        }
                        _ => None,
                    },
                    _ => None,
                };
                if got != Some(want) {
                    let read: Vec<_> = plan.filters.iter().map(|f| (f.surface.as_str(), f.comparison)).collect();
                    misses.push(format!("{lang} {form:?}: {read:?} free {:?}", plan.free_text));
                }
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
