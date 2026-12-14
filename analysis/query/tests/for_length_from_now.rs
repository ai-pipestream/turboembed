//! `N <length> starting now` runs from the reference instant for that
//! length: `now` is an instant, so the length starts there. Both default
//! profiles read it as one range over the whole query. A length in
//! working days has no reading from an instant and is refused, so the
//! words read on their own.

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
/// the free text left over. A filter that is not temporal says so in its
/// surface and has no bounds.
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

/// Each query is one range filter with the surface and bounds given and
/// the free text given per profile.
fn check(want: &[(&str, &str, &str, &str, &str, &str)]) {
    let mut failures = Vec::new();
    for &(query, surface, start, end, en_free, es_free) in want {
        let row = (surface.to_owned(), QueryComparisonOp::Range, Some(local(start)), Some(local(end)));
        for (language, free) in [("en", en_free), ("es", es_free)] {
            let want = (vec![row.clone()], free.to_owned());
            let got = rows(&analyzer(language), query);
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_clock_length_starting_now_runs_from_the_reference_instant() {
    let whole = |q: &'static str, end: &'static str| (q, q, "2026-07-14T00:00", end, "", "");
    check(&[
        whole("2 hours starting now", "2026-07-14T02:00"),
        whole("2 Hours Starting Now", "2026-07-14T02:00"),
        whole("2 hours beginning now", "2026-07-14T02:00"),
        whole("2 hours starting from now", "2026-07-14T02:00"),
        whole("30 minutes starting now", "2026-07-14T00:30"),
        whole("for 2 hours from now", "2026-07-14T02:00"),
    ]);
}

#[test]
fn a_day_length_starting_now_runs_from_the_reference_instant() {
    check(&[
        ("3 days starting now", "3 days starting now", "2026-07-14T00:00", "2026-07-17T00:00", "", ""),
        ("2 weeks starting now", "2 weeks starting now", "2026-07-14T00:00", "2026-07-28T00:00", "", ""),
    ]);
}

/// A `for` before `starting` is not part of the rule, as with `for 2
/// hours starting tomorrow`: the English profile drops it as a filler
/// word and the Spanish profile keeps it as free text.
#[test]
fn a_leading_for_reads_as_it_does_before_a_day() {
    check(&[
        ("for 2 hours starting now", "2 hours starting now", "2026-07-14T00:00", "2026-07-14T02:00", "", "for"),
        ("for 30 minutes starting now", "30 minutes starting now", "2026-07-14T00:00", "2026-07-14T00:30", "", "for"),
    ]);
}

/// No two filters of these share a word, whatever the separator.
#[test]
fn no_two_filters_share_a_word() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for query in [
            "for 2 hours starting now",
            "for 2 hours\nstarting now",
            "for 2 hours, starting now",
            "3 business days starting now",
            "2 hours starting right now",
            "durante 2 horas a partir de ahora",
        ] {
            let plan = analyzer.analyze(query).unwrap();
            for (i, a) in plan.filters.iter().enumerate() {
                for b in &plan.filters[i + 1..] {
                    let (a, b) = (a.span.range(), b.span.range());
                    assert!(a.end <= b.start || b.end <= a.start, "{language} {query:?}: {:?}", plan.filters);
                }
            }
        }
    }
}
