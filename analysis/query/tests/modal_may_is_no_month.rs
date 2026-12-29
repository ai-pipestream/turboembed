//! The English modal in `may last 2 days` is no month (#3748). The
//! Spanish time layer reads `may` as the abbreviation of `mayo`, which
//! holds beside a day or a year and where `last` opens a past period.

use turbo_query::{Date, OnePassQueryAnalyzer, QueryAnalysisProfile, StructuredFilterPayload};

/// The surface and value of each temporal filter, the same from
/// AnalyzeQuery and from the query profile, read on 2026-07-14.
fn filters(query: &str) -> Vec<(String, String)> {
    let day = Date::new(2026, 7, 14).unwrap();
    let plan = OnePassQueryAnalyzer::builder().with_reference_date(day).build().unwrap().analyze(query).unwrap();
    let one: Vec<_> = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
            (filter.surface.clone(), t.value_text.clone())
        })
        .collect();
    let analysis = QueryAnalysisProfile::with_reference_date(day).analyze(query).unwrap();
    let profile: Vec<_> = analysis.temporal_filters().map(|(f, t)| (f.surface.clone(), t.value_text.clone())).collect();
    assert_eq!(one, profile, "{query}");
    one
}

fn row(surface: &str, value: &str) -> (String, String) {
    (surface.to_owned(), value.to_owned())
}

#[test]
fn may_before_the_verb_last_is_no_month() {
    assert_eq!(filters("may last 2 days"), [row("2 days", "P2D")]);
    assert_eq!(filters("May last 3 hours"), [row("3 hours", "PT3H")]);
    assert_eq!(filters("the outage may last 2 days"), [row("2 days", "P2D")]);
    assert_eq!(filters("may last"), []);
    let friday = filters("it may last until friday");
    assert_eq!(friday.len(), 1, "{friday:?}");
    assert_eq!(friday[0].0, "until friday");
}

#[test]
fn may_stays_a_month_beside_a_date_or_a_past_period() {
    assert_eq!(filters("may 2026"), [row("may 2026", "2026-05")]);
    assert_eq!(filters("12 may 2026"), [row("12 may 2026", "2026-05-12")]);
    // `last year` and `last week` are periods, so `may` is not their verb cue.
    assert_eq!(filters("may last year")[0], row("may", "XXXX-05"));
    assert_eq!(filters("may last week")[0], row("may", "XXXX-05"));
    // A month on a line of its own.
    assert_eq!(filters("may\nlast 2 days")[0], row("may", "XXXX-05"));
}
