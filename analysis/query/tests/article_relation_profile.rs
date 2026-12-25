//! A relation word across an article before a day word, a weekday or a
//! month (`after the tomorrow`, `since the yesterday`, `after the july`)
//! reads one bound with the same surface and the same edges in the
//! one-pass plan (`OnePassQueryAnalyzer`) and in the query profile
//! (`QueryAnalysisProfile`), as the document grammar now reads the
//! article (#3811). Reference: 2026-07-14.

use turbo_query::{Date, OnePassQueryAnalyzer, QueryAnalysisProfile, StructuredFilterPayload};

/// A temporal filter's surface and its start and end in epoch seconds.
type Bound = (String, Option<i64>, Option<i64>);

fn plan(query: &str) -> Vec<Bound> {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("en")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                Some((f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
            }
            _ => None,
        })
        .collect()
}

fn profile(query: &str) -> Vec<Bound> {
    let profile = QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap());
    let analysis = profile.analyze(query).unwrap();
    analysis.temporal_filters().map(|(f, t)| (f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds)).collect()
}

/// Every row reads one one-sided bound over its whole surface on both
/// query paths, with the same edges; every miss is listed.
#[test]
fn a_relation_across_an_article_binds_on_both_query_paths() {
    let rows = [
        "after the tomorrow",
        "before the tomorrow",
        "until the tomorrow",
        "after the today",
        "since the yesterday",
        "after the monday",
        "after the july",
    ];
    let mut misses = Vec::new();
    for query in rows {
        let (one_pass, profiled) = (plan(query), profile(query));
        let one_sided =
            one_pass.len() == 1 && one_pass[0].0 == query && (one_pass[0].1.is_none() != one_pass[0].2.is_none());
        if !one_sided || one_pass != profiled {
            misses.push(format!("{query:?}: plan {one_pass:?}, profile {profiled:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
