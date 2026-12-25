//! A relation word before an article and a day or month name binds the same
//! bound in the one-pass query plan and in the grammar-backed query profile
//! (#3811): `after the tomorrow` is on or after the day after the reference
//! in both paths, as `after tomorrow` is. The relation rules take the
//! article themselves, so a day with a time keeps its time: `after the
//! monday at 3pm` is after 15:00 and no whole day. The article is the
//! grammar's own in `after the end of the week` and `after the week`; those
//! stay as they were. A doubled article binds nothing, and a line break may
//! cross between the relation, the article and the day where a paragraph
//! break may not.

use turbo_analysis_layers::{DAY_SECONDS, Relation};
use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

fn local(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

fn on_2026_07_14() -> (OnePassQueryAnalyzer, QueryAnalysisProfile) {
    let date = Date::new(2026, 7, 14).unwrap();
    (
        OnePassQueryAnalyzer::builder().with_reference_date(date).build().unwrap(),
        QueryAnalysisProfile::with_reference_date(date),
    )
}

/// The one-pass plan's temporal filter row: surface, comparison, bounds,
/// relation.
type PlanRow = (String, QueryComparisonOp, Option<i64>, Option<i64>, Relation);

fn plan_row(analyzer: &OnePassQueryAnalyzer, query: &str) -> PlanRow {
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
    assert_eq!(&query[filter.span.range()], filter.surface, "{query:?}");
    (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation)
}

/// The grammar-backed profile's temporal filter row: surface, bounds,
/// relation, and the bound inclusivity that stands in for the one-pass
/// comparison operator.
type ProfileRow = (String, Option<i64>, Option<i64>, Relation, bool, bool);

fn profile_row(profile: &QueryAnalysisProfile, query: &str) -> ProfileRow {
    let analysis = profile.analyze(query).unwrap();
    let mut temporals = analysis.temporal_filters();
    let (filter, t) = temporals.next().unwrap_or_else(|| panic!("{query}: no temporal filter"));
    assert!(temporals.next().is_none(), "{query}: more than one temporal filter");
    assert_eq!(&query[filter.span.range()], filter.surface, "{query:?}");
    (
        filter.surface.clone(),
        t.start_epoch_seconds,
        t.end_epoch_seconds,
        t.modifier.relation,
        t.start_inclusive,
        t.end_inclusive,
    )
}

type Case = (&'static str, QueryComparisonOp, Option<i64>, Option<i64>, Relation, bool, bool);

/// Each query must be one filter over the whole query on both paths: the
/// one-pass row carries the comparison from the issue table, and the
/// profile row carries the same surface, bounds, relation and the
/// inclusivity that encodes that comparison. Every miss is listed.
fn check(cases: &[Case]) {
    let (analyzer, profile) = on_2026_07_14();
    let misses: Vec<String> = cases
        .iter()
        .filter_map(|&(query, comparison, start, end, relation, start_inc, end_inc)| {
            let plan_want = (query.to_owned(), comparison, start, end, relation);
            let profile_want = (query.to_owned(), start, end, relation, start_inc, end_inc);
            let mut misses = Vec::new();
            let plan_got = plan_row(&analyzer, query);
            if plan_got != plan_want {
                misses.push(format!("one-pass got {plan_got:?}, want {plan_want:?}"));
            }
            let profile_got = profile_row(&profile, query);
            if profile_got != profile_want {
                misses.push(format!("profile got {profile_got:?}, want {profile_want:?}"));
            }
            (!misses.is_empty()).then(|| format!("{query}: {}", misses.join("; ")))
        })
        .collect();
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn a_relation_binds_across_the_article_before_a_day_or_month() {
    use QueryComparisonOp::{Gte, Lt};
    use Relation::{After, Before, Since, Until};
    check(&[
        ("after tomorrow", Gte, local("2026-07-16T00:00"), None, After, true, false),
        ("after the tomorrow", Gte, local("2026-07-16T00:00"), None, After, true, false),
        ("before the tomorrow", Lt, None, local("2026-07-15T00:00"), Before, true, false),
        ("until the tomorrow", Lt, None, local("2026-07-16T00:00"), Until, true, false),
        ("after the today", Gte, local("2026-07-15T00:00"), None, After, true, false),
        ("since the yesterday", Gte, local("2026-07-13T00:00"), None, Since, true, false),
        ("after the monday", Gte, local("2026-07-21T00:00"), None, After, true, false),
        ("after the july", Gte, local("2026-08-01T00:00"), None, After, true, false),
    ]);
}

#[test]
fn the_grammar_owned_article_forms_keep_their_reading() {
    use QueryComparisonOp::Gte;
    use Relation::After;
    check(&[
        ("after the end of the week", Gte, local("2026-07-20T00:00"), None, After, true, false),
        ("after the week", Gte, local("2026-07-20T00:00"), None, After, true, false),
    ]);
}

/// A day with a clock time or a part of the day after the article keeps
/// it: the bound is that time on that day, and the relation takes the
/// whole phrase. A rule that read only `the monday` as a point would cut
/// `at 3pm` off and bound the whole day.
#[test]
fn a_day_with_a_time_after_the_article_keeps_its_time() {
    use QueryComparisonOp::{Gt, Gte, Lt};
    use Relation::{After, Before, Since};
    check(&[
        ("after the monday at 3pm", Gt, local("2026-07-20T15:00"), None, After, false, false),
        ("since the monday at 3pm", Gte, local("2026-07-20T15:00"), None, Since, true, false),
        ("prior to the monday at 3pm", Lt, None, local("2026-07-20T15:00"), Before, true, false),
        ("after the july 20 at noon", Gt, local("2026-07-20T12:00"), None, After, false, false),
        ("before the monday morning", Lt, None, local("2026-07-20T08:00"), Before, true, false),
        ("until the monday morning", Lt, None, local("2026-07-20T08:00"), Before, true, false),
        ("before the friday night", Lt, None, local("2026-07-17T20:00"), Before, true, false),
    ]);
}

/// A doubled article binds nothing on either path: the day stays plain,
/// with the relation words left outside the filter surface.
#[test]
fn a_doubled_article_binds_nothing() {
    for query in ["after the the tomorrow", "since the the yesterday"] {
        let (analyzer, profile) = on_2026_07_14();
        let (surface, day) = if query.contains("yesterday") {
            ("yesterday", local("2026-07-13T00:00"))
        } else {
            ("tomorrow", local("2026-07-15T00:00"))
        };
        let next = day.map(|s| s + DAY_SECONDS);
        let plan = plan_row(&analyzer, query);
        assert_eq!(plan.0, surface, "one-pass {query:?}");
        assert_eq!(plan.1, QueryComparisonOp::Range, "one-pass {query:?}");
        assert_eq!((plan.2, plan.3, plan.4), (day, next, Relation::None), "one-pass {query:?}");
        let profile = profile_row(&profile, query);
        assert_eq!(profile, (surface.to_owned(), day, next, Relation::None, true, false), "profile {query:?}");
    }
}

/// A line break may cross between the relation, the article and the day;
/// a paragraph break may not. Both paths agree in each case.
#[test]
fn line_breaks_and_paragraph_breaks_between_relation_article_and_day() {
    use QueryComparisonOp::{Gte, Range};
    use Relation::After;
    let bound = local("2026-07-21T00:00");
    for query in ["after the\nmonday", "after\nthe monday", "after\nthe\nmonday"] {
        let (analyzer, profile) = on_2026_07_14();
        assert_eq!(plan_row(&analyzer, query), (query.to_owned(), Gte, bound, None, After), "one-pass {query:?}");
        assert_eq!(
            profile_row(&profile, query),
            (query.to_owned(), bound, None, After, true, false),
            "profile {query:?}"
        );
    }
    // A paragraph break stops the relation on both paths, before the
    // article and after it: the day stays plain, as in `after\n\nmonday`.
    let (day, next) = (local("2026-07-20T00:00"), bound);
    for query in ["after the\n\nmonday", "after\n\nthe monday", "after\n\nmonday"] {
        let (analyzer, profile) = on_2026_07_14();
        assert_eq!(
            plan_row(&analyzer, query),
            ("monday".to_owned(), Range, day, next, Relation::None),
            "one-pass {query:?}"
        );
        assert_eq!(
            profile_row(&profile, query),
            ("monday".to_owned(), day, next, Relation::None, true, false),
            "profile {query:?}"
        );
    }
}
