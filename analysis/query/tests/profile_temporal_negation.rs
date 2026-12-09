//! Leading `no` or `not` on one-sided temporal bounds in [`QueryAnalysisProfile`].

use turbo_analysis_layers::{Date, DateTime, Relation};
use turbo_query::{OnePassQueryAnalyzer, QueryAnalysisProfile, StructuredFilterPayload};

type Row = (String, Option<i64>, Option<i64>, bool, bool, Relation);
type Case = (&'static str, Option<i64>, Option<i64>, bool, bool, Relation);

const THREE_PM: Option<i64> = Some(54_000);

fn local(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

fn ref_date() -> Date {
    Date::new(2026, 7, 14).unwrap()
}

fn profile() -> QueryAnalysisProfile {
    QueryAnalysisProfile::with_reference_date(ref_date())
}

fn one_pass() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(ref_date()).build().unwrap()
}

fn profile_row(p: &QueryAnalysisProfile, query: &str) -> Row {
    let analysis = p.analyze(query).unwrap();
    let temporals: Vec<_> = analysis.temporal_filters().collect();
    let [(filter, t)] = temporals.as_slice() else { panic!("{query}: {temporals:?}") };
    assert_eq!(&query[filter.span.range()], filter.surface, "{query:?}");
    (
        filter.surface.clone(),
        t.start_epoch_seconds,
        t.end_epoch_seconds,
        t.start_inclusive,
        t.end_inclusive,
        t.modifier.relation,
    )
}

fn one_pass_row(analyzer: &OnePassQueryAnalyzer, query: &str) -> Row {
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
    assert_eq!(&query[filter.span.range()], filter.surface, "{query:?}");
    (
        filter.surface.clone(),
        t.start_epoch_seconds,
        t.end_epoch_seconds,
        t.start_inclusive,
        t.end_inclusive,
        t.modifier.relation,
    )
}

#[test]
fn profile_negates_one_sided_temporal_bounds() {
    use Relation::{After, Before, Since, Until};

    let p = profile();
    let analyzer = one_pass();

    let cases: &[Case] = &[
        // Issue #3601 repro cases.
        ("no later than 3pm", None, THREE_PM, true, true, Until),
        ("no-later-than 3pm", None, THREE_PM, true, true, Until),
        ("not before 3pm", THREE_PM, None, true, false, Since),
        ("not after 2016", None, local("2017-01-01T00:00"), true, false, Before),
        ("no later than 3pm tomorrow", None, local("2026-07-15T15:00"), true, true, Until),
        // Additional negated forms and separators.
        ("no\u{2060}later than 3pm", None, THREE_PM, true, true, Until),
        ("no earlier than 3pm", THREE_PM, None, true, false, Since),
        ("not until 3pm", THREE_PM, None, true, false, Since),
        ("not as late as 3pm", THREE_PM, None, false, false, After),
        ("not <= 3pm", THREE_PM, None, false, false, After),
        ("not since 3pm", None, THREE_PM, true, false, Before),
        ("no antes de las 3 de la tarde", THREE_PM, None, true, false, Since),
    ];

    let mut misses = Vec::new();
    for &(query, start, end, start_inc, end_inc, relation) in cases {
        let want = (query.to_owned(), start, end, start_inc, end_inc, relation);
        let got_profile = profile_row(&p, query);
        if got_profile != want {
            misses.push(format!("profile {query:?}: got {got_profile:?}, want {want:?}"));
        }
        let got_one_pass = one_pass_row(&analyzer, query);
        if got_one_pass != want {
            misses.push(format!("one_pass {query:?}: got {got_one_pass:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn profile_preserves_unnegated_and_separated_bounds() {
    use Relation::{After, Before, Since, Until};

    let p = profile();
    for (query, surface, start, end, start_inc, end_inc, relation) in [
        ("3pm or earlier", "3pm or earlier", None, THREE_PM, true, true, Until),
        ("before 3pm", "before 3pm", None, THREE_PM, true, false, Before),
        ("later than 3pm", "later than 3pm", THREE_PM, None, false, false, After),
        ("after 2016", "after 2016", local("2017-01-01T00:00"), None, true, false, After),
        ("no flights before 3pm", "before 3pm", None, THREE_PM, true, false, Before),
        ("café: not, before 3pm", "before 3pm", None, THREE_PM, true, false, Before),
        ("not-3pm or later", "3pm or later", THREE_PM, None, true, false, Since),
    ] {
        let want = (surface.to_owned(), start, end, start_inc, end_inc, relation);
        assert_eq!(profile_row(&p, query), want, "{query:?}");
    }
}

#[test]
fn profile_covers_negation_cue_and_one_pass_does_not_double_negate() {
    use Relation::Until;

    let p = profile();
    let analyzer = one_pass();

    let analysis = p.analyze("flights no later than 3pm").unwrap();
    let temporals: Vec<_> = analysis.temporal_filters().collect();
    assert_eq!(temporals.len(), 1);
    assert_eq!(temporals[0].0.surface, "no later than 3pm");
    assert_eq!(analysis.free_text, "flights");

    // A second leading negation word must not be re-applied in one-pass enrichment.
    let double = "not no later than 3pm";
    let want = ("no later than 3pm".to_owned(), None, THREE_PM, true, true, Until);
    assert_eq!(profile_row(&p, double), want);
    assert_eq!(one_pass_row(&analyzer, double), want);
}

#[test]
fn one_pass_value_span_leaves_out_the_negation_cue() {
    let analyzer = one_pass();
    for (query, span, value) in [
        ("not before 3pm", "not before 3pm", "before 3pm"),
        ("no later than 3pm", "no later than 3pm", "later than 3pm"),
        ("no-later-than 3pm", "no-later-than 3pm", "later-than 3pm"),
        ("no\u{2060}later than 3pm", "no\u{2060}later than 3pm", "later than 3pm"),
        ("before 3pm", "before 3pm", "before 3pm"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        assert_eq!(&query[filter.span.range()], span, "{query:?}");
        assert_eq!(&query[filter.value_span.range()], value, "{query:?}");
    }
}
