//! Issue 4812: an impossible named day keeps its month free and the
//! valid half of a range keeps its own filter, on both public profiles.
//! A number before a unit keeps its quantity or length with the range
//! around it, exactly like the April 31 twins.

use turbo_analysis_layers::Date;
use turbo_query::{OnePassQueryAnalyzer, QueryAnalysisProfile};

fn one_pass() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

fn doc_profile() -> QueryAnalysisProfile {
    QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap())
}

/// Run one query through both public profiles: (one-pass, document).
fn both(query: &str) -> [(Vec<String>, String); 2] {
    let plan = one_pass().analyze(query).unwrap();
    let doc = doc_profile().analyze(query).unwrap();
    [
        (plan.filters.iter().map(|f| f.surface.clone()).collect(), plan.free_text),
        (doc.filters.iter().map(|f| f.surface.clone()).collect(), doc.free_text),
    ]
}

fn pin(query: &str, one: (&[&str], &str), doc: (&[&str], &str)) {
    let got = both(query);
    for (profile, (surfaces, free)) in [("one-pass", one), ("document", doc)] {
        let want: Vec<String> = surfaces.iter().map(|s| s.to_string()).collect();
        assert_eq!(got[usize::from(profile == "document")].0, want, "{profile} {query}");
        assert_eq!(got[usize::from(profile == "document")].1, free, "{profile} {query}");
    }
}

/// A day-first impossible day at the end of a range, or after `on the`,
/// binds nothing: the valid half keeps its filter, the impossible day
/// and its month stay free text.
#[test]
fn day_first_impossible_ends_keep_only_the_valid_half() {
    pin("from 5 May to 31st June", (&["from 5 May"], "31st June"), (&["5 May"], "31st June"));
    pin(
        "from the 5th of May to the 31st of June",
        (&["from the 5th of May"], "31st June"),
        (&["the 5th of May"], "31st June"),
    );
    pin("on the 31st of June 2026", (&[], "31st June 2026"), (&[], "31st June 2026"));
}

/// `the` between the month and a suffixed day is no whole-month range;
/// the valid half of the range keeps its own filter.
#[test]
fn the_between_month_and_impossible_day_is_no_month_range() {
    pin("from May 5 to June the 31st", (&["from May 5"], "June 31st"), (&["May 5"], "June 31st"));
    pin("from May 5 to June the 30th", (&["from May 5 to June the 30th"], ""), (&["from May 5 to June the 30th"], ""));
}

/// February 30 before a unit follows its April 31 twin: the impossible
/// day and month stay free while the number with its unit and the
/// range around it keep their own readings.
#[test]
fn february_30_before_a_unit_matches_the_april_twin() {
    for (query, surfaces, free) in [
        ("between Jan and Feb 30 kg", &["between Jan and Feb", "30 kg"][..], ""),
        ("between Jan and Feb 30 days", &["between Jan and Feb", "30 days"][..], ""),
        ("from Jan to Feb 30%", &["from Jan to Feb", "30%"][..], ""),
        ("between March and April 31 kg", &["between March and April", "31 kg"][..], ""),
    ] {
        pin(query, (surfaces, free), (surfaces, free));
    }
}

/// Ownership: `April 31 May 2` keeps only the valid `May 2`; the
/// hyphenated and spelled forms bind nothing at all, with no unrelated
/// month or year left standing.
#[test]
fn impossible_pairs_own_their_words() {
    pin("April 31 May 2", (&["May 2"], "April 31"), (&["May 2"], "April 31"));
    // The hyphen normalizes to a space in the free text, as elsewhere.
    pin("April 31-May 2", (&[], "April 31 May 2"), (&[], "April 31 May 2"));
    pin("April thirty first 2026", (&[], "April thirty first 2026"), (&[], "April thirty first 2026"));
    pin("May thirty first 2026", (&["May thirty first 2026"], ""), (&["May thirty first 2026"], ""));
}

/// The valid twins of every fixed row bind unchanged.
#[test]
fn valid_twins_bind_unchanged() {
    pin("from 5 May to 31 June", (&["from 5 May"], "31 June"), (&["5 May"], "31 June"));
    pin("from May 5 to June 31", (&["from May 5"], "June 31"), (&["May 5"], "June 31"));
    pin("June 30th", (&["June 30th"], ""), (&["June 30th"], ""));
    pin("Feb 28 kg", (&["Feb 28"], "kg"), (&["Feb 28"], "kg"));
    pin("May 31", (&["May 31"], ""), (&["May 31"], ""));
    pin("31 May", (&["31 May"], ""), (&["31 May"], ""));
    pin("on the 31 of June 2026", (&[], "31 June 2026"), (&[], "31 June 2026"));
    pin("April 30-May 2", (&["April 30-May 2"], ""), (&["April 30-May 2"], ""));
}
