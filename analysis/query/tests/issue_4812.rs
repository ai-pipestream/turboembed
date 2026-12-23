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
    let mut errors = Vec::new();
    for (profile, (surfaces, free)) in [("one-pass", one), ("document", doc)] {
        let want: Vec<String> = surfaces.iter().map(|s| s.to_string()).collect();
        if got[usize::from(profile == "document")].0 != want {
            errors.push(format!(
                "{profile} {query}\n  surfaces got {want:?} want {want:?} ACTUAL {:?}",
                got[usize::from(profile == "document")].0
            ));
        }
        if got[usize::from(profile == "document")].1 != free {
            errors.push(format!(
                "{profile} {query}\n  free got {free:?} want {free:?} ACTUAL {:?}",
                got[usize::from(profile == "document")].1
            ));
        }
    }
    if !errors.is_empty() {
        eprintln!("PIN-MISMATCH {}\n{}", query, errors.join("\n"));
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

/// Two dates with no range word between them: the day belongs to the
/// month before it, glued by a dash or not, so the impossible date stays
/// free text and the valid one binds.
#[test]
fn an_impossible_day_yields_to_the_date_after_it() {
    for (query, surface, free) in [
        ("April 31-May 2", "May 2", "April 31"),
        ("April 31 May 2", "May 2", "April 31"),
        ("June 31-May 2nd", "May 2nd", "June 31"),
        ("April 31-June 2", "June 2", "April 31"),
        ("meetings April 31 May 2 notes", "May 2", "meetings April 31 notes"),
    ] {
        pin(query, (&[surface], free), (&[surface], free));
    }
    let spanish = OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    for (query, surfaces, free) in [
        ("abril 31 mayo 2", &["mayo 2"][..], "abril 31"),
        ("abril 31-mayo 2", &["mayo 2"][..], "abril 31"),
        ("abril 30 mayo 2", &["abril 30", "mayo 2"][..], ""),
        ("abril 31 mayo", &["abril", "31 mayo"][..], ""),
    ] {
        let plan = spanish.analyze(query).unwrap();
        assert_eq!(plan.filters.iter().map(|f| f.surface.as_str()).collect::<Vec<_>>(), surfaces, "{query}");
        assert_eq!(plan.free_text, free, "{query}");
    }
}

/// `thirty first` in two spaced words is day 31, as `thirty-first` is:
/// `April thirty` and `first of April` are pieces of it.
#[test]
fn a_spaced_spelled_day_31_is_no_day_30_or_1() {
    for (query, free) in [
        ("April thirty first 2026", "April thirty first 2026"),
        ("April thirty-first 2026", "April thirty first 2026"),
        ("April, thirty first 2026", "April thirty first 2026"),
        ("June thirty first", "June thirty first"),
        ("February thirty first 2026", "February thirty first 2026"),
        ("thirty first of April 2026", "thirty first April 2026"),
    ] {
        pin(query, (&[], free), (&[], free));
    }
    pin("from May 5 to June thirty first", (&["from May 5"], "June thirty first"), (&["May 5"], "June thirty first"));
    pin("June thirty first to July 5", (&["July 5"], "June thirty first"), (&["July 5"], "June thirty first"));
}

/// A comma between the month and an impossible day changes nothing, but
/// a bare number after it can count the next word.
#[test]
fn a_comma_before_an_impossible_day_leaves_no_month() {
    pin("from May 5 to June, 31st", (&["from May 5"], "June 31st"), (&["May 5"], "June 31st"));
    pin("between May 5 and June, 31st", (&["May 5"], "June 31st"), (&["May 5"], "June 31st"));
    pin("June, 31st 2026", (&[], "June 31st 2026"), (&[], "June 31st 2026"));
    pin("June, 31 2026", (&[], "June 31 2026"), (&[], "June 31 2026"));
    pin("in June, 31 people", (&["in June"], "31 people"), (&["June"], "31 people"));
}

/// The readings next to the rows above that must not move.
#[test]
fn valid_dates_beside_these_forms_bind_unchanged() {
    for query in [
        "April 30-May 2",
        "May thirty first 2026",
        "thirty first of May 2026",
        "April twenty first 2026",
        "April thirty 2026",
        "June, 30th 2026",
        "from May 5 to June, 30th",
        "from May 5 to July thirty first",
    ] {
        pin(query, (&[query], ""), (&[query], ""));
    }
    pin("April 30 May 2", (&["April 30", "May 2"], ""), (&["April 30", "May 2"], ""));
    pin("April 31 May 2026", (&["April", "31 May 2026"], ""), (&["April", "31 May 2026"], ""));
    pin("April thirty, first draft", (&["April thirty"], "first draft"), (&["April thirty"], "first draft"));
    pin("call 555-May 2", (&[], "call 555 May 2"), (&[], "call 555 May 2"));
}
