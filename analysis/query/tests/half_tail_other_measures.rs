//! A speed, a rate or a distance whose unit ends in a word of time, such
//! as `50 km/hr` or `10 light years`, is no length of time: a punctuated
//! half tail before `ago` or `geleden` leaves it alone, in both analyzers.

use turbo_query::{Date, OnePassQueryAnalyzer, QueryAnalysisProfile};

/// The filter surfaces and the free text of `query`, checked to be the
/// same in the profile and the one-pass analyzer.
fn read(language: &str, query: &str) -> (Vec<String>, String) {
    let date = Date::new(2026, 7, 14).unwrap();
    let profile =
        QueryAnalysisProfile::builder().with_default_language(language).with_reference_date(date).build().unwrap();
    let one_pass =
        OnePassQueryAnalyzer::builder().with_default_language(language).with_reference_date(date).build().unwrap();
    let analysis = profile.analyze(query).unwrap();
    let plan = one_pass.analyze(query).unwrap();
    let surfaces: Vec<String> = analysis.filters.iter().map(|filter| filter.surface.clone()).collect();
    let one_pass_surfaces: Vec<String> = plan.filters.iter().map(|filter| filter.surface.clone()).collect();
    assert_eq!(surfaces, one_pass_surfaces, "{language} {query:?}: the analyzers disagree on the filters");
    assert_eq!(analysis.free_text, plan.free_text, "{language} {query:?}: the analyzers disagree on the free text");
    (surfaces, analysis.free_text)
}

fn check(rows: &[(&str, &str, &[&str], &str)]) {
    let mut failures = Vec::new();
    for &(language, query, filters, free) in rows {
        let (got, got_free) = read(language, query);
        if got != filters || got_free != free {
            failures.push(format!(
                "{language} {query:?}:\n   got {got:?}, free {got_free:?}\n  want {filters:?}, free {free:?}"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The quantity reads as it does with no closing word after the half.
#[test]
fn a_measure_that_ends_in_a_time_word_keeps_its_quantity() {
    check(&[
        ("en", "50 km/hr, and a half ago", &["50 km/hr"], "half ago"),
        ("en", "10 m/sec, and a half ago", &["10 m/sec"], "half ago"),
        ("en", "50 km per hour, and a half ago", &["50 km per hour"], "half ago"),
        ("en", "100 MB/sec, and a half ago", &["100 MB/sec"], "half ago"),
        ("en", "10 light years, and a half ago", &["10 light years"], "half ago"),
        ("nl", "100 km/uur, en een half geleden", &["100 km/uur"], "half geleden"),
        ("nl", "100 km per uur, en een half geleden", &["100 km per uur"], "half geleden"),
        ("es", "50 km/hora, y media geleden", &["50 km/hora"], "media geleden"),
        ("es", "50 km por hora, y media geleden", &["50 km por hora"], "media geleden"),
    ]);
}

/// A length of time read as a quantity is still refused with its tail.
#[test]
fn a_length_of_time_read_as_a_quantity_is_still_refused() {
    check(&[
        ("en", "3000000 hours, and a half ago", &[], "3000000 hours half ago"),
        ("nl", "3000000 uur, en een half geleden", &[], "3000000 uur half geleden"),
        ("en", "1 month, and a half ago", &[], "1 month half ago"),
        ("nl", "1 maand, en een half geleden", &[], "1 maand half geleden"),
    ]);
}
