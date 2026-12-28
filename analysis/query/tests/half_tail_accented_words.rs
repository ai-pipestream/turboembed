//! A word of a half tail spelled with an accent reads as the lexer folds
//! it. The Dutch and Spanish grammars drop an accent from a word, composed
//! (`dág`, `én`) or combining (`da\u{301}g`, `e\u{301}n`), so the punctuated
//! tail refuses whole in every such spelling of its unit, its joining
//! word, its article, its half and its closing word, in both analyzers,
//! and no duration reads alone before `geleden` or `ago`.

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

/// The composed twin of each combining spelling refuses whole too, and
/// so does an accent on any other word of the tail.
#[test]
fn an_accented_word_of_a_punctuated_half_tail_refuses_whole() {
    check(&[
        // The unit, with the accent composed into its letter.
        ("nl", "1 dág, en een half geleden", &[], "1 dág half geleden"),
        ("nl", "1 däg, en een half geleden", &[], "1 däg half geleden"),
        ("nl", "1 wëek, en een half geleden", &[], "1 wëek half geleden"),
        ("nl", "1 máánd, en een half geleden", &[], "1 máánd half geleden"),
        ("es", "1 dîa, y media ago", &[], "1 dîa media ago"),
        // The joining word, composed and combining, before both tails.
        ("nl", "1 dag, én een half geleden", &[], "1 dag én half geleden"),
        ("nl", "1 dag, e\u{301}n een half geleden", &[], "1 dag e\u{301}n half geleden"),
        ("nl", "1 dag, én half geleden", &[], "1 dag én half geleden"),
        ("nl", "1 maand - én een half geleden", &[], "1 maand én half geleden"),
        // The article, the half and the closing word.
        ("nl", "1 week, en één half geleden", &[], "1 week één half geleden"),
        ("nl", "1 week, en een hálf geleden", &[], "1 week hálf geleden"),
        ("nl", "1 week, en een half geléden", &[], "1 week half geléden"),
        ("nl", "1 week, en een half gele\u{301}den", &[], "1 week half gele\u{301}den"),
        ("es", "1 quincena, y média ago", &[], "1 quincena média ago"),
        ("es", "1 semana, y me\u{301}dia geleden", &[], "1 semana me\u{301}dia geleden"),
        // Every word at once.
        ("nl", "1 dág, én één hálf geléden", &[], "1 dág én één hálf geléden"),
        // The tables serve the three languages together, so the fold
        // does too: no lone `1 month` reads before an accented tail.
        ("en", "1 month, and a hálf ago", &[], "1 month hálf ago"),
    ]);
}

/// With no punctuation the grammar reads the move itself in an accented
/// spelling, and the fold refuses none of it. A clock length keeps its
/// duration before an accented tail as before a plain one.
#[test]
fn an_accented_spaced_tail_and_a_clock_length_read_as_their_plain_twins() {
    check(&[
        ("nl", "1 dag en een half geleden", &["1 dag en een half geleden"], ""),
        ("nl", "1 dag én een half geleden", &["1 dag én een half geleden"], ""),
        ("nl", "1 week en één half geleden", &["1 week en één half geleden"], ""),
        ("nl", "1 week en een hálf geleden", &["1 week en een hálf geleden"], ""),
        ("nl", "1 week en een half geléden", &["1 week en een half geléden"], ""),
        ("nl", "1 week en een hálf na vandaag", &["1 week en een hálf na vandaag"], ""),
        ("nl", "1 uur, en een half geleden", &["1 uur"], "half geleden"),
        ("nl", "1 úur, en een half geleden", &["1 úur"], "half geleden"),
        ("nl", "1 uur, én een half geleden", &["1 uur"], "én half geleden"),
    ]);
}

/// A spaced half tail the analyzers do not read as a move refuses whole
/// in an accented spelling as in the plain one: no length reads alone
/// beside a bare `ago` or a bare day.
#[test]
fn an_accented_spaced_tail_the_grammar_refuses_reads_no_lone_length() {
    check(&[
        ("es", "1 mes y media ago", &[], "1 mes media ago"),
        ("es", "1 mes y média ago", &[], "1 mes média ago"),
        ("es", "1 mes, y média ago", &[], "1 mes média ago"),
        ("nl", "een week en een half na het weekend", &[], "week half weekend"),
        ("nl", "een week én een half na het weekend", &[], "week én half weekend"),
        ("es", "1 día y médio después de hoy", &[], "1 día médio después hoy"),
    ]);
}
