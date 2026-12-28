//! A `within` conjunction that says clock units before working days is
//! declined, and its tail goes with it (#3795): the query gets no
//! open-ended `from now` bound and no stray length.

use turbo_query::{Date, OnePassQueryAnalyzer};

fn surfaces(language: &str, query: &str) -> Vec<String> {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 17).unwrap())
        .build()
        .unwrap();
    analyzer.analyze(query).unwrap().filters.into_iter().map(|filter| filter.surface).collect()
}

#[test]
fn the_tail_of_a_declined_conjunction_is_no_filter() {
    for (language, query) in [
        ("en", "within one hour and two business days from now"),
        ("en", "within one hour and two business days and 5 minutes"),
        ("en", "reply within one hour and two business days from tomorrow"),
        ("nl", "binnen een uur en twee werkdagen vanaf nu"),
        ("es", "dentro de una hora y 2 días hábiles desde ahora"),
    ] {
        assert_eq!(surfaces(language, query), Vec::<String>::new(), "{query}");
    }
}

#[test]
fn other_within_phrases_keep_their_readings() {
    assert_eq!(surfaces("en", "within one hour from now"), ["one hour from now"]);
    assert_eq!(surfaces("en", "within one hour and two days from now"), ["within one hour", "two days from now"]);
    assert_eq!(
        surfaces("en", "within two business days and one hour from now"),
        ["two business days and one hour from now"]
    );
}

#[test]
fn a_range_after_the_declined_conjunction_is_read_whole() {
    assert_eq!(surfaces("en", "within one hour and two business days from monday"), ["from monday"]);
    assert_eq!(
        surfaces("en", "within one hour and two business days from monday to friday"),
        ["from monday to friday"]
    );
    assert_eq!(
        surfaces("es", "dentro de una hora y dos días hábiles desde el lunes hasta el viernes"),
        ["desde el lunes hasta el viernes"]
    );
}
