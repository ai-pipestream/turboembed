//! A query with a zero digit ordinal runs the grammar, which reads no
//! ordinal there, so the query is analysed instead of refused.
use turbo_query::{Date, OnePassQueryAnalyzer, QueryAnalysisProfile};

#[test]
fn zero_digit_ordinals_leave_the_query_analysable() {
    let reference = Date::new(2026, 7, 14).unwrap();
    let dutch: &[&str] = &["0e", "0de", "00e", "de 0e keer", "rapporten van de 0de week"];
    let cases: [(&str, &[&str]); 4] =
        [("nl", dutch), ("nld", dutch), ("en", &["0th", "the 0th row"]), ("es", &["0º", "el 0º lugar"])];
    for (lang, queries) in cases {
        let profile =
            QueryAnalysisProfile::builder().with_default_language(lang).with_reference_date(reference).build().unwrap();
        let one_pass =
            OnePassQueryAnalyzer::builder().with_default_language(lang).with_reference_date(reference).build().unwrap();
        for query in queries {
            let plan = profile.analyze(query).unwrap_or_else(|e| panic!("{lang} {query:?}: {e:?}"));
            assert!(plan.filters.is_empty(), "{lang} {query:?}: {:?}", plan.filters);
            let plan = one_pass.analyze(query).unwrap_or_else(|e| panic!("{lang} {query:?}: {e:?}"));
            assert!(plan.filters.is_empty(), "{lang} {query:?}: {:?}", plan.filters);
        }
    }
}
