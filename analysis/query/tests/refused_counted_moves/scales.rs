//! Check the grammar's base unit and numeral style before treating a
//! fractional count as an impossible move.

use super::{Date, LANGUAGES, QueryAnalysisProfile, QueryComparisonOp, analyzer, local, rows};

#[test]
fn scaled_and_grouped_counts_keep_the_same_window_as_whole_counts() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let a = analyzer(language);
        let p = QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        for (query, control) in [
            ("1.5 to 3 decades ago", "15 to 30 years ago"),
            ("1.5 to 3 decades from today", "15 to 30 years from today"),
            ("1/2 to 3 decades ago", "5 to 30 years ago"),
            ("one and a half to three decades ago", "15 to 30 years ago"),
            ("0.15 to 2 centuries ago", "15 to 200 years ago"),
            ("1,200 to 2,000 months ago", "1200 to 2000 months ago"),
            ("1,200 to 2,000 months from today", "1200 to 2000 months from today"),
            ("hace de 1,5 a 3 semestres", "hace de 9 a 18 meses"),
            ("hace de 1,5 a 3 décadas", "hace de 15 a 30 años"),
            ("hace de 1.200 a 2.000 meses", "hace de 1200 a 2000 meses"),
            ("1,5 tot 3 decennia geleden", "15 tot 30 jaar geleden"),
            ("1.200 tot 2.000 maanden geleden", "1200 tot 2000 maanden geleden"),
            ("1.200 tot 2.000 weekend geleden", "1200 tot 2000 weekend geleden"),
            ("1.5 to twenty-one days from today", "1.5 to 21 days from today"),
        ] {
            // Only the Dutch profile includes the Dutch time grammar.
            if language != "nl" && query.contains(" tot ") {
                continue;
            }
            let (mut expected, _) = rows(&a, control);
            if let [r] = expected.as_mut_slice() {
                r.0 = query.into();
            }
            let (got, free) = rows(&a, query);
            let plan = p.analyze(query).unwrap();
            let whole = p.analyze(control).unwrap();
            if expected.len() != 1
                || got != expected
                || !free.is_empty()
                || plan.filters.len() != 1
                || plan.filters[0].surface != query
                || whole.filters.len() != 1
                || plan.filters[0].kind != whole.filters[0].kind
            {
                failures.push(format!(
                    "{language} {query}: got {got:?}, expected {expected:?}, profile {} filters",
                    plan.filters.len()
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn an_inexact_count_stays_free_text_after_scaling_or_reading_a_hyphen() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let a = analyzer(language);
        let p = QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        for query in [
            "1.25 to 3 decades ago",
            "0.005 to 2 centuries ago",
            "hace de 1,2 a 3 semestres",
            "1,25 tot 3 decennia geleden",
            "1.200 to 2.000 months ago",
            "1,200.5 to 2,000 months ago",
            "hace de 1,200 a 2,000 meses",
            "1,200 tot 2,000 maanden geleden",
            "1,200 tot 2,000 weekend geleden",
            "0,001 tot 3 week geleden",
            "1.5 to twenty-one months from today",
            "1.5 to thirty-two months from today",
            "between 7/14 and 3 months from today",
            "entre 1/2 y 3 meses después de hoy",
        ] {
            let (got, free) = rows(&a, query);
            let plan = p.analyze(query).unwrap();
            if !got.is_empty() || !plan.filters.is_empty() || free.is_empty() || plan.free_text.is_empty() {
                failures.push(format!("{language} {query}: got {got:?}, profile {} filters", plan.filters.len()));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn entre_keeps_a_complete_calendar_range() {
    let query = "entre 15/06 y 3 meses después de hoy";
    let expected = vec![(
        query.to_owned(),
        QueryComparisonOp::Range,
        Some(local("2026-06-15T00:00")),
        Some(local("2026-10-15T00:00")),
    )];
    assert_eq!(rows(&analyzer("es"), query), (expected, String::new()));
}
