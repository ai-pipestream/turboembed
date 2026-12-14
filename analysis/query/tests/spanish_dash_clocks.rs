//! A dash between Spanish day numbers is insufficient evidence for a clock.

use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

#[test]
fn day_numbers_stay_searchable_in_each_profile() {
    for language in ["es", "en", "nl"] {
        let a = analyzer(language);
        for text in [
            "el 15-20",
            "desde el 15-20",
            "desde el 15 - 20",
            "El 15–20",
            "del 15-20",
            "al 15-20",
            "los 15-20",
            "el 15-20 UTC_foo",
            "el 15-20 pt",
            "el 15-20 ist",
            "el 15-20 h_1",
            "el 15-20\nUTC",
        ] {
            let plan = a.analyze(text).unwrap();
            assert!(plan.filters.is_empty(), "{language} {text}: {:?}", plan.filters);
            for number in ["15", "20"] {
                assert!(
                    plan.free_text.split_whitespace().any(|w| w == number),
                    "{language} {text}: {}",
                    plan.free_text
                );
            }
        }
    }
}

#[test]
fn a_separate_duration_keeps_its_own_number() {
    let plan = analyzer("es").analyze("el 15-20 2h").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!(filter.surface, "2h");
    assert_eq!(plan.free_text, "15 20");
}

#[test]
fn clock_or_calendar_evidence_survives() {
    for language in ["es", "en", "nl"] {
        let a = analyzer(language);
        for text in [
            "15-20",
            "taller 15-20",
            "las 15-20",
            "desde las 15-20",
            "el 15:00-20:00",
            "el 15-20 UTC",
            "el 15-20 GMT",
            "el 15-20 CET",
            "el 15-20 PST",
            "el 15-20 PT",
            "el 15-20 CST",
            "el 15-20 h",
            "el 15-20 horas",
            "el 15-20 hrs",
        ] {
            let plan = a.analyze(text).unwrap();
            let [filter] = plan.filters.as_slice() else { panic!("{language} {text}: {:?}", plan.filters) };
            assert_eq!(filter.comparison, QueryComparisonOp::Range, "{language} {text}");
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{text}") };
            assert_eq!(
                (t.start_epoch_seconds, t.end_epoch_seconds),
                (Some(15 * 3600), Some(20 * 3600)),
                "{language} {text}"
            );
        }
        for text in ["el 15-20 de julio", "del 15 al 20 de julio"] {
            let plan = a.analyze(text).unwrap();
            let [filter] = plan.filters.as_slice() else { panic!("{language} {text}: {:?}", plan.filters) };
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{text}") };
            assert_eq!(filter.comparison, QueryComparisonOp::Range, "{language} {text}");
            assert!(t.end_epoch_seconds.unwrap() - t.start_epoch_seconds.unwrap() >= 5 * 86400, "{language} {text}");
        }
    }
}
