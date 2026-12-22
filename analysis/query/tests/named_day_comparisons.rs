//! Comparisons about a named day must keep the day and the head together.
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language(lang)
        .build()
        .unwrap()
}

fn at(iso: &str) -> i64 {
    DateTime::parse(iso).unwrap().local_seconds()
}

type Bounds = (QueryComparisonOp, Option<i64>, Option<i64>, bool, bool);

fn bounds(a: &OnePassQueryAnalyzer, text: &str) -> Bounds {
    let plan = a.analyze(text).unwrap();
    let [f] = plan.filters.as_slice() else { panic!("{text}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{text}: {f:?}") };
    assert_eq!(f.surface, text, "{text}");
    assert_eq!(&text[f.span.range()], text);
    assert_eq!(plan.free_text, "", "{text}");
    (f.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.start_inclusive, t.end_inclusive)
}

#[test]
fn a_named_day_supplies_midnight_for_a_clock_window() {
    for lang in ["en", "es"] {
        let a = analyzer(lang);
        for (text, start, end) in [
            ("menos de 3 horas después de navidad", "2026-12-25T00:00", "2026-12-25T03:00"),
            ("menos de 90 minutos después de mañana", "2026-07-15T00:00", "2026-07-15T01:30"),
            ("menos de 1 hora después de mañana", "2026-07-15T00:00", "2026-07-15T01:00"),
            ("less than 3 hours after christmas", "2026-12-25T00:00", "2026-12-25T03:00"),
        ] {
            assert_eq!(
                bounds(&a, text),
                (QueryComparisonOp::Range, Some(at(start)), Some(at(end)), true, false),
                "{lang}: {text}"
            );
            assert_eq!(
                bounds(&a, &format!("no {text}")),
                (QueryComparisonOp::Gte, Some(at(end)), None, true, false),
                "{lang}: {text}"
            );
        }
    }
}

#[test]
fn a_joined_negation_keeps_the_named_boundary() {
    for lang in ["en", "es"] {
        let a = analyzer(lang);
        for (text, start) in [
            ("no less than 0 days from today", "2026-07-14T00:00"),
            ("no menos de 0 días a partir de hoy", "2026-07-14T00:00"),
            ("no less than 1 day from today", "2026-07-15T00:00"),
            ("no menos de 1 día a partir de hoy", "2026-07-15T00:00"),
            ("no less than 3 days from today", "2026-07-17T00:00"),
            ("no menos de 3 días a partir de hoy", "2026-07-17T00:00"),
            ("no less than 3 days after christmas", "2026-12-28T00:00"),
            ("not less than 3 days after christmas", "2026-12-28T00:00"),
        ] {
            let expected = (QueryComparisonOp::Gte, Some(at(start)), None, true, false);
            assert_eq!(bounds(&a, text), expected);
            for sep in ["\u{2060}", "\u{feff}", "\u{200b}"] {
                let joined = text.replacen(' ', sep, 1);
                assert_eq!(bounds(&a, &joined), expected, "{lang}: {joined:?}");
            }
        }
    }
}

#[test]
fn a_fractional_day_and_hours_form_one_move() {
    for lang in ["en", "es"] {
        let a = analyzer(lang);
        for text in [
            "more than 1.5 days and 2 hours from today",
            "más de 1,5 días y 2 horas a partir de hoy",
            "more than 1 day and 14 hours from today",
            "más de 1 día y 14 horas a partir de hoy",
        ] {
            assert_eq!(
                bounds(&a, text),
                (QueryComparisonOp::Gt, Some(at("2026-07-15T14:00")), None, false, false),
                "{lang}: {text}"
            );
        }
    }
}

#[test]
fn an_empty_clock_window_does_not_expose_the_day_inside() {
    for lang in ["en", "es"] {
        let a = analyzer(lang);
        for text in [
            "menos de 0 horas después de mañana",
            "less than 0 hours after today",
            "less than 0 minutes after today",
            "menos de 0 horas después de hoy",
        ] {
            let plan = a.analyze(text).unwrap();
            assert!(plan.filters.is_empty(), "{text}: {:?}", plan.filters);
        }
    }
}

#[test]
fn a_joined_negation_before_a_day_closes_at_the_moved_instant() {
    for lang in ["en", "es"] {
        let a = analyzer(lang);
        for (text, end) in [
            ("no less than 3 days before christmas", "2026-12-22T00:00"),
            ("no menos de 3 días antes de navidad", "2026-12-22T00:00"),
            ("no less than 1 day before christmas", "2026-12-24T00:00"),
            ("no menos de 1 día antes de navidad", "2026-12-24T00:00"),
        ] {
            let expected = (QueryComparisonOp::Lte, None, Some(at(end)), true, true);
            assert_eq!(bounds(&a, text), expected);
            for sep in ["\u{2060}", "\u{feff}"] {
                assert_eq!(bounds(&a, &text.replacen(' ', sep, 1)), expected);
            }
        }
    }
}
