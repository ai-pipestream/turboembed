//! Regression cases from the two closed day-range PRs. A source span is
//! consumed only by a real filter, even after a multibyte prefix.
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn surfaces(a: &OnePassQueryAnalyzer, text: &str) -> Vec<String> {
    a.analyze(text)
        .unwrap()
        .filters
        .into_iter()
        .map(|f| {
            assert_eq!(&text[f.span.range()], f.surface, "{text}");
            assert!(f.span.contains(f.value_span), "{text}: {f:?}");
            f.surface
        })
        .collect()
}

#[test]
fn refusals_own_both_endpoints_and_their_year_in_every_profile() {
    for language in ["en", "es", "nl"] {
        let a = analyzer(language);
        for text in [
            "may 31 a 2",
            "jul 31 a 2",
            "mar 31 a 2",
            "oct 31 a 2",
            "31 a 2 de jul",
            "may 31 to 2 in may",
            "july 31 to july 2 2026",
            "july 31-2 in 2026",
            "july 31 to 2 in 2026",
            "31 to 2 of july in 2026",
            "del 31 al 2 de julio del 2026",
            "del 31 de julio al 2 de julio de 2026",
            "del 31.º al 2.º de julio",
            "del 31º al 2º de jul",
            "del trigésimo primero al segundo de julio",
            "van twintig tot vijf mei",
            "december 31 t / m 2",
            "31 t / m 2 december",
            "tussen de 31 en de 2 december",
            "31-2 december",
            "31\u{2013}2 december",
            "van 20 tot 5 december",
            "van 24 tot 1 december",
            "van 20 tot en met 5 december",
            "dec. 31 tot 2",
            "juli de 31e tot de 2e",
            "july the 31st to the 2nd",
            "july, 31 to 2",
        ] {
            assert!(surfaces(&a, text).is_empty(), "{language} {text}: {:?}", surfaces(&a, text));
        }
    }
}

#[test]
fn partial_connectors_and_foreign_months_leave_the_baseline_dates_and_clocks() {
    let cases: &[(&str, &str, &[&str])] = &[
        ("es", "del 31 a el 2 de julio", &["2 de julio"]),
        ("es", "31 - el 2 de julio", &["2 de julio"]),
        ("es", "31 ~ el 2 de julio", &["2 de julio"]),
        ("es", "31 al el 2 de julio", &["2 de julio"]),
        ("es", "entre 31 y el 2 de julio", &["2 de julio"]),
        ("es", "entre el 31 y el 2 de julio", &["2 de julio"]),
        ("es", "entre el 31 y 2 de julio", &["2 de julio"]),
        ("es", "dec 31 ~ el 24 de julio", &["dec 31", "24 de julio"]),
        ("es", "may 20 \u{2013} 5 juli", &["may 20"]),
        ("es", "julio 31 \u{2013} 2", &["julio 31"]),
        ("es", "31 al 2 julio", &["2 julio"]),
        ("es", "31 al 2 van may", &["may"]),
        ("es", "del 31ro al 2da de julio", &["julio"]),
        ("es", "del 31ª al 2ª de julio", &["julio"]),
        ("en", "31 to 2 july", &["2 july"]),
        ("en", "31 to 2 de july", &["july"]),
        // `in` joins the month as `of` does, so the refused range owns it.
        ("en", "between 3 and 1 in next month", &[]),
        ("nl", "31 tot 2 de december", &["december"]),
        ("nl", "20 tot 5 May", &["20 tot 5"]),
        ("nl", "tussen 20 en 5 May", &["tussen 20 en 5"]),
        ("nl", "tussen 20 tot 5 May", &["tussen 20 tot 5"]),
        ("nl", "vanaf 20 tot 5 May", &["20 tot 5"]),
        ("en", "july. 31 to 2", &["july"]),
        ("nl", "juli. 31 tot 2", &["juli"]),
        ("en", "july 31 to 2.5", &["july 31 to 2.5"]),
        ("en", "May 10 to 20 o'clock", &["May 10 to 20"]),
        ("en", "july 31 to 2 O clock", &["july 31", "2 O clock"]),
        ("en", "july 31 to 2 hours", &["july 31", "2 hours"]),
        ("en", "july 31 to 2 hours from", &["july 31", "2 hours"]),
        ("en", "july 31 to 2 minutes from now", &["july", "31 to 2 minutes from now"]),
        ("en", "july 31 to 2 hours from today", &["july", "31 to 2 hours from today"]),
        ("en", "july 31 to 2 days ago", &["july 31 to 2 days ago"]),
        ("en", "july 31 to 2 months from now", &["july 31 to 2 months from now"]),
        ("es", "julio 31 al 2 minutos desde ahora", &["julio 31", "2 minutos desde ahora"]),
        ("nl", "juli 31 tot 2 minuten vanaf nu", &["juli", "31 tot 2 minuten vanaf nu"]),
        ("en", "may 20 2025 to may 5 2026", &["may 20 2025 to may 5 2026"]),
    ];
    for language in ["en", "es", "nl"] {
        let a = analyzer(language);
        for &(lang, text, want) in cases.iter().filter(|c| c.0 == language) {
            assert_eq!(surfaces(&a, text), want, "{lang} {text}");
        }
        assert_eq!(surfaces(&a, "31 to 2 days"), ["2 days"]);
        assert_eq!(surfaces(&a, "31 to 2 hours"), ["2 hours"]);
        assert!(surfaces(&a, "between the 31st and the 2nd hours").is_empty());
    }
}

#[test]
fn decimals_and_a_foreign_month_keep_the_exact_date() {
    for (lang, text, date, start, end) in [
        ("en", "May 31 to 2.75", "May 31", "2027-05-31", "2027-06-01"),
        ("nl", "May 31 tot 2", "May 31", "2027-05-31", "2027-06-01"),
        ("nl", "december 31 tot 2.75", "december 31", "2026-12-31", "2027-01-01"),
        ("nl", "juli 31 tot 24.00", "juli 31", "2026-07-31", "2026-08-01"),
        ("es", "julio 31 al 2.75", "julio 31", "2026-07-31", "2026-08-01"),
    ] {
        let plan = analyzer(lang).analyze(text).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{text}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{text}: {f:?}") };
        let midnight = |d| Some(DateTime::parse(&format!("{d}T00:00")).unwrap().local_seconds());
        assert_eq!(
            (&text[f.span.range()], f.comparison, t.start_epoch_seconds, t.end_epoch_seconds),
            (date, QueryComparisonOp::Range, midnight(start), midnight(end))
        );
    }
}

#[test]
fn a_refusal_between_two_readings_preserves_source_byte_offsets() {
    let text = "café 3pm, del treinta y uno al dos de julio del 2026, 8pm";
    for lang in ["en", "es", "nl"] {
        let plan = analyzer(lang).analyze(text).unwrap();
        let spans: Vec<_> = plan.filters.iter().map(|f| (f.span.range(), f.value_span.range())).collect();
        let clock = |s: &str| {
            let start = text.find(s).unwrap();
            start..start + s.len()
        };
        assert_eq!(spans, [(clock("3pm"), clock("3pm")), (clock("8pm"), clock("8pm"))], "{lang}");
        for word in ["café", "treinta", "dos", "julio", "2026"] {
            assert!(plan.free_text.contains(word), "{plan:?}");
        }
    }
}

#[test]
fn crossing_the_reference_day_does_not_turn_a_reversed_july_pair_into_a_year() {
    for lang in ["en", "es", "nl"] {
        for reference in [Date::new(2026, 6, 30).unwrap(), Date::new(2026, 8, 1).unwrap()] {
            let a = OnePassQueryAnalyzer::builder()
                .with_default_language(lang)
                .with_reference_date(reference)
                .build()
                .unwrap();
            for query in ["july 31 to july 2", "del 31 al 2 de julio", "van 31 tot 2 juli"] {
                let plan = a.analyze(query).unwrap();
                assert!(plan.filters.is_empty(), "{lang} {reference:?} {query}: {:?}", plan.filters);
                assert!(plan.free_text.contains("31") && plan.free_text.contains('2'), "{query}: {}", plan.free_text);
            }
        }
    }
}
