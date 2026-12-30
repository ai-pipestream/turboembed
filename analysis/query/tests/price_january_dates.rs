//! Slash dates after a price can be confused with the fractional
//! part of a mixed number. Check both query APIs and source spans.

use turbo_query::{Date, DateTime, FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, StructuredFilterPayload};

type Row = (String, Option<i64>, Option<i64>);

fn date(surface: &str, start: &str, end: &str) -> Row {
    let seconds = |iso| Some(DateTime::parse(iso).unwrap().local_seconds());
    (surface.into(), seconds(start), seconds(end))
}

fn check(query: &str, expected: &[Row]) {
    check_languages(query, expected, &["en", "es", "nl"]);
}

fn check_languages(query: &str, expected: &[Row], languages: &[&str]) {
    for &language in languages {
        let reference = Date::new(2026, 7, 14).unwrap();
        let plan = OnePassQueryAnalyzer::builder()
            .with_default_language(language)
            .with_reference_date(reference)
            .build()
            .unwrap()
            .analyze(query)
            .unwrap();
        let profile = QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(reference)
            .build()
            .unwrap()
            .analyze(query)
            .unwrap();
        let planned: Vec<_> = plan
            .filters
            .iter()
            .map(|f| {
                assert_eq!(f.surface, &query[f.span.range()]);
                match &f.payload {
                    StructuredFilterPayload::Temporal(t) => {
                        (f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds)
                    }
                    StructuredFilterPayload::Money { .. } => (f.surface.clone(), None, None),
                    _ => panic!("{language} {query}: {f:?}"),
                }
            })
            .collect();
        let analyzed: Vec<_> = profile
            .filters
            .iter()
            .map(|f| {
                assert_eq!(f.surface, &query[f.span.range()]);
                match &f.kind {
                    FilterKind::Temporal(t) => (f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds),
                    FilterKind::Money(_) => (f.surface.clone(), None, None),
                    _ => panic!("{language} {query}: {f:?}"),
                }
            })
            .collect();
        assert_eq!(planned, expected, "plan: {language} {query}");
        assert_eq!(analyzed, expected, "profile: {language} {query}");
    }
}

fn price() -> Row {
    ("$20".into(), None, None)
}

#[test]
fn two_digit_days_stay_dates() {
    check("$20 1/13", &[price(), date("1/13", "2027-01-13T00:00", "2027-01-14T00:00")]);
    check("$20 1/16", &[price(), date("1/16", "2027-01-16T00:00", "2027-01-17T00:00")]);
    check("$20 1/31", &[price(), date("1/31", "2027-01-31T00:00", "2027-02-01T00:00")]);
    check("$20 01/02", &[price(), date("01/02", "2027-01-02T00:00", "2027-01-03T00:00")]);
    check("$20 1/2 2026 at 3pm", &[price(), date("1/2 2026 at 3pm", "2026-01-02T15:00", "2026-01-02T16:00")]);
    check("$20 1/2 2026", &[price(), date("1/2 2026", "2026-01-02T00:00", "2026-01-03T00:00")]);
}

#[test]
fn one_digit_days_keep_both_range_endpoints() {
    for pair in ["1/2-1/5", "1/2 - 1/5", "1/2 to 1/5", "01/02-01/05"] {
        check(&format!("$20 {pair}"), &[price(), date(pair, "2026-01-02T00:00", "2026-01-06T00:00")]);
    }
    check("$20 1/16-1/18", &[price(), date("1/16-1/18", "2026-01-16T00:00", "2026-01-19T00:00")]);
}

#[test]
fn january_date_survives_a_separate_move() {
    let day = || date("1/16", "2027-01-16T00:00", "2027-01-17T00:00");
    check("$20 1/16 to 3.5 months from today", &[price(), day()]);
    check(
        "$20 1/16 to 3 hours from today",
        &[price(), day(), date("3 hours from today", "2026-07-14T03:00", "2026-07-14T04:00")],
    );
}

#[test]
fn bare_fractions_and_units_do_not_add_calendar_filters() {
    for pair in [
        "1/2",
        "1/3",
        "1/4",
        "1/10",
        "1/11",
        "1/12",
        "1/32",
        "1/2-1/32",
        "1/16-0/0",
        "1/16 hour",
        "1/16 kg",
        "1/2-3/4 months from today",
        "1/16 to 3/4 months from today",
    ] {
        check(&format!("$20 {pair}"), &[price()]);
    }
}

#[test]
fn a_date_shaped_fraction_keeps_its_quantity() {
    let query = "€12.5 1/16 kg";
    for language in ["en", "es", "nl"] {
        let plan =
            OnePassQueryAnalyzer::builder().with_default_language(language).build().unwrap().analyze(query).unwrap();
        let [price, weight] = plan.filters.as_slice() else {
            panic!("{language} {query}: {:?}", plan.filters);
        };
        assert_eq!(&query[price.span.range()], "€12.5");
        assert_eq!(&query[weight.span.range()], "1/16 kg");
        assert!(matches!(weight.payload, StructuredFilterPayload::Quantity { si_value_f64: 0.0625, .. }));
    }
}

#[test]
fn comma_before_the_year_keeps_the_date() {
    check("$20 1/2, 2026", &[price(), date("1/2, 2026", "2026-01-02T00:00", "2026-01-03T00:00")]);
    check("$20 1/2, 2026 at 3pm", &[price(), date("1/2, 2026 at 3pm", "2026-01-02T15:00", "2026-01-02T16:00")]);
}

#[test]
fn a_shared_unit_does_not_turn_an_endpoint_into_a_filter() {
    for pair in
        ["1/2-3/4 kg", "1/2 - 3/4 kg", "1/2~3/4 kg", "1/2 to 3/4 kg", "1/2-1/16 km", "1/2-3/4%", "1/2-3/4 hours"]
    {
        check(&format!("$20 {pair}"), &[price()]);
    }
}

#[test]
fn tilde_between_dates_keeps_the_range() {
    for pair in ["1/2~3/4", "1/2 ~ 3/4"] {
        check(&format!("$20 {pair}"), &[price(), date(pair, "2026-01-02T00:00", "2026-03-05T00:00")]);
    }
}

#[test]
fn dutch_shift_after_a_suffix_price_keeps_the_fraction() {
    for price in ["5€", "5$", "5,50€"] {
        for movement in ["1/2 uur geleden", "½ uur geleden"] {
            check_languages(
                &format!("{price} {movement}"),
                &[(price.into(), None, None), date(movement, "2026-07-13T23:30", "2026-07-14T00:30")],
                &["nl"],
            );
        }
    }
}

#[test]
fn day_qualifiers_after_a_price_need_a_day_word() {
    for (price, pair, qualifier, start, end) in [
        ("€20", "1/2", "working lunch", "2027-01-02T00:00", "2027-01-03T00:00"),
        ("5€", "3/4", "laboral", "2027-03-04T00:00", "2027-03-05T00:00"),
        ("£12.5", "1/16", "hábiles", "2027-01-16T00:00", "2027-01-17T00:00"),
        ("20$", "1/2", "business report", "2027-01-02T00:00", "2027-01-03T00:00"),
        ("$5", "1/2-3/4", "business meeting", "2026-01-02T00:00", "2026-03-05T00:00"),
    ] {
        check(&format!("{price} {pair} {qualifier}"), &[(price.into(), None, None), date(pair, start, end)]);
    }
    for phrase in ["1/2 working days after today", "1/2 días hábiles después de hoy", "1/2\n\nbusiness meeting"] {
        check(&format!("$20 {phrase}"), &[price()]);
    }
}

#[test]
fn a_regional_dollar_price_leaves_the_date_and_its_clock_intact() {
    for price in ["$A5", "$US5", "$CA5", "A$5", "CDN$5"] {
        for day in [
            date("3/4 at 3pm", "2027-03-04T15:00", "2027-03-04T16:00"),
            date("1/16", "2027-01-16T00:00", "2027-01-17T00:00"),
        ] {
            let query = format!("{price} {}", day.0);
            check(&query, &[(price.into(), None, None), day]);
        }
    }
}
