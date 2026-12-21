//! Keep numeric dates separate from prices and fractional lengths.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language(language)
        .build()
        .unwrap()
}

fn local(iso: &str) -> Option<i64> {
    Some(DateTime::parse(iso).unwrap().local_seconds())
}

#[test]
fn a_dotted_date_and_a_fractional_move_keep_both_spans() {
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (prefix, day, from, until) in [
            ("$", "2.1.2026", "2026-01-02T00:00:00", "2026-01-03T00:00:00"),
            ("€", "2.1.2026", "2026-01-02T00:00:00", "2026-01-03T00:00:00"),
            ("$", "2.1.26", "2026-01-02T00:00:00", "2026-01-03T00:00:00"),
            ("€", "02.01.2026", "2026-01-02T00:00:00", "2026-01-03T00:00:00"),
            ("£", "31.12.2026", "2026-12-31T00:00:00", "2027-01-01T00:00:00"),
            ("", "2.1.2026", "2026-01-02T00:00:00", "2026-01-03T00:00:00"),
        ] {
            for tail in ["½ hour ago", "1/2 hour ago", "half hour ago"] {
                let query = format!("{prefix}{day} {tail}");
                let plan = analyzer.analyze(&query).unwrap();
                assert_eq!(plan.filters.len(), 2, "{language} {query}: {:?}", plan.filters);
                assert!(plan.free_text.is_empty(), "{language} {query}: {:?}", plan.free_text);
                for (filter, (surface, start, end)) in
                    plan.filters.iter().zip([(day, from, until), (tail, "2026-07-13T23:30:00", "2026-07-14T00:30:00")])
                {
                    assert_eq!(filter.surface, surface, "{language} {query}");
                    assert_eq!(&query[filter.span.range()], surface, "{language} {query}");
                    assert_eq!(filter.comparison, QueryComparisonOp::Range);
                    let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                        panic!("{language} {query}: {filter:?}");
                    };
                    assert_eq!(
                        (t.start_epoch_seconds, t.end_epoch_seconds),
                        (local(start), local(end)),
                        "{language} {query}"
                    );
                }
            }
        }
    }
}

#[test]
fn each_dotted_date_keeps_its_year() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let query = "$2.1.2026 ½ hour ago $3.1.2026 1/2 hour ago";
    let plan = analyzer.analyze(query).unwrap();
    let spans: Vec<_> = plan.filters.iter().map(|f| &query[f.span.range()]).collect();
    assert_eq!(spans, ["2.1.2026", "½ hour ago", "3.1.2026", "1/2 hour ago"]);
}

#[test]
fn date_cues_keep_their_bounds_across_a_price_sign() {
    let day = local("2026-01-02T00:00:00");
    let next = local("2026-01-03T00:00:00");
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (cue, op, start, end) in [
            ("on", QueryComparisonOp::Range, day, next),
            ("before", QueryComparisonOp::Lt, None, day),
            ("after", QueryComparisonOp::Gte, next, None),
        ] {
            for sign in ["$", "£", "€", ""] {
                for tail in ["", "½ hour ago", "1/2 hour ago", "half hour ago"] {
                    let date = format!("{cue} {sign}2.1.2026");
                    let query = format!("{date} {tail}");
                    let plan = analyzer.analyze(query.trim_end()).unwrap();
                    assert_eq!(
                        plan.filters.len(),
                        if tail.is_empty() { 1 } else { 2 },
                        "{language} {query}: {:?}",
                        plan.filters
                    );
                    assert!(plan.free_text.is_empty(), "{language} {query}");
                    for (filter, (surface, comparison, a, b)) in plan.filters.iter().zip([
                        (date.as_str(), op, start, end),
                        (tail, QueryComparisonOp::Range, local("2026-07-13T23:30:00"), local("2026-07-14T00:30:00")),
                    ]) {
                        assert_eq!(&query[filter.span.range()], surface, "{language} {query}");
                        assert_eq!(filter.surface, surface, "{language} {query}");
                        let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                            panic!("{language} {query}: {filter:?}");
                        };
                        assert_eq!(
                            (filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds),
                            (comparison, a, b),
                            "{language} {query}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn independent_slash_dates_survive_a_price() {
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (price, amount, date, trailing, from, until) in [
            ("$20", 20.0, "3/4", "", "2027-03-04T00:00:00", "2027-03-05T00:00:00"),
            ("$20", 20.0, "2/29", "", "2028-02-29T00:00:00", "2028-03-01T00:00:00"),
            // A third field keeps the date grammar's ordering for the profile.
            if language == "nl" {
                ("$20", 20.0, "1/2/2026", "", "2026-02-01T00:00:00", "2026-02-02T00:00:00")
            } else {
                ("$20", 20.0, "1/2/2026", "", "2026-01-02T00:00:00", "2026-01-03T00:00:00")
            },
            ("$20", 20.0, "12/25", "", "2026-12-25T00:00:00", "2026-12-26T00:00:00"),
            ("€80", 80.0, "3/4", " dinner", "2027-03-04T00:00:00", "2027-03-05T00:00:00"),
            ("5€", 5.0, "3/4", "", "2027-03-04T00:00:00", "2027-03-05T00:00:00"),
            ("£5", 5.0, "03/04", "", "2027-03-04T00:00:00", "2027-03-05T00:00:00"),
            ("$20", 20.0, "3/4 at 3pm", "", "2027-03-04T15:00:00", "2027-03-04T16:00:00"),
            ("$20", 20.0, "12/5", "", "2026-12-05T00:00:00", "2026-12-06T00:00:00"),
            ("$20", 20.0, "12/5", " dinner", "2026-12-05T00:00:00", "2026-12-06T00:00:00"),
            ("$20", 20.0, "12/5 at 3pm", "", "2026-12-05T15:00:00", "2026-12-05T16:00:00"),
            ("€80", 80.0, "10/3", "", "2026-10-03T00:00:00", "2026-10-04T00:00:00"),
            ("5€", 5.0, "12/5", "", "2026-12-05T00:00:00", "2026-12-06T00:00:00"),
            ("$20", 20.0, "2/2", "", "2027-02-02T00:00:00", "2027-02-03T00:00:00"),
        ] {
            let query = format!("{price} {date}{trailing}");
            let plan = analyzer.analyze(&query).unwrap();
            let [money, day] = plan.filters.as_slice() else {
                panic!("{language} {query}: {:?}", plan.filters);
            };
            assert_eq!(&query[money.span.range()], price);
            assert!(matches!(money.payload, StructuredFilterPayload::Money { amount_f64, .. } if amount_f64 == amount));
            assert_eq!(&query[day.span.range()], date);
            assert_eq!(day.comparison, QueryComparisonOp::Range);
            let StructuredFilterPayload::Temporal(t) = &day.payload else {
                panic!("{language} {query}: {day:?}");
            };
            assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (local(from), local(until)), "{language} {query}");
            assert_eq!(plan.free_text, trailing.trim(), "{language} {query}");
        }
    }
}

#[test]
fn comparison_signs_and_clocks_keep_their_bounds_and_prices_stay_money() {
    let day = local("2026-01-02T00:00:00");
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (query, op, start, end) in [
            ("< 2.1.2026", QueryComparisonOp::Lt, None, day),
            ("< $2.1.2026", QueryComparisonOp::Lt, None, day),
            (">= 2.1.2026", QueryComparisonOp::Gte, day, None),
            (">= €2.1.2026", QueryComparisonOp::Gte, day, None),
            ("before $2026-01-02", QueryComparisonOp::Lt, None, day),
            ("on $1/2/2026", QueryComparisonOp::Range, day, local("2026-01-03T00:00:00")),
            ("after £10:30", QueryComparisonOp::Gt, Some(37_800), None),
            ("before £3pm", QueryComparisonOp::Lt, None, Some(54_000)),
        ] {
            let plan = analyzer.analyze(query).unwrap();
            let [filter] = plan.filters.as_slice() else {
                panic!("{language} {query}: {:?}", plan.filters);
            };
            let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                panic!("{language} {query}: {filter:?}");
            };
            assert_eq!(&query[filter.span.range()], query);
            assert_eq!(
                (filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds),
                (op, start, end),
                "{language} {query}"
            );
        }
        for (query, price, amount) in [
            ("before $5.50", "$5.50", 5.5),
            ("after £20", "£20", 20.0),
            ("on €500", "€500", 500.0),
            ("before $5m", "$5m", 5_000_000.0),
        ] {
            let plan = analyzer.analyze(query).unwrap();
            let [money] = plan.filters.as_slice() else {
                panic!("{language} {query}: {:?}", plan.filters);
            };
            assert_eq!(&query[money.span.range()], price);
            assert!(matches!(money.payload, StructuredFilterPayload::Money { amount_f64, .. } if amount_f64 == amount));
        }
    }
}

#[test]
fn slash_pairs_after_prices_respect_units_and_the_next_price() {
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (query, price, amount, unit) in [
            ("$5 3/4 second", "$5", 5.0, "3/4 second"),
            ("€12.5 3/4 kg", "€12.5", 12.5, "3/4 kg"),
            ("$1,000.50 3/4 kg", "$1,000.50", 1000.5, "3/4 kg"),
            ("$5 1/2 3pm", "$5", 5.0, "3pm"),
        ] {
            let plan = analyzer.analyze(query).unwrap();
            let [money, value] = plan.filters.as_slice() else {
                panic!("{language} {query}: {:?}", plan.filters);
            };
            assert_eq!(&query[money.span.range()], price);
            assert_eq!(&query[value.span.range()], unit);
            assert!(matches!(money.payload, StructuredFilterPayload::Money { amount_f64, .. } if amount_f64 == amount));
            match (&value.payload, unit) {
                (StructuredFilterPayload::Quantity { si_value_f64, .. }, "3/4 kg") => assert_eq!(*si_value_f64, 0.75),
                (StructuredFilterPayload::Temporal(t), "3/4 second") => assert_eq!(t.duration_ms, Some(750)),
                (StructuredFilterPayload::Temporal(t), "3pm") => assert_eq!(t.start_epoch_seconds, Some(54_000)),
                _ => panic!("{language} {query}: {value:?}"),
            }
            assert_eq!(plan.free_text, if unit == "3pm" { "1 2" } else { "" }, "{language} {query}");
        }
        for query in ["€5 3/4 kg", "5€ 3/4 kg", "$5 3/4 months ago", "$5 3/4%", "$5 3/4 €", "$20 2/30"] {
            let plan = analyzer.analyze(query).unwrap();
            assert!(matches!(plan.filters[0].payload, StructuredFilterPayload::Money { .. }));
            assert!(
                !plan.filters.iter().any(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))),
                "{language} {query}: {:?}",
                plan.filters
            );
        }
        let query = "$20 3/4 €10";
        let plan = analyzer.analyze(query).unwrap();
        let spans: Vec<_> = plan.filters.iter().map(|f| &query[f.span.range()]).collect();
        assert_eq!(spans, ["$20", "3/4", "€10"]);
    }
    let query = "$5 3/4 per hour";
    let plan = analyzer("en").analyze(query).unwrap();
    let [money] = plan.filters.as_slice() else {
        panic!("{query}: {:?}", plan.filters);
    };
    assert_eq!(&query[money.span.range()], query);
    assert!(matches!(money.payload, StructuredFilterPayload::Money { amount_f64: 5.75, .. }));
}

#[test]
fn explicit_year_keeps_dutch_date_order_after_a_suffix_price() {
    let analyzer = analyzer("nl");
    for (price, amount, date, start, end) in [
        ("5,50€", 5.5, "1/2/2026", "2026-02-01T00:00:00", "2026-02-02T00:00:00"),
        ("20$", 20.0, "1/2/2026", "2026-02-01T00:00:00", "2026-02-02T00:00:00"),
        ("5£", 5.0, "12-03-1985", "1985-03-12T00:00:00", "1985-03-13T00:00:00"),
        ("5€", 5.0, "12/03/1985 10:00", "1985-03-12T10:00:00", "1985-03-12T10:01:00"),
        ("5€", 5.0, "1.2.2026", "2026-02-01T00:00:00", "2026-02-02T00:00:00"),
    ] {
        let query = format!("{price} {date}");
        let plan = analyzer.analyze(&query).unwrap();
        let [money, day] = plan.filters.as_slice() else {
            panic!("{query}: {:?}", plan.filters);
        };
        assert_eq!(&query[money.span.range()], price);
        assert!(matches!(money.payload, StructuredFilterPayload::Money { amount_f64, .. } if amount_f64 == amount));
        assert_eq!(&query[day.span.range()], date);
        let StructuredFilterPayload::Temporal(t) = &day.payload else {
            panic!("{query}: {day:?}");
        };
        assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (local(start), local(end)), "{query}");
        assert!(plan.free_text.is_empty(), "{query}");
    }
}

#[test]
fn price_magnitude_does_not_decide_between_a_fraction_and_a_date() {
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (price, amount) in [("$5", 5.0), ("$20", 20.0)] {
            for (tail, day) in [
                ("1/2", None),
                ("3/4", Some("2027-03-04T00:00:00")),
                ("on 1/2", Some(if language == "nl" { "2027-02-01T00:00:00" } else { "2027-01-02T00:00:00" })),
                ("1/2/2026", Some(if language == "nl" { "2026-02-01T00:00:00" } else { "2026-01-02T00:00:00" })),
            ] {
                let query = format!("{price} {tail}");
                let plan = analyzer.analyze(&query).unwrap();
                let [money, rest @ ..] = plan.filters.as_slice() else { panic!("{language} {query}") };
                assert_eq!(&query[money.span.range()], price);
                assert!(
                    matches!(money.payload, StructuredFilterPayload::Money { amount_f64, .. } if amount_f64 == amount)
                );
                if let Some(day) = day {
                    let [date] = rest else { panic!("{language} {query}: {rest:?}") };
                    let StructuredFilterPayload::Temporal(t) = &date.payload else { panic!("{query}: {date:?}") };
                    assert_eq!(t.start_epoch_seconds, local(day), "{language} {query}");
                    assert!(plan.free_text.is_empty(), "{language} {query}");
                } else {
                    assert!(rest.is_empty(), "{language} {query}: {rest:?}");
                    assert_eq!(plan.free_text, "1 2", "{language} {query}");
                }
            }
        }
    }
}
