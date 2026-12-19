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
fn a_slash_date_that_cannot_form_a_mixed_number_survives_a_price() {
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (price, amount, date, trailing, from, until) in [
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
