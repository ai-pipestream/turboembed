//! A number beside a sign the money reader reads
//! ([`turbo_numeric::money::DEFAULT_SYMBOLS`], the eleven `Sc` signs it maps
//! to a currency) is a price and never the whole part of a following spaced
//! fractional length; other `Sc` signs (`¢`, `₦`) price nothing. A glyph
//! glued to the number (`$5½`) is part of it and stays with the length.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

#[derive(Debug, PartialEq)]
enum Kind {
    Money(String, f64),
    Temporal(String, QueryComparisonOp, Option<i64>, Option<i64>),
    Duration(String, Option<i64>),
    Other(String),
}

fn kinds(a: &OnePassQueryAnalyzer, query: &str) -> (Vec<Kind>, String) {
    let plan = a.analyze(query).unwrap();
    let out = plan
        .filters
        .iter()
        .map(|f| match &f.payload {
            StructuredFilterPayload::Money { amount_f64, .. } => Kind::Money(f.surface.clone(), *amount_f64),
            StructuredFilterPayload::Temporal(t)
                if t.start_epoch_seconds.is_none() && t.end_epoch_seconds.is_none() =>
            {
                Kind::Duration(f.surface.clone(), t.duration_ms)
            }
            StructuredFilterPayload::Temporal(t) => {
                Kind::Temporal(f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
            }
            _ => Kind::Other(f.surface.clone()),
        })
        .collect();
    (out, plan.free_text)
}

#[test]
fn currency_prefix_and_suffix_keep_price_separate_from_half_hour_in_english() {
    let half_ago = (Some(local("2026-07-13T23:30:00")), Some(local("2026-07-14T00:30:00")));
    for lang in ["en", "es", "nl"] {
        let a = analyzer(lang);
        for (query, price, time_surface) in [
            ("$5 ½ hour ago", "$5", "½ hour ago"),
            ("€5 ½ hour ago", "€5", "½ hour ago"),
            ("£5 ½ hour ago", "£5", "½ hour ago"),
            ("¥5 ½ hour ago", "¥5", "½ hour ago"),
            ("€5 1/2 hour ago", "€5", "1/2 hour ago"),
            ("£5 1/2 hour ago", "£5", "1/2 hour ago"),
            ("5$ ½ hour ago", "5$", "½ hour ago"),
            ("5€ ½ hour ago", "5€", "½ hour ago"),
            ("5€ 1/2 hour ago", "5€", "1/2 hour ago"),
        ] {
            let (got, free) = kinds(&a, query);
            let want = vec![
                Kind::Money(price.into(), 5.0),
                Kind::Temporal(time_surface.into(), QueryComparisonOp::Range, half_ago.0, half_ago.1),
            ];
            assert_eq!((got, free), (want, String::new()), "{lang} {query:?}");
        }
    }
}

#[test]
fn currency_prefix_and_suffix_keep_price_separate_in_spanish_and_dutch() {
    let es = analyzer("es");
    let half_ago = (Some(local("2026-07-13T23:30:00")), Some(local("2026-07-14T00:30:00")));
    for (query, price) in [("€5 ½ hora atrás", "€5"), ("£5 ½ hora atrás", "£5"), ("5€ ½ hora atrás", "5€")]
    {
        let (got, free) = kinds(&es, query);
        let want = vec![Kind::Money(price.into(), 5.0), Kind::Duration("½ hora".into(), Some(1_800_000))];
        assert_eq!((got, free), (want, "atrás".into()), "es {query:?}");
    }
    for (query, price) in [("€5 hace ½ hora", "€5"), ("£5 hace ½ hora", "£5")] {
        let (got, free) = kinds(&es, query);
        let want = vec![
            Kind::Money(price.into(), 5.0),
            Kind::Temporal("hace ½ hora".into(), QueryComparisonOp::Range, half_ago.0, half_ago.1),
        ];
        assert_eq!((got, free), (want, String::new()), "es {query:?}");
    }

    let nl = analyzer("nl");
    for (query, price) in [("5$ ½ uur geleden", "5$"), ("5€ ½ uur geleden", "5€"), ("€5 ½ uur geleden", "€5")]
    {
        let (got, free) = kinds(&nl, query);
        let want = vec![
            Kind::Money(price.into(), 5.0),
            Kind::Temporal("½ uur geleden".into(), QueryComparisonOp::Range, half_ago.0, half_ago.1),
        ];
        assert_eq!((got, free), (want, String::new()), "nl {query:?}");
    }
}

#[test]
fn a_mixed_number_reads_five_and_a_half_hours_with_or_without_a_price_sign() {
    let five_half_ago = (Some(local("2026-07-13T18:30:00")), Some(local("2026-07-13T19:30:00")));
    for lang in ["en", "es", "nl"] {
        let a = analyzer(lang);
        for query in ["5 ½ hour ago", "5 1/2 hour ago", "5½ hour ago"] {
            let (got, free) = kinds(&a, query);
            let want = vec![Kind::Temporal(query.into(), QueryComparisonOp::Range, five_half_ago.0, five_half_ago.1)];
            assert_eq!((got, free), (want, String::new()), "{lang} {query:?}");
        }
        // A glyph glued to a priced whole is part of its number: the
        // numeric money scan reads no vulgar fraction, and the grammar
        // money reading of `$5½` as 5.5 yields to the length here.
        for &(sign, _) in turbo_numeric::money::DEFAULT_SYMBOLS.iter() {
            let query = format!("{sign}5½ hour ago");
            let (got, free) = kinds(&a, &query);
            let want =
                vec![Kind::Temporal("5½ hour ago".into(), QueryComparisonOp::Range, five_half_ago.0, five_half_ago.1)];
            assert_eq!((got, free), (want, String::new()), "{lang} {query:?}");
        }
        let (got, free) = kinds(&a, "$5¾ hour ago");
        let want = vec![Kind::Temporal(
            "5¾ hour ago".into(),
            QueryComparisonOp::Range,
            Some(local("2026-07-13T18:15:00")),
            Some(local("2026-07-13T19:15:00")),
        )];
        assert_eq!((got, free), (want, String::new()), "{lang} three quarters");
    }
}

/// A sign glued after a date or a clock opens the next amount (`7/4/2026€20`):
/// the date and the clock keep the reading they have beside a spaced price.
#[test]
fn a_sign_that_opens_the_next_amount_leaves_the_time_before_it() {
    let a = analyzer("en");
    let day = |from: &str, to: &str| (Some(local(from)), Some(local(to)));
    for (query, surface, (start, end), price, free) in [
        ("7/4/2026€20", "7/4/2026", day("2026-07-04T00:00:00", "2026-07-05T00:00:00"), "€20", ""),
        ("12/25$5", "12/25", day("2026-12-25T00:00:00", "2026-12-26T00:00:00"), "$5", ""),
        ("in 2024€5 was cheap", "in 2024", day("2024-01-01T00:00:00", "2025-01-01T00:00:00"), "€5", "cheap"),
        ("3pm€5", "3pm", (Some(15 * 3600), Some(16 * 3600)), "€5", ""),
    ] {
        let (got, got_free) = kinds(&a, query);
        let amount = if price.ends_with("20") { 20.0 } else { 5.0 };
        let want = vec![
            Kind::Temporal(surface.into(), QueryComparisonOp::Range, start, end),
            Kind::Money(price.into(), amount),
        ];
        assert_eq!((got, got_free), (want, free.to_owned()), "{query:?}");
    }
    // A sign that closes an amount stays its price sign: the clock after
    // the price reads.
    let (got, _) = kinds(&a, "5€ 3pm");
    let want = vec![
        Kind::Money("5€".into(), 5.0),
        Kind::Temporal("3pm".into(), QueryComparisonOp::Range, Some(15 * 3600), Some(16 * 3600)),
    ];
    assert_eq!(got, want);
}

/// Every sign the money reader reads before or after an amount is a price
/// sign: the price and the half hour after it stay apart.
#[test]
fn every_sign_the_money_reader_reads_is_a_price_sign() {
    let half_ago = (Some(local("2026-07-13T23:30:00")), Some(local("2026-07-14T00:30:00")));
    for lang in ["en", "es", "nl"] {
        let a = analyzer(lang);
        for &(sign, _) in turbo_numeric::money::DEFAULT_SYMBOLS.iter() {
            for (price, fraction) in [
                (format!("{sign}5"), "½ hour ago"),
                (format!("{sign}5"), "1/2 hour ago"),
                (format!("5{sign}"), "½ hour ago"),
                (format!("5{sign}"), "1/2 hour ago"),
            ] {
                let query = format!("{price} {fraction}");
                let (got, free) = kinds(&a, &query);
                let want = vec![
                    Kind::Money(price, 5.0),
                    Kind::Temporal(fraction.into(), QueryComparisonOp::Range, half_ago.0, half_ago.1),
                ];
                assert_eq!((got, free), (want, String::new()), "{lang} {query:?}");
            }
        }
    }
}

/// A sign the money reader does not read (`¢`, `₦`, `₱`, the fullwidth dollar)
/// is no price sign, so the number stays the whole part of the length.
#[test]
fn a_sign_the_money_reader_does_not_read_leaves_the_length_whole() {
    let five_half_ago = (Some(local("2026-07-13T18:30:00")), Some(local("2026-07-13T19:30:00")));
    for lang in ["en", "es", "nl"] {
        let a = analyzer(lang);
        for (query, surface, free) in [
            ("¢5 ½ hour ago", "5 ½ hour ago", ""),
            ("¢5 1/2 hour ago", "5 1/2 hour ago", ""),
            ("price ¢5 ½ hour ago", "5 ½ hour ago", "price"),
            ("₦5 ½ hour ago", "5 ½ hour ago", ""),
            ("₱5 ½ hour ago", "5 ½ hour ago", ""),
            ("\u{ff04}5 ½ hour ago", "5 ½ hour ago", ""),
        ] {
            let (got, got_free) = kinds(&a, query);
            let want = vec![Kind::Temporal(surface.into(), QueryComparisonOp::Range, five_half_ago.0, five_half_ago.1)];
            assert_eq!((got, got_free), (want, free.to_owned()), "{lang} {query:?}");
        }
    }
}

/// A sign right after a year, a date or a clock (`2024€`, `1/2€`, `10:30€`)
/// is no price sign of it: the year, date or clock keeps its own reading.
#[test]
fn a_sign_after_a_year_date_or_clock_keeps_its_reading() {
    let year = (Some(local("2024-01-01T00:00:00")), Some(local("2025-01-01T00:00:00")));
    let second_of_january = (Some(local("2027-01-02T00:00:00")), Some(local("2027-01-03T00:00:00")));
    let half_past_ten = (Some(10 * 3600 + 30 * 60), Some(10 * 3600 + 31 * 60));
    let second_of_january_2024 = (Some(local("2024-01-02T00:00:00")), Some(local("2024-01-03T00:00:00")));
    let second_of_january_2026 = (Some(local("2026-01-02T00:00:00")), Some(local("2026-01-03T00:00:00")));
    let three_pm = (Some(15 * 3600), Some(16 * 3600));
    for lang in ["en", "es"] {
        let a = analyzer(lang);
        for (query, surface, (start, end), free) in [
            ("2024$", "2024", year, ""),
            ("2024€", "2024", year, ""),
            ("2024£", "2024", year, ""),
            ("budget 2024€", "2024", year, "budget"),
            ("1/2€", "1/2", second_of_january, ""),
            ("10:30€", "10:30", half_past_ten, ""),
            ("2024-01-02€", "2024-01-02", second_of_january_2024, ""),
            ("2024/01/02€", "2024/01/02", second_of_january_2024, ""),
            ("2.1.2026€", "2.1.2026", second_of_january_2026, ""),
            ("3pm€", "3pm", three_pm, ""),
        ] {
            let (got, got_free) = kinds(&a, query);
            let want = vec![Kind::Temporal(surface.into(), QueryComparisonOp::Range, start, end)];
            assert_eq!((got, got_free), (want, free.to_owned()), "{lang} {query:?}");
        }
    }
}

/// A sign after a decimal amount prices it (`12.5€`, `5,50€`); a Dutch day
/// and month joined by a dash (`5-10€`) stays the date.
#[test]
fn a_sign_after_a_decimal_amount_prices_it_and_a_dutch_date_stays() {
    let three_pm = (Some(15 * 3600), Some(16 * 3600));
    let a = analyzer("en");
    for (query, price, amount) in [("12.5€ 3pm", "12.5€", 12.5), ("5,50€ 3pm", "5,50€", 5.5)] {
        let (got, free) = kinds(&a, query);
        let want = vec![
            Kind::Money(price.into(), amount),
            Kind::Temporal("3pm".into(), QueryComparisonOp::Range, three_pm.0, three_pm.1),
        ];
        assert_eq!((got, free), (want, String::new()), "{query:?}");
    }
    let (got, free) = kinds(&analyzer("nl"), "5-10€");
    let fifth_of_october = (Some(local("2026-10-05T00:00:00")), Some(local("2026-10-06T00:00:00")));
    let want = vec![Kind::Temporal("5-10".into(), QueryComparisonOp::Range, fifth_of_october.0, fifth_of_october.1)];
    assert_eq!((got, free), (want, String::new()));
}

/// A sign glued before a clock or a date (`€3pm`, `€10:30`, `€1/2/2026`) is
/// no price sign of it: it keeps its reading, while a bare four-digit or
/// scaled amount (`€2024`, `€5m`) stays money.
#[test]
fn a_sign_before_a_date_or_clock_keeps_its_reading_while_a_bare_amount_stays_money() {
    let three_pm = (Some(15 * 3600), Some(16 * 3600));
    let half_past_ten = (Some(10 * 3600 + 30 * 60), Some(10 * 3600 + 31 * 60));
    let second_of_january_2026 = (Some(local("2026-01-02T00:00:00")), Some(local("2026-01-03T00:00:00")));
    let second_of_january_2024 = (Some(local("2024-01-02T00:00:00")), Some(local("2024-01-03T00:00:00")));
    for lang in ["en", "es", "nl"] {
        let a = analyzer(lang);
        for (query, surface, (start, end)) in [
            ("€3pm", "3pm", three_pm),
            ("£3pm", "3pm", three_pm),
            ("$3pm", "3pm", three_pm),
            ("€10:30", "10:30", half_past_ten),
            ("£10:30", "10:30", half_past_ten),
            ("$10:30", "10:30", half_past_ten),
            ("€1/2/2026", "1/2/2026", second_of_january_2026),
            ("£1/2/2026", "1/2/2026", second_of_january_2026),
            ("$1/2/2026", "1/2/2026", second_of_january_2026),
            ("€2.1.2026", "2.1.2026", second_of_january_2026),
            ("€2024-01-02", "2024-01-02", second_of_january_2024),
            ("€2024/01/02", "2024/01/02", second_of_january_2024),
        ] {
            let (got, free) = kinds(&a, query);
            let want = vec![Kind::Temporal(surface.into(), QueryComparisonOp::Range, start, end)];
            assert_eq!((got, free), (want, String::new()), "{lang} {query:?}");
        }
        for (query, amount) in
            [("€2024", 2024.0), ("£2024", 2024.0), ("$2024", 2024.0), ("€5m", 5_000_000.0), ("$5M", 5_000_000.0)]
        {
            let (got, free) = kinds(&a, query);
            assert_eq!((got, free), (vec![Kind::Money(query.into(), amount)], String::new()), "{lang} {query:?}");
        }
    }
}

/// Across one line break a bare whole still joins its fraction and a priced
/// number stays apart; a paragraph break splits even a bare whole.
#[test]
fn line_and_paragraph_breaks_between_price_or_whole_and_fraction() {
    let half_ago = (Some(local("2026-07-13T23:30:00")), Some(local("2026-07-14T00:30:00")));
    let five_half_ago = (Some(local("2026-07-13T18:30:00")), Some(local("2026-07-13T19:30:00")));
    for lang in ["en", "es", "nl"] {
        let a = analyzer(lang);
        for (query, price, time_surface) in
            [("€5\n½ hour ago", "€5", "½ hour ago"), ("5€\n1/2 hour ago", "5€", "1/2 hour ago")]
        {
            let (got, free) = kinds(&a, query);
            let want = vec![
                Kind::Money(price.into(), 5.0),
                Kind::Temporal(time_surface.into(), QueryComparisonOp::Range, half_ago.0, half_ago.1),
            ];
            assert_eq!((got, free), (want, String::new()), "{lang} {query:?}");
        }
        let (got, free) = kinds(&a, "5\n½ hour ago");
        let want =
            vec![Kind::Temporal("5\n½ hour ago".into(), QueryComparisonOp::Range, five_half_ago.0, five_half_ago.1)];
        assert_eq!((got, free), (want, String::new()), "{lang} single line break");

        let (got, free) = kinds(&a, "5\n\n½ hour ago");
        let want = vec![Kind::Temporal("½ hour ago".into(), QueryComparisonOp::Range, half_ago.0, half_ago.1)];
        assert_eq!((got, free), (want, "5".into()), "{lang} paragraph break");
    }
}

/// A year-month or a non-dollar range keeps its date or range reading.
#[test]
fn year_month_and_prefixed_ranges_are_not_partial_prices() {
    let january = (Some(local("2024-01-01T00:00:00")), Some(local("2024-02-01T00:00:00")));
    let july = (Some(local("2026-07-01T00:00:00")), Some(local("2026-08-01T00:00:00")));
    let half_ago = (Some(local("2026-07-13T23:30:00")), Some(local("2026-07-14T00:30:00")));
    let start = Some(local("2026-07-13T11:30:00"));
    for lang in ["en", "es"] {
        let a = analyzer(lang);
        for (query, surface, bounds) in
            [("2024-01€", "2024-01", january), ("2024-1€", "2024-1", january), ("2026-07€", "2026-07", july)]
        {
            let (got, free) = kinds(&a, query);
            let want = vec![Kind::Temporal(surface.into(), QueryComparisonOp::Range, bounds.0, bounds.1)];
            assert_eq!((got, free), (want, String::new()), "{lang} {query:?}");
        }
        let (got, free) = kinds(&a, "2024-01€ ½ hour ago");
        let want = vec![
            Kind::Temporal("2024-01".into(), QueryComparisonOp::Range, january.0, january.1),
            Kind::Temporal("½ hour ago".into(), QueryComparisonOp::Range, half_ago.0, half_ago.1),
        ];
        assert_eq!((got, free), (want, String::new()), "{lang}");
    }
    // A leading dollar price stays outside the following time window.
    let end = Some(local("2026-07-13T12:30:00"));
    for lang in ["en", "es", "nl"] {
        let a = analyzer(lang);
        for tail in ["12 ½ hour ago", "12 1/2 hour ago"] {
            let query = format!("$10-{tail}");
            let time = Kind::Temporal(tail.into(), QueryComparisonOp::Range, start, end);
            let want = vec![Kind::Money("$10".into(), 10.0), time];
            assert_eq!(kinds(&a, &query), (want, String::new()), "{lang} {query:?}");
        }
    }
    for query in ["€10-12 ½ hour ago", "£10-12 ½ hour ago"] {
        let (got, free) = kinds(&analyzer("en"), query);
        let want = vec![Kind::Temporal(
            "10-12 ½ hour ago".into(),
            QueryComparisonOp::Range,
            start,
            Some(local("2026-07-13T15:00:00")),
        )];
        assert_eq!((got, free), (want, String::new()), "{query:?}");
    }
}

/// A sign after a bare year outside 1900..=2099 (`1492€`, `2100$`) is no price
/// sign either: the grammars read years from 1000 to 2999.
#[test]
fn a_sign_after_a_year_outside_1900_to_2099_keeps_its_year() {
    for lang in ["en", "es", "nl"] {
        let a = analyzer(lang);
        for year in [1000, 1492, 1700, 1899, 2100, 2999] {
            let bounds =
                (Some(local(&format!("{year}-01-01T00:00:00"))), Some(local(&format!("{}-01-01T00:00:00", year + 1))));
            for sign in ["$", "€", "£"] {
                let query = format!("{year}{sign}");
                let (got, free) = kinds(&a, &query);
                let want = vec![Kind::Temporal(year.to_string(), QueryComparisonOp::Range, bounds.0, bounds.1)];
                assert_eq!((got, free), (want, String::new()), "{lang} {query:?}");
            }
        }
    }
}

/// A grouped prefix amount with two group marks (`€1,000,000`, `€1.000.000`)
/// is one amount, so the price and the half hour after it stay apart.
#[test]
fn grouped_prefix_amounts_with_two_group_marks_stay_prices() {
    let half_ago = (Some(local("2026-07-13T23:30:00")), Some(local("2026-07-14T00:30:00")));
    let en = analyzer("en");
    for &(sign, _) in turbo_numeric::money::DEFAULT_SYMBOLS.iter() {
        for (price, amount) in [(format!("{sign}1,000,000"), 1_000_000.0), (format!("{sign}1,000,000.50"), 1_000_000.5)]
        {
            let query = format!("{price} ½ hour ago");
            let (got, free) = kinds(&en, &query);
            let want = vec![
                Kind::Money(price, amount),
                Kind::Temporal("½ hour ago".into(), QueryComparisonOp::Range, half_ago.0, half_ago.1),
            ];
            assert_eq!((got, free), (want, String::new()), "en {query:?}");
        }
    }
    for lang in ["es", "nl"] {
        let a = analyzer(lang);
        for &(sign, _) in turbo_numeric::money::DEFAULT_SYMBOLS.iter() {
            for (price, amount) in
                [(format!("{sign}1.000.000"), 1_000_000.0), (format!("{sign}1.000.000,50"), 1_000_000.5)]
            {
                let query = format!("{price} ½ hour ago");
                let (got, free) = kinds(&a, &query);
                let want = vec![
                    Kind::Money(price, amount),
                    Kind::Temporal("½ hour ago".into(), QueryComparisonOp::Range, half_ago.0, half_ago.1),
                ];
                assert_eq!((got, free), (want, String::new()), "{lang} {query:?}");
            }
        }
    }
}

/// The price signs are exactly the `Sc` symbols the money reader maps to a
/// currency; `Sc` signs it does not read price nothing.
#[test]
fn price_signs_are_the_money_readers_sc_symbols() {
    for &(sign, _) in turbo_numeric::money::DEFAULT_SYMBOLS.iter() {
        assert_eq!(turbo_unicode::category::general_category(sign), turbo_unicode::GeneralCategory::Sc, "{sign:?}");
    }
    for sign in ['\u{00A2}', '\u{00A4}', '\u{20A6}', '\u{20B1}', '\u{FF04}'] {
        assert_eq!(turbo_unicode::category::general_category(sign), turbo_unicode::GeneralCategory::Sc, "{sign:?}");
        assert!(!turbo_numeric::money::DEFAULT_SYMBOLS.iter().any(|&(s, _)| s == sign), "{sign:?}");
    }
    let five_half_ago = (Some(local("2026-07-13T18:30:00")), Some(local("2026-07-13T19:30:00")));
    let (got, free) = kinds(&analyzer("en"), "¤5 ½ hour ago");
    let want = vec![Kind::Temporal("5 ½ hour ago".into(), QueryComparisonOp::Range, five_half_ago.0, five_half_ago.1)];
    assert_eq!((got, free), (want, String::new()));
}

#[test]
fn four_digit_amounts_outside_year_range_are_prices() {
    let three_pm = (Some(15 * 3600), Some(16 * 3600));
    for (query, price, amount) in [("3000€ 3pm", "3000€", 3000.0), ("9999€ 3pm", "9999€", 9999.0)] {
        let (got, free) = kinds(&analyzer("en"), query);
        let want = vec![
            Kind::Money(price.into(), amount),
            Kind::Temporal("3pm".into(), QueryComparisonOp::Range, three_pm.0, three_pm.1),
        ];
        assert_eq!((got, free), (want, String::new()), "{query:?}");
    }
}

#[test]
fn a_fraction_after_a_price_does_not_become_a_date() {
    for lang in ["en", "es", "nl"] {
        let a = analyzer(lang);
        for &(sign, _) in turbo_numeric::money::DEFAULT_SYMBOLS.iter() {
            for (query, surface) in
                [(format!("{sign}5 1/2"), format!("{sign}5")), (format!("5{sign} 1/2"), format!("5{sign}"))]
            {
                let (got, free) = kinds(&a, &query);
                assert_eq!(got, vec![Kind::Money(surface, 5.0)], "{lang} {query:?}");
                assert_eq!(free, "1 2", "{lang} {query:?}");
            }
        }
        for (query, free) in [("€5 1/3", "1 3"), ("5$ 1/4", "1 4"), ("€5 1/2 was cheap", "1 2 cheap")] {
            let (got, left) = kinds(&a, query);
            assert_eq!(got.len(), 1, "{lang} {query:?}: {got:?}");
            assert!(matches!(got[0], Kind::Money(_, _)), "{lang} {query:?}: {got:?}");
            let expected = if query.ends_with("was cheap") && lang == "es" { "1 2 was cheap" } else { free };
            assert_eq!(left, expected, "{lang} {query:?}");
        }
    }
}

#[test]
fn priced_fraction_pieces_do_not_recombine_as_dates_or_clocks() {
    for lang in ["en", "es", "nl"] {
        let a = analyzer(lang);
        for &(sign, _) in turbo_numeric::money::DEFAULT_SYMBOLS.iter() {
            for amount in ["12.5", "1,000", "1,000,000"] {
                let prefix = format!("{sign}{amount} 1/2");
                let suffix = (lang == "en").then(|| format!("{amount}{sign} 1/2"));
                for query in std::iter::once(prefix).chain(suffix) {
                    let (got, free) = kinds(&a, &query);
                    assert_eq!(got.len(), 1, "{lang} {query:?}: {got:?}");
                    assert!(matches!(got[0], Kind::Money(_, _)), "{lang} {query:?}: {got:?}");
                    assert_eq!(free, "1 2", "{lang} {query:?}: {free:?}");
                }
            }
        }
        for query in ["5$ 1/2 dag", "5$ 1/2 dagen", "5$ 1/2 maand"] {
            let (got, free) = kinds(&a, query);
            assert_eq!(got.len(), 1, "{lang} {query:?}: {got:?}");
            assert!(matches!(got[0], Kind::Money(_, _)), "{lang} {query:?}: {got:?}");
            assert!(free.contains('1') && free.contains('2'), "{lang} {query:?}: {free:?}");
        }
        for (query, temporal) in [
            ("€5 1/2 ago", if lang == "en" { &[][..] } else { &["ago"][..] }),
            ("€12.5 1/2 3pm", &["3pm"][..]),
            ("€1,000 1/2 in 3 hours", &["in 3 hours"][..]),
        ] {
            let (got, _) = kinds(&a, query);
            let surfaces: Vec<&str> = got
                .iter()
                .filter_map(|kind| match kind {
                    Kind::Temporal(surface, ..) | Kind::Duration(surface, _) => Some(surface.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(surfaces, temporal, "{lang} {query:?}: {got:?}");
        }
    }
}

#[test]
fn priced_fractions_keep_valid_lengths_and_quantities_only() {
    for (lang, query, fragment) in [
        ("en", "before $5 1/2 month", "1/2"),
        ("en", "on $5 3/4 year", "3/4"),
        ("en", "after $12.5 1/4 day was cheap", "1/4"),
        ("nl", "€12.5 1/2 dag", "1/2"),
    ] {
        let (got, _) = kinds(&analyzer(lang), query);
        assert!(
            got.iter().any(|kind| matches!(kind, Kind::Duration(surface, ..) if surface.contains(fragment))),
            "{lang} {query:?}: {got:?}"
        );
    }
    for (query, fragment) in [("$1,000.50 1/2 kg", "1/2 kg"), ("€12.5 1/2 meters", "1/2 meters")] {
        let (got, _) = kinds(&analyzer("en"), query);
        assert!(
            got.iter().any(|kind| matches!(kind, Kind::Other(surface) if surface.contains(fragment))),
            "{query:?}: {got:?}"
        );
    }
    for lang in ["en", "es", "nl"] {
        for query in ["€5 1/3 hora", "5$ 1/3 hora", "€5 1/3 minuut", "€5 1/3 hrs", "€5 1/3 sec"] {
            let (got, _) = kinds(&analyzer(lang), query);
            assert_eq!(got.len(), 1, "{lang} {query:?}: {got:?}");
            assert!(matches!(got[0], Kind::Money(_, _)), "{lang} {query:?}: {got:?}");
        }
    }
    for (query, price, amount, length, ms) in [
        ("$5 1/2 sec", "$5", 5.0, "1/2 sec", 500),
        ("$5 1/2 second", "$5", 5.0, "1/2 second", 500),
        ("$5 3/4 second", "$5", 5.0, "3/4 second", 750),
        ("5$ 1/2 sec", "5$", 5.0, "1/2 sec", 500),
        ("€1,000 1/2 second", "€1,000", 1000.0, "1/2 second", 500),
    ] {
        let (got, free) = kinds(&analyzer("en"), query);
        let want = vec![Kind::Money(price.into(), amount), Kind::Duration(length.into(), Some(ms))];
        assert_eq!((got, free), (want, String::new()), "{query:?}");
    }
    let three_pm = (Some(15 * 3600), Some(16 * 3600));
    let fifteen = (Some(15 * 3600), Some(15 * 3600 + 60));
    for (query, price, clock, bounds) in [
        ("$5 1/2 at 15:00", "$5", "15:00", fifteen),
        ("€5 1/2 at 15:00", "€5", "15:00", fifteen),
        ("$5 1/2 at 3pm", "$5", "3pm", three_pm),
        ("€5 1/2 at 3pm", "€5", "3pm", three_pm),
        ("5$ 1/2 at 3pm", "5$", "3pm", three_pm),
        ("$5 1/2 3pm", "$5", "3pm", three_pm),
    ] {
        let (got, free) = kinds(&analyzer("en"), query);
        let want = vec![
            Kind::Money(price.into(), 5.0),
            Kind::Temporal(clock.into(), QueryComparisonOp::Range, bounds.0, bounds.1),
        ];
        assert_eq!((got, free), (want, "1 2".into()), "{query:?}");
    }
}

#[test]
fn suffix_currency_signs_keep_leading_zero_hhmm_clocks() {
    for lang in ["en", "es"] {
        let a = analyzer(lang);
        for &(sign, _) in turbo_numeric::money::DEFAULT_SYMBOLS.iter() {
            for (digits, seconds) in [("0000", 0), ("0600", 21_600), ("0730", 27_000), ("0959", 35_940)] {
                let query = format!("{digits}{sign}");
                let (got, free) = kinds(&a, &query);
                let want =
                    vec![Kind::Temporal(digits.into(), QueryComparisonOp::Range, Some(seconds), Some(seconds + 60))];
                assert_eq!((got, free), (want, String::new()), "{lang} {query:?}");
            }
        }
    }
}
