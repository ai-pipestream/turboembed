//! What the amounts of made-up texts say of their currencies.

use std::collections::{BTreeMap, BTreeSet};

use turbo_analysis::ViewId;

use super::*;
use crate::MoneyExtractor;

/// The amounts of `text` with their marks.
fn read(text: &str) -> (Money, Vec<Mark>) {
    let mut money = Money::new(ViewId::SOURCE);
    MoneyExtractor::default().scan(text, &mut money);
    let marks = money.spans.iter().map(|(ix, span)| mark(text, span, money.currency[ix.get()])).collect();
    (money, marks)
}

/// Each amount as its own currency or as the sign it shares.
fn marks(text: &str) -> Vec<String> {
    let name = |mark| match mark {
        Mark::Own(currency) => currency.to_string(),
        Mark::Shared(sign) => sign.to_string(),
    };
    read(text).1.into_iter().map(name).collect()
}

/// What `text` shows of a bare `$`: the currency, or `not` one.
fn dollars(text: &str) -> String {
    let (money, marks) = read(text);
    match shown(text, &money, &marks, '$') {
        Shown { carried: Some(currency), not: None } => currency.to_string(),
        Shown { carried: None, not: Some(currency) } => format!("not {currency}"),
        Shown { carried: None, not: None } => String::new(),
        both => panic!("{both:?}"),
    }
}

#[test]
fn an_amount_says_its_currency_or_shares_a_sign() {
    let cases: [(&str, &[&str]); 13] = [
        ("It cost $50 and then -$1.2M.", &["$", "$"]),
        ("It cost US$50, A$50, NZ$ 50 or R$50.", &["USD", "AUD", "NZD", "BRL"]),
        ("It cost \u{A3}50, 70\u{A3} and \u{A5}50.", &["\u{A3}", "\u{A3}", "\u{A5}"]),
        ("It cost 50 AUD and EUR 50.", &["AUD", "EUR"]),
        ("It cost \u{20AC}50, 50 euros and 50\u{20B9}.", &["EUR", "EUR", "INR"]),
        ("It cost 50 dollars and 50 Pounds.", &["$", "\u{A3}"]),
        ("It cost 50 rupees or 50 pounds sterling.", &["\u{20A8}", "GBP"]),
        ("It cost $50 AUD, or $50 (NZD).", &["AUD", "NZD"]),
        ("It cost AUD $50, or U.S. $50, or US $50.", &["AUD", "USD", "USD"]),
        // The code of the next amount, and codes of no dollar.
        ("They cost $50 AUD 60.", &["$", "AUD"]),
        ("It cost $50 EUR.", &["$"]),
        ("The BUS $50 and the THE $50.", &["$", "$"]),
        ("It cost $50 AUDI.", &["$"]),
    ];
    for (text, want) in cases {
        assert_eq!(marks(text), want, "{text}");
    }
}

#[test]
fn amounts_that_agree_say_the_currency_of_the_bare_ones() {
    for (text, want) in [
        ("A$50 for one and $20 for two.", "AUD"),
        ("A$50, A$60 and 70 AUD, and $20.", "AUD"),
        ("The levy is 50,000 Australian dollars, or $2 a day.", "AUD"),
        ("It made 3 million New Zealand dollars. Then it made $4.", "NZD"),
        ("Exports of AUD15 billion rose by $2 billion.", "AUD"),
        // The headline has the amount of the text without its sign.
        ("Levy of $50,000. The levy of A$50,000 is new. $5 is not.", "AUD"),
        ("Sale for $1.5M. It went for A$1.50 million.", "AUD"),
        // Euros say nothing of a dollar, and no amount is bare.
        ("A$50, 7 euros and $20.", "AUD"),
        ("7 euros and $20.", ""),
        // `R$` is a sign of its own.
        ("R$50 and $20.", ""),
        ("A$50 and A$60.", ""),
        ("$50 and $60.", ""),
        // Two currencies, or a bare one before the first.
        ("A$50, NZ$60 and $20.", ""),
        ("$20 for one and A$50 for two.", ""),
        ("US$50 for one and 60 Canadian dollars and $20.", ""),
        // Words that are no amounts.
        ("The Australian dollar fell. It cost A$5 and $20.", "AUD"),
        ("The Australian dollar fell. It cost $20.", ""),
        ("Many Canadian dollars were spent, $20 of them.", ""),
        ("The part AUD15x costs $20.", "AUD"),
        ("The part XAUD15 costs $20.", ""),
    ] {
        assert_eq!(dollars(text), want, "{text}");
    }
}

#[test]
fn one_amount_in_two_currencies_shows_which_the_sign_is_not() {
    for (text, want) in [
        ("It paid C$50 million ($38 million) for it.", "not CAD"),
        ("It paid C$50 million (about $38 million) for it.", "not CAD"),
        ("It paid C$50 million, or $38 million.", "not CAD"),
        ("It paid C$50 million or about $38 million.", "not CAD"),
        ("It paid $38 million (C$50 million) for it.", "not CAD"),
        ("It paid 50 million Canadian dollars ($38 million).", "not CAD"),
        ("It paid C$50/$38.", "not CAD"),
        // Two amounts.
        ("It paid C$50 or $38.", "CAD"),
        ("It paid C$50 (in 1999) and $38.", "CAD"),
        ("It paid C$50 and, for the boats, or so they said on that day in May, $38.", "CAD"),
    ] {
        assert_eq!(dollars(text), want, "{text}");
    }
}

#[test]
fn the_shared_signs_are_those_the_countries_share() {
    let mut currencies: BTreeMap<char, BTreeSet<Currency>> = BTreeMap::new();
    for (sign, currency) in REGION_CONFIGS.iter().filter_map(|row| row.3) {
        currencies.entry(sign).or_default().insert(currency);
    }
    let shared: BTreeSet<char> = currencies.into_iter().filter(|(_, of)| of.len() > 1).map(|(s, _)| s).collect();
    assert_eq!(shared, SHARED_SIGNS.into());
}

#[test]
fn a_sign_in_a_country_is_its_own_currency() {
    let of = |sign, country| {
        let country = RegionCode::parse(country).unwrap();
        currency_in(sign, country).map(|c| c.to_string())
    };
    for (sign, country, want) in [
        ('$', "AU", Some("AUD")),
        ('$', "HK", Some("HKD")),
        ('$', "US", Some("USD")),
        ('$', "DE", None),
        ('$', "BR", None),
        ('\u{A3}', "GB", Some("GBP")),
        ('\u{A3}', "AU", None),
        ('\u{A5}', "CN", Some("CNY")),
    ] {
        assert_eq!(of(sign, country).as_deref(), want, "{sign} {country}");
    }
}

/// A text of many amounts is read in time that grows with its length.
#[test]
fn many_amounts_are_read_quickly() {
    let text = "It cost A$1,234 and 5 Canadian dollars, or AUD15, and $7. ".repeat(20_000);
    let start = std::time::Instant::now();
    let (money, marks) = read(&text);
    assert_eq!(shown(&text, &money, &marks, '$'), Shown::default());
    assert!(start.elapsed().as_secs() < 20, "{:?}", start.elapsed());
}
