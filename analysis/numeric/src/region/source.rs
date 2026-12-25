//! What the currency of an amount was read from.

use turbo_analysis_layers::{Currency, RegionCode};

use super::REGION_CONFIGS;

/// What says that an amount is in the currency it is in.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CurrencySource {
    /// The text: a code (`50 AUD`), a sign or a word of one currency
    /// (`50 €`, `50 euros`), or a sign with its country (`A$50`).
    Written,
    /// The country of the document, for a sign of several currencies: `$50`
    /// in a text about Australia.
    Region,
    /// Nothing. The amount has a sign or a word of several currencies and is
    /// read as the best known of them: `$50` and `50 dollars` as US dollars.
    Default,
}

/// The signs of more than one currency in the table of the countries, as
/// they are written and in full width.
const SHARED_SIGNS: [(char, char); 6] = [
    ('$', '$'),
    ('\u{FF04}', '$'),
    ('\u{00A3}', '\u{00A3}'),
    ('\u{FFE1}', '\u{00A3}'),
    ('\u{00A5}', '\u{00A5}'),
    ('\u{FFE5}', '\u{00A5}'),
];

/// The words of more than one currency among those that
/// [`MoneyExtractor`](crate::MoneyExtractor) reads.
const SHARED_WORDS: [&str; 6] = ["dollar", "dollars", "pound", "pounds", "rupee", "rupees"];

/// What the currency of `amount` was read from: the text of a mention that
/// [`RegionAwareMoneyAnnotator`](crate::RegionAwareMoneyAnnotator) found in
/// `currency`, in a document that it read as one of the country `winner`.
///
/// ```
/// use turbo_numeric::{Currency, CurrencySource, RegionCode, currency_source};
///
/// let (aud, usd) = (Currency::parse("AUD").unwrap(), Currency::parse("USD").unwrap());
/// let australia = RegionCode::parse("AU").ok();
/// assert_eq!(currency_source("$50", aud, australia), CurrencySource::Region);
/// assert_eq!(currency_source("US$50", usd, australia), CurrencySource::Written);
/// assert_eq!(currency_source("$50", usd, None), CurrencySource::Default);
/// ```
pub fn currency_source(amount: &str, currency: Currency, winner: Option<RegionCode>) -> CurrencySource {
    let shared = |c: char| SHARED_SIGNS.iter().find(|&&(written, _)| written == c).map(|&(_, sign)| sign);
    let mut before = None;
    for c in amount.chars() {
        if let Some(sign) = shared(c) {
            if before.is_some_and(char::is_alphabetic) {
                return CurrencySource::Written;
            }
            let of_country = winner
                .and_then(|w| REGION_CONFIGS.binary_search_by_key(&w.bytes(), |&(k, ..)| k).ok())
                .and_then(|at| REGION_CONFIGS[at].3);
            return match of_country == Some((sign, currency)) {
                true => CurrencySource::Region,
                false => CurrencySource::Default,
            };
        }
        before = Some(c);
    }
    let last = amount.rsplit(char::is_whitespace).next().unwrap_or_default();
    match SHARED_WORDS.iter().any(|word| last.eq_ignore_ascii_case(word)) {
        true => CurrencySource::Default,
        false => CurrencySource::Written,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use turbo_analysis_layers::Money;

    use super::*;
    use crate::MoneyExtractor;

    /// The source of each amount of `text` in a document about `country`.
    fn sources(text: &str, country: Option<&str>) -> Vec<(String, CurrencySource)> {
        let winner = country.map(|c| RegionCode::parse(c).unwrap());
        let extractor = winner.map_or_else(MoneyExtractor::default, MoneyExtractor::for_region);
        let mut money = Money::new(turbo_analysis::ViewId::SOURCE);
        extractor.scan(text, &mut money);
        let row = |(ix, span): (turbo_analysis::Ix<Money>, turbo_analysis::Span)| {
            let currency = money.currency[ix.get()];
            (currency.to_string(), currency_source(&text[span.range()], currency, winner))
        };
        money.spans.iter().map(row).collect()
    }

    #[test]
    fn a_sign_of_several_currencies_is_read_by_the_country_or_by_default() {
        use CurrencySource::{Default, Region, Written};
        let cases = [
            ("It cost $50 and then -$1.2M.", Some("AU"), vec![("AUD", Region), ("AUD", Region)]),
            ("It cost $50.", None, vec![("USD", Default)]),
            ("It cost $50.", Some("US"), vec![("USD", Region)]),
            ("It cost $50.", Some("FR"), vec![("USD", Default)]),
            ("It cost US$50, A$50 or NZ$ 50.", Some("AU"), vec![("USD", Written), ("AUD", Written), ("NZD", Written)]),
            ("It cost \u{A3}50 and 70\u{A3}.", Some("AU"), vec![("GBP", Default), ("GBP", Default)]),
            ("It cost \u{A3}50.", Some("GB"), vec![("GBP", Region)]),
            ("It cost \u{A5}50.", Some("CN"), vec![("CNY", Region)]),
            ("It cost 50 AUD and EUR 50.", Some("US"), vec![("AUD", Written), ("EUR", Written)]),
            ("It cost \u{20AC}50, 50 euros and 50\u{20B9}.", Some("DE"), vec![("EUR", Written); 2]),
            ("It cost 50 dollars and 50 Pounds.", Some("AU"), vec![("USD", Default), ("GBP", Default)]),
            ("It cost 50 pounds sterling.", None, vec![("GBP", Written)]),
        ];
        for (text, country, want) in cases {
            let want: Vec<_> = want.into_iter().map(|(currency, source)| (currency.to_owned(), source)).collect();
            assert_eq!(sources(text, country)[..want.len()], want, "{text:?} {country:?}");
        }
        let aud = Currency::parse("AUD").unwrap();
        assert_eq!(currency_source("\u{FF04}50", aud, RegionCode::parse("AU").ok()), Region);
    }

    #[test]
    fn the_shared_signs_are_those_the_countries_share() {
        let mut currencies: BTreeMap<char, BTreeSet<Currency>> = BTreeMap::new();
        for (sign, currency) in REGION_CONFIGS.iter().filter_map(|row| row.3) {
            currencies.entry(sign).or_default().insert(currency);
        }
        let shared: BTreeSet<char> = currencies.into_iter().filter(|(_, of)| of.len() > 1).map(|(s, _)| s).collect();
        assert_eq!(shared, SHARED_SIGNS.iter().map(|&(_, sign)| sign).collect());
    }
}
