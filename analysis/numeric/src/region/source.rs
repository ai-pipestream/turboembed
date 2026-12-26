//! What the amounts of a text say of their currencies: which of them have
//! one of their own, and what those with one say of the others.

mod again;
mod said;
#[cfg(test)]
mod tests;

use std::collections::HashSet;

use turbo_analysis::Span;
use turbo_analysis_layers::{CountryEvidence, Currency, Money, RegionCode};

use self::again::{Amount, said_again};
use super::REGION_CONFIGS;
use crate::money::{DOLLAR_PREFIXES, code};
use crate::scan::{boundary_after, boundary_before};

/// The signs of more than one currency in the table of the countries.
const SHARED_SIGNS: [char; 3] = ['$', '\u{00A3}', '\u{00A5}'];

/// The words of more than one currency among those that
/// [`MoneyExtractor`](crate::MoneyExtractor) reads, each with its sign.
const SHARED_WORDS: [(&str, char); 6] = [
    ("dollar", '$'),
    ("dollars", '$'),
    ("pound", '\u{00A3}'),
    ("pounds", '\u{00A3}'),
    ("rupee", '\u{20A8}'),
    ("rupees", '\u{20A8}'),
];

/// The countries with rupees or pounds of their own that the table of the
/// countries has with another sign or with none, and those that use the US
/// dollar by ISO 4217 and have no `$` there, in the order of their codes. The
/// table is that of the signs `MoneyExtractor` reads for a country, so it
/// stays as it is.
const OTHER_SIGNS: [([u8; 2], char, Currency); 18] = [
    (*b"EG", '\u{00A3}', code(b"EGP")),
    (*b"FM", '$', code(b"USD")),
    (*b"HT", '$', code(b"USD")),
    (*b"IN", '\u{20A8}', code(b"INR")),
    (*b"IO", '$', code(b"USD")),
    (*b"LB", '\u{00A3}', code(b"LBP")),
    (*b"LK", '\u{20A8}', code(b"LKR")),
    (*b"MU", '\u{20A8}', code(b"MUR")),
    (*b"NP", '\u{20A8}', code(b"NPR")),
    (*b"PA", '$', code(b"USD")),
    (*b"PK", '\u{20A8}', code(b"PKR")),
    (*b"PW", '$', code(b"USD")),
    (*b"SC", '\u{20A8}', code(b"SCR")),
    (*b"SD", '\u{00A3}', code(b"SDP")),
    (*b"SV", '$', code(b"USD")),
    (*b"SY", '\u{00A3}', code(b"SYP")),
    (*b"TC", '$', code(b"USD")),
    (*b"VG", '$', code(b"USD")),
];

/// How many names of its own country a currency needs to be that of the bare
/// amounts. One name is in every story of a foreign firm (`Canadian retailer
/// Orex rose to C$142.10. Delve added $3.20.`).
const LEAST_NAMES: u32 = 2;

/// The currencies with the sign `$` that are no dollars.
const PESOS: [Currency; 6] = [code(b"ARS"), code(b"CLP"), code(b"COP"), code(b"CUP"), code(b"MXN"), code(b"UYU")];

/// The words behind an amount in dollars that say whose they are.
const WHOSE_BEHIND: [(&str, Currency); 8] = [
    ("Australian", code(b"AUD")),
    ("American", code(b"USD")),
    ("Canadian", code(b"CAD")),
    ("CDN", code(b"CAD")),
    ("Cdn", code(b"CAD")),
    ("New Zealand", code(b"NZD")),
    ("U.S.", code(b"USD")),
    ("US", code(b"USD")),
];
/// The words that can follow one of them. Before any other it is the word
/// of a thing (`a $40 Canadian ham`).
const AFTER_WHOSE: [&str; 15] =
    ["a", "an", "at", "by", "each", "for", "from", "in", "is", "on", "or", "per", "to", "was", "with"];

/// What an amount says of its currency.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Mark {
    /// This currency and no other.
    Own(Currency),
    /// One of those that share this sign.
    Shared(char),
}

/// The currency that `sign` stands for in `country`.
pub(super) fn currency_in(sign: char, country: RegionCode) -> Option<Currency> {
    let country = country.bytes();
    // The table has no one-letter sign for it, as its source has none.
    if (sign, country) == ('$', *b"HK") {
        return Some(code(b"HKD"));
    }
    let own = |&&(of, for_sign, _): &&([u8; 2], char, Currency)| (of, for_sign) == (country, sign);
    if let Some(&(.., currency)) = OTHER_SIGNS.iter().find(own) {
        return Some(currency);
    }
    let at = REGION_CONFIGS.binary_search_by_key(&country, |&(k, ..)| k).ok()?;
    REGION_CONFIGS[at].3.filter(|&(of, _)| of == sign).map(|(_, currency)| currency)
}

/// Whether `currency` is one of those that share `sign`. The real is not:
/// `R$` is a sign of its own.
fn shares(sign: char, currency: Currency) -> bool {
    REGION_CONFIGS.iter().any(|row| row.3 == Some((sign, currency)))
        || OTHER_SIGNS.iter().any(|&(_, of, own)| (of, own) == (sign, currency))
        || sign == '$' && currency != code(b"BRL") && DOLLAR_PREFIXES.iter().any(|p| p.1 == currency)
}

/// Whether the text that shows a currency `own` with its amounts can mean the
/// one of `country` with a bare `sign`. A peso is none for the dollar of a
/// country, since a text in English writes `$` for a dollar.
fn is_rival(sign: char, own: Currency, country: RegionCode) -> bool {
    currency_in(sign, country).is_some_and(|other| other != own && (!is_peso(other) || is_peso(own)))
}

/// Whether the names of a text speak for the currency `own` with a bare
/// `sign`: they name its country twice, that one more than any other, and in no
/// way another with the sign. They never do for US dollars: a text that writes
/// `US$` has a `$` that is something else.
pub(super) fn is_from(evidence: &CountryEvidence, sign: char, own: Currency) -> bool {
    // The code of a currency starts with that of its country (`AUD`, `EGP`).
    // One of several countries (`XCD`) has none.
    let country = own.as_str().get(..2).and_then(|code| RegionCode::parse(code).ok());
    let Some(country) = country.filter(|_| own != code(b"USD")) else { return false };
    let sure = evidence.sure_names(country);
    let others = || evidence.names.iter().filter(|n| n.country != country && n.is_shown());
    sure >= LEAST_NAMES && others().all(|n| n.sure < sure && !is_rival(sign, own, n.country))
}

/// Whether `currency` has the sign `$` and is no dollar.
pub(super) fn is_peso(currency: Currency) -> bool {
    PESOS.contains(&currency)
}

/// Whether the amount on `span` of `text` with the shared sign `$` says
/// `dollars` (`50 dollars`, `$50 dollars`), so that no peso is meant.
pub(super) fn says_dollars(text: &str, span: Span, sign: char) -> bool {
    sign == '$' && (!text[span.range()].contains(sign) || starts_with_dollars(behind(text, span.end as usize)))
}

/// What the amount on `span` of `text` says, which was read as `currency`.
pub(super) fn mark(text: &str, span: Span, currency: Currency) -> Mark {
    let amount = &text[span.range()];
    let mut before = None;
    for c in amount.chars() {
        if SHARED_SIGNS.contains(&c) {
            if before.is_some_and(char::is_alphabetic) {
                return Mark::Own(currency);
            }
            let before = code_before(text, span).filter(|&code| shares(c, code));
            return before.or_else(|| said_behind(text, span, c)).map_or(Mark::Shared(c), Mark::Own);
        }
        before = Some(c);
    }
    let last = amount.rsplit(char::is_whitespace).next().unwrap_or_default();
    let word = SHARED_WORDS.iter().find(|(word, _)| last.eq_ignore_ascii_case(word));
    let Some(&(_, sign)) = word else { return Mark::Own(currency) };
    said_behind(text, span, sign).map_or(Mark::Shared(sign), Mark::Own)
}

/// The currency with `sign` that the words behind an amount say.
fn said_behind(text: &str, span: Span, sign: char) -> Option<Currency> {
    let end = span.end as usize;
    let found = [code_behind(text, end), whose_behind(text, end)];
    found.into_iter().flatten().find(|&code| shares(sign, code))
}

/// The code or the country right before the amount on `span` (`AUD $50`,
/// `U.S. $50`).
fn code_before(text: &str, span: Span) -> Option<Currency> {
    let before = &text[..span.start as usize];
    let words = before.strip_suffix([' ', '\u{A0}']).unwrap_or(before);
    let ends = |us: &str| words.ends_with(us) && boundary_before(before, words.len() - us.len());
    if ends("U.S.") || ends("US") && !in_capitals(&words[..words.len() - 2], &text[span.end as usize..]) {
        return Some(code(b"USD"));
    }
    iso_code(before, words.len().checked_sub(3)?)
}

/// Whether the word that ends `before` or the one that starts `after` is in
/// capitals, so that `US` between them can be `us` (`JOIN US $50 OFF`).
fn in_capitals(before: &str, after: &str) -> bool {
    let capitals = |word: &str| {
        let word = word.trim_matches(|c: char| !c.is_alphanumeric());
        word.len() > 1 && word.bytes().all(|b| b.is_ascii_uppercase())
    };
    before.trim_end().rsplit(char::is_whitespace).next().is_some_and(capitals)
        || after.split_whitespace().next().is_some_and(capitals)
}

/// The code right behind an amount (`$50 AUD`, `$50 (AUD)`), and not the
/// one of the next amount (`$50 AUD 60`).
fn code_behind(text: &str, end: usize) -> Option<Currency> {
    let at = text.len() - behind(text, end).len();
    let found = iso_code(text, at)?;
    let next = text[at + 3..].trim_start();
    (!next.starts_with(|c: char| c.is_ascii_digit() || c == '$')).then_some(found)
}

/// The text behind an amount without a space and a bracket.
fn behind(text: &str, end: usize) -> &str {
    let rest = &text[end..];
    let rest = rest.strip_prefix([' ', '\u{A0}']).unwrap_or(rest);
    rest.strip_prefix('(').unwrap_or(rest)
}

/// Whose dollars the words behind an amount say they are (`$40 Canadian`,
/// `$40 (Australian)`, `$40 US dollars`, `$40 in Hong Kong dollars`).
fn whose_behind(text: &str, end: usize) -> Option<Currency> {
    let rest = behind(text, end);
    let dollars = said::whose_dollars(rest.strip_prefix("in ").unwrap_or(rest));
    if let Some((_, currency)) = dollars.filter(|(next, _)| starts_with_dollars(next)) {
        return Some(currency);
    }
    let &(name, currency) = WHOSE_BEHIND.iter().find(|(name, _)| {
        rest.strip_prefix(name).is_some_and(|next| !next.starts_with(|c: char| c.is_alphanumeric() || c == '-'))
    })?;
    let next = rest[name.len()..].trim_start();
    let word = word(next);
    (word.is_empty() && !next.starts_with(SHARED_SIGNS) || AFTER_WHOSE.contains(&word)).then_some(currency)
}

fn starts_with_dollars(text: &str) -> bool {
    ["dollar", "dollars"].iter().any(|dollars| word(text).eq_ignore_ascii_case(dollars))
}

/// The word that `text` starts with, if any.
fn word(text: &str) -> &str {
    text.split(|c: char| !c.is_alphanumeric()).next().unwrap_or_default()
}

fn iso_code(text: &str, at: usize) -> Option<Currency> {
    let found = Currency::parse(text.get(at..at + 3)?)?;
    (boundary_before(text, at) && boundary_after(text, at + 3)).then_some(found)
}

/// What the amounts of a document show of those with a bare sign.
pub(super) struct Shown {
    /// The amounts that say their currency, in the order of the text.
    said: Vec<(Span, Currency)>,
    /// The amounts with a bare sign, each with its row and its sign.
    bare: Vec<(Span, usize, char)>,
    /// The rows of those that are another amount again, in another currency
    /// (`C$50 million ($38 million)`), each with that currency.
    again: HashSet<(usize, Currency)>,
}

impl Shown {
    /// Reads the amounts of `money` in `text`, each with its mark.
    pub(super) fn of(text: &str, money: &Money, marks: &[Mark]) -> Shown {
        let mut shown = Shown { said: Vec::new(), bare: Vec::new(), again: HashSet::new() };
        let mut amounts = Vec::with_capacity(marks.len());
        for (ix, span) in money.spans.iter() {
            amounts.push(Amount { span, row: Some(ix.get()) });
            match marks[ix.get()] {
                Mark::Own(currency) => shown.said.push((span, currency)),
                Mark::Shared(sign) => shown.bare.push((span, ix.get(), sign)),
            }
        }
        if shown.bare.is_empty() {
            return shown;
        }
        let others = said::others(text);
        amounts.extend(others.iter().map(|&(span, _)| Amount { span, row: None }));
        amounts.sort_by_key(|a| a.span);
        shown.said.extend(others);
        shown.said.sort_by_key(|s| s.0);
        for same in said_again(text, &amounts) {
            // Once for the run, which can have all amounts of the text.
            let currencies = shown.currencies(same);
            for row in same.iter().filter_map(|a| a.row) {
                if let Mark::Shared(sign) = marks[row] {
                    let others = currencies.iter().filter(|&&c| shares(sign, c));
                    shown.again.extend(others.map(|&currency| (row, currency)));
                }
            }
        }
        shown
    }

    /// The currencies that `amounts` say.
    fn currencies(&self, amounts: &[Amount]) -> HashSet<Currency> {
        let said = amounts.iter().filter_map(|amount| {
            #[cfg(test)]
            tests::LOOKED_UP.with(|count| count.set(count.get() + 1));
            let at = self.said.binary_search_by_key(&amount.span, |s| s.0).ok()?;
            Some(self.said[at].1)
        });
        said.collect()
    }

    /// The one currency that the bare amounts with `sign` are in, too.
    ///
    /// A text says the currency with the first amount and leaves it out
    /// behind it. So all that say one with this sign have to say the same,
    /// and no bare amount comes before the first of them. One that is the
    /// same amount again in another currency shows that the text does not
    /// leave this currency out.
    pub(super) fn carried(&self, sign: char) -> Option<Currency> {
        let mut said = self.said.iter().filter(|s| shares(sign, s.1));
        let &(first, currency) = said.next()?;
        let mut bare = self.bare.iter().filter(|b| b.2 == sign);
        let agree = said.all(|s| s.1 == currency) && bare.next().is_some_and(|b| b.0.start > first.start);
        (agree && !self.again.iter().any(|a| a.1 == currency)).then_some(currency)
    }

    /// Whether the amount in `row` is one of `currency` said again, and so
    /// not in this currency.
    pub(super) fn is_other_than(&self, row: usize, currency: Currency) -> bool {
        self.again.contains(&(row, currency))
    }
}
