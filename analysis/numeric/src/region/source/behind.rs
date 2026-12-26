//! What the words right behind an amount say of its currency.

use turbo_analysis::Span;
use turbo_analysis_layers::Currency;

use super::said::whose_dollars;
use super::{Mark, SHARED_SIGNS, iso_code, shares};
use crate::money::code;

/// The words behind an amount in dollars that say whose they are.
const WHOSE: [(&str, Currency); 8] = [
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
/// Those that can when another amount is behind them.
const BEFORE_AMOUNT: [&str; 3] = ["and ", "but ", "plus "];

/// The names before another money than dollars, with its word.
const WHOSE_OTHERS: [(&str, &str, Currency); 8] = [
    ("Argentine", "pesos", code(b"ARS")),
    ("Argentinian", "pesos", code(b"ARS")),
    ("British", "pounds", code(b"GBP")),
    ("Chilean", "pesos", code(b"CLP")),
    ("Colombian", "pesos", code(b"COP")),
    ("Cuban", "pesos", code(b"CUP")),
    ("Mexican", "pesos", code(b"MXN")),
    ("Uruguayan", "pesos", code(b"UYU")),
];

/// The words of money, each with the sign it goes with.
const MONEY: [(&str, Option<char>); 12] = [
    ("baht", None),
    ("dollars", Some('$')),
    ("euros", None),
    ("francs", None),
    ("pesos", Some('$')),
    ("pounds", Some('\u{00A3}')),
    ("reais", None),
    ("renminbi", Some('\u{00A5}')),
    ("ringgit", None),
    ("rupees", Some('\u{20A8}')),
    ("yen", Some('\u{00A5}')),
    ("yuan", Some('\u{00A5}')),
];

/// The codes behind an amount with the sign of another currency that say it is
/// in this one (`$20 EUR`). Others are words in capitals (`$20 ALL DAY`).
const CODES: [Currency; 14] = [
    code(b"AUD"),
    code(b"BRL"),
    code(b"CAD"),
    code(b"CHF"),
    code(b"CNY"),
    code(b"EUR"),
    code(b"GBP"),
    code(b"INR"),
    code(b"JPY"),
    code(b"KRW"),
    code(b"MXN"),
    code(b"NZD"),
    code(b"PHP"),
    code(b"USD"),
];

/// What the words behind the amount on `span` with `sign` say, if anything.
pub(super) fn said_behind(text: &str, span: Span, sign: char) -> Option<Mark> {
    let rest = behind(text, span.end as usize);
    let of_sign = |&currency: &Currency| shares(sign, currency);
    let code = code_behind(rest);
    if let Some(currency) = code.filter(of_sign).or_else(|| whose(rest).filter(of_sign)) {
        return Some(Mark::Own(currency));
    }
    if code.is_some_and(|code| CODES.contains(&code)) { Some(Mark::Unread) } else { money(rest, sign) }
}

/// The text behind an amount without a space and a bracket.
pub(super) fn behind(text: &str, end: usize) -> &str {
    let rest = &text[end..];
    let rest = rest.strip_prefix([' ', '\u{A0}']).unwrap_or(rest);
    rest.strip_prefix(['(', '[']).unwrap_or(rest)
}

pub(super) fn starts_with_dollars(text: &str) -> bool {
    ["dollar", "dollars"].iter().any(|dollars| word(text).eq_ignore_ascii_case(dollars))
}

fn without_in(rest: &str) -> &str {
    rest.strip_prefix("in ").unwrap_or(rest)
}

/// The code that starts `rest` (`$50 AUD`, `$50 (AUD)`, `$50 in AUD`), and not
/// the one of the next amount (`$50 AUD 60`).
fn code_behind(rest: &str) -> Option<Currency> {
    let rest = without_in(rest);
    let found = iso_code(rest, 0)?;
    let next = rest[3..].trim_start();
    (!next.starts_with(|c: char| c.is_ascii_digit() || c == '$')).then_some(found)
}

/// Whose dollars `rest` says they are (`$40 Canadian`, `$40 (Australian)`, `$40
/// US dollars`, `$40 in Hong Kong dollars`, `$40 in US currency`).
fn whose(rest: &str) -> Option<Currency> {
    let of_dollars = |(next, _): &(&str, Currency)| {
        starts_with_dollars(next) || rest.starts_with("in ") && ["currency", "funds", "money"].contains(&word(next))
    };
    if let Some((_, currency)) = whose_dollars(without_in(rest)).filter(of_dollars) {
        return Some(currency);
    }
    let &(name, currency) = WHOSE.iter().find(|(name, _)| {
        rest.strip_prefix(name).is_some_and(|next| !next.starts_with(|c: char| c.is_alphanumeric() || c == '-'))
    })?;
    let next = rest[name.len()..].trim_start();
    let word = word(next);
    let amount = BEFORE_AMOUNT.iter().any(|and| next.strip_prefix(and).is_some_and(starts_with_amount));
    (word.is_empty() && !next.starts_with(SHARED_SIGNS) || amount || AFTER_WHOSE.contains(&word)).then_some(currency)
}

/// `$30`, `US$30` and `30`
fn starts_with_amount(text: &str) -> bool {
    let sign = text.trim_start_matches(|c: char| c.is_ascii_uppercase());
    sign.starts_with(SHARED_SIGNS) && text.len() - sign.len() < 4 || text.starts_with(|c: char| c.is_ascii_digit())
}

/// What a word of money says behind an amount with `sign`, and the names before
/// it (`$500 pesos`, `$500 Mexican pesos`, `$20 euros`, `$20 Martian dollars`).
fn money(rest: &str, sign: char) -> Option<Mark> {
    let (all, mut rest) = (rest, without_in(rest));
    let of = |currency: &&(&str, &str, Currency)| rest.starts_with(currency.0) && shares(sign, currency.2);
    if let Some((name, pesos, currency)) = WHOSE_OTHERS.iter().find(of)
        && word(rest[name.len()..].trim_start()) == *pesos
    {
        return Some(Mark::Own(*currency));
    }
    // `$20 euro`, and not `a $20 euro zone map`
    if word(rest) == "euro" {
        let next = word(rest[4..].trim_start());
        return (next.is_empty() || AFTER_WHOSE.contains(&next)).then_some(Mark::Unread);
    }
    for names in 0..4 {
        let first = word(rest);
        let found = MONEY.iter().find(|(money, _)| first.eq_ignore_ascii_case(money));
        if let Some(&(money, of_sign)) = found {
            return match money {
                "pesos" if names == 0 && sign == '$' => Some(Mark::Pesos),
                _ if names == 0 && of_sign == Some(sign) => None,
                _ => Some(Mark::Unread),
            };
        }
        // `$20 in Martian currency`
        if names > 0 && first == "currency" && all.starts_with("in ") {
            return Some(Mark::Unread);
        }
        if !first.starts_with(char::is_uppercase) {
            return None;
        }
        rest = rest[first.len()..].strip_prefix([' ', '-'])?;
    }
    None
}

/// The word that `text` starts with, if any.
fn word(text: &str) -> &str {
    text.split(|c: char| !c.is_alphanumeric()).next().unwrap_or_default()
}
