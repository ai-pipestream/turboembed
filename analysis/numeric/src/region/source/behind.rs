//! What the words right behind an amount say of its currency.

#[cfg(test)]
mod tests;

use turbo_analysis::Span;
use turbo_analysis_layers::Currency;

use super::said::{WHOSE_DOLLARS, number, whose_dollars};
use super::{Mark, SHARED_SIGNS, iso_code, shares};
use crate::money::code;

/// The words behind an amount in dollars that say whose they are, and whether
/// each is also that of the people and the things of a country (`the $5
/// million Canadian`, `a $40 Canadian ham`).
const WHOSE: [(&str, bool, Currency); 8] = [
    ("Australian", true, code(b"AUD")),
    ("American", true, code(b"USD")),
    ("Canadian", true, code(b"CAD")),
    ("CDN", false, code(b"CAD")),
    ("Cdn", false, code(b"CAD")),
    ("New Zealand", true, code(b"NZD")),
    ("U.S.", false, code(b"USD")),
    ("US", false, code(b"USD")),
];
/// The words that make the amount behind them a part of what is said of a
/// thing (`a $40 Canadian ham`).
const OF_A_THING: [&str; 12] = ["a", "an", "her", "his", "its", "my", "our", "that", "the", "their", "this", "your"];

/// The words that can follow the currency of an amount: those of the
/// grammar and of a time. Before any other word it can be the first word of
/// a thing (`$5 million US players`), and so it can before one with a capital
/// (`the $9 US Weekly`), other than `I` and the [days](DAYS).
const FOLLOWING: [&str; 131] = [
    "a",
    "about",
    "above",
    "after",
    "again",
    "against",
    "ago",
    "all",
    "already",
    "also",
    "although",
    "an",
    "annually",
    "any",
    "apiece",
    "are",
    "around",
    "as",
    "at",
    "because",
    "before",
    "below",
    "between",
    "both",
    "by",
    "can",
    "compared",
    "could",
    "daily",
    "despite",
    "did",
    "does",
    "down",
    "due",
    "during",
    "each",
    "earlier",
    "either",
    "even",
    "every",
    "except",
    "excluding",
    "for",
    "from",
    "had",
    "has",
    "have",
    "he",
    "her",
    "here",
    "his",
    "how",
    "if",
    "in",
    "including",
    "into",
    "is",
    "it",
    "its",
    "just",
    "last",
    "later",
    "less",
    "may",
    "might",
    "monthly",
    "more",
    "must",
    "my",
    "no",
    "nor",
    "not",
    "now",
    "of",
    "on",
    "once",
    "only",
    "our",
    "out",
    "per",
    "rather",
    "she",
    "should",
    "since",
    "so",
    "some",
    "still",
    "such",
    "than",
    "that",
    "the",
    "their",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "though",
    "through",
    "to",
    "today",
    "tomorrow",
    "tonight",
    "too",
    "under",
    "unless",
    "until",
    "up",
    "upon",
    "was",
    "we",
    "weekly",
    "were",
    "what",
    "when",
    "where",
    "whether",
    "which",
    "while",
    "who",
    "whose",
    "will",
    "with",
    "within",
    "without",
    "worth",
    "would",
    "yearly",
    "yesterday",
    "you",
];
const DAYS: [&str; 7] = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
/// Those that can when another amount is behind them.
const BEFORE_AMOUNT: [&str; 4] = ["and ", "but ", "or ", "plus "];

/// The words of another money than dollars with the name before each, or
/// none for one that a single country has.
const WHOSE_OTHERS: [(&str, &str, Currency); 16] = [
    ("", "RMB", code(b"CNY")),
    ("", "renminbi", code(b"CNY")),
    ("", "yen", code(b"JPY")),
    ("", "yuan", code(b"CNY")),
    ("Argentine", "pesos", code(b"ARS")),
    ("Argentinian", "pesos", code(b"ARS")),
    ("British", "pounds", code(b"GBP")),
    ("Chilean", "pesos", code(b"CLP")),
    ("Chinese", "renminbi", code(b"CNY")),
    ("Chinese", "yuan", code(b"CNY")),
    ("Colombian", "pesos", code(b"COP")),
    ("Cuban", "pesos", code(b"CUP")),
    ("Egyptian", "pounds", code(b"EGP")),
    ("Japanese", "yen", code(b"JPY")),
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

/// What is behind the name or the code of a currency.
#[derive(Copy, Clone, Debug, PartialEq)]
enum Next {
    /// The end of the phrase: a mark, an empty line, or the end of the text.
    End,
    /// Another amount, or one of the words that [follow](FOLLOWING) one.
    Follows,
    /// Any other word, which can be that of a thing.
    Thing,
}

/// What the words behind the amount on `span` with `sign` say, if anything.
///
/// They say its currency when nothing but the end of the phrase or a word
/// that no thing starts with is behind them. Where they can be a thing (`$5
/// million US players`), the currency is only [likely](Mark::Likely).
pub(super) fn said_behind(text: &str, span: Span, sign: char) -> Option<Mark> {
    let mut rest = behind(text, span.end as usize);
    // `$20-30 US`
    if let Some(more) = rest.strip_prefix(['-', '\u{2013}'])
        && more.starts_with(|c: char| c.is_ascii_digit())
    {
        rest = behind(more, number(more, 0).0);
    }
    // `$20 dollars US`
    if sign == '$' && starts_with_dollars(rest) {
        rest = behind(rest, word(rest).len());
    }
    let before = text[..span.start as usize].trim_end().rsplit(|c: char| !c.is_alphanumeric()).next();
    let of_a_thing = before.is_some_and(|word| OF_A_THING.iter().any(|of| word.eq_ignore_ascii_case(of)));
    code_behind(rest, sign).or_else(|| whose(rest, sign, of_a_thing)).or_else(|| money(rest, sign))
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

/// The currency `own` before `rest`, as sure as `rest` lets it be.
fn sure(own: Currency, is_sure: bool) -> Mark {
    if is_sure { Mark::Own(own) } else { Mark::Likely(own) }
}

/// What the code that starts `rest` says (`$50 AUD`, `$50 (AUD)`, `$50 in
/// AUD`). One before a number is that of the next amount (`$50 AUD 60`).
fn code_behind(all: &str, sign: char) -> Option<Mark> {
    let rest = without_in(all);
    let found = iso_code(rest, 0).or_else(|| in_small_letters(rest))?;
    let behind = &rest[3..];
    let more = behind.trim_start();
    let is_line = behind[..behind.len() - more.len()].contains('\n');
    if more.starts_with('$') || !is_line && more.starts_with(|c: char| c.is_ascii_digit()) {
        return None;
    }
    let next = next("USD", behind);
    let named = if super::is_peso(found) { "pesos" } else { "dollars" };
    let is_named = word(behind.trim_start()).eq_ignore_ascii_case(named);
    // `a $4,000 cad program` and `a $4,000 cad/cam system`
    let is_cad = found == code(b"CAD") && !rest.starts_with("CAD");
    if is_cad && !is_named && (next != Next::End || behind.starts_with('/')) {
        return None;
    }
    if !shares(sign, found) {
        return (CODES.contains(&found) && next != Next::Thing).then_some(Mark::Unread);
    }
    // `$50 USD dollars` and `$50 MXN pesos`
    if sign == '$' && is_named {
        return Some(Mark::Own(found));
    }
    // `$5 CUP OF SOUP`
    if found == code(b"CUP") {
        return (next == Next::End).then_some(Mark::Likely(found));
    }
    let is_sure = !is_cad && (next == Next::End || next == Next::Follows && rest.len() == all.len());
    (is_sure || CODES.contains(&found)).then(|| sure(found, is_sure))
}

/// `$20 usd`
fn in_small_letters(rest: &str) -> Option<Currency> {
    let codes = ["aud", "cad", "nzd", "usd"];
    let code = codes.into_iter().find(|code| word(rest).eq_ignore_ascii_case(code))?;
    Currency::parse(&code.to_ascii_uppercase())
}

/// Whose dollars `rest` says they are (`$40 Canadian`, `$40 (Australian)`, `$40
/// US dollars`, `$40 in Hong Kong dollars`, `$40 in US currency`). An amount that
/// is said of a thing says so with `dollars` alone.
fn whose(rest: &str, sign: char, of_a_thing: bool) -> Option<Mark> {
    if sign != '$' {
        return None;
    }
    if let Some((behind, currency)) = whose_dollars(without_in(rest)) {
        let word = word(behind);
        let behind = &behind[word.len()..];
        if starts_with_dollars(word) {
            // `$2 million in US dollars and euros`
            let more = rest.starts_with("in ") && ["and", "or"].contains(&self::word(behind.trim_start()));
            return Some(sure(currency, !more));
        }
        if rest.starts_with("in ") && ["currency", "funds", "money"].contains(&word) {
            return Some(sure(currency, word == "currency" && next(word, behind) == Next::End));
        }
    }
    let is_word = |name: &str| {
        rest.strip_prefix(name)
            .is_some_and(|next| !next.starts_with(|c: char| c.is_alphanumeric() || matches!(c, '-' | '$')))
    };
    let Some(&(name, of_people, currency)) = WHOSE.iter().find(|(name, ..)| is_word(name)) else {
        // `$20 NZ` and `$20 Aussie` are no names of the country or its things
        // at the end of a phrase, and `$499 Fiji` can be one.
        let &(name, currency) = WHOSE_DOLLARS.iter().find(|(name, _)| is_word(name))?;
        return (next(name, &rest[name.len()..]) != Next::Thing).then_some(Mark::Likely(currency));
    };
    let next = next(name, &rest[name.len()..]);
    if of_people && of_a_thing {
        // `the $5 million Canadian was sold`, and not `a $40 Canadian ham`
        return (next != Next::Thing).then_some(Mark::Likely(currency));
    }
    Some(sure(currency, next != Next::Thing))
}

/// What `rest` goes on with behind `name`, that of a currency.
fn next(name: &str, rest: &str) -> Next {
    let near = rest.trim_start();
    let breaks = rest[..rest.len() - near.len()].matches('\n').count();
    // One line break is a space, but not behind a code in a list of prices
    // (`Adults $20 US\nChildren $10 US`).
    let is_code = name.len() == 3 || ["US", "U.S."].contains(&name);
    let is_line = is_code && near.starts_with(|c: char| c.is_uppercase() || c.is_ascii_digit());
    if breaks > 1 || breaks == 1 && is_line {
        return Next::End;
    }
    let rest = near;
    if BEFORE_AMOUNT.iter().any(|and| rest.strip_prefix(and).is_some_and(starts_with_amount)) {
        return Next::Follows;
    }
    let word = word(rest);
    if word.is_empty() {
        // `CAD/CAM software`, and not `$40,000 USD/year`, `$20 US/C$26` and
        // `$20 USD/CAD $26`
        let is_amount = |rest: &str| {
            let sign = rest.trim_start_matches(|c: char| c.is_ascii_uppercase());
            sign.trim_start().starts_with(SHARED_SIGNS) || crate::money::dollar_prefix(rest).is_some()
        };
        let of_name = |rest: &str| rest.starts_with(char::is_uppercase) && !is_amount(rest);
        let joined = rest.strip_prefix('/').is_some_and(of_name)
            || rest.strip_prefix(['-', '\u{2013}']).is_some_and(|rest| rest.starts_with(char::is_alphabetic));
        let of_a_thing = joined || rest.starts_with(['$', '&', '%', '\u{00A3}', '\u{00A5}', '\u{20AC}']);
        return if of_a_thing { Next::Thing } else { Next::End };
    }
    // `It paid $38 million U.S. The firm is big.`
    let is_end = name.ends_with('.') && FOLLOWING.iter().any(|of| word.eq_ignore_ascii_case(of));
    let follows =
        word == "I" || is_end || FOLLOWING.contains(&word) || DAYS.iter().any(|day| word.eq_ignore_ascii_case(day));
    if follows && !rest[word.len()..].starts_with('-') { Next::Follows } else { Next::Thing }
}

/// `$30`, `US$30` and `30`
fn starts_with_amount(text: &str) -> bool {
    let sign = text.trim_start_matches(|c: char| c.is_ascii_uppercase());
    sign.starts_with(SHARED_SIGNS) && text.len() - sign.len() < 4
        || crate::money::dollar_prefix(text).is_some()
        || text.starts_with(|c: char| c.is_ascii_digit())
}

/// What a word of money says behind an amount with `sign`, and the names before
/// it (`$500 pesos`, `$500 Mexican pesos`, `$20 euros`, `$20 Martian dollars`).
fn money(rest: &str, sign: char) -> Option<Mark> {
    let (all, mut rest) = (rest, without_in(rest));
    let of = |&&(name, money, currency): &&(&str, &str, Currency)| {
        shares(sign, currency) && rest.strip_prefix(name).is_some_and(|rest| word(rest.trim_start()) == money)
    };
    if let Some(&(.., currency)) = WHOSE_OTHERS.iter().find(of) {
        return Some(Mark::Own(currency));
    }
    // `$20 euro`, and not `a $20 euro zone map`
    if word(rest) == "euro" {
        return (next("euro", &rest[4..]) != Next::Thing).then_some(Mark::Unread);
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
