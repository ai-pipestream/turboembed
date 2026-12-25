//! What the amounts of a text say of their currencies: which of them have
//! one of their own, and what those with one say of the others.

#[cfg(test)]
mod tests;

use std::collections::HashSet;

use turbo_analysis::Span;
use turbo_analysis_layers::{Currency, Money, RegionCode};

use super::REGION_CONFIGS;
use crate::money::{DOLLAR_PREFIXES, code};
use crate::scan::{boundary_after, boundary_before};

/// The signs of more than one currency in the table of the countries.
const SHARED_SIGNS: [char; 3] = ['$', '\u{00A3}', '\u{00A5}'];

/// The words of more than one currency among those that
/// [`MoneyExtractor`](crate::MoneyExtractor) reads, each with its sign. The
/// table of the countries has none for the rupee.
const SHARED_WORDS: [(&str, char); 6] = [
    ("dollar", '$'),
    ("dollars", '$'),
    ("pound", '\u{00A3}'),
    ("pounds", '\u{00A3}'),
    ("rupee", '\u{20A8}'),
    ("rupees", '\u{20A8}'),
];

/// The names before `dollars` that say whose they are, the longer first
/// where one ends with another.
const WHOSE_DOLLARS: [(&str, Currency); 16] = [
    ("Australian", code(b"AUD")),
    ("Bahamian", code(b"BSD")),
    ("Barbadian", code(b"BBD")),
    ("Bermudian", code(b"BMD")),
    ("Canadian", code(b"CAD")),
    ("Fijian", code(b"FJD")),
    ("Hong Kong", code(b"HKD")),
    ("Jamaican", code(b"JMD")),
    ("Namibian", code(b"NAD")),
    ("New Zealand", code(b"NZD")),
    ("Singapore", code(b"SGD")),
    ("Taiwan", code(b"TWD")),
    ("U.S.", code(b"USD")),
    ("US", code(b"USD")),
    ("United States", code(b"USD")),
    ("American", code(b"USD")),
];

/// The words of a number that a currency follows.
const SCALES: [&str; 7] = ["hundred", "thousand", "million", "billion", "trillion", "bn", "mn"];

/// The words between two amounts that say the same one twice (`A$50 million,
/// or about $38 million`).
const AGAIN: [&str; 15] = [
    "a",
    "at",
    "equal",
    "equivalent",
    "just",
    "less",
    "more",
    "or",
    "over",
    "some",
    "than",
    "the",
    "to",
    "under",
    "worth",
];
/// Those of them that say so after `or` with no comma before it.
const ABOUT: [&str; 6] = ["about", "almost", "approximately", "around", "nearly", "roughly"];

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
    // The table has no one-letter sign for it, as its source has none.
    if (sign, country.bytes()) == ('$', *b"HK") {
        return Some(code(b"HKD"));
    }
    let at = REGION_CONFIGS.binary_search_by_key(&country.bytes(), |&(k, ..)| k).ok()?;
    REGION_CONFIGS[at].3.filter(|&(of, _)| of == sign).map(|(_, currency)| currency)
}

/// Whether `currency` is one of those that share `sign`. The real is not:
/// `R$` is a sign of its own.
fn shares(sign: char, currency: Currency) -> bool {
    REGION_CONFIGS.iter().any(|row| row.3 == Some((sign, currency)))
        || sign == '$' && currency != code(b"BRL") && DOLLAR_PREFIXES.iter().any(|p| p.1 == currency)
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
            let around = code_before(&text[..span.start as usize]).or_else(|| code_behind(text, span.end as usize));
            return around.filter(|&code| shares(c, code)).map_or(Mark::Shared(c), Mark::Own);
        }
        before = Some(c);
    }
    let last = amount.rsplit(char::is_whitespace).next().unwrap_or_default();
    let word = SHARED_WORDS.iter().find(|(word, _)| last.eq_ignore_ascii_case(word));
    word.map_or(Mark::Own(currency), |&(_, sign)| Mark::Shared(sign))
}

/// The code or the country right before a sign (`AUD $50`, `U.S. $50`).
fn code_before(before: &str) -> Option<Currency> {
    let words = before.strip_suffix([' ', '\u{A0}']).unwrap_or(before);
    if ["US", "U.S."].iter().any(|us| words.ends_with(us) && boundary_before(before, words.len() - us.len())) {
        return Some(code(b"USD"));
    }
    let at = words.len().checked_sub(3)?;
    iso_code(before, at)
}

/// The code right behind an amount (`$50 AUD`, `$50 (AUD)`), and not the
/// one of the next amount (`$50 AUD 60`).
fn code_behind(text: &str, end: usize) -> Option<Currency> {
    let rest = &text[end..];
    let at = rest.strip_prefix([' ', '\u{A0}']).unwrap_or(rest);
    let at = at.strip_prefix('(').unwrap_or(at);
    let at = text.len() - at.len();
    let found = iso_code(text, at)?;
    let next = text[at + 3..].trim_start();
    (!next.starts_with(|c: char| c.is_ascii_digit() || c == '$')).then_some(found)
}

fn iso_code(text: &str, at: usize) -> Option<Currency> {
    let found = Currency::parse(text.get(at..at + 3)?)?;
    (boundary_before(text, at) && boundary_after(text, at + 3)).then_some(found)
}

/// An amount that says its currency.
#[derive(Copy, Clone, Debug)]
struct Said {
    span: Span,
    currency: Currency,
    /// The row of the amount, for one that is in the layer.
    row: Option<usize>,
}

/// What the amounts of a document with a currency of their own say of the
/// others with `sign`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Shown {
    /// The one currency the others are in, too.
    pub(super) carried: Option<Currency>,
    /// The one they are not in: `C$50 million ($38 million)`.
    pub(super) not: Option<Currency>,
}

/// Reads what the amounts of `money` in `text`, each with its mark, show of
/// those with `sign`.
///
/// A text says the currency with the first amount and leaves it out behind
/// it. So all that say one have to say the same, and no bare amount comes
/// before the first of them but the same one, as a headline has it. Two
/// amounts side by side that are one in two currencies show that the bare
/// sign is another one.
pub(super) fn shown(text: &str, money: &Money, marks: &[Mark], sign: char) -> Shown {
    let mut said: Vec<Said> = Vec::new();
    let mut bare: Vec<(Span, usize)> = Vec::new();
    for (ix, span) in money.spans.iter() {
        match marks[ix.get()] {
            Mark::Own(currency) if shares(sign, currency) => {
                said.push(Said { span, currency, row: Some(ix.get()) });
            }
            Mark::Shared(of) if of == sign => bare.push((span, ix.get())),
            _ => {}
        }
    }
    if bare.is_empty() {
        return Shown::default();
    }
    if sign == '$' {
        said_in_words(text, &mut said);
        said_in_codes(text, &mut said);
        said.sort_by_key(|s| s.span);
    }
    let Some(first) = said.first() else { return Shown::default() };
    let one = said.iter().all(|s| s.currency == first.currency).then_some(first.currency);
    if let Some(other) = same_amount_twice(text, &said, &bare) {
        return Shown { carried: None, not: Some(other) };
    }
    let numbers: HashSet<(&str, i64)> = said.iter().filter_map(|s| s.row).map(|row| number(money, row)).collect();
    let mut early = bare.iter().take_while(|(span, _)| span.start < first.span.start);
    Shown { carried: one.filter(|_| early.all(|&(_, row)| numbers.contains(&number(money, row)))), not: None }
}

/// The digits and the scale of an amount without the zeros behind.
fn number(money: &Money, row: usize) -> (&str, i64) {
    let digits = money.coefficient.get(row);
    let short = digits.trim_end_matches('0');
    (short, i64::from(money.scale[row]) - (digits.len() - short.len()) as i64)
}

/// The currency of an amount with a bare one beside it that says it again
/// (`A$50 million ($38 million)`, `$38 million, or A$50 million`).
fn same_amount_twice(text: &str, said: &[Said], bare: &[(Span, usize)]) -> Option<Currency> {
    said.iter().find_map(|s| {
        let at = bare.partition_point(|(span, _)| span.start < s.span.start);
        let before = at.checked_sub(1).map(|i| (bare[i].0, s.span));
        let behind = bare.get(at).map(|b| (s.span, b.0));
        [before, behind].into_iter().flatten().any(|(a, b)| says_again(text, a, b)).then_some(s.currency)
    })
}

/// Whether the text between two amounts, the one on `first` and the one on
/// `second` behind it, makes them one.
fn says_again(text: &str, first: Span, second: Span) -> bool {
    /// More text than this says something else.
    const LONGEST: usize = 48;
    let gap = text.get(first.end as usize..second.start as usize).filter(|gap| gap.len() <= LONGEST);
    let Some(gap) = gap.map(str::trim) else { return false };
    if matches!(gap, "/" | "=") {
        return true;
    }
    let words = gap.trim_start_matches(['(', '[', ',']);
    let mut all = words.split_whitespace();
    // `A$50 or $60` are two amounts, and so are `A$50, or $2 a day`.
    let ends = !text[second.end as usize..].trim_start().starts_with(char::is_alphanumeric);
    let mut two = all.clone();
    let or =
        two.next() == Some("or") && (gap.starts_with(',') && ends || two.next().is_some_and(|w| ABOUT.contains(&w)));
    (or || gap.starts_with(['(', '['])) && all.all(|word| AGAIN.contains(&word) || ABOUT.contains(&word))
}

/// Adds the amounts of `Australian dollars`, which
/// [`MoneyExtractor`](crate::MoneyExtractor) does not read as amounts.
fn said_in_words(text: &str, said: &mut Vec<Said>) {
    for (at, word) in text.match_indices("dollar") {
        let before = text[..at].trim_end();
        let whose = |name: &str| before.ends_with(name) && boundary_before(text, before.len() - name.len());
        let found = WHOSE_DOLLARS.iter().find(|(name, _)| whose(name));
        let Some(&(name, currency)) = found else { continue };
        let start = before.len() - name.len();
        let number = text[..start].trim_end();
        let last = number.rsplit(char::is_whitespace).next().unwrap_or_default();
        if number.len() < start && (last.ends_with(|c: char| c.is_ascii_digit()) || SCALES.contains(&last)) {
            let end = at + word.len() + usize::from(text[at + word.len()..].starts_with('s'));
            let from = number.len() - last.len();
            said.push(Said { span: Span::new(from as u32, end as u32), currency, row: None });
        }
    }
}

/// Adds the amounts with a code and no space (`AUD15 billion`).
fn said_in_codes(text: &str, said: &mut Vec<Said>) {
    let bytes = text.as_bytes();
    for at in 0..bytes.len().saturating_sub(3) {
        if bytes[at + 3].is_ascii_digit()
            && bytes[at..at + 3].iter().all(u8::is_ascii_uppercase)
            && boundary_before(text, at)
            && let Some(currency) = Currency::parse(&text[at..at + 3])
            && shares('$', currency)
        {
            let digits = bytes[at + 3..].iter().take_while(|b| b.is_ascii_digit() || matches!(b, b',' | b'.')).count();
            let end = at + 3 + digits;
            said.push(Said { span: Span::new(at as u32, end as u32), currency, row: None });
        }
    }
}
