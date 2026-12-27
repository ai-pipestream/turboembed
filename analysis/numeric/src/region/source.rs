//! What the amounts of a text say of their currencies: which of them have
//! one of their own, and what those with one say of the others.

mod again;
mod behind;
mod said;
#[cfg(test)]
mod tests;

use std::cmp::Reverse;
use std::collections::HashSet;

use turbo_analysis::{Ix, Span};
use turbo_analysis_layers::{CountryEvidence, Currency, Money, RegionCode, Undecided};

use self::again::{Amount, said_again};
use self::behind::{behind, said_behind, starts_with_dollars};
use super::REGION_CONFIGS;
use crate::money::{DOLLAR_PREFIXES, code};
use crate::scan::{boundary_after, boundary_before};
use crate::sentence::ends_sentence;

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

/// How many sentences have to name the country of a currency for this to be
/// that of the bare amounts. One is in every story with a foreign price
/// (`Canadian retailer Orex of Ottawa rose to C$142.10. Delve added $3.20.`),
/// and it can say one place in two names.
const LEAST_SENTENCES: u32 = 2;

/// The currencies with the sign `$` that are no dollars.
const PESOS: [Currency; 6] = [code(b"ARS"), code(b"CLP"), code(b"COP"), code(b"CUP"), code(b"MXN"), code(b"UYU")];

/// What an amount says of its currency.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Mark {
    /// This currency and no other.
    Own(Currency),
    /// This currency by its words, if these are not those of a thing (`$5
    /// million US players`). So no other source gives it another.
    Likely(Currency),
    /// One of those that share this sign.
    Shared(char),
    /// One of the [`PESOS`], as its words say.
    Pesos,
    /// Another one than its sign or the caller says, by words that are not
    /// read into a currency (`$20 euros`, `$20 Martian dollars`).
    Unread,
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

/// The currency `own` when the names of a text speak for it with a bare
/// `sign`: they name its country in two sentences and more often than any
/// other, and in no way another with the sign.
pub(super) fn spoken_for(evidence: &CountryEvidence, sign: char, own: Currency) -> Result<Currency, Undecided> {
    // The code of a currency starts with that of its country (`AUD`, `EGP`).
    // One of several countries (`XCD`) has none.
    let country = own.as_str().get(..2).and_then(|code| RegionCode::parse(code).ok()).ok_or(Undecided::Places)?;
    let others = || evidence.names.iter().filter(|n| n.country != country && n.is_shown());
    let rivals = others().filter(|n| is_rival(sign, own, n.country));
    // The one the text names most, and the first by its code.
    if let Some(rival) = rivals.min_by_key(|n| (Reverse(n.sure + n.doubtful), Reverse(n.sure), n.country)) {
        return Err(Undecided::OtherCountry(rival.country));
    }
    let own_names = evidence.names.iter().find(|n| n.country == country && n.sentences >= LEAST_SENTENCES);
    let is_first = own_names.is_some_and(|own| others().all(|n| n.sure < own.sure));
    if is_first { Ok(own) } else { Err(Undecided::Places) }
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

/// What each amount of `money` in `text` says. One end of a range says what
/// the other does (`$20 to $30 US`, `US$20-$30`).
pub(super) fn marks(text: &str, money: &Money) -> Vec<Mark> {
    let mark = |(ix, span): (Ix<Money>, Span)| mark(text, span, money.currency[ix.get()]);
    let mut marks: Vec<Mark> = money.spans.iter().map(mark).collect();
    let span = |i: usize| money.spans.get(Ix::new(i as u32));
    let of_sign = |mark: Mark, sign: char| match mark {
        Mark::Own(currency) | Mark::Likely(currency) => shares(sign, currency),
        Mark::Pesos | Mark::Unread => sign == '$',
        Mark::Shared(_) => false,
    };
    for i in (1..marks.len()).rev() {
        if let Mark::Shared(sign) = marks[i - 1]
            && of_sign(marks[i], sign)
            // A suffix labels both endpoints ($20 to $30 US). A prefix
            // on the second amount belongs to it alone, even in $US30.
            && text[span(i).range()].starts_with(sign)
            && crate::money::dollar_prefix(&text[span(i).range()]).is_none()
            && is_range(text, span(i - 1), span(i))
        {
            marks[i - 1] = marks[i];
        }
    }
    for i in 1..marks.len() {
        if let Mark::Shared(sign) = marks[i]
            && of_sign(marks[i - 1], sign)
            && is_range(text, span(i - 1), span(i))
        {
            marks[i] = marks[i - 1];
        }
    }
    marks
}

/// The verbs of a change of money. `to` behind one has another currency (`She
/// converted $100 to $136 Canadian`), and so it has behind `rate`
/// with one dollar at either end (`a rate of US$1 to $1.30`). `exchange` is
/// mostly a noun (`the New York Stock Exchange`).
const CHANGED: [&str; 14] = [
    "change",
    "changed",
    "changes",
    "changing",
    "convert",
    "converted",
    "converting",
    "converts",
    "exchanged",
    "exchanging",
    "swap",
    "swapped",
    "swapping",
    "swaps",
];

/// The most bytes before an amount that are looked at for one.
const SENTENCE: usize = 100;

/// Whether the amounts on `first` and `second` are the ends of a range: `$20
/// to $30`, `$20-$30` and `between $20 and $30`. A line break is a space.
fn is_range(text: &str, first: Span, second: Span) -> bool {
    let between = text.get(first.end as usize..second.start as usize).unwrap_or_default();
    if ["-", "\u{2013}"].contains(&between) {
        return true;
    }
    let start = first.start as usize;
    let mut from = text.ceil_char_boundary(start.saturating_sub(SENTENCE));
    if text[..from].ends_with(char::is_alphanumeric) {
        // No part of a word (`corporate`).
        from = start - text[from..start].trim_start_matches(char::is_alphanumeric).len();
    }
    let near = &text[from..first.end as usize];
    let before = &near[..start - from];
    match between.trim() {
        "to" => {
            let marks = before.match_indices(['.', '!', '?', '\n']).map(|(at, _)| at + 1);
            let start = marks.rev().find(|&at| ends_sentence(near, at)).unwrap_or(0);
            let sentence = before[start..].to_lowercase();
            let is_rate = is_one(&text[first.range()]) || is_one(&text[second.range()]);
            let mut words = sentence.split(|c: char| !c.is_alphanumeric());
            !words.any(|word| CHANGED.contains(&word) || is_rate && word == "rate")
        }
        "and" => before.trim_end().to_lowercase().ends_with("between"),
        _ => false,
    }
}

/// `US$1`, `$1.00` and `1 dollar`
fn is_one(amount: &str) -> bool {
    let number = amount.trim_start_matches(|c: char| !c.is_ascii_digit());
    ["1", "1.00", "1 dollar"].contains(&number)
}

/// What the amount on `span` of `text` says, which was read as `currency`.
pub(super) fn mark(text: &str, span: Span, currency: Currency) -> Mark {
    let amount = &text[span.range()];
    let mut before = None;
    for c in amount.chars() {
        if SHARED_SIGNS.contains(&c) {
            // The extractor includes letters next to the sign only for
            // a recognized regional mark, both A$40 and $A40.
            let reversed = matches!(amount.trim_start_matches('-').as_bytes(), [b'$', b'A'..=b'Z', ..]);
            if before.is_some_and(char::is_alphabetic) || reversed {
                return Mark::Own(currency);
            }
            let before = code_before(text, span).filter(|&code| shares(c, code)).map(Mark::Own);
            return before.or_else(|| said_behind(text, span, c)).unwrap_or(Mark::Shared(c));
        }
        before = Some(c);
    }
    let last = amount.rsplit(char::is_whitespace).next().unwrap_or_default();
    let word = SHARED_WORDS.iter().find(|(word, _)| last.eq_ignore_ascii_case(word));
    let Some(&(_, sign)) = word else { return Mark::Own(currency) };
    said_behind(text, span, sign).unwrap_or(Mark::Shared(sign))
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

fn iso_code(text: &str, at: usize) -> Option<Currency> {
    let found = Currency::parse(text.get(at..at + 3)?)?;
    (boundary_before(text, at) && boundary_after(text, at + 3)).then_some(found)
}

/// What the amounts of a document show of those with a bare sign.
pub(super) struct Shown {
    /// The amounts that say their currency, in the order of the text.
    said: Vec<(Span, Currency)>,
    /// The currencies that others are [likely](Mark::Likely) in.
    likely: HashSet<Currency>,
    /// The amounts with a bare sign, each with its row and its sign.
    bare: Vec<(Span, usize, char)>,
    /// The rows of those that are another amount again (`EUR 50 million ($65
    /// million)`).
    again: HashSet<usize>,
    /// Those whose other amount has a currency with the same sign (`C$50
    /// million ($38 million)`), each with that currency.
    not_in: HashSet<(usize, Currency)>,
}

impl Shown {
    /// Reads the amounts of `money` in `text`, each with its mark.
    pub(super) fn of(text: &str, money: &Money, marks: &[Mark]) -> Shown {
        let mut shown = Shown {
            said: Vec::new(),
            likely: HashSet::new(),
            bare: Vec::new(),
            again: HashSet::new(),
            not_in: HashSet::new(),
        };
        let mut amounts = Vec::with_capacity(marks.len());
        for (ix, span) in money.spans.iter() {
            amounts.push(Amount { span, row: Some(ix.get()) });
            match marks[ix.get()] {
                Mark::Own(currency) => shown.said.push((span, currency)),
                Mark::Shared(sign) => shown.bare.push((span, ix.get(), sign)),
                Mark::Likely(currency) => {
                    shown.likely.insert(currency);
                }
                Mark::Pesos | Mark::Unread => {}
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
                    shown.again.extend((!currencies.is_empty()).then_some(row));
                    let others = currencies.iter().filter(|&&c| shares(sign, c));
                    shown.not_in.extend(others.map(|&currency| (row, currency)));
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

    /// The one currency that the bare amounts with `sign` are in, too, or why
    /// there is none.
    ///
    /// A text says the currency with the first amount and leaves it out
    /// behind it. So all that say one with this sign, sure or not, have to say
    /// the same, and no bare amount comes before the first of them. One that is the
    /// same amount again in another currency shows that the text does not
    /// leave this currency out. US dollars are none: a text that writes `US$`
    /// has a `$` that is something else.
    pub(super) fn carried(&self, sign: char) -> Result<Currency, Undecided> {
        let mut said = self.said.iter().filter(|s| shares(sign, s.1));
        let &(first, currency) = said.next().ok_or(Undecided::NoneWritten)?;
        let mut likely = self.likely.iter().filter(|&&c| shares(sign, c));
        if said.any(|s| s.1 != currency) || likely.any(|&c| c != currency) {
            return Err(Undecided::WrittenDisagree);
        }
        if currency == code(b"USD") {
            return Err(Undecided::OnlyUsDollars);
        }
        if self.not_in.iter().any(|a| a.1 == currency) {
            return Err(Undecided::SaidTwice);
        }
        let mut bare = self.bare.iter().filter(|b| b.2 == sign);
        if bare.next().is_some_and(|b| b.0.start < first.start) { Err(Undecided::BareFirst) } else { Ok(currency) }
    }

    /// Whether the amount in `row` is another one again.
    pub(super) fn is_again(&self, row: usize) -> bool {
        self.again.contains(&row)
    }

    /// Whether the amount in `row` is one of `currency` said again, and so
    /// not in this currency.
    pub(super) fn is_other_than(&self, row: usize, currency: Currency) -> bool {
        self.not_in.contains(&(row, currency))
    }
}
