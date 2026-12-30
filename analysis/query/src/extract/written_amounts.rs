//! The written amount before a length's unit: digits, leading decimals,
//! slash or vulgar fractions, written counts, `anderhalve`, and halves
//! before or after the unit. Word spans skip slash and vulgar symbols,
//! so those are read from the text between words. A half can follow the
//! unit: `a month and a half`, `un mes y medio`, `een maand en een half`.
//!
//! A quantity whose unit has a half after it is refused: `3 meter` is not
//! the amount of `3 meter en een half`. Money reads the half as half of
//! its unit, in `halved_money`: `5 dollars and a half` is 5.5 dollars.
//!
//! A time or quantity filter that starts inside such an amount reads only its
//! last part as the length: `2 months ago` in `1 1/2 months ago`, `3/2
//! days after today` in `1 3/2 days after today`. One that lies inside
//! the amount reads it as something else: the slash date `1/2` in `1/2
//! días después de hoy`. Both are dropped, so the phrase stays free text.

mod currency;
mod filters;

use turbo_analysis::Span;
use turbo_grammar::engine::paragraph_break_in;

pub(super) use self::currency::{drop_cut_priced_ranges, starts_proper_fraction};
pub(crate) use self::currency::{
    ends_in_priced_fraction, follows_bare_priced_fraction, follows_priced_amount, is_currency_adjacent, is_price_sign,
    min_after_price, number_start,
};
use self::filters::is_unit_start;
pub(super) use self::filters::{
    drop_cut_amounts, drop_halved_quantities, drop_hundred_halves, priced_partial_temporal,
};
use crate::lang_model::with_lowercase;

/// An amount before a unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Amount {
    /// Where it starts in the source.
    pub(super) start: u32,
    /// Its first word, or the unit's when it is only a vulgar fraction.
    pub(super) first: usize,
    /// Whether it holds a fraction: `1.5`, `1/2`, `1 1/2`, `½`, `1 y medio`,
    /// `half a`, `medio`, `een halve`.
    pub(super) fraction: bool,
    /// Whether twice the amount is a whole number: `1.5`, `2/4`, `1 1/2`,
    /// `½`, `1 y medio`. Of a unit of two weeks it is whole weeks.
    pub(super) halves: bool,
}

/// A digit amount: `3`, `1.5`, `0,001`.
fn is_number(word: &str) -> bool {
    word.bytes().any(|b| b.is_ascii_digit()) && word.bytes().all(|b| b.is_ascii_digit() || b == b'.' || b == b',')
}

pub(super) fn is_whole(word: &str) -> bool {
    !word.is_empty() && word.bytes().all(|b| b.is_ascii_digit())
}

/// A fractional part must contain a nonzero digit, as in `1,05`.
fn has_decimal(word: &str) -> bool {
    let Some((whole, part)) = word.rsplit_once(['.', ',']) else { return false };
    if !is_whole(part) || part.bytes().all(|digit| digit == b'0') {
        return false;
    }
    if is_whole(whole) {
        return true;
    }
    // The grouping mark is the other separator in both `1,000.5`
    // and `1.000,5`. A repeated grouping mark alone has no fraction.
    let group = if word.as_bytes()[whole.len()] == b'.' { ',' } else { '.' };
    let mut groups = whole.split(group);
    let first = groups.next().unwrap_or_default();
    first.len() <= 3 && is_whole(first) && groups.all(|g| g.len() == 3 && is_whole(g))
}

/// Whether the decimal ends in one half: `1.5`, `0,50`, `1.000,5`.
fn has_half(word: &str) -> bool {
    has_decimal(word) && word.rsplit(['.', ',']).next().is_some_and(|part| part.trim_end_matches('0') == "5")
}

/// Whether `numerator/denominator` is a valid whole integer (`4/2`, `2/2`,
/// `0/2`). A zero denominator gives no number.
fn is_whole_slash(numerator: &str, denominator: &str) -> bool {
    let (Ok(n), Ok(d)) = (numerator.parse::<u64>(), denominator.parse::<u64>()) else { return false };
    d != 0 && n % d == 0
}

/// Whether twice `numerator/denominator` is a whole number: `1/2`, `3/2`,
/// `2/4`. A zero denominator gives no amount.
fn is_halves(numerator: &str, denominator: &str) -> bool {
    let (Ok(n), Ok(d)) = (numerator.parse::<u64>(), denominator.parse::<u64>()) else { return false };
    d != 0 && n.checked_mul(2).is_some_and(|twice| twice % d == 0)
}

#[test]
fn halves_of_a_slash_fraction() {
    #[rustfmt::skip]
    let cases = [
        ("1", "2", true), ("3", "2", true), ("2", "4", true), ("0", "2", true),
        ("1", "3", false), ("3", "4", false), ("1", "0", false), ("18446744073709551615", "2", false),
    ];
    for (numerator, denominator, halves) in cases {
        assert_eq!(is_halves(numerator, denominator), halves, "{numerator}/{denominator}");
    }
    assert!(
        is_whole_slash("4", "2") && is_whole_slash("2", "2") && !is_whole_slash("3", "2") && !is_whole_slash("1", "0")
    );
}

/// `¼`, `½`, `¾` and `⅐` to `⅞`.
pub(crate) fn is_vulgar(c: char) -> bool {
    matches!(c, '\u{BC}'..='\u{BE}' | '\u{2150}'..='\u{215E}')
}

/// Whether `gap` is whitespace with no paragraph break, or empty. The
/// words of one amount or phrase may sit on either side of one line
/// break, as in a grammar mention, but not of a paragraph break.
pub(super) fn joins_words(gap: &str) -> bool {
    gap.chars().all(char::is_whitespace) && !paragraph_break_in(gap)
}

/// The tokenizer skips the fraction in `½ hours`. Include it when the
/// time window opens on the unit or a connector in `½ to 3 days`.
pub(crate) fn include_fraction(src: &str, start: usize, word: &str) -> usize {
    let Some(at) = vulgar_before(&src[..start])
        .filter(|_| with_lowercase(word, |w| is_unit_start(w) || super::refused_counts::is_connector(w)))
    else {
        return start;
    };
    // A glyph glued to a run of digits is part of their number: take the
    // digits too, priced or not, so the grammar reads the mixed number
    // whole (`$5½ hour ago` as `5½ hour ago` reads). A spaced glyph
    // (`$5 ½`) stays the separate fraction it is.
    let mut whole = at;
    while src.as_bytes().get(whole.wrapping_sub(1)).is_some_and(u8::is_ascii_digit) {
        whole -= 1;
    }
    if whole < at && !src[..whole].ends_with(['.', ',']) { whole } else { at }
}

fn vulgar_before(text: &str) -> Option<usize> {
    let mark = text.trim_end();
    let (at, c) = mark.char_indices().next_back()?;
    (is_vulgar(c) && !paragraph_break_in(&text[mark.len()..])).then_some(at)
}

#[test]
fn a_fraction_symbol_before_a_paragraph_break_is_no_amount() {
    assert_eq!(vulgar_before("1 ½ "), Some(2));
    assert_eq!(vulgar_before("1 ½\n"), Some(2));
    assert_eq!(vulgar_before("1 ½\n\n"), None);
    assert_eq!(vulgar_before("1 ½\u{2029}"), None);
}

/// Whitespace, at least one character, with no paragraph break.
pub(super) fn is_space(gap: &str) -> bool {
    !gap.is_empty() && joins_words(gap)
}

/// The amount that ends just before word `unit`, with only whitespace and
/// no paragraph break after it.
pub(super) fn amount_before(src: &str, toks: &[Span], unit: usize) -> Option<Amount> {
    amount_ending_at(src, toks, unit, toks[unit].start as usize)
}

/// As above, but the boundary may be a dash between counts rather
/// than the start of the next token.
pub(super) fn amount_ending_at(src: &str, toks: &[Span], unit: usize, end: usize) -> Option<Amount> {
    let word = |k: usize| &src[toks[k].range()];
    let gap = |a: usize, b: usize| &src[toks[a].end as usize..toks[b].start as usize];
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(word(k), f);
    // A number beside a price sign is a price, which the time window
    // never takes: it is no whole part of the fraction after it (`$5 1/2
    // hour ago`, `€5 ½ hour ago`, `5€ 1/2 hour ago`). A glyph glued to
    // the whole (`$5½ hour ago`) is part of its number instead: the
    // `turbo_numeric` money scan reads no vulgar fraction, and although
    // the grammar money reader can read `$5½` as 5.5 where a window
    // covers it, before a length the glued number stays with the length.
    let priced = |k: usize| is_currency_adjacent(src, toks[k].start as usize, toks[k].end as usize);
    let prev = unit.checked_sub(1);
    let tail_start = prev.map_or(0, |p| toks[p].end as usize);
    let tail = &src[tail_start..end];
    if let Some(at) = vulgar_before(tail) {
        // A vulgar fraction may start a paragraph: the whole number
        // before it then belongs to the paragraph before.
        let whole = prev.filter(|&p| is_whole(word(p)) && (!priced(p) || at == 0) && joins_words(&tail[..at]));
        let halves = tail[at..].starts_with('½');
        return Some(match whole {
            Some(p) => Amount { start: toks[p].start, first: p, fraction: true, halves },
            None => Amount { start: u32::try_from(tail_start + at).ok()?, first: unit, fraction: true, halves },
        });
    }
    if !joins_words(tail) {
        return None;
    }
    let p = prev?;
    let plain = Amount { start: toks[p].start, first: p, fraction: has_decimal(word(p)), halves: has_half(word(p)) };
    let whole_before = |k: usize| k.checked_sub(1).filter(|&w| is_whole(word(w)) && is_space(gap(w, k)));
    // A decimal with no whole part: `.5 months`, `,5 meses`, its mark in
    // the word or just before it. After a digit it is the decimal part of
    // a number the words split (`3000000.5`), which is no such amount.
    let lead = &src[..toks[p].start as usize];
    let bare = |before: &str| !before.ends_with(|c: char| c.is_alphanumeric());
    let bare_halves = |digits: &str| digits.trim_end_matches('0') == "5";
    if let Some(digits) = word(p).strip_prefix(['.', ',']).filter(|d| is_whole(d))
        && bare(lead)
    {
        return Some(Amount { fraction: true, halves: bare_halves(digits), ..plain });
    }
    if is_whole(word(p)) {
        if let Some(mark) = lead.strip_suffix(['.', ',']).filter(|before| bare(before)) {
            return Some(Amount {
                start: u32::try_from(mark.len()).ok()?,
                first: p,
                fraction: true,
                halves: bare_halves(word(p)),
            });
        }
        // A time window can start on the ASCII denominator of "５/6 hours".
        // Include the numerator when deciding whether that window cuts a fraction.
        let Some(numerator) =
            p.checked_sub(1).filter(|&n| gap(n, p) == "/" && word(n).chars().all(crate::grammar_step::digit))
        else {
            return Some(plain);
        };
        let whole = whole_before(numerator).filter(|&w| !priced(w));
        let first = whole.unwrap_or(numerator);
        let fraction = whole.is_some() || !is_whole_slash(word(numerator), word(p));
        let halves = fraction && is_halves(word(numerator), word(p));
        return Some(Amount { start: toks[first].start, first, fraction, halves });
    }
    let counted_before =
        |k: usize| k.checked_sub(1).filter(|&w| (is_whole(word(w)) || is(w, is_number_word)) && is_space(gap(w, k)));
    if let Some(half) = p.checked_sub(1).filter(|&h| is(p, |w| matches!(w, "a" | "an")) && is(h, |w| w == "half")) {
        return is_space(gap(half, p)).then_some(Amount {
            start: toks[half].start,
            first: half,
            fraction: true,
            halves: true,
        });
    }
    if is(p, |w| w == "half") {
        let article = p.checked_sub(1).filter(|&a| is(a, |w| matches!(w, "a" | "een")) && is_space(gap(a, p)));
        // A bare `half` opening the phrase or after `than` amounts its unit.
        let Some(article) = article else {
            let opens = p.checked_sub(1).is_none_or(|b| !is_space(gap(b, p)) || is(b, |w| w == "than"));
            return opens.then_some(Amount { start: toks[p].start, first: p, fraction: true, halves: true });
        };
        let english = is(article, |w| w == "a");
        let is_link: fn(&str) -> bool = if english { |w| w == "and" } else { |w| w == "en" };
        let link = article.checked_sub(1).filter(|&n| is(n, is_link) && is_space(gap(n, article)));
        // With no count before `and` or `en`, the half is an amount of
        // its own: `a half week` in `half a day and a half week ago`,
        // `een half jaar` in `minder dan een half jaar na vandaag`.
        let first = link.and_then(counted_before).unwrap_or(article);
        return Some(Amount { start: toks[first].start, first, fraction: true, halves: true });
    }
    if is(p, |w| matches!(w, "medio" | "media")) {
        // So is a `medio` with no `y` and count before it: `medio año`,
        // `media semana` in `medio día y media semana`.
        let y = p.checked_sub(1).filter(|&y| is(y, |w| w == "y") && is_space(gap(y, p)));
        let first = y.and_then(counted_before).unwrap_or(p);
        return Some(Amount { start: toks[first].start, first, fraction: true, halves: true });
    }
    if is(p, |w| w == "halve") {
        let een = p.checked_sub(1).filter(|&e| is(e, |w| w == "een") && is_space(gap(e, p)))?;
        return Some(Amount { start: toks[een].start, first: een, fraction: true, halves: true });
    }
    if is_number(word(p)) {
        return Some(plain);
    }
    // Dutch `anderhalf` is one and a half: `anderhalve maand`.
    if is(p, |w| matches!(w, "anderhalf" | "anderhalve")) {
        return Some(Amount { fraction: true, halves: true, ..plain });
    }
    // A written count is a whole amount, so a sum that opens with one is
    // walked like its digits: `two months` in `two months and half a day
    // ago`.
    let mut first = is(p, is_number_word).then_some(p)?;
    while let Some(before) = counted_before(first) {
        first = before;
    }
    Some(Amount { start: toks[first].start, first, fraction: false, halves: false })
}

/// A written cardinal or article that counts a unit: `one`, `a`, `twenty`,
/// `hundred`, `dos`, `doscientos`, `una`, `een`, `twintig`.
#[rustfmt::skip]
pub(crate) fn is_number_word(lower: &str) -> bool {
    let base = lower.rsplit('-').next().unwrap_or(lower);
    crate::lang_model::is_es_number_word(base)
        || matches!(
            base,
            "zero" | "a" | "an" | "one" | "two" | "three" | "four" | "five" | "six" | "seven" | "eight" | "nine" | "ten"
                | "eleven" | "twelve" | "thirteen" | "fourteen" | "fifteen" | "sixteen" | "seventeen" | "eighteen" | "nineteen"
                | "twenty" | "thirty" | "forty" | "fifty" | "sixty" | "seventy" | "eighty" | "ninety" | "hundred" | "thousand" | "million" | "billion"
                | "un" | "una" | "doscientos" | "doscientas" | "trescientos" | "trescientas" | "cuatrocientos" | "cuatrocientas"
                | "quinientos" | "quinientas" | "seiscientos" | "seiscientas" | "setecientos" | "setecientas" | "ochocientos" | "ochocientas" | "novecientos" | "novecientas"
                | "nul" | "een" | "één" | "twee" | "drie" | "vier" | "vijf" | "zes" | "zeven" | "acht" | "negen" | "tien" | "elf" | "twaalf"
                | "dertien" | "veertien" | "vijftien" | "zestien" | "zeventien" | "achttien" | "negentien" | "twintig" | "dertig" | "veertig"
                | "vijftig" | "zestig" | "zeventig" | "tachtig" | "negentig" | "honderd"
        )
        || is_nl_compound_cardinal(base)
}

/// Dutch compound cardinals written as one word (`vijfentwintig`,
/// `tweehonderd`), excluding scale compounds like `duizend` or `miljoen`.
#[rustfmt::skip]
fn is_nl_compound_cardinal(lower: &str) -> bool {
    const SUFFIXES: &[&str] = &["twintig", "dertig", "veertig", "vijftig", "zestig", "zeventig", "tachtig", "negentig", "honderd"];
    SUFFIXES.iter().any(|s| lower.len() > s.len() && lower.ends_with(s))
}

/// The joining word of a half when the words that end at word `last` are
/// `and a half`, `and half`, `y medio`, `y media`, `en een half` or `en
/// half`, with no paragraph break among them, and the half starts no
/// count ([`half_starts_count_at`]).
pub(super) fn link_before_half(src: &str, toks: &[Span], last: usize) -> Option<usize> {
    if half_starts_count_at(src, toks, last) {
        return None;
    }
    half_link(src, toks, last)
}

/// Whether the half at word `last` starts a count of its own: `half a
/// liter`, `half a dozen`, `half a million`, `medio millón`. One line
/// break after the half reads as a space: `half\na liter` starts a count
/// as `half a liter` does. A paragraph break does not.
pub(super) fn half_starts_count_at(src: &str, toks: &[Span], last: usize) -> bool {
    let rest = &src[toks[last].end as usize..];
    let run = rest.len() - rest.trim_start().len();
    let rest = if is_space(&rest[..run]) { &rest[run..] } else { rest };
    turbo_grammar::lang::half_starts_count(&src[toks[last].range()], rest)
}

/// The joining word of the half at word `last`, whatever follows it.
pub(super) fn half_link(src: &str, toks: &[Span], last: usize) -> Option<usize> {
    let gap = |a: usize, b: usize| &src[toks[a].end as usize..toks[b].start as usize];
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(&src[toks[k].range()], f);
    let back = |k: usize, f: fn(&str) -> bool| k.checked_sub(1).filter(|&w| is(w, f) && is_space(gap(w, k)));
    if is(last, |w| matches!(w, "medio" | "media")) {
        back(last, |w| w == "y")
    } else if is(last, |w| w == "half") {
        let article = back(last, |w| matches!(w, "a" | "een" | "één"));
        let link = back(article.unwrap_or(last), |w| matches!(w, "and" | "en"))?;
        let english = is(link, |w| w == "and");
        (!article.is_some_and(|a| is(a, |w| w == "a") != english)).then_some(link)
    } else {
        None
    }
}

/// The unit such a half follows: the word before its joining word.
pub(super) fn unit_before_half(src: &str, toks: &[Span], last: usize) -> Option<usize> {
    let link = link_before_half(src, toks, last)?;
    link.checked_sub(1).filter(|&u| is_space(&src[toks[u].end as usize..toks[link].start as usize]))
}

/// Where the amount of a unit with a half after it starts: at its digit
/// or written amount (`1 month and a half`, `a month and a half`, `un mes
/// y medio`), or at the unit when it has none (`month and a half`). A
/// slash or vulgar count is read whole, as in [`amount_before`]: twice
/// its total is whole only when twice the fraction is.
pub(super) fn halved_amount(src: &str, toks: &[Span], unit: usize) -> Amount {
    let word = |k: usize| &src[toks[k].range()];
    let gap = |a: usize, b: usize| &src[toks[a].end as usize..toks[b].start as usize];
    let priced = |k: usize| is_currency_adjacent(src, toks[k].start as usize, toks[k].end as usize);
    let prev = unit.checked_sub(1);
    let tail_start = prev.map_or(0, |p| toks[p].end as usize);
    let tail = &src[tail_start..toks[unit].start as usize];
    if let Some(at) = vulgar_before(tail) {
        let whole = prev.filter(|&p| is_whole(word(p)) && (!priced(p) || at == 0) && joins_words(&tail[..at]));
        let halves = tail[at..].starts_with('½');
        return match whole {
            Some(p) => Amount { start: toks[p].start, first: p, fraction: true, halves },
            None => Amount {
                start: u32::try_from(tail_start + at).unwrap_or(toks[unit].start),
                first: unit,
                fraction: true,
                halves,
            },
        };
    }
    let counted =
        prev.filter(|&p| is_space(gap(p, unit)) && (is_number(word(p)) || with_lowercase(word(p), is_number_word)));
    if let Some(p) = counted.filter(|&p| is_whole(word(p)))
        && let Some(numerator) = p.checked_sub(1).filter(|&n| is_whole(word(n)) && gap(n, p) == "/")
    {
        let whole =
            numerator.checked_sub(1).filter(|&w| is_whole(word(w)) && !priced(w) && is_space(gap(w, numerator)));
        let first = whole.unwrap_or(numerator);
        return Amount { start: toks[first].start, first, fraction: true, halves: is_halves(word(numerator), word(p)) };
    }
    let first = counted.unwrap_or(unit);
    // The half after the unit adds to its count: `1.25 weeks and a half`.
    let halves = counted.is_none_or(|p| !has_decimal(word(p)) || has_half(word(p)));
    Amount { start: toks[first].start, first, fraction: true, halves }
}

/// The half after byte offset `after_end` whose joining word is word
/// `link`, with no paragraph break among them: `and a half`, `and half`,
/// `y medio`, `y media`, `en een half`, `en half`. The offset is the end
/// of an amount, which can be a sign and no word: `50%`, `50€`.
pub(super) fn half_after_span(src: &str, toks: &[Span], after_end: u32, link: usize) -> Option<usize> {
    let first = toks.get(link)?;
    if !is_space(&src[after_end as usize..first.start as usize]) {
        return None;
    }
    (link + 1..toks.len().min(link + 3)).find(|&k| link_before_half(src, toks, k) == Some(link))
}

/// Whether the word after the half at word `half` is the half's own
/// unit: a length of time, a percent word, or a unit word of the language
/// of the joining word `link`. The `of` and `in` of `2 cups and a half
/// of flour` and `3 meters and a half in length` are no such words. A
/// percent sign is the half's unit too, though it is no word (`and a
/// half %`, `and a half%`), as it is in the grammar.
pub(super) fn unit_follows_half(src: &str, toks: &[Span], link: usize, half: usize) -> bool {
    let rest = &src[toks[half].end as usize..];
    let sign = rest.find(|c: char| !c.is_whitespace());
    if sign.is_some_and(|at| rest[at..].starts_with('%') && joins_words(&rest[..at])) {
        return true;
    }
    toks.get(half + 1).is_some_and(|next| {
        let word = &src[next.range()];
        is_space(&src[toks[half].end as usize..next.start as usize])
            && (with_lowercase(word, |w| super::refused_shifts::is_unit(w) || is_percent_word(w))
                || percent_in_two_words(src, toks, link, half + 1)
                || turbo_grammar::lang::half_opens_unit(&src[toks[link].range()], word))
    })
}

fn is_percent_word(lower: &str) -> bool {
    matches!(lower, "percent" | "percents" | "percentage" | "percentages" | "procent" | "procenten")
}

/// A percent in two words from word `first`: `per cent`, `por ciento`,
/// `por cien`. `por cien` before a unit word counts that unit (`por cien
/// gramos`, a price per hundred grams) and is no percent, as in the
/// grammar; nor is it before a currency, percent or per mille sign in its
/// paragraph (`por cien €`).
fn percent_in_two_words(src: &str, toks: &[Span], link: usize, first: usize) -> bool {
    let word = |k: usize| &src[toks[k].range()];
    let spaced = |k: usize| k < toks.len() && is_space(&src[toks[k - 1].end as usize..toks[k].start as usize]);
    if !spaced(first + 1) {
        return false;
    }
    with_lowercase(word(first), |a| {
        with_lowercase(word(first + 1), |b| match (a, b) {
            ("per", "cent") | ("por", "ciento") => true,
            ("por", "cien") => {
                !(spaced(first + 2) && turbo_grammar::lang::half_opens_unit(word(link), word(first + 2)))
                    && !super::halved_money::sign_after(src, toks[first + 1].end)
            }
            _ => false,
        })
    })
}

#[test]
fn a_half_or_a_written_count_before_its_unit() {
    // The amount before the last word, as its first word and whether it
    // holds a fraction.
    #[rustfmt::skip]
    let cases = [
        ("medio año", Some(("medio", true))), ("día y media semana", Some(("media", true))),
        ("2 y media semanas", Some(("2", true))), ("day and a half week", Some(("a", true))),
        ("two and a half weeks", Some(("two", true))), ("half a day", Some(("half", true))),
        ("een halve maand", Some(("een", true))), ("een half jaar", Some(("een", true))),
        ("2 en een half jaar", Some(("2", true))), ("eerste halve maand", None), ("eerste half jaar", None),
        ("half week", Some(("half", true))), ("than half week", Some(("half", true))), ("first half week", None),
        ("two months", Some(("two", false))), ("twenty one days", Some(("twenty", false))),
        ("a day", Some(("a", false))), ("the day", None),
        ("4/2 quarters", Some(("4", false))), ("3/2 quarters", Some(("3", true))), ("1 4/2 quarters", Some(("1", true))),
    ];
    for (src, want) in cases {
        let mut toks = Vec::new();
        for (at, word) in src.match_indices(|c: char| c.is_alphanumeric()) {
            let start = at as u32;
            if toks.last().is_some_and(|t: &Span| t.end == start) {
                toks.last_mut().unwrap().end = start + word.len() as u32;
            } else {
                toks.push(Span::new(start, start + word.len() as u32));
            }
        }
        let got = amount_before(src, &toks, toks.len() - 1);
        let first = got.map(|a| (&src[toks[a.first].range()], a.fraction));
        assert_eq!(first, want, "{src:?}");
        assert!(got.is_none_or(|a| a.start == toks[a.first].start), "{src:?}");
    }
}
