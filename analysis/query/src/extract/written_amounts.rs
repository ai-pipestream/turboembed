//! The written amount of a length just before its unit, read on the
//! source words and the text between them: `3`, `1.5`, `0,001`, a
//! fraction `1/2`, a mixed number `1 1/2`, a vulgar fraction `½` or
//! `1½`, `1 and a half`, `1 y medio`, and a half before the unit, `half a`,
//! `a half`, bare `half`, `medio`, `media` or `een halve`/`een half`. The word spans skip the
//! slash and the vulgar fraction, so they are read from the text between
//! two words. A half can also follow the unit: `a month and a half`, `un
//! mes y medio`, `een maand en een half`.
//!
//! A quantity whose unit has a half after it is refused: `3 meter` is not
//! the amount of `3 meter en een half`. Money reads the half as half of
//! its unit, in `halved_money`: `5 dollars and a half` is 5.5 dollars.
//!
//! A time or quantity filter that starts inside such an amount reads only its
//! last part as the length: `2 months ago` in `1 1/2 months ago`, `3/2
//! days after today` in `1 3/2 days after today`. It is dropped, so the
//! phrase stays free text.

use turbo_analysis::{Document, Span};
use turbo_grammar::engine::paragraph_break_in;

use super::halved_money::{hundred, scale_goes_on, scale_power};
use crate::lang_model::with_lowercase;
use crate::model::QueryFilter;
use crate::one_pass_filters::source_word_spans;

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

/// Whether twice `numerator/denominator` is a whole number: `1/2`, `3/2`,
/// `2/4`. A zero denominator gives no amount.
fn is_halves(numerator: &str, denominator: &str) -> bool {
    let (Ok(n), Ok(d)) = (numerator.parse::<u64>(), denominator.parse::<u64>()) else { return false };
    d != 0 && n.checked_mul(2).is_some_and(|twice| twice % d == 0)
}

#[test]
fn halves_of_a_slash_fraction() {
    for (numerator, denominator, halves) in [
        ("1", "2", true),
        ("3", "2", true),
        ("2", "4", true),
        ("0", "2", true),
        ("1", "3", false),
        ("3", "4", false),
        ("1", "0", false),
        ("18446744073709551615", "2", false),
    ] {
        assert_eq!(is_halves(numerator, denominator), halves, "{numerator}/{denominator}");
    }
}

/// `¼`, `½`, `¾` and `⅐` to `⅞`.
pub(super) fn is_vulgar(c: char) -> bool {
    matches!(c, '\u{BC}'..='\u{BE}' | '\u{2150}'..='\u{215E}')
}

/// Whether `gap` is whitespace with no paragraph break, or empty. The
/// words of one amount or phrase may sit on either side of one line
/// break, as in a grammar mention, but not of a paragraph break.
pub(super) fn joins_words(gap: &str) -> bool {
    gap.chars().all(char::is_whitespace) && !paragraph_break_in(gap)
}

/// The tokenizer skips the fraction in `½ hours`. Include it when the
/// time window opens on the unit so the grammar sees the entire length.
pub(crate) fn include_fraction(src: &str, start: usize, word: &str) -> usize {
    vulgar_before(&src[..start]).filter(|_| with_lowercase(word, is_unit_start)).unwrap_or(start)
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

/// Whether `c` is a sign the query's money reader reads as a price (`$`,
/// `€`, `£`, `¥`, `₹`, ...: [`turbo_numeric::money::DEFAULT_SYMBOLS`]).
/// A currency sign it does not read (`¢`, `₦`) is no price sign: no
/// price would take the number's place.
fn is_price_sign(c: char) -> bool {
    turbo_numeric::money::DEFAULT_SYMBOLS.iter().any(|&(sign, _)| sign == c)
}

/// Whether the token at `start..end` is an amount a sign after it can
/// price: digits with at most one decimal or group mark (`5`, `12.5`,
/// `5,50`) that are no year (`2024`), no dotted date (`2.1.2026`), and
/// continue no date or clock (`1/2`, `10:30`). A sign after any other
/// token (`2024€`, `2024-01-02€`, `3pm€`) leaves it the reading it has
/// alone.
fn plain_amount(src: &str, start: usize, end: usize) -> bool {
    let token = src.get(start..end).unwrap_or_default();
    let marks = token.bytes().filter(|&b| b == b'.' || b == b',').count();
    token.bytes().all(|b| b.is_ascii_digit() || b == b'.' || b == b',')
        && marks <= 1
        && !(token.len() == 4 && marks == 0)
        && !src.get(..start).unwrap_or_default().ends_with(['/', ':'])
}

/// Whether a price sign stands immediately before `start` or
/// immediately after `end` in `src`. A sign after `end` prices only a
/// plain amount, and not when a digit right behind it opens the next
/// amount (`7/4/2026€20`, `3pm€5`).
pub(crate) fn is_currency_adjacent(src: &str, start: usize, end: usize) -> bool {
    let mut after = src.get(end..).unwrap_or_default().chars();
    src.get(..start).and_then(|s| s.chars().next_back()).is_some_and(is_price_sign)
        || (after.next().is_some_and(is_price_sign)
            && !after.next().is_some_and(|c| c.is_ascii_digit())
            && plain_amount(src, start, end))
}

/// The amount that ends just before word `unit`, with only whitespace and
/// no paragraph break after it.
pub(super) fn amount_before(src: &str, toks: &[Span], unit: usize) -> Option<Amount> {
    let word = |k: usize| &src[toks[k].range()];
    let gap = |a: usize, b: usize| &src[toks[a].end as usize..toks[b].start as usize];
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(word(k), f);
    // A number right beside a price sign (`$`, `€`, `£`, `¥`, etc.) is a
    // price, which the time window never takes: it is no whole part of the
    // fraction after it (`$5 1/2 hour ago`, `€5 ½ hour ago`, `5€ 1/2 hour ago`).
    let priced = |k: usize| is_currency_adjacent(src, toks[k].start as usize, toks[k].end as usize);
    let prev = unit.checked_sub(1);
    let tail_start = prev.map_or(0, |p| toks[p].end as usize);
    let tail = &src[tail_start..toks[unit].start as usize];
    if let Some(at) = vulgar_before(tail) {
        // A vulgar fraction may start a paragraph: the whole number
        // before it then belongs to the paragraph before.
        let whole = prev.filter(|&p| is_whole(word(p)) && !priced(p) && joins_words(&tail[..at]));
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
    if is_whole(word(p)) {
        let Some(numerator) = p.checked_sub(1).filter(|&n| is_whole(word(n)) && gap(n, p) == "/") else {
            return Some(plain);
        };
        let first = whole_before(numerator).filter(|&w| !priced(w)).unwrap_or(numerator);
        let halves = is_halves(word(numerator), word(p));
        return Some(Amount { start: toks[first].start, first, fraction: true, halves });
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
pub(super) fn is_number_word(lower: &str) -> bool {
    let base = lower.rsplit('-').next().unwrap_or(lower);
    crate::lang_model::is_es_number_word(base)
        || matches!(
            base,
            "zero" | "a" | "an" | "one" | "two" | "three" | "four" | "five" | "six" | "seven" | "eight" | "nine"
                | "ten" | "eleven" | "twelve" | "thirteen" | "fourteen" | "fifteen" | "sixteen" | "seventeen"
                | "eighteen" | "nineteen" | "twenty" | "thirty" | "forty" | "fifty" | "sixty" | "seventy"
                | "eighty" | "ninety" | "hundred" | "thousand" | "million" | "billion"
                | "un" | "una" | "doscientos" | "doscientas" | "trescientos" | "trescientas" | "cuatrocientos"
                | "cuatrocientas" | "quinientos" | "quinientas" | "seiscientos" | "seiscientas" | "setecientos"
                | "setecientas" | "ochocientos" | "ochocientas" | "novecientos" | "novecientas"
                | "nul" | "een" | "één" | "twee" | "drie" | "vier" | "vijf" | "zes" | "zeven" | "acht"
                | "negen" | "tien" | "elf" | "twaalf" | "dertien" | "veertien" | "vijftien" | "zestien"
                | "zeventien" | "achttien" | "negentien" | "twintig" | "dertig" | "veertig" | "vijftig"
                | "zestig" | "zeventig" | "tachtig" | "negentig" | "honderd"
        )
        || is_nl_compound_cardinal(base)
}

/// Dutch compound cardinals written as one word (`vijfentwintig`,
/// `tweehonderd`), excluding scale compounds like `duizend` or `miljoen`.
#[rustfmt::skip]
fn is_nl_compound_cardinal(lower: &str) -> bool {
    const SUFFIXES: &[&str] = &[
        "twintig", "dertig", "veertig", "vijftig", "zestig", "zeventig", "tachtig", "negentig", "honderd",
    ];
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
    let priced = |k: usize| src[..toks[k].start as usize].ends_with('$');
    let prev = unit.checked_sub(1);
    let tail_start = prev.map_or(0, |p| toks[p].end as usize);
    let tail = &src[tail_start..toks[unit].start as usize];
    if let Some(at) = vulgar_before(tail) {
        let whole = prev.filter(|&p| is_whole(word(p)) && !priced(p) && joins_words(&tail[..at]));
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

/// Drops the quantities with a half after them and no paragraph break
/// between (`3 meter en een half`, `2 miles and a half`, `3 km y medio`,
/// `50% and a half`, `een maand en een half na vandaag`): such a quantity
/// reads only its whole unit, so it is refused and stays free text. The
/// half closes the quantity only when it is no other unit's: the grammar
/// read it in a quantity of its own (`3 meters and a half square meter`),
/// or its unit follows it (`3 meter and a half liter`, `3 km y medio
/// litro`). Then the quantity before it stays.
///
/// A quantity with a half right after a hundred or a thousand in its
/// amount (`a hundred and a half kilometers`) is refused the same way:
/// [`half_after_hundred`].
pub(super) fn drop_halved_quantities(doc: &Document, quantities: &mut Vec<QueryFilter>) {
    if quantities.is_empty() {
        return;
    }
    let src = doc.source();
    let toks = source_word_spans(doc);
    let read_apart =
        |half: usize| quantities.iter().any(|q| q.span.start <= toks[half].start && toks[half].end <= q.span.end);
    let halved: Vec<Span> = quantities
        .iter()
        .filter(|q| {
            let link = toks.partition_point(|t| t.start < q.span.end);
            half_after_span(src, &toks, q.span.end, link)
                .is_some_and(|half| !read_apart(half) && !unit_follows_half(src, &toks, link, half))
                || half_after_hundred(src, &toks, q.span)
        })
        .map(|q| q.span)
        .collect();
    quantities.retain(|q| !halved.contains(&q.span));
}

/// A half word in the English, Spanish or Dutch number grammars: `half`,
/// `halve`, `medio`, `media`.
fn is_half_word(lower: &str) -> bool {
    matches!(lower, "half" | "halve" | "medio" | "media")
}

/// Whether the words in `span` hold a half right after a hundred or a
/// thousand: `a hundred and a half`, `a thousand and one half`, `honderd
/// en een half`, `honderd en een halve`, `tweehonderd en een half`,
/// `ciento y medio`. The half may be half of the hundred (`ciento y
/// medio` is 150), so the amount has no reading.
fn half_after_hundred(src: &str, toks: &[Span], span: Span) -> bool {
    let first = toks.partition_point(|t| t.end <= span.start);
    let end = toks.partition_point(|t| t.start < span.end);
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(&src[toks[k].range()], f);
    (first..end).any(|k| {
        if !is(k, is_half_word) {
            return false;
        }
        let counted = k.checked_sub(1).filter(|&a| is(a, |w| matches!(w, "a" | "one" | "een" | "één")));
        let link = counted.unwrap_or(k).checked_sub(1).filter(|&l| is(l, |w| matches!(w, "and" | "en" | "y")));
        link.and_then(|l| l.checked_sub(1)).is_some_and(|w| w >= first && hundred(src, toks, w))
    })
}

/// Whether the words in `span`, a time reading, hold a unit with a half
/// after it and a hundred or a scale in the count before it: `a hundred
/// days and a half`, `cien días y medio`, `tweehonderd dagen en een half`.
/// As in money (`three hundred dollars and a half`), the half may be half
/// of the hundred, so the length has no reading. So does a count that a
/// hundred or a scale goes on into before the reading (`a hundred - 5
/// days and a half`, `cien y 5 días y medio`), as in money:
/// [`scale_goes_on`]. After digits or a count with no hundred it is half
/// of one unit (`100 days and a half`, `three days and a half`). When the
/// reading goes on with a unit of time, the half opens that unit and is
/// its own (`a hundred days and a half hour`).
fn half_after_scaled_unit(src: &str, toks: &[Span], span: Span) -> bool {
    let first = toks.partition_point(|t| t.end <= span.start);
    let end = toks.partition_point(|t| t.start < span.end);
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(&src[toks[k].range()], f);
    let led = scale_goes_on(src, toks, first) == Some(true);
    (first..end).any(|unit| {
        (led || (first..unit).any(|k| is(k, |w| scale_power(w).is_some())))
            && (unit + 1..end.min(unit + 4)).any(|half| {
                unit_before_half(src, toks, half) == Some(unit)
                    && !(half + 1 < end && is(half + 1, super::refused_shifts::is_unit))
            })
    })
}

/// Drops the lengths with a half right after a hundred or a thousand
/// (`a hundred and a half days`) or after the unit of one (`a hundred
/// days and a half`), which have no reading: [`half_after_hundred`],
/// [`half_after_scaled_unit`].
pub(super) fn drop_hundred_halves(doc: &Document, filters: &mut Vec<QueryFilter>) {
    let src = doc.source();
    if !filters.iter().any(|f| {
        f.surface.split(|c: char| !c.is_alphabetic()).any(|w| !w.is_empty() && with_lowercase(w, is_half_word))
    }) {
        return;
    }
    let toks = source_word_spans(doc);
    filters.retain(|f| !half_after_hundred(src, &toks, f.span) && !half_after_scaled_unit(src, &toks, f.span));
}

/// A word that ends a written amount and starts the length's unit:
/// `days`, `business days`.
fn is_unit_start(lower: &str) -> bool {
    super::refused_shifts::is_unit(lower) || matches!(lower, "business" | "working")
}

/// A denominator, the fraction of a mixed number, or the unit alone. The
/// amount reader then refuses a paragraph break before it.
fn may_start_inside(src: &str, filter: &QueryFilter) -> bool {
    let before = src[..filter.span.start as usize].trim_end();
    before.ends_with(|c: char| c == '/' || c.is_ascii_digit() || is_vulgar(c))
}

/// Check for a joining word before collecting the source spans.
fn may_end_inside(src: &str, filter: &QueryFilter) -> bool {
    let after = src[filter.span.end as usize..].trim_start();
    let link = after.split(char::is_whitespace).next().unwrap_or_default();
    ["and", "y", "en"].iter().any(|w| link.eq_ignore_ascii_case(w))
}

/// A shorter reading can end at the unit, as in `in 1 month` when the
/// query says `in 1 month and a half`. The filter must count the unit.
/// In `last week and half a dozen refunds`, the half starts a new phrase.
fn ends_before_half(src: &str, toks: &[Span], span: Span) -> bool {
    let unit = toks.partition_point(|t| t.end < span.end);
    if !toks
        .get(unit)
        .is_some_and(|t| t.end == span.end && with_lowercase(&src[t.range()], super::refused_shifts::is_unit))
    {
        return false;
    }
    let amount = halved_amount(src, toks, unit);
    amount.first < unit
        && amount.start >= span.start
        && (unit + 2..toks.len().min(unit + 4)).any(|last| unit_before_half(src, toks, last) == Some(unit))
}

/// Drop a time or quantity filter that reads only part of a fraction.
pub(super) fn drop_cut_amounts(doc: &Document, filters: &mut Vec<QueryFilter>) {
    let src = doc.source();
    if !filters.iter().any(|f| may_start_inside(src, f) || may_end_inside(src, f)) {
        return;
    }
    let toks = source_word_spans(doc);
    // Selected filters are ordered and disjoint. The last digits of a
    // date or clock cannot count toward a later length (`12:30 1/2 hour`).
    let mut previous_end = 0;
    filters.retain(|f| {
        if may_end_inside(src, f) && ends_before_half(src, &toks, f.span) {
            return false;
        }
        let boundary = std::mem::replace(&mut previous_end, f.span.end);
        if !may_start_inside(src, f) {
            return true;
        }
        let toks = &toks[toks.partition_point(|t| t.end <= boundary)..];
        // The filter starts on a word, or on a fraction symbol, which
        // has no word span: `½ hours ago` in `3000000 ½ hours ago`.
        let at = toks.partition_point(|t| t.start < f.span.start);
        let on_symbol = src[f.span.start as usize..].starts_with(is_vulgar);
        if toks.get(at).is_none_or(|t| t.start != f.span.start && !on_symbol) {
            return true;
        }
        let unit = (at..toks.len().min(at + 3)).find(|&u| with_lowercase(&src[toks[u].range()], is_unit_start));
        !unit.and_then(|u| amount_before(src, toks, u)).is_some_and(|a| a.fraction && a.start < f.span.start)
    });
}

#[test]
fn a_half_or_a_written_count_before_its_unit() {
    // The amount before the last word, as its first word and whether it
    // holds a fraction.
    for (src, want) in [
        ("medio año", Some(("medio", true))),
        ("día y media semana", Some(("media", true))),
        ("2 y media semanas", Some(("2", true))),
        ("day and a half week", Some(("a", true))),
        ("two and a half weeks", Some(("two", true))),
        ("half a day", Some(("half", true))),
        ("een halve maand", Some(("een", true))),
        ("een half jaar", Some(("een", true))),
        ("2 en een half jaar", Some(("2", true))),
        ("eerste halve maand", None),
        ("eerste half jaar", None),
        ("half week", Some(("half", true))),
        ("than half week", Some(("half", true))),
        ("first half week", None),
        ("two months", Some(("two", false))),
        ("twenty one days", Some(("twenty", false))),
        ("a day", Some(("a", false))),
        ("the day", None),
    ] {
        let mut toks = Vec::new();
        for word in src.split(' ') {
            let start = toks.last().map_or(0, |t: &Span| t.end + 1);
            toks.push(Span::new(start, start + word.len() as u32));
        }
        let got = amount_before(src, &toks, toks.len() - 1);
        let first = got.map(|a| (&src[toks[a.first].range()], a.fraction));
        assert_eq!(first, want, "{src:?}");
        assert!(got.is_none_or(|a| a.start == toks[a.first].start), "{src:?}");
    }
}
