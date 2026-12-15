//! The written amount of a length just before its unit, read on the
//! source words and the text between them: `3`, `1.5`, `0,001`, a
//! fraction `1/2`, a mixed number `1 1/2`, a vulgar fraction `½` or
//! `1½`, `1 and a half` and `1 y medio`. The word spans skip the slash
//! and the vulgar fraction, so they are read from the text between two
//! words. A half can also follow the unit: `a month and a half`, `un mes
//! y medio`, `een maand en een half`.
//!
//! A quantity whose unit has a half after it is refused: `3 meter` is not
//! the amount of `3 meter en een half`. Money reads the half as half of
//! its unit: `5 dollars and a half` is 5.5 dollars.
//!
//! A temporal filter that starts inside such an amount reads only its
//! last part as the length: `2 months ago` in `1 1/2 months ago`, `3/2
//! days after today` in `1 3/2 days after today`. It is dropped, so the
//! phrase stays free text.

use turbo_analysis::{Document, Span};
use turbo_analysis_layers::{Currency, DecimalRef};
use turbo_grammar::engine::paragraph_break_in;
use turbo_grammar::{DUTCH, DUTCH_UNITS, ENGLISH, ENGLISH_UNITS, Grammar, SPANISH, SPANISH_UNITS};
use turbo_unicode::category::{GeneralCategory, general_category};

use crate::lang_model::with_lowercase;
use crate::model::{FilterKind, MoneyFilter, QueryFilter};
use crate::one_pass_filters::source_word_spans;

/// An amount before a unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Amount {
    /// Where it starts in the source.
    pub(super) start: u32,
    /// Its first word, or the unit's when it is only a vulgar fraction.
    pub(super) first: usize,
    /// Whether it holds a fraction: `1.5`, `1/2`, `1 1/2`, `½`, `1 y medio`.
    pub(super) fraction: bool,
}

/// A digit amount: `3`, `1.5`, `0,001`.
fn is_number(word: &str) -> bool {
    word.bytes().any(|b| b.is_ascii_digit()) && word.bytes().all(|b| b.is_ascii_digit() || b == b'.' || b == b',')
}

fn is_whole(word: &str) -> bool {
    !word.is_empty() && word.bytes().all(|b| b.is_ascii_digit())
}

/// A whole integer written in digits, plain (`5`, `120`) or grouped by
/// thousands (`1,200`, `1.200`, `1,000,000`). Rejects decimals (`3.5`,
/// `3.0`) and multiplier-suffixed forms (`5M`, `5k`).
fn is_whole_numeral(word: &str) -> bool {
    if is_whole(word) {
        return true;
    }
    let sep = if word.contains(',') {
        ','
    } else if word.contains('.') {
        '.'
    } else {
        return false;
    };
    let mut parts = word.split(sep);
    let Some(first) = parts.next() else { return false };
    if first.is_empty() || first.len() > 3 || !is_whole(first) {
        return false;
    }
    let mut count = 0usize;
    for part in parts {
        if part.len() != 3 || !is_whole(part) {
            return false;
        }
        count += 1;
    }
    count > 0
}

/// A digit, a decimal mark and a digit: `1.5`, `0,001`.
fn has_decimal(word: &str) -> bool {
    word.as_bytes().windows(3).any(|w| w[0].is_ascii_digit() && matches!(w[1], b'.' | b',') && w[2].is_ascii_digit())
}

/// `¼`, `½`, `¾` and `⅐` to `⅞`.
fn is_vulgar(c: char) -> bool {
    matches!(c, '\u{BC}'..='\u{BE}' | '\u{2150}'..='\u{215E}')
}

/// Whitespace, at least one character, with no paragraph break: words of
/// one amount may sit on either side of a line break, as in a grammar
/// mention.
fn is_space(gap: &str) -> bool {
    !gap.is_empty() && gap.chars().all(char::is_whitespace) && !paragraph_break_in(gap)
}

/// The amount that ends just before word `unit`, with only whitespace and
/// no paragraph break after it.
pub(super) fn amount_before(src: &str, toks: &[Span], unit: usize) -> Option<Amount> {
    let word = |k: usize| &src[toks[k].range()];
    let gap = |a: usize, b: usize| &src[toks[a].end as usize..toks[b].start as usize];
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(word(k), f);
    let prev = unit.checked_sub(1);
    let tail_start = prev.map_or(0, |p| toks[p].end as usize);
    let tail = &src[tail_start..toks[unit].start as usize];
    if paragraph_break_in(tail) {
        return None;
    }
    let lead = tail.len() - tail.trim_start().len();
    let mark = tail[lead..].trim_end();
    if !mark.is_empty() {
        let mut chars = mark.chars();
        let (Some(c), None) = (chars.next(), chars.next()) else { return None };
        if !is_vulgar(c) {
            return None;
        }
        let whole = prev.filter(|&p| is_whole(word(p)));
        return Some(match whole {
            Some(p) => Amount { start: toks[p].start, first: p, fraction: true },
            None => Amount { start: u32::try_from(tail_start + lead).ok()?, first: unit, fraction: true },
        });
    }
    let p = prev?;
    let plain = Amount { start: toks[p].start, first: p, fraction: has_decimal(word(p)) };
    let whole_before = |k: usize| k.checked_sub(1).filter(|&w| is_whole(word(w)) && is_space(gap(w, k)));
    if is_whole(word(p)) {
        let Some(numerator) = p.checked_sub(1).filter(|&n| is_whole(word(n)) && gap(n, p) == "/") else {
            return Some(plain);
        };
        let first = whole_before(numerator).unwrap_or(numerator);
        return Some(Amount { start: toks[first].start, first, fraction: true });
    }
    let counted_before =
        |k: usize| k.checked_sub(1).filter(|&w| (is_whole(word(w)) || is(w, is_number_word)) && is_space(gap(w, k)));
    if is(p, |w| w == "half") {
        let a = p.checked_sub(1).filter(|&a| is(a, |w| w == "a") && is_space(gap(a, p)))?;
        let and = a.checked_sub(1).filter(|&n| is(n, |w| w == "and") && is_space(gap(n, a)))?;
        let first = counted_before(and)?;
        return Some(Amount { start: toks[first].start, first, fraction: true });
    }
    if is(p, |w| matches!(w, "medio" | "media")) {
        let y = p.checked_sub(1).filter(|&y| is(y, |w| w == "y") && is_space(gap(y, p)))?;
        let first = counted_before(y)?;
        return Some(Amount { start: toks[first].start, first, fraction: true });
    }
    is_number(word(p)).then_some(plain)
}

/// A written cardinal or article that counts a unit: `one`, `a`, `twenty`,
/// `hundred`, `dos`, `doscientos`, `una`, `een`, `twintig`.
#[rustfmt::skip]
fn is_number_word(lower: &str) -> bool {
    let base = lower.rsplit('-').next().unwrap_or(lower);
    crate::lang_model::is_es_number_word(base)
        || matches!(
            base,
            "zero" | "a" | "an" | "one" | "two" | "three" | "four" | "five" | "six" | "seven" | "eight" | "nine"
                | "ten" | "eleven" | "twelve" | "thirteen" | "fourteen" | "fifteen" | "sixteen" | "seventeen"
                | "eighteen" | "nineteen" | "twenty" | "thirty" | "forty" | "fifty" | "sixty" | "seventy"
                | "eighty" | "ninety" | "hundred"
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

/// The unit a half follows when the words that end at word `last` are
/// `and a half`, `and half`, `y medio`, `y media`, `en een half` or `en
/// half`, with no paragraph break among them: the word before them.
pub(super) fn unit_before_half(src: &str, toks: &[Span], last: usize) -> Option<usize> {
    let gap = |a: usize, b: usize| &src[toks[a].end as usize..toks[b].start as usize];
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(&src[toks[k].range()], f);
    let back = |k: usize, f: fn(&str) -> bool| k.checked_sub(1).filter(|&w| is(w, f) && is_space(gap(w, k)));
    let link = if is(last, |w| matches!(w, "medio" | "media")) {
        back(last, |w| w == "y")?
    } else if is(last, |w| w == "half") {
        let article = back(last, |w| matches!(w, "a" | "een"));
        let link = back(article.unwrap_or(last), |w| matches!(w, "and" | "en"))?;
        let english = is(link, |w| w == "and");
        if article.is_some_and(|a| is(a, |w| w == "a") != english) {
            return None;
        }
        link
    } else {
        return None;
    };
    link.checked_sub(1).filter(|&u| is_space(gap(u, link)))
}

/// Where the amount of a unit with a half after it starts: at its digit
/// or written amount (`1 month and a half`, `a month and a half`, `un mes
/// y medio`), or at the unit when it has none (`month and a half`).
pub(super) fn halved_start(src: &str, toks: &[Span], unit: usize) -> u32 {
    let counted = unit.checked_sub(1).filter(|&p| {
        let gap = &src[toks[p].end as usize..toks[unit].start as usize];
        is_space(gap) && (is_number(&src[toks[p].range()]) || with_lowercase(&src[toks[p].range()], is_number_word))
    });
    toks[counted.unwrap_or(unit)].start
}

/// Drops the quantities whose unit has a half after it with no paragraph
/// break between them (`3 meter en een half`, `2 miles and a half`, `3 km
/// y medio`, `een maand en een half na vandaag`): such a quantity reads only its whole unit, so it
/// is refused and stays free text. The half closes the quantity's unit
/// only when no unit follows it: in `3 meter and a half liter`, `3 km y
/// medio litro` and `3 meter en een half liter` the half is the next
/// unit's, so the quantity before it stays.
pub(super) fn drop_halved_quantities(doc: &Document, quantities: &mut Vec<QueryFilter>) {
    if quantities.is_empty() {
        return;
    }
    let src = doc.source();
    let toks = source_word_spans(doc);
    let halved: Vec<Span> = quantities
        .iter()
        .filter(|q| {
            toks.iter().position(|t| t.end == q.span.end).is_some_and(|u| closing_half(src, &toks, u).is_some())
        })
        .map(|q| q.span)
        .collect();
    quantities.retain(|q| !halved.contains(&q.span));
}

/// The half after byte offset `after_end` starting at token `start_tok`,
/// with no paragraph break between them (`and a half`, `and half`,
/// `y medio`, `y media`, `en een half`, `en half`).
fn half_after_span(src: &str, toks: &[Span], after_end: u32, start_tok: usize) -> Option<usize> {
    let first = toks.get(start_tok)?;
    if !is_space(&src[after_end as usize..first.start as usize]) {
        return None;
    }
    let gap = |a: usize, b: usize| &src[toks[a].end as usize..toks[b].start as usize];
    let is = |k: usize, f: fn(&str) -> bool| toks.get(k).is_some_and(|t| with_lowercase(&src[t.range()], f));
    if is(start_tok, |w| w == "y") {
        let next = start_tok + 1;
        return (is(next, |w| matches!(w, "medio" | "media")) && is_space(gap(start_tok, next))).then_some(next);
    }
    let english = if is(start_tok, |w| w == "and") {
        true
    } else if is(start_tok, |w| w == "en") {
        false
    } else {
        return None;
    };
    let next = start_tok + 1;
    if !toks.get(next).is_some_and(|_| is_space(gap(start_tok, next))) {
        return None;
    }
    if is(next, |w| w == "half") {
        return Some(next);
    }
    let article_ok = if english { is(next, |w| w == "a") } else { is(next, |w| w == "een") };
    let half = next + 1;
    (article_ok && is(half, |w| w == "half") && is_space(gap(next, half))).then_some(half)
}

/// The half after word `unit`, with no paragraph break, that closes it
/// (`and a half`, `y medio`, `en een half`), when no unit follows the
/// half: in `3 meter and a half liter` the half is the liter's.
fn closing_half(src: &str, toks: &[Span], unit: usize) -> Option<usize> {
    closing_half_after(src, toks, toks[unit].end, unit + 1)
}

/// Like [`closing_half`], anchored at byte offset `after_end` (which may
/// follow a trailing currency symbol such as `50€`).
fn closing_half_after(src: &str, toks: &[Span], after_end: u32, start_tok: usize) -> Option<usize> {
    let half = half_after_span(src, toks, after_end, start_tok)?;
    let unit_after = toks.get(half + 1).is_some_and(|next| {
        is_space(&src[toks[half].end as usize..next.start as usize]) && with_lowercase(&src[next.range()], is_unit_word)
    });
    (!unit_after).then_some(half)
}

fn is_currency_symbol(c: char) -> bool {
    general_category(c) == GeneralCategory::Sc
}

/// Last word token inside `span`, plus whether `span` ends with a trailing
/// currency symbol (`50€`, `50 €`, `5$`) after that word.
fn last_token_of(src: &str, toks: &[Span], span: Span) -> Option<(usize, bool)> {
    let last = toks.partition_point(|t| t.end <= span.end).checked_sub(1)?;
    if toks[last].start < span.start {
        return None;
    }
    let trail = &src[toks[last].end as usize..span.end as usize];
    if trail.is_empty() {
        Some((last, false))
    } else if !paragraph_break_in(trail)
        && trail.chars().all(|c| c.is_whitespace() || is_currency_symbol(c))
        && trail.chars().any(is_currency_symbol)
    {
        Some((last, true))
    } else {
        None
    }
}

/// Minor currency unit words and their power-of-ten shift relative to the
/// major currency (`cents` -> 2, `jiao` -> 1, `millibitcoins` -> 3,
/// `satoshis` -> 8).
#[rustfmt::skip]
fn minor_unit_shift(lower: &str) -> Option<i32> {
    match lower {
        "jiao" | "mao" => Some(1),
        "cent" | "cents" | "centen" | "penny" | "pennies" | "pence" | "penique" | "peniques" | "fen"
        | "kopek" | "kopeks" | "kopeck" | "kopecks" | "centavo" | "centavos" | "centimo" | "centimos"
        | "céntimo" | "céntimos" | "centime" | "centimes" | "paisa" | "paise" | "sen" | "penni" => Some(2),
        "millibitcoin" | "millibitcoins" => Some(3),
        "satoshi" | "satoshis" => Some(8),
        _ => None,
    }
}

/// Scale words (`million`, `billion`, `thousand`, ...) and million-unit
/// currency codes (`musd`, `meur`, ...) after which a closing half is
/// ambiguous and must be refused.
#[rustfmt::skip]
fn is_scale_or_mcode(lower: &str) -> bool {
    matches!(
        lower,
        "thousand" | "thousands" | "lakh" | "lakhs" | "million" | "millions" | "mln" | "crore" | "crores"
            | "billion" | "billions" | "bln" | "trillion" | "trillions" | "tln"
            | "mil" | "millon" | "millón" | "millones" | "millardo" | "millardos" | "billon" | "billón"
            | "billones" | "trillon" | "trillón" | "trillones"
            | "duizend" | "duizenden" | "miljoen" | "miljoenen" | "mld" | "mrd" | "miljard" | "miljarden"
            | "biljoen" | "biljoenen" | "biljard" | "triljoen"
    ) || (lower.len() == 4 && lower.is_ascii() && lower.as_bytes()[0] == b'm' && {
        let b = lower.as_bytes();
        let code = [b[1].to_ascii_uppercase(), b[2].to_ascii_uppercase(), b[3].to_ascii_uppercase()];
        Currency::new(code).is_some()
    })
}

/// Adds half of one unit at `10^(-unit_shift)` to `money` (which must have
/// `money.scale <= unit_shift`), keeping `coefficient` canonical (no
/// leading zero on multi-digit values) and rebuilding `decimal_text`.
fn add_half_unit(money: &mut MoneyFilter, unit_shift: i32) {
    if money.coefficient == "0" {
        money.coefficient.clear();
        money.coefficient.push('5');
    } else {
        let pad = usize::try_from(unit_shift - money.scale).unwrap_or(0);
        money.coefficient.extend(std::iter::repeat_n('0', pad));
        money.coefficient.push('5');
    }
    money.scale = unit_shift + 1;
    money.decimal_text =
        DecimalRef { negative: money.negative, digits: &money.coefficient, scale: i64::from(money.scale) }
            .to_plain_string();
}

/// Whether `toks[first..=last]` is a whole count of a single money unit
/// (no scale word, no `M*` currency code, no preceding fraction, and a
/// whole numeral or cardinal word right before the unit or at the end).
fn is_whole_money_count(src: &str, toks: &[Span], first: usize, last: usize, trailing_symbol: bool) -> bool {
    if (first..=last).any(|k| with_lowercase(&src[toks[k].range()], is_scale_or_mcode)) {
        return false;
    }
    let after_slash =
        |k: usize| k.checked_sub(1).is_some_and(|p| &src[toks[p].end as usize..toks[k].start as usize] == "/");
    let last_word = &src[toks[last].range()];
    if trailing_symbol {
        return !after_slash(last) && (is_whole_numeral(last_word) || with_lowercase(last_word, is_number_word));
    }
    if is_whole_numeral(last_word) {
        return !after_slash(last);
    }
    last > first && {
        let prev = last - 1;
        let gap = &src[toks[prev].end as usize..toks[last].start as usize];
        is_space(gap)
            && !amount_before(src, toks, last).is_some_and(|a| a.fraction && a.start < toks[prev].start)
            && (is_whole_numeral(&src[toks[prev].range()]) || with_lowercase(&src[toks[prev].range()], is_number_word))
    }
}

/// Reads a half that closes the unit of a money candidate as half of that
/// unit: `5 dollars and a half` is 5.5 dollars, as `5.5 dollars` is, and
/// `€3 and a half` is 3.5 euros. The candidate takes in the half's words
/// unless a filter in `existing` reads one of them. The half has one
/// reading only after a whole count of the unit right before it, so a
/// candidate with a half after any other amount (`3.5 dollars and a
/// half`, `5 million dollars and a half`, `$5M and a half`) or after a
/// rate (`5 dollars per hour and a half`) is refused with every candidate
/// overlapping it, as is one that ends inside the half (`3 euro en een`).
pub(super) fn read_halved_money(doc: &Document, existing: &[QueryFilter], candidates: &mut Vec<(u8, QueryFilter)>) {
    if candidates.is_empty() {
        return;
    }
    let src = doc.source();
    let toks = source_word_spans(doc);
    let mut refused = Vec::new();
    candidates.retain_mut(|(_, filter)| {
        let Some((last, trailing_symbol)) = last_token_of(src, &toks, filter.span) else { return true };
        let first = toks.partition_point(|t| t.end <= filter.span.start);
        if (first..last).any(|u| half_after_span(src, &toks, toks[u].end, u + 1).is_some_and(|half| half > last)) {
            return false;
        }
        if !trailing_symbol
            && let Some(u) = unit_before_half(src, &toks, last)
            && u >= first
            && !is_whole_money_count(src, &toks, first, u, false)
        {
            refused.push(filter.span);
            return false;
        }
        let Some(half) = closing_half_after(src, &toks, filter.span.end, last + 1) else { return true };
        let tail = Span::new(filter.span.end, toks[half].end);
        if existing.iter().any(|f| f.span.overlaps(tail)) {
            return true;
        }
        let FilterKind::Money(money) = &mut filter.kind else { return true };
        let unit_shift = if trailing_symbol {
            if src[toks[last].end as usize..filter.span.end as usize].contains('¢') { 2 } else { 0 }
        } else {
            with_lowercase(&src[toks[last].range()], minor_unit_shift).unwrap_or(0)
        };
        let counted = is_whole_money_count(src, &toks, first, last, trailing_symbol);
        if !counted || money.scale > unit_shift || money.per.is_some() {
            refused.push(Span::new(filter.span.start, tail.end));
            return false;
        }
        add_half_unit(money, unit_shift);
        filter.span = Span::new(filter.span.start, tail.end);
        filter.surface = src[filter.span.range()].to_owned();
        true
    });
    candidates.retain(|(_, filter)| !refused.iter().any(|r| r.overlaps(filter.span)));
}

/// A word the English, Spanish or Dutch unit grammar reads as a unit, a
/// money word, a percent word or a time word (`liter`, `litro`, `libra`,
/// `euros`, `percent`, `procent`), or a length of time.
fn is_unit_word(lower: &str) -> bool {
    let grammars: [(&dyn Grammar, u16); 3] =
        [(&ENGLISH_UNITS, ENGLISH.dims()), (&SPANISH_UNITS, SPANISH.dims()), (&DUTCH_UNITS, DUTCH.dims())];
    super::refused_shifts::is_unit(lower)
        || matches!(lower, "percent" | "percents" | "percentage" | "percentages" | "procent" | "procenten")
        || grammars.iter().any(|&(units, numbers)| units.lexicon().lookup(lower).iter().any(|e| e.dim.0 >= numbers))
}

/// A word that ends a written amount and starts the length's unit:
/// `days`, `business days`.
fn is_unit_start(lower: &str) -> bool {
    super::refused_shifts::is_unit(lower) || matches!(lower, "business" | "working")
}

/// Whether the filter starts at a word right after a slash or a digit
/// word, so it may start inside an amount.
fn may_start_inside(src: &str, filter: &QueryFilter) -> bool {
    let before = src[..filter.span.start as usize].trim_end_matches([' ', '\t']);
    matches!(filter.kind, FilterKind::Temporal(_)) && before.ends_with(|c: char| c == '/' || c.is_ascii_digit())
}

/// Drops the temporal filters that start inside a written amount and
/// read only its last part as a length.
pub(super) fn drop_cut_amounts(doc: &Document, filters: &mut Vec<QueryFilter>) {
    let src = doc.source();
    if !filters.iter().any(|f| may_start_inside(src, f)) {
        return;
    }
    let toks = source_word_spans(doc);
    filters.retain(|f| {
        if !may_start_inside(src, f) {
            return true;
        }
        let at = toks.partition_point(|t| t.start < f.span.start);
        if toks.get(at).is_none_or(|t| t.start != f.span.start) {
            return true;
        }
        let unit = (at + 1..toks.len().min(at + 3)).find(|&u| with_lowercase(&src[toks[u].range()], is_unit_start));
        !unit.and_then(|u| amount_before(src, &toks, u)).is_some_and(|a| a.start < f.span.start)
    });
}
