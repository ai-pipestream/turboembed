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
use turbo_grammar::{DUTCH, DUTCH_UNITS, ENGLISH, ENGLISH_UNITS, Grammar, SPANISH, SPANISH_UNITS};

use crate::lang_model::with_lowercase;
use crate::model::{FilterKind, QueryFilter};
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

/// A digit, a decimal mark and a digit: `1.5`, `0,001`.
fn has_decimal(word: &str) -> bool {
    word.as_bytes().windows(3).any(|w| w[0].is_ascii_digit() && matches!(w[1], b'.' | b',') && w[2].is_ascii_digit())
}

/// `¼`, `½`, `¾` and `⅐` to `⅞`.
fn is_vulgar(c: char) -> bool {
    matches!(c, '\u{BC}'..='\u{BE}' | '\u{2150}'..='\u{215E}')
}

fn is_inline_space(c: char) -> bool {
    c.is_whitespace() && !turbo_unicode::whitespace::is_line_break(c as u32)
}

/// Spaces on one line, and at least one.
fn is_space(gap: &str) -> bool {
    !gap.is_empty() && gap.chars().all(is_inline_space)
}

/// The amount that ends just before word `unit`, with only spaces after
/// it.
pub(super) fn amount_before(src: &str, toks: &[Span], unit: usize) -> Option<Amount> {
    let word = |k: usize| &src[toks[k].range()];
    let gap = |a: usize, b: usize| &src[toks[a].end as usize..toks[b].start as usize];
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(word(k), f);
    let prev = unit.checked_sub(1);
    let tail_start = prev.map_or(0, |p| toks[p].end as usize);
    let tail = &src[tail_start..toks[unit].start as usize];
    let lead = tail.len() - tail.trim_start_matches(is_inline_space).len();
    let mark = tail[lead..].trim_end_matches(is_inline_space);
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

/// A written cardinal or article that counts a unit: `one`, `a`, `dos`,
/// `una`, `een`.
#[rustfmt::skip]
fn is_number_word(lower: &str) -> bool {
    crate::lang_model::is_es_number_word(lower)
        || matches!(
            lower,
            "a" | "an" | "one" | "two" | "three" | "four" | "five" | "six" | "seven" | "eight" | "nine" | "ten"
                | "un" | "una" | "een" | "één" | "twee" | "drie" | "vier" | "vijf" | "zes" | "zeven" | "acht"
                | "negen" | "tien"
        )
}

/// The unit a half follows when the words that end at word `last` are
/// `and a half`, `and half`, `y medio`, `y media`, `en een half` or `en
/// half` on one line: the word before them.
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

/// Drops the quantities whose unit has a half after it on one line (`3
/// meter en een half`, `2 miles and a half`, `3 km y medio`, `een maand en
/// een half na vandaag`): such a quantity reads only its whole unit, so it
/// is refused and stays free text. The half closes the quantity's unit
/// only when no unit follows it: in `3 meter and a half liter`, `3 km y
/// medio litro` and `3 meter en een half liter` the half is the next
/// unit's, so the quantity before it stays.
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
    let halved: Vec<Span> = quantities
        .iter()
        .filter(|q| {
            toks.iter().position(|t| t.end == q.span.end).is_some_and(|u| closing_half(src, &toks, u).is_some())
                || half_after_hundred(src, &toks, q.span)
        })
        .map(|q| q.span)
        .collect();
    quantities.retain(|q| !halved.contains(&q.span));
}

/// The half after word `unit` on one line that closes it (`and a half`,
/// `y medio`, `en een half`), when no unit follows the half: in `3 meter
/// and a half liter` the half is the liter's.
fn closing_half(src: &str, toks: &[Span], unit: usize) -> Option<usize> {
    let half = (unit + 1..toks.len().min(unit + 4)).find(|&k| unit_before_half(src, toks, k) == Some(unit))?;
    let unit_after = toks.get(half + 1).is_some_and(|next| {
        is_space(&src[toks[half].end as usize..next.start as usize]) && with_lowercase(&src[next.range()], is_unit_word)
    });
    (!unit_after).then_some(half)
}

/// Reads a half that closes the unit of a money candidate as half of that
/// unit: `5 dollars and a half` is 5.5 dollars, as `5.5 dollars` is, and
/// `€3 and a half` is 3.5 euros. The candidate takes in the half's words
/// unless a filter in `existing` reads one of them. The half has one
/// reading only after a whole count of the unit right before it, in
/// digits (`1,200` when the money reads twelve hundred) or in words with
/// no hundred or scale, so a candidate with a half after any other amount
/// (`3.5 dollars and a half`, `5 million dollars and a half`, `cien euros
/// y medio`) or after a rate (`5 dollars per hour and a half`) is refused
/// with every candidate inside it, as is one that ends inside the half
/// (`3 euro en een`, read as 3.01). A half inside the amount right after
/// a hundred or a thousand (`a hundred and a half dollars`, `honderd en
/// een half euro`) may be half of the hundred, so its candidate is
/// refused the same way.
pub(super) fn read_halved_money(doc: &Document, existing: &[QueryFilter], candidates: &mut Vec<(u8, QueryFilter)>) {
    if candidates.is_empty() {
        return;
    }
    let src = doc.source();
    let toks = source_word_spans(doc);
    let mut refused = Vec::new();
    candidates.retain_mut(|(_, filter)| {
        let Some(last) = toks.iter().position(|t| t.end == filter.span.end) else { return true };
        let first = toks.partition_point(|t| t.end <= filter.span.start);
        if (first..last).any(|u| closing_half(src, &toks, u).is_some_and(|half| half > last)) {
            return false;
        }
        if (first..=last).any(|k| unit_before_half(src, &toks, k).is_some_and(|w| w >= first && hundred(src, &toks, w)))
        {
            refused.push(filter.span);
            return false;
        }
        let Some(half) = closing_half(src, &toks, last) else { return true };
        let tail = Span::new(filter.span.end, toks[half].end);
        if existing.iter().any(|f| f.span.overlaps(tail)) {
            return true;
        }
        let FilterKind::Money(money) = &mut filter.kind else { return true };
        let word = |k: usize| &src[toks[k].range()];
        let counted = is_whole(word(last)) || halved_start(src, &toks, last) < toks[last].start;
        let scaled = (first..last).any(|k| with_lowercase(word(k), scale_power).is_some());
        let grouped = (first..=last).any(|k| is_number(word(k)) && !digits_of(word(k)).eq(money.coefficient.bytes()));
        if !counted || scaled || grouped || money.scale != 0 || money.per.is_some() {
            refused.push(filter.span);
            return false;
        }
        money.decimal_text.push_str(".5");
        money.coefficient.push('5');
        money.scale = 1;
        filter.span = Span::new(filter.span.start, tail.end);
        filter.surface = src[filter.span.range()].to_owned();
        true
    });
    candidates.retain(|(_, filter)| !refused.iter().any(|r| r.contains(filter.span)));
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
/// of the hundred, so the length has no reading. After digits or a count
/// with no hundred it is half of one unit (`100 days and a half`, `three
/// days and a half`). When the reading goes on with a unit of time, the
/// half opens that unit and is its own (`a hundred days and a half hour`).
fn half_after_scaled_unit(src: &str, toks: &[Span], span: Span) -> bool {
    let first = toks.partition_point(|t| t.end <= span.start);
    let end = toks.partition_point(|t| t.start < span.end);
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(&src[toks[k].range()], f);
    (first..end).any(|unit| {
        (first..unit).any(|k| is(k, |w| scale_power(w).is_some()))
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

/// The digits of a numeral without its marks: `1200` for `1,200`.
fn digits_of(word: &str) -> impl Iterator<Item = u8> + '_ {
    word.bytes().filter(u8::is_ascii_digit)
}

/// The power of ten of a hundred or a scale of the English, Spanish or
/// Dutch number grammar: 2 for `hundred`, `cien`, `honderd`, 3 for
/// `thousand`, `mil`, `duizend`. A Dutch compound answers for its last
/// part, 2 for `tweehonderd` and 3 for `tweeduizend` or `honderdduizend`,
/// which is not the power of the whole number (`honderdduizend` is ten
/// to the fifth): the callers only ask whether a word is a scale and
/// whether it is below a million.
fn scale_power(lower: &str) -> Option<i64> {
    [ENGLISH_UNITS.lexicon(), SPANISH_UNITS.lexicon(), DUTCH_UNITS.lexicon()]
        .into_iter()
        .find_map(|units| turbo_grammar::scale_power(units, lower))
        .or_else(|| {
            if lower.ends_with("honderd") {
                Some(2)
            } else if lower.ends_with("duizend") {
                Some(3)
            } else {
                None
            }
        })
}

/// Whether word `w` is a hundred or a thousand, below a million: a half
/// after it may be half of it (`a hundred and a half`, `ciento y medio`),
/// while after a million it is the million's (`one million and a half`).
fn hundred(src: &str, toks: &[Span], w: usize) -> bool {
    with_lowercase(&src[toks[w].range()], scale_power).is_some_and(|p| p < 6)
}

/// A word the English, Spanish or Dutch unit grammar reads as a unit, a
/// money word or a time word (`liter`, `litro`, `libra`, `euros`), or a
/// length of time.
fn is_unit_word(lower: &str) -> bool {
    let grammars: [(&dyn Grammar, u16); 3] =
        [(&ENGLISH_UNITS, ENGLISH.dims()), (&SPANISH_UNITS, SPANISH.dims()), (&DUTCH_UNITS, DUTCH.dims())];
    super::refused_shifts::is_unit(lower)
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
