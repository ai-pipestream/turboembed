//! Money with a half after its unit: `5 dollars and a half` is 5.5
//! dollars, as `5.5 dollars` is, and `€3 and a half` is 3.5 euros. The
//! half has one reading only after a whole count of the unit, so any
//! other amount before it is refused.

use turbo_analysis::{Document, Span};
use turbo_analysis_layers::{Currency, DecimalRef};
use turbo_grammar::engine::lexer::{in_address, is_word_char};
use turbo_grammar::engine::paragraph_break_in;
use turbo_grammar::{DUTCH, DUTCH_UNITS, ENGLISH_UNITS, Grammar, SPANISH_UNITS};
use turbo_unicode::category::{GeneralCategory, general_category};

use super::written_amounts::{
    amount_before, half_after_span, half_link, half_starts_count_at, is_number_word, is_space, is_whole, joins_words,
    unit_before_half, unit_follows_half,
};
use crate::lang_model::with_lowercase;
use crate::model::{FilterKind, MoneyFilter, QueryFilter};
use crate::one_pass_filters::source_word_spans;

/// A whole integer written in digits, plain (`5`, `120`), grouped by
/// thousands with one mark (`1,200`, `1.200`, `1\u{202f}200`, `1,000,000`)
/// or grouped the Indian way with commas (`12,34,567`). Rejects decimals
/// (`3.5`, `3.0`), mixed marks and multiplier-suffixed forms (`5M`, `5k`).
fn is_whole_numeral(word: &str) -> bool {
    if is_whole(word) {
        return true;
    }
    // A group counts digits, not bytes. All digits of the numeral
    // must come from one block, as in the numeric scanner.
    let mut zero = None;
    let mut separator = None;
    let mut groups = Vec::new();
    let mut count = 0;
    for c in word.chars() {
        if let Some(digit) = turbo_unicode::java::digit(c) {
            let block = c as u32 - u32::from(digit);
            if *zero.get_or_insert(block) != block {
                return false;
            }
            count += 1;
        } else if matches!(c, ',' | '.' | ' ' | '\u{a0}' | '\u{202f}' | '\u{2009}' | '\'' | '’' | '\u{66c}' | '，')
            && count > 0
            && *separator.get_or_insert(c) == c
        {
            groups.push(count);
            count = 0;
        } else {
            return false;
        }
    }
    let Some((&first, middle)) = groups.split_first() else { return count > 0 };
    if count != 3 {
        return false;
    }
    let threes = first <= 3 && middle.iter().all(|&n| n == 3);
    let indian = separator == Some(',') && first <= 2 && middle.iter().all(|&n| n == 2);
    threes || indian
}

/// The half after byte offset `after_end`, which may follow a trailing
/// currency symbol such as `50€`, that closes the money before it: its
/// joining word is word `link`, the half is no other unit's and no dash
/// follows it. In `5 dollars and a half liter` the half is the liter's,
/// and in `5 dollars and a half-hour` or `a half-price` it joins the word
/// after the dash.
fn closing_half_after(src: &str, toks: &[Span], after_end: u32, link: usize, opens: &[u32]) -> Option<usize> {
    let half = half_after_span(src, toks, after_end, link)?;
    (!half_has_own_unit(src, toks, link, half, opens) && !dash_follows(src, toks[half].end)).then_some(half)
}

/// Whether the half at word `half`, joined by word `link`, has a unit of
/// its own after it: a unit word ([`unit_follows_half`]), a percent of
/// two words ([`percent_words_after`]), or a currency or percent sign,
/// spaced or glued (`a half €`, `a half€`, `a half %`). A sign or a unit
/// word that opens the next money amount (`opens` holds where each one
/// starts) is that amount's: `and a half $3`, `and a half $ 3`, `en een
/// half EUR 3`. A sign that opens none stays the half's: `and a half
/// %50`.
fn half_has_own_unit(src: &str, toks: &[Span], link: usize, half: usize, opens: &[u32]) -> bool {
    let rest = &src[toks[half].end as usize..];
    let gap = rest.len() - rest.trim_start().len();
    let next = toks[half].end + gap as u32;
    if (gap == 0 || is_space(&rest[..gap])) && opens.contains(&next) {
        return false;
    }
    unit_follows_half(src, toks, link, half) || percent_words_after(src, toks, half) || sign_after(src, toks[half].end)
}

/// Whether a currency, percent or per mille sign comes after byte offset
/// `end`, glued or after spaces with no paragraph break: ` €`, `%`, ` ‰`.
pub(super) fn sign_after(src: &str, end: u32) -> bool {
    let rest = &src[end as usize..];
    let gap = rest.len() - rest.trim_start().len();
    (gap == 0 || is_space(&rest[..gap]))
        && rest[gap..].starts_with(|c: char| is_currency_symbol(c) || matches!(c, '%' | '\u{2030}'))
}

/// Whether a percent written in two words follows the half at word
/// `half`: `per cent`, `por ciento`, and `por cien` at the end of the
/// text. `por cien` before more words, or a sign in its paragraph, is for
/// a hundred of them: the half of `5 euros y medio por cien euros` and of
/// `5 euros y medio por cien €` is the money's.
fn percent_words_after(src: &str, toks: &[Span], half: usize) -> bool {
    let word = |k: usize| {
        let (prev, tok) = (toks.get(k - 1)?, toks.get(k)?);
        is_space(&src[prev.end as usize..tok.start as usize]).then(|| src[tok.range()].to_lowercase())
    };
    let (Some(first), Some(second)) = (word(half + 1), word(half + 2)) else { return false };
    match (first.as_str(), second.as_str()) {
        ("per", "cent" | "cents") | ("por", "ciento") => true,
        ("por", "cien") => toks.get(half + 3).is_none() && !sign_after(src, toks[half + 2].end),
        _ => false,
    }
}

/// Whether a dash comes after byte offset `end`, glued or with spaces
/// but no paragraph break around it, and a word or number after it:
/// `-hour`, ` - hour`, `\u{2014}hour`. The word or number starts as the
/// grammar's do, with a letter or an ASCII digit, so a dash before `½`
/// or `²` leaves the half to the money in every profile.
fn dash_follows(src: &str, end: u32) -> bool {
    let gap = |s: &str| s.find(|c: char| !c.is_whitespace()).unwrap_or(s.len());
    let rest = &src[end as usize..];
    let at = gap(rest);
    let mut chars = rest[at..].chars();
    let dash = chars.next().is_some_and(|c| general_category(c) == GeneralCategory::Pd);
    let after = chars.as_str();
    let next = gap(after);
    dash && (at == 0 || is_space(&rest[..at]))
        && (next == 0 || is_space(&after[..next]))
        && after[next..].starts_with(|c: char| c.is_ascii_digit() || is_word_char(c))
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

/// The power of ten of a hundred or a scale of the English, Spanish or
/// Dutch number grammar: 2 for `hundred`, `cien`, `honderd`, 3 for
/// `thousand`, `mil`, `duizend`. A Dutch number written as one word has
/// the power of its last part: 2 for `tweehonderd`, 3 for
/// `honderdduizend`, none for `tweehonderdvijftig`.
pub(super) fn scale_power(lower: &str) -> Option<i64> {
    let power = |word: &str| {
        [ENGLISH_UNITS.lexicon(), SPANISH_UNITS.lexicon(), DUTCH_UNITS.lexicon()]
            .into_iter()
            .find_map(|units| turbo_grammar::scale_power(units, word))
    };
    power(lower).or_else(|| {
        let mut cuts = Vec::new();
        DUTCH.words().split(lower, &mut cuts);
        power(lower.get(*cuts.last()? as usize..)?)
    })
}

/// Whether word `w` is a hundred or a thousand, below a million: a half
/// after it may be half of it (`a hundred and a half`, `ciento y medio`),
/// while after a million it is the million's (`one million and a half`).
pub(super) fn hundred(src: &str, toks: &[Span], w: usize) -> bool {
    with_lowercase(&src[toks[w].range()], scale_power).is_some_and(|p| p < 6)
}

/// Whether the amount that starts at word `first` goes on before it, so
/// a candidate from `first` holds only its last part: a numeral or number
/// word right before it (`1 200 euros`, read from `200`), or a hundred or
/// a scale that goes on into it ([`scale_goes_on`]). A negation word right
/// before `first` opens the amount, which goes on where a signed one does
/// (`hundred minus 5 dollars`, `hundred and minus 5 dollars`). A count of
/// its own before a joining word does not go on: `5 and 3 dollars`.
fn goes_on_before(src: &str, toks: &[Span], first: usize) -> bool {
    amount_goes_on(src, toks, first, false)
}

/// [`goes_on_before`] for the amount at word `first`, which a negation
/// word opens when `signed` is set or `first` is one: then a hundred, a
/// scale or a number word before it goes on into the count, so the money
/// from the count after it would drop the sign (`hundred minus 5
/// dollars`), and a numeral before it is an amount of its own (`5 minus 3
/// dollars`). Where the grammar reads signed money with its half (`twenty
/// minus 5 dollars and a half`), its reading holds the sign and stays.
fn amount_goes_on(src: &str, toks: &[Span], first: usize, signed: bool) -> bool {
    let word = |k: usize| &src[toks[k].range()];
    let signed = signed || with_lowercase(word(first), negation);
    // A regional mark opens a new price even after a count or scale
    // ("tickets 2 CDN$40 and a half"). Keep a negation with its amount.
    if !signed && turbo_numeric::money::dollar_prefix(&src[toks[first].start as usize..]).is_some() {
        return first.checked_sub(1).is_some_and(|prev| {
            with_lowercase(word(prev), negation)
                && is_space(&src[toks[prev].end as usize..toks[first].start as usize])
                && amount_goes_on(src, toks, prev, true)
        });
    }
    if let Some(on) = scale_goes_on(src, toks, first) {
        return on;
    }
    let Some(prev) = first.checked_sub(1) else { return false };
    if !is_space(&src[toks[prev].end as usize..toks[first].start as usize]) {
        return false;
    }
    let number =
        |k: usize| with_lowercase(word(k), |w| !matches!(w, "a" | "an" | "een" | "un" | "una") && is_number_word(w));
    if signed {
        return with_lowercase(word(prev), scale_power).is_some() || number(prev);
    }
    if with_lowercase(word(prev), negation) {
        return amount_goes_on(src, toks, prev, true);
    }
    is_whole_numeral(word(prev)) || number(prev)
}

/// Whether a hundred or a scale goes on into the amount that starts at
/// word `first`, before a joining word (`three hundred and 5 dollars`,
/// read from `5`), a dash gap (`three hundred - 5 dollars`, `hundred-5
/// dollars`, `hundred--5 dollars`, `hundred - - 5 dollars`) or both
/// (`hundred and - 5 dollars`), in one paragraph. `None` when none of
/// them stands right before `first`.
pub(super) fn scale_goes_on(src: &str, toks: &[Span], first: usize) -> Option<bool> {
    let word = |k: usize| &src[toks[k].range()];
    let gap = |a: usize, b: usize| &src[toks[a].end as usize..toks[b].start as usize];
    let scaled = |k: usize| with_lowercase(word(k), scale_power).is_some();
    let link = |k: usize| with_lowercase(word(k), |w| matches!(w, "and" | "y" | "en"));
    let prev = first.checked_sub(1)?;
    // A dash gap after a hundred or a scale refuses like a link word:
    // `three hundred - 5 dollars and a half`, `hundred-5 dollars and a
    // half`, `hundred \u{2013} 5`, `hundred--5` and `hundred - - 5` stay
    // free text, as `three hundred and 5 dollars and a half` does, and so
    // does a link word and a dash gap (`hundred and - 5`). The gap holds
    // dashes of any kind, a minus sign among them, glued or spaced, with
    // no paragraph break, as the grammar walks a run of them.
    let is_dash = |c: char| general_category(c) == GeneralCategory::Pd || c == '\u{2212}';
    let g = gap(prev, first);
    if g.contains(is_dash) {
        let w = if link(prev) { prev.checked_sub(1).filter(|&p| is_space(gap(p, prev))) } else { Some(prev) };
        return Some(g.split(is_dash).all(joins_words) && w.is_some_and(scaled));
    }
    if !is_space(g) || !link(prev) {
        return None;
    }
    Some(prev.checked_sub(1).is_some_and(|p| is_space(gap(p, prev)) && scaled(p)))
}

/// Whether `lower` is a negation word of the English, Spanish or Dutch
/// number grammar: `minus`, `negative`, `menos`, `min`.
fn negation(lower: &str) -> bool {
    [ENGLISH_UNITS.lexicon(), SPANISH_UNITS.lexicon(), DUTCH_UNITS.lexicon()]
        .into_iter()
        .any(|units| turbo_grammar::negation_word(units, lower))
}

/// Whether `held`, a reading that took in the half after `money`, is that
/// count and the half, half of one unit at `10^(-unit_shift)` on: it
/// read the numeral as `money` does (`$1.000 and a half` as 1.5 beside
/// `$1.000` as 1.000), not as a count of its own (`1.200 euros y medio`
/// as 1200.5 beside `1.200 euros` as 1.2 with LatinUs set). Sizes past
/// `u128` are no such reading.
fn is_count_and_half(money: &MoneyFilter, held: &MoneyFilter, unit_shift: i32) -> bool {
    let to = money.scale.max(held.scale).max(unit_shift + 1);
    let at = |coefficient: &str, scale: i32| {
        let power = 10u128.checked_pow(u32::try_from(to - scale).ok()?)?;
        coefficient.parse::<u128>().ok()?.checked_mul(power)
    };
    let (count, half, held) =
        (at(&money.coefficient, money.scale), at("5", unit_shift + 1), at(&held.coefficient, held.scale));
    count.zip(half).and_then(|(count, half)| count.checked_add(half)).is_some_and(|sum| Some(sum) == held)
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
/// A hundred is a scale here: the half after `cien euros` may be half of
/// the hundred, so that count is no whole count either.
fn is_whole_money_count(src: &str, toks: &[Span], first: usize, last: usize, trailing_symbol: bool) -> bool {
    let scaled = |w: &str| is_scale_or_mcode(w) || scale_power(w).is_some();
    if (first..=last).any(|k| with_lowercase(&src[toks[k].range()], scaled)) {
        return false;
    }
    let after_slash =
        |k: usize| k.checked_sub(1).is_some_and(|p| &src[toks[p].end as usize..toks[k].start as usize] == "/");
    let last_word = &src[toks[last].range()];
    if trailing_symbol {
        return !after_slash(last) && (is_whole_numeral(last_word) || with_lowercase(last_word, is_number_word));
    }
    // The tokenizer leaves the regional letters attached to the
    // numeral in "$A40". Only inspect a recognized money candidate.
    let start = toks[last].start as usize;
    if let Some(before) = src[..start].strip_suffix('$')
        && (first == last
            || first + 1 == last
                && with_lowercase(&src[toks[first].range()], negation)
                && is_space(&before[toks[first].end as usize..]))
        && let Some((len, _)) = turbo_numeric::money::dollar_prefix(&src[before.len()..])
    {
        return last_word.get(len - 1..).is_some_and(is_whole_numeral);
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
/// reading only after a whole count of the unit right before it, in
/// digits (`1,200` when the money reads twelve hundred) or in words with
/// no hundred or scale, so a candidate with a half after any other amount
/// (`3.5 dollars and a half`, `5 million dollars and a half`, `$5M and a
/// half`, `cien euros y medio`) or after a rate (`5 dollars per hour and
/// a half`) is refused with every candidate overlapping it, as is one
/// that ends inside the half (`3 euro en een`) or holds only the end of
/// its count (`1 200 euros y medio` read from `200`). A half inside the
/// amount right after a hundred or a thousand (`a hundred and a half
/// dollars`, `honderd en een half euro`) may be half of the hundred, so
/// its candidate is refused the same way. A zero with a mark (`0,000`)
/// takes the half only in a grammar reading, which knows the profile's
/// marks.
pub(super) fn read_halved_money(doc: &Document, existing: &[QueryFilter], candidates: &mut Vec<(u8, QueryFilter)>) {
    if candidates.is_empty() {
        return;
    }
    // One reading per original span: the grammar can yield two readings
    // of one span (nl `1,200` as grouping and decimal), and the refused
    // one would otherwise kill the kept one below. Candidates arrive
    // priority-ordered, so the first is the one to keep.
    let mut seen = Vec::new();
    candidates.retain(|(_, filter)| {
        if seen.contains(&filter.span) {
            return false;
        }
        seen.push(filter.span);
        true
    });
    let src = doc.source();
    let toks = source_word_spans(doc);
    // Where each money amount starts: a sign or a code there opens that
    // amount, and is no half's unit. Starts only move left below.
    let opens: Vec<u32> =
        candidates.iter().filter(|(_, f)| matches!(f.kind, FilterKind::Money(_))).map(|(_, f)| f.span.start).collect();
    let mut refused = Vec::new();
    // A candidate that already holds a half read it by a rule of its own,
    // with its own reading of the count, unless it read the count as the
    // refused candidate does ([`is_count_and_half`]).
    let read: Vec<(Span, Option<MoneyFilter>)> = candidates
        .iter()
        .map(|(_, filter)| {
            let money = match &filter.kind {
                FilterKind::Money(m) => Some(m.clone()),
                _ => None,
            };
            (filter.span, money)
        })
        .collect();
    // A zero keeps no decimals in its value, so a candidate read from a
    // zero can say scale 0 where another reading of the same numeral
    // keeps them: `-0.000 dollars` beside `0.000 dollars` at scale 3.
    let zero_fractions: Vec<(Span, i32)> = candidates
        .iter()
        .filter_map(|(_, filter)| match &filter.kind {
            FilterKind::Money(m) if m.coefficient == "0" && m.scale > 0 => Some((filter.span, m.scale)),
            _ => None,
        })
        .collect();
    candidates.retain_mut(|(_, filter)| {
        let Some((last, trailing_symbol)) = last_token_of(src, &toks, filter.span) else { return true };
        let first = toks.partition_point(|t| t.end <= filter.span.start);
        // A reading that runs through a web address joins words the
        // address keeps apart (`$5 https://example.com and a half`): it
        // goes alone, and the amount before the address keeps its own.
        if (first..=last).any(|k| in_address(src, toks[k].start as usize, toks[k].end as usize)) {
            return false;
        }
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
        // A half inside the amount right after a hundred or a thousand
        // may be half of it: `a hundred and a half dollars`.
        if (first..=last).any(|k| unit_before_half(src, &toks, k).is_some_and(|w| w >= first && hundred(src, &toks, w)))
        {
            refused.push(filter.span);
            return false;
        }
        // A half the amount took in (`$5 and a half` or `50€ and a half`
        // read as one amount) is the next unit's when one follows it
        // (`$5 and a half percent`), and starts a count of its own before
        // a dozen, a scale or `a` (`$5 and a half dozen eggs`, `$5 and
        // half a liter`), as after `5 dollars`: this reading goes.
        if let Some(link) = half_link(src, &toks, last)
            && link > first
            && (half_starts_count_at(src, &toks, last) || half_has_own_unit(src, &toks, link, last, &opens))
        {
            return false;
        }
        let Some(half) = closing_half_after(src, &toks, filter.span.end, last + 1, &opens) else { return true };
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
        let counted =
            is_whole_money_count(src, &toks, first, last, trailing_symbol) && !goes_on_before(src, &toks, first);
        let zero_fraction = money.coefficient == "0"
            && zero_fractions.iter().any(|&(span, scale)| span.overlaps(filter.span) && scale > unit_shift);
        // A zero with a mark (`0,000`) is a decimal zero or a grouped one
        // as the profile reads it, which only the grammar knows: unless a
        // reading that keeps its decimals says so, the half joins it in a
        // grammar reading only.
        let zero_mark = money.coefficient == "0"
            && (first..=last).any(|k| !is_whole(&src[toks[k].range()]) && is_whole_numeral(&src[toks[k].range()]));
        if !counted || zero_fraction || zero_mark || money.scale > unit_shift || money.per.is_some() {
            // Where another candidate reads these words with the half and
            // its own count, this one only gives way: in `1 200 euros y
            // medio por hora` the candidate from `200` does, and the rate
            // stays. One that read this count and the half goes with it:
            // `$1.000 and a half` read as 1.5 beside `$1.000` as 1.000.
            let whole = Span::new(filter.span.start, tail.end);
            let own_count = |held: &Option<MoneyFilter>| {
                zero_mark && !zero_fraction
                    || !held.as_ref().is_some_and(|held| is_count_and_half(money, held, unit_shift))
            };
            if !read.iter().any(|(r, held)| r.contains(whole) && own_count(held)) {
                refused.push(whole);
            }
            return false;
        }
        // A zero coefficient loses its sign before we add the half.
        // Some language packs start the candidate at the numeral.
        if money.coefficient == "0" {
            let start = filter.span.start as usize;
            if let Some(prefix) = src[..start].strip_suffix(['-', '−'])
                && (prefix.is_empty() || prefix.ends_with(char::is_whitespace))
                && src[start..].starts_with('0')
            {
                filter.span.start = prefix.len() as u32;
            }
            let amount = src[filter.span.range()].trim_start();
            money.negative |= amount.starts_with(['-', '−'])
                || amount.split_whitespace().next().is_some_and(|w| w.eq_ignore_ascii_case("minus"));
        }
        add_half_unit(money, unit_shift);
        filter.span = Span::new(filter.span.start, tail.end);
        filter.surface = src[filter.span.range()].to_owned();
        true
    });
    // A candidate that holds a refused span and starts before it counted
    // the unit with a longer count of its own: `1 200 euros y medio` stays
    // when `200 euros y medio` is refused. One from the same start read
    // that count, so `$1.000 and a half per hour` goes with `$1.000 and a
    // half`.
    let holds = |span: Span, r: Span| span.start < r.start && span.contains(r);
    // A refused reading across a paragraph break (nl `honderd` and `en 5
    // euro` joined over one) goes alone: the words after the break keep
    // their own readings.
    refused.retain(|r: &Span| !paragraph_break_in(&src[r.range()]));
    candidates.retain(|(_, filter)| !refused.iter().any(|&r| r.overlaps(filter.span) && !holds(filter.span, r)));
}
