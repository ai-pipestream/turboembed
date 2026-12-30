use turbo_analysis::Span;
use turbo_analysis_layers::Currency;
use turbo_numeric::money::{is_iso_currency, is_test_currency};

use super::is_whole;
use crate::grammar_step::{digit, price_separator, space_group};
use crate::model::QueryFilter;

/// Whether `c` is a sign the query's money reader reads as a price (`$`,
/// `€`, `£`, `¥`, `₹`, ...: [`turbo_numeric::money::DEFAULT_SYMBOLS`]).
/// A currency sign it does not read (`¢`, `₦`) is no price sign: no
/// price would take the number's place.
pub(crate) fn is_price_sign(c: char) -> bool {
    turbo_numeric::money::DEFAULT_SYMBOLS.iter().any(|&(sign, _)| sign == c)
}

/// Whether the token at `start..end` is exactly one amount as the money
/// reader's own scan reads it ([`turbo_numeric::scan::parse`]) in either
/// notation: plain, decimal or grouped digits (`5`, `12.5`, `5,50`,
/// `1,000,000`, `1.000.000,50`), excluding dotted dates (`2.1.2026`, no
/// scan ends there) and suffixed tokens (`3pm`).
fn is_amount(src: &str, start: usize, end: usize) -> bool {
    use turbo_analysis_layers::NumberNotation::{LatinEu, LatinUs};
    let mut coefficient = String::new();
    [LatinUs, LatinEu].iter().any(|&notation| {
        turbo_numeric::scan::parse(src, start, false, notation, &mut coefficient).is_some_and(|r| r.numeral_end == end)
    })
}

/// Return the sign and the start of its number. In `$US5` the tokenizer
/// hands us `US5`, while the fraction reader backs up to just the `5`.
fn price_prefix(src: &str, start: usize) -> Option<(char, usize)> {
    let last = src.get(..start)?.chars().next_back()?;
    if last == '$' && src.as_bytes().get(start).is_some_and(u8::is_ascii_uppercase) {
        let at = start - 1;
        let (len, _) = turbo_numeric::money::dollar_prefix(&src[at..])?;
        return turbo_numeric::scan::boundary_before(src, at).then_some(('$', at + len));
    }
    if is_price_sign(last) {
        return Some((last, start));
    }
    if last.is_ascii_uppercase() {
        for len in [2, 3] {
            let at = start.checked_sub(len)?;
            if src.as_bytes()[at] == b'$'
                && turbo_numeric::scan::boundary_before(src, at)
                && turbo_numeric::money::dollar_prefix(&src[at..]).is_some_and(|(n, _)| n == len)
            {
                return Some(('$', start));
            }
        }
    }
    None
}

/// Whether the token at `start..end` is an amount a sign before it can
/// price: an amount (`5`, `12.5`, `1,000,000`, `2024`) that opens no
/// date or clock (`1/2/2026`, `10:30`). A sign before any other token
/// (`€3pm`, `€10:30`, `€1/2/2026`, `€2.1.2026`) leaves it the reading
/// it has alone.
fn prefix_amount(src: &str, start: usize, end: usize) -> bool {
    let Some((sign, start)) = price_prefix(src, start) else { return false };
    if start >= end || !is_amount(src, start, end) {
        return false;
    }
    let tail = &src[end..];
    let Some(right) = tail.strip_prefix('-') else {
        return !tail.starts_with(['/', ':']);
    };
    // Keep the existing dollar price outside the time window in
    // `$10-12 ½ hour ago`. Other signs keep the full temporal range.
    // Neither case should split a year-month or a three-field date.
    if sign != '$' || is_year(&src[start..end]) {
        return false;
    }
    let rest = right.trim_start_matches(|c: char| c.is_ascii_digit());
    let second = &right[..right.len() - rest.len()];
    !second.is_empty() && !rest.starts_with('-') && !is_year(second)
}

/// Bare year in each date grammar (`b_year_digits` in `turbo-grammar`).
fn is_year(token: &str) -> bool {
    token.len() == 4 && is_whole(token) && token.parse::<u16>().is_ok_and(|n| (1000..3000).contains(&n))
}

/// A second count, date or clock after a trailing sign belongs
/// outside the price. A paragraph break separates the phrases.
fn count_after_sign(src: &str, end: usize) -> bool {
    let Some(after) = src[end..].trim_start().strip_prefix(is_price_sign) else { return false };
    let tail = after.trim_start();
    let at = src.len() - tail.len();
    after.len() != tail.len()
        && !turbo_grammar::engine::paragraph_break_in(&src[end..at])
        && (tail.starts_with(digit) || tail.starts_with(super::is_vulgar) || duration_after_price(src, at))
}

/// Whether the token at `start..end` is an amount a sign after it can
/// price: an amount (`5`, `12.5`, `5,50`) that is no year and continues
/// no date or clock (`1/2`, `10:30`). A sign after any other token
/// (`2024€`, `1492€`, `2024-01-02€`, `3pm€`) leaves it the reading it
/// has alone.
fn plain_amount(src: &str, start: usize, end: usize) -> bool {
    let token = src.get(start..end).unwrap_or_default();
    let before = src.get(..start).unwrap_or_default();
    let hhmm = token.len() == 4
        && token.starts_with('0')
        && token.parse::<u16>().is_ok_and(|n| n / 100 <= 23 && n % 100 <= 59);
    is_amount(src, start, end)
        // "1200$" alone may be a year. Before a separate count,
        // date or clock the money reader takes 1200 as the price.
        && ((!is_year(token) && !hhmm)
            || count_after_sign(src, end))
        && !before.ends_with(['/', ':'])
        // A leading minus can open a price. A date or range dash cannot.
        && (!before.ends_with('-') || turbo_numeric::scan::sign_boundary_before(src, start - 1))
}

/// Find the price just before a slash pair, including the groups
/// and decimal marks that the grammar reads in its ASCII copy.
pub(crate) fn number_start(src: &str, end: usize) -> usize {
    let mut at = end;
    for (i, c) in src[..end].char_indices().rev() {
        if digit(c)
            || matches!(c, '.' | ',')
            || price_separator(c).is_some()
            || (space_group(c, &src[at..end]) && src[..i].ends_with(digit))
        {
            at = i;
        } else {
            break;
        }
    }
    at
}

fn price_before_pair(src: &str, at: usize, end: usize) -> bool {
    if prefix_amount(src, at, end) {
        return true;
    }
    // The grammar also accepts an ordinary space between groups and
    // after a sign. The numeric scanner expects a narrow space.
    let head = src[..at].trim_end();
    // In "20 USD 3 1/2 hours" the code already closes the first
    // amount. Only an opening code can take the integer from the duration.
    let iso = head.len() < at
        && strip_code(head).is_some_and(|(before, capitals)| {
            capitals
                && !before.trim_end().ends_with(digit)
                && turbo_grammar::lang::english_currency_prefix(&head[before.len()..])
        });
    if (!iso && price_prefix(src, head.len()).is_none())
        || turbo_grammar::engine::paragraph_break_in(&src[head.len()..at])
    {
        return false;
    }
    let value = src[at..end].replace(' ', "\u{202f}");
    is_amount(&value, 0, value.len())
}

/// A duration can start with "3", "3.5", "3½", "3 1/2" or a
/// written count. Require the unit so "3/4 at 3pm" stays a date.
fn duration_after_price(src: &str, start: usize) -> bool {
    let rest = &src[start..];
    let mut after = rest.trim_start_matches(digit);
    if let Some(decimal) = after.strip_prefix(['.', ',']).filter(|s| s.starts_with(digit)) {
        after = decimal.trim_start_matches(digit);
    }
    let part = after.trim_start();
    if turbo_grammar::engine::paragraph_break_in(&after[..after.len() - part.len()]) {
        return false;
    }
    let mut unit = if let Some(after_glyph) = part.strip_prefix(super::is_vulgar) {
        after_glyph
    } else if let Some(pair) = proper_fraction(src, src.len() - part.len()) {
        &src[pair.end..]
    } else {
        after
    };
    // Only look through the words of a short count, e.g. "and a quarter".
    for _ in 0..5 {
        let tail = unit.trim_start();
        if turbo_grammar::engine::paragraph_break_in(&unit[..unit.len() - tail.len()]) {
            return false;
        }
        let word =
            tail.split(|c: char| !c.is_alphabetic() || super::super::unspaced_letter(c)).next().unwrap_or_default();
        if word.is_empty() {
            return false;
        }
        if crate::lang_model::with_lowercase(word, super::is_unit_start) {
            return tail.len() < rest.len();
        }
        if !crate::lang_model::with_lowercase(word, |w| {
            matches!(w, "and" | "a" | "an" | "half" | "quarter" | "quarters") || super::is_number_word(w)
        }) {
            return false;
        }
        unit = &tail[word.len()..];
    }
    false
}

/// In "1200$ 3 1/2 hours" the sign closes 1200, while in "$ 3
/// 1/2 hours" it prices 3. Only the first has a mixed duration.
fn prices_mixed_count(src: &str, at: usize, end: usize) -> bool {
    let head = src[..at].trim_end();
    if head.len() < at
        && head.strip_suffix(is_price_sign).is_some_and(|s| {
            let left = s.trim_end();
            let from = number_start(left, left.len());
            left.ends_with(digit)
                && (s.len() == left.len()
                    || left[from..].contains(char::is_whitespace)
                    || turbo_grammar::lang::price_position(&left[..from]))
                && !turbo_grammar::engine::paragraph_break_in(&s[left.len()..])
        })
        && duration_after_price(src, at)
    {
        return false;
    }
    price_before_pair(src, at, end)
}

/// Whether a price sign stands immediately before `start` or
/// immediately after `end` in `src`. Each side prices only a plain
/// amount of its own, and a sign after `end` prices nothing when a
/// digit right behind it opens the next amount (`7/4/2026€20`, `3pm€5`).
pub(crate) fn is_currency_adjacent(src: &str, start: usize, end: usize) -> bool {
    let mut after = src.get(end..).unwrap_or_default().chars();
    prefix_amount(src, start, end)
        || (src[end..].starts_with(char::is_whitespace)
            && (src[end..].trim_start().starts_with(super::is_vulgar)
                || proper_fraction(src, src.len() - src[end..].trim_start().len()).is_some())
            && prices_mixed_count(src, number_start(src, end), end))
        // Keep the last group of "1 234 € 3 hours" outside the
        // time window even though the sign stands on its own.
        || (src[end..].starts_with(char::is_whitespace)
            && count_after_sign(src, end)
            && (src[number_start(src, end)..end].contains(char::is_whitespace)
                || turbo_grammar::lang::price_position(&src[..number_start(src, end)]))
            && plain_amount(src, start, end))
        || (after.next().is_some_and(is_price_sign)
            && !after.next().is_some_and(|c| c.is_ascii_digit())
            && plain_amount(src, start, end))
}

/// Whether the minutes at `span` are the count of a price and the
/// `min` of what follows it: `€ 1200 min 60 m2` and `EUR 1200 MIN 60
/// M2` are a price and a minimum. The sign or the code stands apart
/// from the number it opens. After a count of its own it closes that
/// price instead (`20 € 30 min`, `twintig EUR 30 min`), but a count in
/// the paragraph before it is no amount of its own. Capitals also
/// spell words, so a code needs an amount after the `min`: `ALL 30
/// MIN WORKOUTS` keeps its minutes. A code that is not in capitals
/// opens a price only where the money reader itself reads one
/// (`reads_money` at the code's offset): three small letters that
/// merely fold to some code (`top 10 min`) or that open no price
/// here (`eur 45 min 2 personen`) leave the minutes standing. No
/// list of words could make that call, so none is kept.
pub(crate) fn min_after_price(src: &str, span: Span, reads_money: impl Fn(usize) -> bool) -> bool {
    let (head, count) = (&src[..span.start as usize], &src[span.range()]);
    let mark = head.trim_end();
    if !super::is_space(&head[mark.len()..])
        || !crate::lang_model::with_lowercase(count, |c| ["min", "mín", "mi\u{301}n"].iter().any(|m| c.ends_with(m)))
    {
        return false;
    }
    let before = match mark.strip_suffix(is_price_sign) {
        // The letters of `US$` belong to the sign.
        Some(h) => h.trim_end_matches(|c: char| c.is_ascii_uppercase()),
        None => match strip_code(mark) {
            Some((h, capitals)) if amount_follows(&src[span.end as usize..]) && (capitals || reads_money(h.len())) => h,
            _ => return false,
        },
    };
    let own = before.trim_end();
    !(super::joins_words(&before[own.len()..])
        && own
            .rsplit(char::is_whitespace)
            .next()
            .is_some_and(|w| w.ends_with(|c: char| c.is_ascii_digit()) || counts(w)))
}

/// `text` without the currency code that ends it: three letters in
/// any case that stand as a word and name a currency the money
/// reader reads (`EUR`, `eur` and `Eur` alike, as the unit grammars
/// fold a code to capitals), with whether the three letters are all
/// capitals. Whether a code that is not in capitals really opens a
/// price is the money reader's call, not this fold's.
fn strip_code(text: &str) -> Option<(&str, bool)> {
    let (rest, written) = text.split_at_checked(text.len().checked_sub(3)?)?;
    let b: &[u8; 3] = written.as_bytes().try_into().ok()?;
    let code = Currency::new(b.map(|x| x.to_ascii_uppercase()))?;
    let capitals = b.iter().all(u8::is_ascii_uppercase);
    (!rest.ends_with(char::is_alphanumeric) && is_iso_currency(code) && !is_test_currency(code))
        .then_some((rest, capitals))
}

/// Whether an amount follows a `min`, with the dot of its short form
/// or without: digits, a number word, a price sign or a code.
fn amount_follows(rest: &str) -> bool {
    let rest = rest.strip_prefix('.').unwrap_or(rest);
    let next = rest.trim_start();
    let word = next.split(char::is_whitespace).next().unwrap_or_default();
    super::is_space(&rest[..rest.len() - next.len()])
        && (word.starts_with(|c: char| c.is_ascii_digit() || is_price_sign(c))
            || strip_code(word).is_some_and(|(rest, _)| rest.is_empty())
            || counts(word))
}

/// Whether `word` is a written cardinal and no article.
fn counts(word: &str) -> bool {
    crate::lang_model::with_lowercase(word, |w| {
        !matches!(w, "a" | "an" | "un" | "una" | "een") && super::is_number_word(w)
    })
}

struct PricedFraction {
    start: usize,
    end: usize,
    ambiguous_unit_fraction: bool,
}

impl PricedFraction {
    fn next_word<'a>(&self, src: &'a str) -> &'a str {
        src[self.end..].trim_start().split(|c: char| !c.is_alphabetic()).next().unwrap_or_default()
    }

    // The date check runs before filter selection. It must agree with
    // the later length check on a day qualifier that stands alone.
    fn before_standalone_qualifier(&self, src: &str) -> bool {
        let gap = &src[self.end..];
        let tail = gap.trim_start();
        if !super::is_space(&gap[..gap.len() - tail.len()]) {
            return false;
        }
        let word = self.next_word(src);
        crate::lang_model::with_lowercase(word, |w| {
            super::filters::standalone_qualifier(w, || {
                let rest = &tail[word.len()..];
                let after = rest.trim_start();
                let next = after.split(|c: char| !c.is_alphanumeric()).next().unwrap_or_default();
                super::is_space(&rest[..rest.len() - after.len()])
                    && (next.eq_ignore_ascii_case("day") || next.eq_ignore_ascii_case("days"))
            })
        })
    }

    // In "1/2-3/4 hours" and "1/16 to 3/4 months", the unit
    // after the second slash count belongs to the pair.
    fn shared_unit_range(&self, src: &str) -> Option<Span> {
        let rest = src[self.end..].trim_start();
        let upper = if let Some(tail) = rest.strip_prefix(range_mark) {
            tail
        } else {
            let (link, tail) = rest.split_once(char::is_whitespace)?;
            if !crate::lang_model::with_lowercase(link, |w| {
                matches!(w, "to" | "through" | "thru" | "until" | "till" | "til" | "a" | "al" | "hasta" | "tot")
            }) {
                return None;
            }
            tail
        };
        let start = src.len() - upper.trim_start().len();
        let upper = proper_fraction(src, start)?;
        (!turbo_grammar::engine::paragraph_break_in(&src[self.end..start])
            && !upper.before_standalone_qualifier(src)
            && upper.has_unit(src))
        .then_some(Span::new(self.start as u32, upper.end as u32))
    }

    // A digit fraction has no joining word to select a language. Check
    // the same three unit lexicons as a half after "and", "y" or "en".
    fn has_unit(&self, src: &str) -> bool {
        let rest = &src[self.end..];
        let tail = rest.trim_start();
        if turbo_grammar::engine::paragraph_break_in(&rest[..rest.len() - tail.len()]) {
            return false;
        }
        if super::super::halved_money::sign_after(src, self.end as u32) {
            // A sign that opens the next price belongs to that amount.
            return !tail
                .strip_prefix(is_price_sign)
                .is_some_and(|s| s.trim_start().as_bytes().first().is_some_and(u8::is_ascii_digit));
        }
        let word = self.next_word(src);
        !word.is_empty()
            && (crate::lang_model::with_lowercase(word, |w| {
                super::is_unit_start(w) || super::is_percent_word(w) || matches!(w, "per" | "por")
            }) || ["and", "y", "en"].iter().any(|link| turbo_grammar::lang::half_opens_unit(link, word)))
    }
}

fn range_mark(c: char) -> bool {
    c == '~' || turbo_unicode::props::dash(c)
}

/// A shared unit belongs to the entire range. Keep a complete reading
/// with its unit, but never a calendar range ending before the unit or
/// a filter on just the upper amount (or its denominator).
pub(in crate::extract) fn drop_cut_priced_ranges(src: &str, filters: &mut Vec<QueryFilter>) {
    for (slash, _) in src.match_indices('/') {
        if let Some(pair) = priced_fraction(src, slash + 1).and_then(|f| f.shared_unit_range(src)) {
            filters.retain(|f| !pair.overlaps(f.span) || (f.span.start <= pair.start && f.span.end > pair.end));
        }
    }
}

/// Where a proper fraction after a price ends. The grammar only joins
/// a positive fraction smaller than one to a whole number. Leave a
/// separate date (`$20 12/5` or `$20 1/2/2026`) to the time reader.
fn priced_fraction(src: &str, mut start: usize) -> Option<PricedFraction> {
    // A caller can point to either field. Back up by at most one slash.
    if src.get(..start).is_some_and(|before| before.ends_with('/')) {
        let mut numerator = start - 1;
        while src.as_bytes().get(numerator.wrapping_sub(1)).is_some_and(u8::is_ascii_digit) {
            numerator -= 1;
        }
        if numerator < start - 1 {
            start = numerator;
        }
    }
    let pair = proper_fraction(src, start)?;
    let mut at = start;
    while let Some(c) = src.get(..at).unwrap_or_default().chars().next_back().filter(|c| c.is_whitespace()) {
        at -= c.len_utf8();
    }
    if turbo_grammar::engine::paragraph_break_in(&src[at..start]) {
        return None;
    }
    // In "20 USD 1/2 kg" the code closes a price. Its following
    // fraction has a unit and cannot be a calendar date.
    if let Some((before, true)) = strip_code(&src[..at]) {
        let value = before.trim_end();
        let from = number_start(src, value.len());
        if from < value.len()
            && is_amount(value, from, value.len())
            && !turbo_grammar::engine::paragraph_break_in(&before[value.len()..])
            && pair.has_unit(src)
        {
            return Some(pair);
        }
    }
    let suffix_sign = src.get(..at).and_then(|s| s.chars().next_back()).filter(|&c| is_price_sign(c));
    if let Some(sign) = suffix_sign {
        at -= sign.len_utf8();
    }
    let end = at;
    let at = number_start(src, end);
    if at == end {
        return None;
    }
    let prefix = prices_mixed_count(src, at, end);
    let suffix = suffix_sign.is_some() && plain_amount(src, at, end);
    if !(prefix || suffix) {
        return None;
    }
    Some(pair)
}

/// The unit grammar reads the folded digits, including mixed scripts
/// on opposite sides of the slash. Compare the same two fields here.
pub(in crate::extract) fn starts_proper_fraction(measure: &str) -> bool {
    let folded = crate::grammar_step::ascii_digits(measure);
    proper_fraction(folded.as_ref().map_or(measure, |(s, _)| s.as_str()), 0).is_some()
}

fn proper_fraction(src: &str, start: usize) -> Option<PricedFraction> {
    let bytes = src.as_bytes();
    let mut after = start;
    while bytes.get(after).is_some_and(u8::is_ascii_digit) {
        after += 1;
    }
    if after == start || bytes.get(after) != Some(&b'/') {
        return None;
    }
    let denom = after + 1;
    after = denom;
    while bytes.get(after).is_some_and(u8::is_ascii_digit) {
        after += 1;
    }
    // Compare significant digits without converting either field to a machine integer.
    let first = &src[start..denom - 1];
    let second = &src[denom..after];
    let numerator = first.trim_start_matches('0');
    let denominator = second.trim_start_matches('0');
    // A bare 1/n favors a fraction while both fields could be a month.
    // A day above 12 or written with padding gives evidence for a date.
    let dated = second.len() == 2
        && (first.starts_with('0') || second.starts_with('0') || matches!(second.parse::<u8>(), Ok(13..=31)));
    (!numerator.is_empty()
        && (numerator.len(), numerator) < (denominator.len(), denominator)
        && bytes.get(after) != Some(&b'/'))
    .then_some(PricedFraction { start, end: after, ambiguous_unit_fraction: numerator == "1" && !dated })
}

/// Keep ambiguous unit fractions and fractions followed by a unit out
/// of partial dates. Otherwise let the date grammar decide whether
/// the calendar reading is valid, even when the pair can be a fraction.
pub(crate) fn follows_priced_amount(src: &str, start: usize) -> bool {
    priced_fraction(src, start).is_some_and(|fraction| {
        !fraction.before_standalone_qualifier(src)
            && (fraction.ambiguous_unit_fraction || fraction.has_unit(src) || fraction.shared_unit_range(src).is_some())
    })
}

/// An ambiguous `1/n` favors a fraction, even before a separate clock.
/// Allow the calendar grammar to read a likely date (`1/16`, `01/02`),
/// a pair followed by a year, or a range with two dates.
pub(crate) fn follows_bare_priced_fraction(src: &str, start: usize) -> bool {
    priced_fraction(src, start).is_some_and(|fraction| {
        let rest = src[fraction.end..].trim_start();
        if rest.starts_with(range_mark) {
            return fraction.shared_unit_range(src).is_some();
        }
        if !fraction.ambiguous_unit_fraction {
            return false;
        }
        let year = rest
            .strip_prefix(',')
            .unwrap_or(rest)
            .trim_start()
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .unwrap_or_default();
        if is_year(year) {
            return false;
        }
        let word = fraction.next_word(src);
        word.is_empty() || word.eq_ignore_ascii_case("at")
    })
}

/// Whether `span` ends in a priced `m/n` fraction (`$5 1/2`, `€1,000 1/2`,
/// `$ 1/2` after `5$`), so a grammar money span absorbed a fraction that
/// follows a separate price.
pub(crate) fn ends_in_priced_fraction(src: &str, span: turbo_analysis::Span) -> bool {
    let (start, end) = (span.start as usize, span.end as usize);
    let bytes = src.as_bytes();
    let mut denom = end;
    while denom > start && bytes.get(denom - 1).is_some_and(u8::is_ascii_digit) {
        denom -= 1;
    }
    denom < end
        && denom > start
        && bytes.get(denom - 1) == Some(&b'/')
        && priced_fraction(src, denom).is_some_and(|f| f.end == end)
}

#[cfg(test)]
mod tests {
    use turbo_analysis::Span;

    use super::{ends_in_priced_fraction, follows_bare_priced_fraction, follows_priced_amount};

    #[test]
    fn dollar_ranges_leave_dates_whole() {
        for (src, first) in [("$2024-01", "2024"), ("$12-2024", "12"), ("$01-02-2024", "01")] {
            assert!(!super::is_currency_adjacent(src, 1, 1 + first.len()), "{src}");
        }
        assert!(super::is_currency_adjacent("$8-9 hours ago", 1, 2));
    }

    #[test]
    fn priced_fractions_cover_both_slash_fields() {
        for src in ["€12.5 1/2", "€1,000 1/2"] {
            let numerator = src[..src.find('/').unwrap() - 1].rfind(' ').map_or(0, |at| at + 1);
            assert!(follows_priced_amount(src, numerator), "{src:?}");
            assert!(follows_priced_amount(src, src.find('/').unwrap() + 1), "{src:?}");
            assert!(follows_bare_priced_fraction(src, numerator), "{src:?}");
            assert!(ends_in_priced_fraction(src, Span::new(0, src.len() as u32)), "{src:?}");
        }
        for src in ["5$ 1/2 dag", "€5 1/2 hour ago"] {
            let numerator = src[..src.find('/').unwrap() - 1].rfind(' ').map_or(0, |at| at + 1);
            assert!(follows_priced_amount(src, numerator), "{src:?}");
            assert!(!follows_bare_priced_fraction(src, numerator), "{src:?}");
            assert!(!follows_bare_priced_fraction(src, src.find('/').unwrap() + 1), "{src:?}");
        }
        assert!(ends_in_priced_fraction("5$ 1/2 at 3pm", Span::new(1, 6)));
        for (src, end) in [("$5", 2), ("$5/hour", 7), ("$5 1/2 per hour", 15), ("$1/2", 4), ("€5\n\n1/2", 8)] {
            assert!(!ends_in_priced_fraction(src, Span::new(0, end)), "{src:?}");
        }
        assert!(!ends_in_priced_fraction("€5 1/2/2026", Span::new(0, 8)));
        for src in ["$20 0/2", "$20 1/0", "$20 2/2", "$20 12/05", "$20 1/2/2026"] {
            assert!(!follows_priced_amount(src, 4), "{src}");
            assert!(!follows_priced_amount(src, src.find('/').unwrap() + 1), "{src}");
        }
        assert!(follows_priced_amount("$20 01/2", 4));
    }
}
