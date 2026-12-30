//! Test the same price boundaries for the amount and time readers.
use turbo_analysis::{Document, Span};
use turbo_grammar::GRAMMAR_MONEY;

use super::written_amounts;

/// The tokenizer can start a new word here without a space.
pub(crate) fn unspaced_letter(c: char) -> bool {
    use turbo_tokenize_layers::WordType::{Hangul, Hiragana, Ideographic, Katakana, SoutheastAsian};
    turbo_unicode::category::general_category(c).is_letter()
        && matches!(
            turbo_tokenize::uax29::word_type(c.encode_utf8(&mut [0; 4])),
            Some(Ideographic | Hiragana | Katakana | Hangul | SoutheastAsian)
        )
}

/// Footnote numbers can touch a complete word or price. A decimal
/// digit, underscore, letter or combining mark continues an identifier.
pub(crate) fn word_end(src: &str, end: usize) -> bool {
    turbo_numeric::scan::boundary_after(src, end)
        || src[end..]
            .starts_with(|c| turbo_unicode::category::general_category(c) == turbo_unicode::GeneralCategory::No)
}

/// An invalid price must not hide a year before it. Check the source
/// edges here and when choosing between a price and a temporal filter.
/// The grammar can stop at the sign in 7$A40. A numeric window can start
/// at CDN in 型号CDN$40. The numeric reader allows a plain sign after a
/// date (12/25$5), but a regional mark needs a word boundary.
pub(super) fn rejected_price(src: &str, span: Span, grammar: bool) -> bool {
    use turbo_numeric::scan::{boundary_after, boundary_before};
    let raw = &src[span.range()];
    // The cursor may borrow the closing sign from the previous
    // paragraph even when the grammar has kept the prices apart.
    if turbo_grammar::engine::paragraph_break_in(raw) {
        return true;
    }
    // A separate reading of "50 cents" must not survive when the
    // original price was folded and "cents_1" names an identifier.
    if grammar && !word_end(src, span.end as usize) {
        let word = &raw[raw.trim_end_matches(char::is_alphabetic).len()..];
        if word.eq_ignore_ascii_case("cent") || word.eq_ignore_ascii_case("cents") {
            return true;
        }
    }
    let inside_code = raw.split_once('$').is_some_and(|(left, right)| {
        let letter = |c: char| c.is_ascii_alphabetic();
        let (start, end) = (span.start as usize, span.end as usize);
        if left.ends_with(letter) || right.starts_with(letter) || (grammar && right.is_empty()) {
            let before = raw.trim_end_matches(char::is_alphabetic);
            let unit = &raw[before.len()..];
            let complete = grammar
                && !unit.is_empty()
                && (before.ends_with(|c: char| c.is_whitespace() || c == '/')
                    || unit.eq_ignore_ascii_case("cent")
                    || unit.eq_ignore_ascii_case("cents"));
            let ends = if complete {
                word_end(src, end)
            } else {
                boundary_after(src, end) || (right.is_empty() && src[end..].starts_with(unspaced_letter))
            };
            return !boundary_before(src, start) || !ends;
        }
        // A plain sign can touch a date or unspaced text, but the
        // grammar must not restart at the dollar inside a longer mark.
        if left.is_empty() && turbo_numeric::money::letter_before_symbol(src, start) {
            return true;
        }
        // Keep the sign in "minus $40²". Superscripts and vulgar
        // fractions are not decimal digits in the grammar.
        grammar && !word_end(src, end)
    });
    inside_code
        || crate::grammar_step::invalid_price(src, span)
        || (grammar && written_amounts::ends_in_priced_fraction(src, span))
}

/// The numeric reader can restart at the sign in "1 234 € 12/25".
/// Its shorter "€ 12" cannot compete with the date when the grammar
/// has already used that sign to close the preceding price.
pub(super) fn reuses_price_sign(doc: &Document, span: Span, dates: &[super::QueryFilter]) -> bool {
    let src = doc.source();
    let Some(sign) = src[span.range()].chars().next().filter(|&c| super::is_price_sign(c)) else { return false };
    let end = span.start + sign.len_utf8() as u32;
    // Only a numeral closes the price here. In "$5 and a half $ 3"
    // the half belongs to the first price and the sign opens the second.
    if !src[end as usize..].starts_with(char::is_whitespace)
        || !src[..span.start as usize].trim_end().ends_with(crate::grammar_step::digit)
    {
        return false;
    }
    doc.get_key(&GRAMMAR_MONEY).is_some_and(|money| {
        money.spans.iter().any(|(_, raw)| {
            let price = doc.to_source(money.spans.view(), raw);
            price.end == end
                && price.start < span.start
                && !rejected_price(src, price, true)
                && !dates.iter().any(|date| date.span.overlaps(price))
        })
    })
}

/// A duration cannot borrow the last group of a price as its
/// integer part ("$A1'234 1/2 hr"), even if its span is longer.
pub(super) fn borrows_group(src: &str, price: Span, time: Span) -> bool {
    if price.start >= time.start || price.end >= time.end || price.end <= time.start {
        return false;
    }
    let tail = &src[price.end as usize..];
    tail.starts_with(char::is_whitespace)
        && src[price.range()].contains('$')
        && src[time.start as usize..price.end as usize].chars().all(crate::grammar_step::digit)
        && super::follows_priced_amount(src, src.len() - tail.trim_start().len())
}

/// A slash fraction with a physical unit after a whole dollar price
/// stays in free text. A decimal price cannot take a mixed fraction,
/// so "$1,000.50 1/2 kg" keeps the weight. Durations are read separately.
pub(super) fn ambiguous_measure(src: &str, span: Span, prices: &[super::QueryFilter]) -> bool {
    let measure = &src[span.range()];
    if prices.is_empty() || !measure.trim_start_matches(crate::grammar_step::digit).starts_with('/') {
        return false;
    }
    let before = &src[..span.start as usize];
    let end = before.trim_end().len();
    // A trailing sign closes the price: "20$ 1/2 kg" has two amounts.
    end < before.len()
        && !turbo_grammar::engine::paragraph_break_in(&before[end..])
        && prices.iter().any(|p| {
            p.span.end as usize == end
                && p.surface.contains('$')
                && p.surface.ends_with(crate::grammar_step::digit)
                && matches!(&p.kind, super::FilterKind::Money(m) if m.scale <= 0)
        })
        && written_amounts::starts_proper_fraction(measure)
}

/// In "$1 200 dollars" the cursor sees "200 dollars". Attach its
/// currency word to the complete grouped price before ranking spans.
pub(super) fn with_currency_word(
    src: &str,
    span: Span,
    currency: turbo_analysis_layers::Currency,
    candidates: &[(u8, super::QueryFilter)],
) -> Option<Span> {
    let raw = &src[span.range()];
    if !raw.ends_with(crate::grammar_step::digit) || !raw.contains(super::is_price_sign) || !raw.contains(' ') {
        return None;
    }
    candidates.iter().find_map(|(_, f)| {
        let super::FilterKind::Money(other) = &f.kind else { return None };
        if other.currency != currency
            || other.per.is_some()
            || !(span.start < f.span.start && f.span.start < span.end && span.end < f.span.end)
        {
            return None;
        }
        let group = &src[f.span.start as usize..span.end as usize];
        let word = &src[span.end as usize..f.span.end as usize];
        (src[..f.span.start as usize].ends_with(' ')
            && crate::grammar_step::space_group(' ', group)
            && word.trim_start().chars().all(char::is_alphabetic))
        .then(|| Span::new(span.start, f.span.end))
    })
}
