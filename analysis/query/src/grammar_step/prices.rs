//! Keep query prices on their source spans when reading a second spelling.
use turbo_analysis::{Error, Span};
use turbo_analysis_layers::Money;
use turbo_grammar::GrammarAnnotator;

use super::{digit, mixed_numeral, price_separator};

/// A content word next to a group can supply its own number, as in
/// "laptop under $900 512 ssd" or "model 3 500$ deposit". A linking
/// word in "between $10 000 and $12 500" leaves both groups intact.
fn count_word(word: &str) -> bool {
    use turbo_stopword::{StopwordLanguage, StopwordList};
    !word.is_empty()
        && !StopwordList::bundled(StopwordLanguage::English).contains(word)
        && !["per", "minus", "negative", "under", "over", "between", "new", "us"]
            .iter()
            .any(|w| word.eq_ignore_ascii_case(w))
}

fn count_before(head: &str) -> bool {
    count_word(head.trim_end().rsplit(|c: char| !c.is_alphabetic()).next().unwrap_or_default())
}

fn measurement_after(tail: &str) -> bool {
    let unit = tail.trim_start();
    let word = unit.split(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
    !turbo_grammar::engine::paragraph_break_in(&tail[..tail.len() - unit.len()])
        && (unit.starts_with(['%', '％', '°']) || count_word(word))
}

/// The numeric cursor treats an ordinary space as a break. Let the
/// grammar read the full price, but keep "500 kg" and "100%" separate.
pub(crate) fn space_grouped_price(text: &str) -> bool {
    use crate::extract::is_price_sign;
    text.match_indices(' ').any(|(at, _)| {
        let left = &text[..at];
        let right = &text[at + 1..];
        if !left.ends_with(digit) || !super::space_group(' ', right) {
            return false;
        }
        let mut after = right.trim_start_matches(digit);
        if let Some(dec) = after.strip_prefix(['.', ',']).filter(|s| s.starts_with(digit)) {
            after = dec.trim_start_matches(digit);
        }
        let tail = after.trim_start_matches(' ');
        let word = tail.split(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
        if tail.starts_with(is_price_sign) || iso_code(word) {
            return !count_before(left.trim_end_matches(digit));
        }
        if measurement_after(after) {
            return false;
        }
        let before = left.trim_end_matches(digit).trim_end_matches(' ');
        if before.ends_with(is_price_sign) {
            return true;
        }
        // A reversed dollar mark can precede a second, independent
        // count ("tickets $US100 200"). A following mixed duration
        // gives that count a separate start after the group.
        if let Some((i, _)) = before.char_indices().rev().take(4).find(|&(_, c)| c == '$')
            && turbo_numeric::money::dollar_prefix(&text[i..]).is_some_and(|(size, _)| i + size == before.len())
        {
            let rest = tail.trim_start_matches(digit);
            return rest.len() < tail.len()
                && (rest.starts_with(char::is_whitespace) || rest.starts_with(crate::extract::is_vulgar));
        }
        false
    })
}

fn iso_code(word: &str) -> bool {
    let Ok(bytes) = <[u8; 3]>::try_from(word.as_bytes()) else { return false };
    bytes.iter().all(u8::is_ascii_uppercase)
        && turbo_analysis_layers::Currency::new(bytes).is_some_and(turbo_numeric::money::is_iso_currency)
}

/// The grammar can join a date to a price as a mixed number, or read
/// the start of an identifier as a rate or cents. Keep the complete
/// price, including a word such as "minus", in both cases.
fn price_prefix(text: &str, span: Span) -> Option<&str> {
    let raw = &text[span.range()];
    if !raw.contains(crate::extract::is_price_sign) {
        return None;
    }
    let tail = &text[span.end as usize..];
    // A price may absorb all of 3/4, or just the first field of
    // 12/5, 3/4/2026 or 3:15 as cents. Never split a grouped numeral.
    if let Some((price, field)) = raw.rsplit_once(char::is_whitespace)
        && price.trim_end().ends_with(digit)
    {
        let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
        let pair = field.split_once('/').is_some_and(|(a, b)| digits(a) && digits(b));
        let first = field.len() <= 2
            && digits(field)
            && tail.strip_prefix(['/', ':']).is_some_and(|rest| rest.starts_with(digit));
        let length = field.strip_prefix(crate::extract::is_vulgar) == Some("")
            && crate::lang_model::with_lowercase(
                tail.trim_start().split(|c: char| !c.is_alphabetic()).next().unwrap_or_default(),
                crate::extract::is_unit,
            );
        let amount = field.split_once(['.', ',']).map_or(field, |(whole, fraction)| {
            if !fraction.is_empty() && fraction.chars().all(digit) { whole } else { field }
        });
        let measure = amount.chars().count() == 3 && amount.chars().all(digit) && measurement_after(tail);
        if pair || first || length || measure {
            return Some(price.trim_end());
        }
    }
    // Cut off only a separate final word. A price inside a code
    // ($A40_1 or $40k_1) must still fail the boundary check.
    if !crate::extract::word_end(text, span.end as usize) {
        let before = raw.trim_end_matches(char::is_alphabetic);
        let unit = &raw[before.len()..];
        if unit.eq_ignore_ascii_case("cents") || unit.eq_ignore_ascii_case("cent") {
            let count = before.trim_end();
            let price = count.trim_end_matches(digit);
            if price.len() < count.len() && price.ends_with(char::is_whitespace) {
                return Some(price.trim_end());
            }
        }
        if before.len() < raw.len() && before.ends_with(|c: char| c.is_whitespace() || c == '/') {
            return Some(before.trim_end_matches(['/', ' ']));
        }
    }
    None
}

/// The numeric cursor still has the price in "gate 4 250€ fee".
/// Discard the competing grammar reading that would also take the gate.
fn borrows_count(text: &str, span: Span) -> bool {
    let raw = &text[span.range()];
    let rest = raw.trim_start_matches(digit);
    rest.len() < raw.len()
        && rest.strip_prefix(' ').is_some_and(|s| super::space_group(' ', s))
        && raw.ends_with(crate::extract::is_price_sign)
        && count_before(&text[..span.start as usize])
}

/// Reparse only disjoint matches, never the whole query per price.
pub(super) fn separate_tails(inner: &GrammarAnnotator, text: &str, money: Money) -> Result<Money, Error> {
    if !text.contains(crate::extract::is_price_sign)
        || !money.spans.iter().any(|(_, span)| borrows_count(text, span) || price_prefix(text, span).is_some())
    {
        return Ok(money);
    }
    let mut out = Money::new(money.spans.view());
    for (ix, span) in money.spans.iter() {
        if borrows_count(text, span) {
            continue;
        }
        if let Some(price) = price_prefix(text, span) {
            let (_, short) = inner.find_quantities_and_money(price, money.spans.view())?;
            if let Some((j, short_span)) = short.spans.iter().find(|(_, s)| s.start == 0) {
                let mut m = short.get(j);
                m.span = Span::new(span.start, span.start + short_span.end);
                out.push_with_per(m, short.per(j).unwrap_or_default());
                continue;
            }
        }
        out.push_with_per(money.get(ix), money.per(ix).unwrap_or_default());
    }
    Ok(out)
}

/// Merge dollar amounts written with non-ASCII digits in source order.
/// Keep the entire price, including a negation, cents or a rate unit.
/// As in the scanner, a single numeral uses one digit block.
pub(super) fn with_folded_dollars(text: &str, original: Money, folded: &Money, origin: &[u32]) -> Money {
    let mut out = Money::new(original.spans.view());
    let mut unchanged = original.spans.iter().peekable();
    let copy = |out: &mut Money, ix| {
        out.push_with_per(original.get(ix), original.per(ix).unwrap_or_default());
    };
    for (ix, sp) in folded.spans.iter() {
        let per = folded.per(ix).unwrap_or_default();
        let span = Span::new(origin[sp.start as usize], origin[sp.end as usize]);
        let raw = &text[span.range()];
        if !raw.contains('$') || !raw.chars().any(|c| (!c.is_ascii() && digit(c)) || price_separator(c).is_some()) {
            continue;
        }
        // Discard partial readings even if the complete numeral is
        // invalid. Otherwise $A1,２00 can leave a price of one dollar.
        while let Some((j, prior)) = unchanged.next_if(|(_, s)| s.start < span.end) {
            if prior.end <= span.start {
                copy(&mut out, j);
            }
        }
        if mixed_numeral(raw) {
            continue;
        }
        let mut m = folded.get(ix);
        m.span = span;
        out.push_with_per(m, per);
    }
    for (ix, _) in unchanged {
        copy(&mut out, ix);
    }
    out
}
