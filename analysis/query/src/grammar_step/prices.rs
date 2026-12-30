//! Keep query prices on their source spans when reading a second spelling.
use turbo_analysis::{Error, Span};
use turbo_analysis_layers::Money;
use turbo_grammar::GrammarAnnotator;

use super::{digit, mixed_numeral, price_separator};

/// An identifier or rank can own a number before a suffix price.
/// A word such as "budget" or "pay" does not establish a separate count.
fn count_before(head: &str) -> bool {
    let word = head.trim_end().rsplit(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
    crate::lang_model::with_lowercase(word, |w| {
        matches!(
            w,
            "model"
                | "version"
                | "series"
                | "generation"
                | "iphone"
                | "windows"
                | "pixel"
                | "galaxy"
                | "top"
                | "size"
                | "gate"
                | "level"
                | "row"
                | "seat"
                | "room"
                | "flight"
                | "route"
                | "section"
                | "item"
                | "number"
                | "page"
                | "chapter"
                | "part"
                | "lot"
                | "rank"
        )
    })
}

/// Return the text after the digits, including an optional decimal
/// part. Both the trigger and the matched price must see the same tail.
fn after_number(text: &str) -> &str {
    let after = text.trim_start_matches(digit);
    if let Some(dec) = after.strip_prefix(['.', ',']).filter(|s| s.starts_with(digit)) {
        return dec.trim_start_matches(digit);
    }
    after
}

fn group_tail(text: &str) -> Option<&str> {
    super::space_group(' ', text).then(|| after_number(text))
}

/// Require a count or a unit. The grammar's broader trigger word list
/// also includes currency names and links such as "and" and "in".
fn measurement_after(tail: &str) -> bool {
    let start = tail.trim_start();
    let other = start.strip_prefix(turbo_unicode::props::dash).or_else(|| {
        start
            .get(..2)
            .filter(|s| s.eq_ignore_ascii_case("to") && start[2..].starts_with(char::is_whitespace))
            .map(|_| &start[2..])
    });
    let unit =
        other.map(str::trim_start).filter(|s| s.starts_with(digit)).map_or(start, |s| after_number(s).trim_start());
    let word =
        unit.split(|c: char| !c.is_alphabetic() || crate::extract::unspaced_letter(c)).next().unwrap_or_default();
    !turbo_grammar::engine::paragraph_break_in(&tail[..tail.len() - unit.len()])
        && (unit.starts_with(['%', '％', '°'])
            || !word.is_empty()
                && crate::lang_model::with_lowercase(word, |w| {
                    matches!(
                        w,
                        "off"
                            | "ssd"
                            | "hdd"
                            | "ram"
                            | "count"
                            | "thread"
                            | "threads"
                            | "level"
                            | "pack"
                            | "packs"
                            | "pieces"
                            | "piece"
                            | "pcs"
                            | "units"
                            | "items"
                            | "pages"
                            | "seats"
                            | "tickets"
                            | "sheets"
                            | "tablets"
                            | "capsules"
                            | "servings"
                            | "bottles"
                            | "pairs"
                            | "percent"
                    ) || turbo_grammar::lang::english_measure(w)
                }))
}

/// Match a spaced sign followed by a slash pair even when the
/// query contains no other grammar cue.
fn slash_after_sign(tail: &str) -> bool {
    let Some(rest) = tail.trim_start().strip_prefix(crate::extract::is_price_sign) else { return false };
    let value = rest.trim_start();
    let after = value.trim_start_matches(digit);
    rest.len() > value.len()
        && after.len() < value.len()
        && after.strip_prefix('/').is_some_and(|s| s.starts_with(digit))
        && !turbo_grammar::engine::paragraph_break_in(&tail[..tail.len() - value.len()])
}

/// The numeric cursor treats an ordinary space as a break. Let the
/// grammar read the full price, but keep "500 kg" and "100%" separate.
pub(crate) fn space_grouped_price(text: &str) -> bool {
    use crate::extract::is_price_sign;
    if text.contains('/')
        && text
            .match_indices(is_price_sign)
            .any(|(i, _)| (i == 0 || text[..i].ends_with(char::is_whitespace)) && slash_after_sign(&text[i..]))
    {
        return true;
    }
    text.match_indices(' ').any(|(at, _)| {
        let left = &text[..at];
        let right = &text[at + 1..];
        if left.ends_with(digit)
            && right
                .trim_start()
                .strip_prefix(is_price_sign)
                .is_some_and(|s| s.starts_with(char::is_whitespace) && s.trim_start().starts_with(digit))
            && turbo_grammar::lang::price_position(&left[..crate::extract::number_start(left, at)])
        {
            return true;
        }
        if !left.ends_with(digit) {
            return false;
        }
        let Some(after) = group_tail(right) else { return false };
        let tail = after.trim_start_matches(' ');
        let word = tail.split(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
        if tail.starts_with(is_price_sign) || iso_code(word) {
            return true;
        }
        if measurement_after(after) {
            return false;
        }
        let before = left.trim_end_matches(digit).trim_end_matches(' ');
        if before.ends_with(is_price_sign)
            || before
                .rsplit(|c: char| !c.is_alphabetic())
                .next()
                .is_some_and(turbo_grammar::lang::english_currency_prefix)
        {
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
    if !raw.contains(crate::extract::is_price_sign)
        && !raw.split_whitespace().next().is_some_and(turbo_grammar::lang::english_currency_prefix)
    {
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
        let measure = group_tail(field) == Some("") && measurement_after(tail);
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

/// In "gate 4 250€ fee" only 250€ is the price. Keep that part
/// even when the price ends the query and the cursor reports nothing.
fn borrows_count(text: &str, span: Span) -> bool {
    let raw = &text[span.range()];
    let rest = raw.trim_start_matches(digit);
    if rest.len() == raw.len() || !count_before(&text[..span.start as usize]) {
        return false;
    }
    let Some(mut tail) = rest.strip_prefix(' ').and_then(group_tail) else { return false };
    while let Some(next) = tail.strip_prefix(' ').and_then(group_tail) {
        tail = next;
    }
    let mark = tail.trim_start();
    mark.starts_with(crate::extract::is_price_sign)
        || mark.split(|c: char| !c.is_alphabetic()).next().is_some_and(iso_code)
}

/// Reparse only disjoint matches, never the whole query per price.
pub(super) fn separate_tails(inner: &GrammarAnnotator, text: &str, money: Money) -> Result<Money, Error> {
    if !money.spans.iter().any(|(_, span)| borrows_count(text, span) || price_prefix(text, span).is_some()) {
        return Ok(money);
    }
    let mut out = Money::new(money.spans.view());
    for (ix, span) in money.spans.iter() {
        let slice = if borrows_count(text, span) {
            let raw = &text[span.range()];
            let price = raw.trim_start_matches(digit).trim_start();
            Some((span.end - price.len() as u32, price))
        } else {
            price_prefix(text, span).map(|price| (span.start, price))
        };
        if let Some((offset, price)) = slice {
            let (_, short) = inner.find_quantities_and_money(price, money.spans.view())?;
            if let Some((j, short_span)) = short.spans.iter().find(|(_, s)| s.start == 0) {
                let mut m = short.get(j);
                m.span = Span::new(offset, offset + short_span.end);
                out.push_with_per(m, short.per(j).unwrap_or_default());
                continue;
            }
            if offset != span.start {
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
