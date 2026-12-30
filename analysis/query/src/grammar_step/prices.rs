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
                | "xbox"
                | "ps"
                | "tv"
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

/// A measurement can end in a fractional count, including the upper
/// bound of a range. Do not treat a calendar date as a fraction.
fn after_part(tail: &str) -> &str {
    let start = tail.trim_start();
    if let Some(rest) = start.strip_prefix(crate::extract::is_vulgar) {
        return rest.trim_start();
    }
    let num = start.trim_start_matches(digit);
    if num.len() < start.len()
        && let Some(den) = num.strip_prefix('/')
    {
        let rest = den.trim_start_matches(digit);
        if rest.len() < den.len() && !rest.starts_with('/') {
            return rest.trim_start();
        }
    }
    if start.get(..3).is_some_and(|s| s.eq_ignore_ascii_case("and")) && start[3..].starts_with(char::is_whitespace) {
        let mut part = start[3..].trim_start();
        for _ in 0..3 {
            let word = part.split(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
            if crate::lang_model::with_lowercase(word, |w| matches!(w, "half" | "quarter" | "quarters")) {
                return part[word.len()..].trim_start();
            }
            if word.is_empty()
                || !crate::lang_model::with_lowercase(word, |w| w == "a" || crate::extract::is_number_word(w))
            {
                break;
            }
            part = part[word.len()..].trim_start();
        }
    }
    start
}

/// Require a count or a unit. The grammar's broader trigger word list
/// also includes currency names and links such as "and" and "in".
pub(super) fn measurement_group(field: &str) -> bool {
    let Some(tail) = group_tail(field) else { return false };
    // "500.5 kg" is a count. In "€1 234.50 ½ kg" a decimal
    // cannot also take a mixed fraction, so 234.50 belongs to €1.
    let number = &field[..field.len() - tail.len()];
    if number.contains(['.', ',']) && after_part(tail).len() < tail.trim_start().len() {
        return false;
    }
    if measurement_tail(tail, true) {
        return true;
    }
    // Any product descriptor can own the count ("512 nvme", "104 keys").
    // Leave a leading zero, a currency name, a price qualifier or a
    // link to the next clause with the grouped price.
    tail.starts_with(char::is_whitespace)
        && !field.starts_with(|c| turbo_unicode::java::digit(c) == Some(0))
        && counted_by_word(tail)
}

/// A qualifier can end a price ("shipping included") or introduce
/// the thing being counted ("500 shipping boxes"). Follow consecutive
/// modifiers to their noun, stopping at a clause or paragraph boundary.
fn counted_by_word(mut tail: &str) -> bool {
    let mut qualified = false;
    while let Some(after) = same_paragraph(tail) {
        let word =
            after.split(|c: char| !c.is_alphabetic() || crate::extract::unspaced_letter(c)).next().unwrap_or_default();
        if word.is_empty() {
            break;
        }
        let modifier = crate::lang_model::with_lowercase(word, |w| {
            matches!(
                w,
                "shipping"
                    | "delivery"
                    | "available"
                    | "refundable"
                    | "nonrefundable"
                    | "prepaid"
                    | "guaranteed"
                    | "firm"
                    | "reduced"
                    | "discounted"
                    | "dated"
            )
        });
        if !modifier {
            if !qualified {
                return !price_context(word);
            }
            // A compound such as "prepaid SIM cards" can put
            // several words between the modifier and the plural.
            // Stop at the first new clause, e.g. "delivery in 3 days".
            if crate::lang_model::with_lowercase(word, turbo_grammar::lang::english_measure) {
                return true;
            }
            if price_clause(word) {
                return false;
            }
            if crate::lang_model::with_lowercase(word, |w| {
                w.ends_with('s')
                    && !w.ends_with("ss")
                    && !matches!(w, "overseas" | "always")
                    && !super::WORDS[super::ENGLISH].is_unit(w)
            }) {
                return true;
            }
        }
        qualified = true;
        tail = &after[word.len()..];
        if !tail.starts_with(char::is_whitespace) {
            break;
        }
    }
    false
}

/// Right beside a numeral the grammar can read a currency adjective
/// such as "US". Inside "prepaid US SIM cards" it modifies the product.
fn price_context(word: &str) -> bool {
    super::WORDS[super::ENGLISH].is_unit(word) || price_clause(word)
}

#[rustfmt::skip]
fn price_clause(word: &str) -> bool {
    crate::lang_model::is_time_ctx(word, 0, word.len(), crate::lang_model::is_en_time_trigger(word))
        || crate::lang_model::with_lowercase(word, |w| {
            matches!(w,
                    "plus" | "including" | "excluding" | "inclusive" | "exclusive" | "included" | "excluded"
                    | "with" | "without" | "tax" | "taxes" | "vat" | "net" | "gross" | "cash" | "total"
                    | "budget" | "price" | "priced" | "cost" | "costs" | "paid" | "rent" | "just" | "only"
                    | "each" | "per" | "exactly" | "precisely" | "approximately" | "was" | "is" | "now"
                    | "salary" | "fee" | "fees" | "deposit" | "worth" | "value" | "spent" | "spend" | "charge"
                    | "charges" | "amount" | "payment" | "paying" | "sale" | "payable" | "discount" | "offer"
                    | "apiece" | "negotiable" | "upfront"
                    | "precio" | "售价" | "im" | "vor")
        })
}

fn measurement_tail(tail: &str, grouped: bool) -> bool {
    let start = after_part(tail);
    let other = start.strip_prefix(turbo_unicode::props::dash).or_else(|| {
        start
            .get(..2)
            .filter(|s| {
                (s.eq_ignore_ascii_case("to") || s.eq_ignore_ascii_case("or"))
                    && start[2..].starts_with(char::is_whitespace)
            })
            .map(|_| &start[2..])
    });
    let endpoint = other.map(str::trim_start).filter(|s| s.starts_with(digit));
    let unit = endpoint.map_or(start, |s| after_part(after_number(s)));
    let unit = unit.strip_prefix('+').map_or(unit, str::trim_start);
    let word =
        unit.split(|c: char| !c.is_alphabetic() || crate::extract::unspaced_letter(c)).next().unwrap_or_default();
    // A separate fractional duration in "EUR 12 500 1/2 hours"
    // follows the complete grouped price, as in the time reader.
    if grouped
        && start.len() < tail.trim_start().len()
        && crate::lang_model::with_lowercase(word, crate::extract::is_unit)
    {
        return false;
    }
    !turbo_grammar::engine::paragraph_break_in(&tail[..tail.len() - unit.len()])
        && (unit.starts_with(['%', '％', '‰', '°'])
            || (endpoint.is_some() && counted_by_word(unit))
            || !word.is_empty()
                && crate::lang_model::with_lowercase(word, |w| {
                    matches!(w, "off" | "percent") || turbo_grammar::lang::english_measure(w)
                }))
}

/// A separate unit in "hotels 20 € 3 hours" gives the sign a
/// preceding price. A date, clock or identifier can own that number.
pub(crate) fn before_measure(text: &str, end: usize) -> bool {
    let left = &text[..end];
    let from = crate::extract::number_start(left, end);
    let before = &left[..from];
    if turbo_grammar::lang::price_position(before) {
        return true;
    }
    let word = before.trim_end().trim_end_matches(':').split_whitespace().next_back().unwrap_or_default();
    if count_before(before)
        || crate::lang_model::is_en_time_trigger(word)
        || ["on", "in", "at", "from", "to"].iter().any(|w| word.eq_ignore_ascii_case(w))
        || before.ends_with(['/', ':', '-'])
        || left[from..].parse::<u16>().is_ok_and(|n| (1000..3000).contains(&n))
    {
        return false;
    }
    let Some(rest) = text[end..].trim_start().strip_prefix(crate::extract::is_price_sign) else { return false };
    let number = rest.trim_start();
    number.len() < rest.len() && number.starts_with(digit) && measurement_tail(after_number(number), false)
}

fn currency_mark(text: &str) -> bool {
    text.starts_with(crate::extract::is_price_sign)
        || text.split(|c: char| !c.is_alphabetic()).next().is_some_and(iso_code)
}

/// Whitespace connects amounts only within a paragraph.
fn same_paragraph(tail: &str) -> Option<&str> {
    let text = tail.trim_start();
    (!turbo_grammar::engine::paragraph_break_in(&tail[..tail.len() - text.len()])).then_some(text)
}

/// The next price can open with a sign or a code, or close with one
/// after any number of groups. Never borrow a sign from a later paragraph.
fn next_price(tail: &str) -> bool {
    let Some(text) = same_paragraph(tail) else { return false };
    if text.starts_with(digit) {
        let mut rest = after_number(text);
        while let Some(next) = rest.strip_prefix(' ').and_then(group_tail) {
            rest = next;
        }
        return same_paragraph(rest).is_some_and(currency_mark);
    }
    let rest = if let Some((size, _)) = turbo_numeric::money::dollar_prefix(text) {
        &text[size..]
    } else if let Some(rest) = text.strip_prefix(crate::extract::is_price_sign) {
        rest
    } else if text.get(..3).is_some_and(turbo_grammar::lang::english_currency_prefix) {
        &text[3..]
    } else {
        return false;
    };
    same_paragraph(rest).is_some_and(|s| s.starts_with(digit))
}

/// Prevent the lexer from grouping a price with the next measurement
/// or using one trailing sign twice. Keep the byte width of the
/// separating whitespace so spans refer to the original query.
pub(super) fn separate_counts(text: &str) -> Option<String> {
    use crate::extract::is_price_sign;
    let mut separated = None;
    for (at, gap) in text.match_indices(char::is_whitespace) {
        let left = &text[..at];
        let right = &text[at + gap.len()..];
        if !right.starts_with(digit) {
            continue;
        }
        let measure = gap == " " && left.ends_with(digit) && measurement_group(right) && {
            let mark = left[..crate::extract::number_start(left, at)].trim_end();
            mark.ends_with(is_price_sign)
                || reversed_dollar(text, mark)
                || mark.split_whitespace().next_back().is_some_and(turbo_grammar::lang::english_currency_prefix)
        };
        let left = left.trim_end();
        if turbo_grammar::engine::paragraph_break_in(&text[left.len()..at + gap.len()]) {
            continue;
        }
        let closing = left.strip_suffix(is_price_sign).or_else(|| {
            let (before, code) = left.split_at_checked(left.len().checked_sub(3)?)?;
            iso_code(code).then_some(before)
        });
        let prices = closing.is_some_and(|s| {
            let amount = s.trim_end();
            if !amount.ends_with(digit) || turbo_grammar::engine::paragraph_break_in(&s[amount.len()..]) {
                return false;
            }
            next_price(right) || (measurement_tail(after_number(right), false) && before_measure(text, amount.len()))
        });
        if measure || prices {
            let separator = &";   "[..gap.len()];
            separated.get_or_insert_with(|| text.to_owned()).replace_range(at..at + gap.len(), separator);
        }
    }
    separated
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
        if measurement_group(right) {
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
        if reversed_dollar(text, before) {
            if right[..right.len() - after.len()].contains(['.', ',']) {
                return true;
            }
            let rest = tail.trim_start_matches(digit);
            return rest.len() < tail.len()
                && (rest.starts_with(char::is_whitespace) || rest.starts_with(crate::extract::is_vulgar));
        }
        false
    })
}

fn reversed_dollar(text: &str, before: &str) -> bool {
    before.char_indices().rev().take(4).find(|&(_, c)| c == '$').is_some_and(|(i, _)| {
        turbo_numeric::money::dollar_prefix(&text[i..]).is_some_and(|(size, _)| i + size == before.len())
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
        let measure = group_tail(field) == Some("") && measurement_group(&text[span.end as usize - field.len()..]);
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

/// Keep the gap when looking back for a price or a count phrase.
fn previous_word(head: &str) -> Option<(&str, &str)> {
    let trimmed = head.trim_end();
    if turbo_grammar::engine::paragraph_break_in(&head[trimmed.len()..]) {
        return None;
    }
    let word = trimmed.split_whitespace().next_back()?;
    Some((&trimmed[..trimmed.len() - word.len()], word))
}

/// Keep the grammar's grouped amount unless the first number
/// belongs to a model, a rank or a count. "Table for 6" counts
/// guests, while "tickets for 1 200€" names the price of the tickets.
fn separate_count(text: &str, span: Span) -> bool {
    let raw = &text[span.range()];
    let rest = raw.trim_start_matches(digit);
    let head = &text[..span.start as usize];
    if rest.len() == raw.len() || turbo_grammar::lang::price_position(head) {
        return false;
    }
    let Some(mut tail) = rest.strip_prefix(' ').and_then(group_tail) else { return false };
    while let Some(next) = tail.strip_prefix(' ').and_then(group_tail) {
        tail = next;
    }
    if !currency_mark(tail.trim_start()) {
        return false;
    }
    let Some((before_link, link)) = previous_word(head) else { return false };
    if count_before(head) {
        return true;
    }
    let Some((before_owner, owner)) = previous_word(before_link) else { return false };
    crate::lang_model::with_lowercase(owner, |name| {
        let singular = match name {
            "boxes" | "batches" => &name[..name.len() - 2],
            _ => name.strip_suffix('s').unwrap_or(name),
        };
        if link.eq_ignore_ascii_case("for") {
            return singular == "table";
        }
        // A conditional has a complement after the amount ("in
        // cases of 1 200$ loss"). A packaging count can stand alone
        // or precede a new clause ("sold in cases of 12 300$ each").
        if singular == "case"
            && let Some((before_in, prep)) = previous_word(before_owner)
            && prep.eq_ignore_ascii_case("in")
        {
            if name == "cases"
                && link.eq_ignore_ascii_case("of")
                && previous_word(before_in).is_some_and(|(_, verb)| {
                    crate::lang_model::with_lowercase(verb, |w| {
                        matches!(w, "sold" | "shipped" | "packed" | "packaged" | "supplied" | "delivered")
                    })
                })
            {
                return true;
            }
            let after = same_paragraph(&text[span.end as usize..]).unwrap_or_default();
            let complement = after.split(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
            if name == "case" || (!complement.is_empty() && !price_context(complement)) {
                return false;
            }
        }
        link.eq_ignore_ascii_case("of")
            && matches!(singular, "pack" | "set" | "group" | "box" | "case" | "bundle" | "lot" | "batch")
    })
}

/// Reparse only disjoint matches, never the whole query per price.
pub(super) fn separate_tails(inner: &GrammarAnnotator, text: &str, money: Money) -> Result<Money, Error> {
    if !money.spans.iter().any(|(_, span)| separate_count(text, span) || price_prefix(text, span).is_some()) {
        return Ok(money);
    }
    let mut out = Money::new(money.spans.view());
    for (ix, span) in money.spans.iter() {
        let slice = if separate_count(text, span) {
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
