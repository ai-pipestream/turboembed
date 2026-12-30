//! Keep query prices on their source spans when reading a second spelling.
use turbo_analysis::{Error, Span};
use turbo_analysis_layers::Money;
use turbo_grammar::GrammarAnnotator;

use super::{digit, mixed_numeral, price_separator};

/// The grammar joins a proper fraction to a whole number. In a query,
/// the slash pair after a dollar price can be a date or a separate
/// quantity. Read the price alone so it keeps its sign and grouping.
/// Only reparse disjoint matches, never the whole query per price.
pub(super) fn separate_dates(inner: &GrammarAnnotator, text: &str, money: Money) -> Result<Money, Error> {
    if !text.contains('/') || !text.contains('$') {
        return Ok(money);
    }
    let mut out = Money::new(money.spans.view());
    for (ix, span) in money.spans.iter() {
        let raw = &text[span.range()];
        if let Some((left, denominator)) = raw.rsplit_once('/')
            && !denominator.is_empty()
            && denominator.bytes().all(|b| b.is_ascii_digit())
            && let Some((price, numerator)) = left.rsplit_once(char::is_whitespace)
            && !numerator.is_empty()
            && numerator.bytes().all(|b| b.is_ascii_digit())
            && price.contains('$')
            && price.trim_end().ends_with(digit)
        {
            let price = price.trim_end();
            let (_, short) = inner.find_quantities_and_money(price, money.spans.view())?;
            if let Some((j, _)) = short.spans.iter().find(|(_, s)| s.start == 0 && s.end as usize == price.len()) {
                let mut m = short.get(j);
                m.span = Span::new(span.start, span.start + price.len() as u32);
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
