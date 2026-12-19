//! Amounts in a profile's number notation, with a second notation for a
//! numeral the first does not read. A Spanish or Dutch profile reads
//! `1.200` as twelve hundred and `1,5` as one and a half, as its unit
//! grammar does; `1.5`, whose dot groups nothing, is no numeral there and
//! reads as the decimal the grammar also reads. A mention of the second
//! notation counts only where it overlaps no mention of the first, so a
//! numeral the first notation reads keeps that reading. The one
//! exception is a dot after a head that starts with a zero (`0.683`): the
//! grammar reads a fraction there, so the first notation's 683 is dropped
//! and the second reads it.

use turbo_analysis::{Ix, Span};
use turbo_analysis_layers::{Money, Quantities};
use turbo_numeric::{MoneyExtractor, QuantityExtractor};

fn overlaps(a: Span, b: Span) -> bool {
    a.start < b.end && b.start < a.end
}

/// Whether the numeral that starts the amount at `span` has a dot after
/// a head that starts with a zero: `0.683`, `00.683`, `01.200`. No
/// notation groups thousands after such a head, and the unit grammars
/// read it as a fraction, so the first notation's reading of it (683)
/// does not count and the second takes it.
fn zero_headed(text: &str, span: Span) -> bool {
    let numeral = text[span.start as usize..span.end as usize].trim_start_matches(|c: char| !c.is_ascii_digit());
    numeral.starts_with('0') && numeral.trim_start_matches(|c: char| c.is_ascii_digit()).starts_with('.')
}

/// Money in `text` read by `primary`, and by `secondary` where `primary`
/// reads nothing, in span order.
pub(crate) fn scan_money(primary: &MoneyExtractor, secondary: Option<&MoneyExtractor>, text: &str, out: &mut Money) {
    let Some(secondary) = secondary else {
        primary.scan(text, out);
        return;
    };
    let mut first = Money::new(out.spans.view());
    primary.scan(text, &mut first);
    let mut second = Money::new(out.spans.view());
    secondary.scan(text, &mut second);
    let kept = |s: Span| !zero_headed(text, s);
    let free = |s: Span| !first.spans.iter().any(|(_, f)| kept(f) && overlaps(f, s));
    let mut picked: Vec<(Span, bool, Ix<Money>)> =
        first.spans.iter().filter(|&(_, s)| kept(s)).map(|(ix, s)| (s, true, ix)).collect();
    picked.extend(second.spans.iter().filter(|&(_, s)| free(s)).map(|(ix, s)| (s, false, ix)));
    picked.sort_by_key(|&(s, _, _)| (s.start, s.end));
    for (_, from_first, ix) in picked {
        let layer = if from_first { &first } else { &second };
        out.push_with_per(layer.get(ix), layer.per.get(ix.get()));
    }
}

/// Quantities in `text` read by `primary`, and by `secondary` where
/// `primary` reads nothing, in span order.
pub(crate) fn scan_quantities(
    primary: &QuantityExtractor,
    secondary: Option<&QuantityExtractor>,
    text: &str,
    out: &mut Quantities,
) {
    let Some(secondary) = secondary else {
        primary.scan(text, out);
        return;
    };
    let mut first = Quantities::new(out.spans.view());
    primary.scan(text, &mut first);
    let mut second = Quantities::new(out.spans.view());
    secondary.scan(text, &mut second);
    let kept = |s: Span| !zero_headed(text, s);
    let free = |s: Span| !first.spans.iter().any(|(_, f)| kept(f) && overlaps(f, s));
    let mut picked: Vec<(Span, bool, Ix<Quantities>)> =
        first.spans.iter().filter(|&(_, s)| kept(s)).map(|(ix, s)| (s, true, ix)).collect();
    picked.extend(second.spans.iter().filter(|&(_, s)| free(s)).map(|(ix, s)| (s, false, ix)));
    picked.sort_by_key(|&(s, _, _)| (s.start, s.end));
    for (_, from_first, ix) in picked {
        out.push(if from_first { first.get(ix) } else { second.get(ix) });
    }
}
