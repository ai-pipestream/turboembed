use super::*;
use crate::lang::nl::DUTCH_TIMES;

/// `jaren negentig`, `jaren nul`: a decade in words. Zero names the ten
/// years from 2000, as the written `00` does.
pub(in crate::lang) fn b_decade_spelled(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let y = en::spelled(&v[0])?;
    (y == 0 || (y % 10 == 0 && (10..100).contains(&y)))
        .then(|| emit_date(c, DateSpec::Decade { year: YearRef::Short(y as u8) }))?
}

/// `jaren 1990`, `de jaren '90`, `de jaren 00`: `en::b_decade` refuses a
/// zero before four digits and reads the written `00` as `the 00s`.
pub(in crate::lang) fn b_decade(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::b_decade(&v[v.len() - 1..], c)
}

/// `het decennium 90`, `decennium van 1990`: the decade those digits
/// name. Two digits other than `00` that a time unit follows count it
/// instead: `een decennium van 10 jaar`.
pub(in crate::lang) fn b_decennium_digits(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let year = v.last()?;
    let counts = dig_len(year) == 2 && term(year).0 != 0 && counts_unit(c);
    (!counts).then(|| en::b_decade(&[*year], c))?
}

/// Whether a time unit (`jaar`, `jaren`, `dagen`) directly follows the span.
fn counts_unit(c: &Ctx<'_>) -> bool {
    c.after()
        .is_some_and(|a| c.joins_previous(a) && DUTCH_TIMES.lexicon().lookup(c.word(a)).iter().any(|e| e.dim == UNIT))
}

/// `het decennium van de jaren 90`: the noun before a decade named
/// another way; any other period after it is refused.
pub(in crate::lang) fn b_decennium_of(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    match date_of(c, v.last()?)? {
        d @ DateSpec::Decade { .. } => emit_date(c, d),
        _ => None,
    }
}

/// `het jaar`: the running period. A decade before a number in the same
/// paragraph reads nothing: the digits name the decade (`het decennium
/// 1990`), or name no decade and the noun does not fall back to the
/// running one (`het decennium 05`, `het decennium 3 keer`).
pub(in crate::lang) fn b_period_the(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let number_follows = |a: usize| c.lexeme(a).kind == Kind::Numeral && c.joins_previous(a);
    if en::unit_grain(&v[0]) == Some(TimeGrain::Decade) && c.after().is_some_and(number_follows) {
        return None;
    }
    en::b_period_the(v, c)
}
