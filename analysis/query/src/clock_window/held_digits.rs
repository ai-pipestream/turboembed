//! Digits beside `ago` that another reading already holds, so they
//! cannot be the day or the year of a Spanish date in August.

/// Whether the digits at `start..end` belong to an amount a price sign
/// stands against: the `5` of `$5` and `5€`, and each group of `€5.50`
/// and `$1,200`.
pub(super) fn priced(text: &str, start: usize, end: usize) -> bool {
    let b = text.as_bytes();
    let digit = |at: usize| b.get(at).is_some_and(u8::is_ascii_digit);
    let (mut lo, mut hi) = (start, end);
    while lo > 0 && (digit(lo - 1) || lo > 1 && matches!(b[lo - 1], b'.' | b',') && digit(lo - 2)) {
        lo -= 1;
    }
    while digit(hi) || matches!(b.get(hi), Some(b'.' | b',')) && digit(hi + 1) {
        hi += 1;
    }
    crate::extract::is_currency_adjacent(text, lo, hi)
}
