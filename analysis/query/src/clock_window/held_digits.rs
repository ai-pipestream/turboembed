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

/// Whether the digits at `start..end` are the hour or the minutes of a
/// clock that reads on its own: `3pm`, `3 p.m.`, `3:30` and `15:00`.
pub(super) fn clock(text: &str, start: usize, end: usize) -> bool {
    let b = text.as_bytes();
    let digits = b[start..end].iter().take_while(|c| c.is_ascii_digit()).count();
    let minutes = |at: usize| {
        matches!(b.get(at..at + 2), Some([b'0'..=b'5', b'0'..=b'9'])) && !b.get(at + 2).is_some_and(u8::is_ascii_digit)
    };
    let after = start + digits;
    // The token ends with its digits or with the meridiem glued to them.
    let meridiem = turbo_grammar::time::meridiem_suffix_len(&text[after..]) != 0
        && text[after..end].chars().all(|c| matches!(c, 'a' | 'A' | 'p' | 'P' | 'm' | 'M' | '.'));
    let hour = (1..=2).contains(&digits) && (meridiem || after == end && b.get(end) == Some(&b':') && minutes(end + 1));
    let minute_part =
        after == end && minutes(start) && start >= 2 && b[start - 1] == b':' && b[start - 2].is_ascii_digit();
    hour || minute_part
}
