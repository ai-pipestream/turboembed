//! The parts of an ISO calendar date at the edges of a time window.

use super::token_at;

/// A four-token window after a cue can take just the second year in
/// `desde YYYY-MM-DD, YYYY-MM-DD`. Stop before the comma so an
/// independent year, date or timestamp keeps its own reading.
pub(crate) fn splits_iso_list(text: &str, starts: &[u32], ends: &[u32], hi: usize) -> bool {
    let gap = |i: usize| &text[ends[i] as usize..starts[i + 1] as usize];
    let digits = |i: usize, n| {
        let s = token_at(text, starts, ends, i);
        s.len() == n && s.bytes().all(|b| b.is_ascii_digit())
    };
    hi >= 4
        && gap(hi - 2).trim() == ","
        && digits(hi - 1, 4)
        && digits(hi - 4, 4)
        && gap(hi - 4) == "-"
        && digits(hi - 3, 2)
        && gap(hi - 3) == "-"
        && digits(hi - 2, 2)
}

/// The year of an ISO calendar date when `start` is its month or day.
/// A window that opens on `05` of `2026-05-15 o más tarde` would otherwise
/// read `05-15` and leave `2026` out of the mention.
pub(crate) fn include_iso_year(text: &str, start: usize) -> usize {
    let bytes = text.as_bytes();
    let mut at = start;
    for _ in 0..2 {
        if at == 0 || bytes.get(at - 1) != Some(&b'-') {
            return start;
        }
        let field_end = at - 1;
        let mut field_start = field_end;
        while field_start > 0 && bytes[field_start - 1].is_ascii_digit() {
            field_start -= 1;
        }
        match field_end - field_start {
            4 => {
                let boundary = field_start == 0
                    || (!bytes[field_start - 1].is_ascii_alphanumeric() && bytes[field_start - 1] != b'_');
                return if boundary { field_start } else { start };
            }
            2 => at = field_start,
            _ => return start,
        }
    }
    start
}
