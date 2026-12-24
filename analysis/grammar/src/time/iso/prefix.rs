//! The longest resolvable prefix of a timestamp whose seconds tail or
//! zone is malformed (`:3`, `:300`, `:30:15`, `:30+2`): the valid
//! prefix reads on both paths and the bad tail stays free text, as it
//! stays outside a query window (#4869).

use turbo_analysis_layers::DateTime;

use super::clock_value;

/// Whether the malformed `rest` after a kept clock field is a tail a
/// query window leaves outside, so the prefix still reads: an extra
/// colon field (`:30:15`), a cut-off zone (`:30+2`), or a seconds field
/// that is not two digits (`:3`, `:300`). A complete but invalid zone
/// or fraction (`+14:30`, `.12a`) keeps the whole literal unresolved.
fn malformed_tail(rest: &str, seconds_kept: bool) -> bool {
    if let Some(after) = rest.strip_prefix(':') {
        let digits = after.bytes().take_while(|b| b.is_ascii_digit()).count();
        return if seconds_kept { digits > 0 } else { digits > 0 && digits != 2 };
    }
    seconds_kept
        && rest.strip_prefix(['+', '-']).is_some_and(|zone| {
            !zone.is_empty() && zone.bytes().all(|b| b.is_ascii_digit()) && zone.len() != 2 && zone.len() != 4
        })
}

/// A malformed seconds tail or zone does not sink the whole literal:
/// the field-complete prefix (`...T15:00:30`, else `...T15:00`) still
/// resolves. `local` is the whole written literal through `tail`.
pub(super) fn prefix_clock(local: &str, tail: &str) -> Option<(DateTime, usize)> {
    let b = tail.as_bytes();
    let two = |i: usize| b.len() > i + 1 && b[i..i + 2].iter().all(u8::is_ascii_digit);
    let minutes = (two(0) && b.get(2) == Some(&b':') && two(3)).then_some(5);
    let seconds = minutes.filter(|&m| b.get(m) == Some(&b':') && two(m + 1));
    for (cut, seconds_kept) in [(seconds.map(|m| m + 3), true), (minutes, false)] {
        let Some(at) = cut else { continue };
        if !malformed_tail(&tail[at..], seconds_kept) {
            continue;
        }
        if let Some((value, _)) = clock_value(&local[..local.len() - tail.len() + at], &tail.as_bytes()[..at]) {
            return Some((value, at));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kept(clock: &str) -> Option<usize> {
        prefix_clock(&format!("2026-07-14T{clock}"), clock).map(|(_, cut)| cut)
    }

    #[test]
    fn malformed_tails_keep_the_field_complete_prefix() {
        assert_eq!(kept("15:00:3"), Some(5));
        assert_eq!(kept("15:00:300"), Some(5));
        assert_eq!(kept("15:00:30:15"), Some(8));
        assert_eq!(kept("15:00:30+2"), Some(8));
        // Complete but invalid zones and fractions stay unresolved.
        assert_eq!(kept("15:00:30+14:30"), None);
        assert_eq!(kept("15:00:30.12a"), None);
        assert_eq!(kept("12:99:00"), None);
    }
}
