//! What the hour after `la` or `las` is: the number one, and an hour
//! that nothing after it makes a written clock.

use crate::engine::{Ctx, Grammar, Kind};

use super::{NUMBER_DIMS, SPANISH_TIMES};

/// Whether the hour at `hour` (after `la` or `las` at `hour - 1`) is the
/// number one.
pub(super) fn is_hour_one(ctx: &Ctx<'_>, hour: usize) -> bool {
    match ctx.lexeme(hour).kind {
        Kind::Numeral => {
            let raw = ctx.raw(hour);
            raw.bytes().all(|b| b.is_ascii_digit()) && raw.parse::<u16>().is_ok_and(|h| h == 1)
        }
        Kind::Word => matches!(ctx.word(hour), "un" | "uno" | "una"),
        _ => false,
    }
}

/// Whether the hour at `hour` is written as `una` or `1` (the singular
/// hour form after `la`).
pub(super) fn is_singular_one(ctx: &Ctx<'_>, hour: usize) -> bool {
    match ctx.lexeme(hour).kind {
        Kind::Numeral => ctx.raw(hour) == "1",
        Kind::Word => ctx.word(hour) == "una",
        _ => false,
    }
}

/// Whether the match ends in a bare hour after its article: `las 2`, `la
/// una`. A written clock (`15:00`, `14.45`, `15h`, `3 pm`, `3 de la
/// tarde`) or a date ends in something else, and a noun after one of
/// those does not take it back.
pub(super) fn ends_in_bare_hour(ctx: &Ctx<'_>) -> bool {
    let Some(i) = ctx.end.checked_sub(1).filter(|&i| i >= 1) else { return false };
    let raw = ctx.raw(i);
    let hour = match ctx.lexeme(i).kind {
        Kind::Numeral => raw.len() <= 2 && raw.bytes().all(|b| b.is_ascii_digit()),
        Kind::Word => SPANISH_TIMES.lexicon().lookup(ctx.word(i)).iter().any(|e| e.dim.0 < NUMBER_DIMS),
        _ => false,
    };
    hour && matches!(ctx.word(i - 1), "la" | "las")
}
