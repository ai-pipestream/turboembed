//! The guard that keeps a cue from rescuing a fully invalid ISO date
//! (`desde 2026-13-01`).

use crate::engine::{Ctx, Node};
use crate::lang::en::time::tval;
use crate::time::spec::TimeValue;

/// Spanish words are already lowercased and accent-folded. A cue may
/// start the range itself (`antes de ...`) or precede its first lexeme
/// (`antes` followed by a range starting at `de`, or at the year).
fn cued(ctx: &Ctx<'_>) -> bool {
    if matches!(ctx.word(ctx.start), "desde" | "hasta" | "antes" | "despues")
        || (ctx.word(ctx.start) == "a" && ctx.start + 1 < ctx.end && ctx.word(ctx.start + 1) == "partir")
    {
        return true;
    }
    for i in (0..ctx.start).rev() {
        match ctx.word(i) {
            "de" | "del" | "la" | "las" | "el" | "los" | "lo" | "un" | "una" | "unos" | "unas" => continue,
            "cerca" | "alrededor" | "desde" | "hasta" | "antes" | "despues" => return true,
            word => return word == "partir" && i > 0 && ctx.word(i - 1) == "a",
        }
    }
    false
}

/// A cue cannot turn an invalid ISO day into a range or attach a
/// second year to a full date. A lenient day the calendar rolls
/// (`2026-02-30`, a day-grain point) is not a range.
pub(in crate::lang::es::time) fn cued_invalid_iso(ctx: &Ctx<'_>, node: &Node) -> bool {
    if !matches!(tval(ctx, &node.value), Some(TimeValue::Range { .. })) || !cued(ctx) {
        return false;
    }
    // A full ISO day already names its year. A comma and another year
    // after it cannot complete the day as a range. In a query that year
    // can also be the beginning of the next date or timestamp.
    let comma_year = ctx.end >= ctx.start + 7
        && ctx.is_punct(ctx.end - 2, ',')
        && ctx.word(ctx.end - 1).len() == 4
        && ctx.word(ctx.end - 1).bytes().all(|b| b.is_ascii_digit());
    let end = if comma_year { ctx.end - 2 } else { ctx.end };
    let mut tail = String::new();
    for i in (ctx.start..end).rev() {
        let word = ctx.word(i);
        if word.is_empty() || !word.bytes().all(|b| b.is_ascii_digit() || b == b'-') {
            break;
        }
        tail.insert_str(0, word);
    }
    let mut fields = tail.split('-');
    let full = matches!(
        (fields.next(), fields.next(), fields.next(), fields.next()),
        (Some(y), Some(m), Some(d), None)
            if y.len() == 4 && (!comma_year || (m.len() == 2 && d.len() == 2))
                && y.bytes().chain(m.bytes()).chain(d.bytes()).all(|b| b.is_ascii_digit())
    );
    full && (comma_year || turbo_analysis_layers::Date::parse(&tail).is_none())
}
