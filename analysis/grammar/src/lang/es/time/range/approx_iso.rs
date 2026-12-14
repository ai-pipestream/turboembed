//! An approximate cue before a fully invalid ISO date: `cerca de la
//! 2026-13-01`.

use crate::engine::{Ctx, Node};
use crate::lang::en::time::tval;
use crate::time::spec::TimeValue;

/// Whether an approximate cue fronts a range whose last operand is a
/// fully invalid ISO date (`cerca de la 2026-13-01`): month 13 or day 0
/// never resolves, and keeping the coarser fallback would match a whole
/// year. The look-back reaches the cue through `de`/`del` and the
/// articles `la`/`las`/`el`/`los`/`lo`, so the article form refuses like
/// the direct one. A valid date, a partial date, and a lenient day the
/// calendar rolls (`2026-02-30`, kept as a day-grain date) are not this
/// shape.
pub(in crate::lang::es::time) fn approx_invalid_iso(ctx: &Ctx<'_>, node: &Node) -> bool {
    let mut at = ctx.start;
    let cue = loop {
        if at == 0 {
            break false;
        }
        let word = ctx.word(at - 1);
        if word.eq_ignore_ascii_case("de")
            || word.eq_ignore_ascii_case("del")
            || word.eq_ignore_ascii_case("la")
            || word.eq_ignore_ascii_case("las")
            || word.eq_ignore_ascii_case("el")
            || word.eq_ignore_ascii_case("los")
            || word.eq_ignore_ascii_case("lo")
        {
            at -= 1;
            continue;
        }
        break word.eq_ignore_ascii_case("cerca") || word.eq_ignore_ascii_case("alrededor");
    };
    if !cue {
        return false;
    }
    if !matches!(tval(ctx, &node.value), Some(TimeValue::Range { .. })) {
        return false;
    }
    let mut tail = String::new();
    for i in (ctx.start..ctx.end).rev() {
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
            if y.len() == 4 && y.bytes().chain(m.bytes()).chain(d.bytes()).all(|b| b.is_ascii_digit())
    );
    full && turbo_analysis_layers::Date::parse(&tail).is_none()
}
