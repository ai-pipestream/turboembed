//! When two real readings share `después`, give the clock its whole relation
//! rather than using the standalone "later" as the final endpoint of a range.

use crate::engine::{Chart, Ctx, Rule};
use crate::time::TimeValue;
use crate::time::spec::{DateSpec, TimeOfDay};

use super::super::{LRANGE, MODED, RANGE, TRANGE, keep, rule_name};

/// A complete date range ends in `<duration> después` ("N days later").
/// Follow its final child, so unrelated uses of `después` do not compete.
fn ends_in_later(chart: &Chart, rules: &[Rule], mut id: u32) -> bool {
    let end = chart.nodes[id as usize].end;
    while let Some(&child) = chart.children(id).last() {
        let n = &chart.nodes[child as usize];
        if n.end != end {
            break;
        }
        if rule_name(rules, n) == "dt_later" {
            return true;
        }
        id = child;
    }
    false
}

pub(in crate::lang::es::time) fn takes_clock_cue(ctx: &Ctx<'_>, rules: &[Rule]) -> bool {
    let cue = ctx.end - 1;
    if ctx.word(cue) != "despues" || !ctx.after().is_some_and(|i| matches!(ctx.word(i), "de" | "del")) {
        return false;
    }
    // The finished chart knows whether the object is a clock with a legal
    // after relation. No second clock parser and no second parse of the text.
    let owns_clock = ctx.nodes_at(cue, MODED).any(|n| {
        rule_name(rules, n) == "moded_despues"
            && matches!(ctx.time_of(&n.value), Some(TimeValue::Point {point, ..})
                if point.date == DateSpec::None && matches!(point.time, TimeOfDay::Clock(_)))
            && keep(rules, n, &Ctx { start: cue, end: n.end as usize, ..*ctx })
    });
    if !owns_clock {
        return false;
    }
    // A range can start on the preposition (`de 9 y media a 14`)
    // or on the clock (`del mediodía hasta las 17:30`). Keep the day
    // range in either case. A pair of bare hours can take a time zone.
    if [cue + 1, cue + 2].into_iter().any(|start| {
        ctx.chart.starting_at(start).any(|(_, n)| {
            matches!(n.dim, TRANGE | LRANGE) && keep(rules, n, &Ctx { start, end: n.end as usize, ..*ctx })
        })
    }) {
        return false;
    }
    // Check the final child, independently of how the day range began
    // (`a partir de`, `desde`, `entre`, ...).
    (0..=ctx.start).rev().any(|p| {
        ctx.chart.starting_at(p).any(|(id, n)| {
            if n.dim != RANGE || n.end as usize != ctx.end {
                return false;
            }
            let range = Ctx { start: p, ..*ctx };
            ends_in_later(ctx.chart, rules, id) && !range.has_paragraph_break() && !range.has_skipped_address()
        })
    })
}
