//! The bounds and ranges that a negation before their relation word bars:
//! `nunca antes de las 9`, `nunca desde el lunes hasta el viernes a las 11`.

use super::*;

/// Whether the mention is a bound, or a time inside one, whose negation no
/// rule took in, so that reading it states the opposite: `nunca antes de
/// 9:30`, `tampoco después de las 15:30`, `nunca desde el lunes`. A range
/// from one time to another is no such bound (`nunca desde el lunes hasta
/// el viernes`). A `no` before a sign bars the bound alone (`no > 9:30`).
pub(super) fn drops_a_negation(node: &Node, c: &Ctx<'_>) -> bool {
    if sign(c, c.start) && (no_before(c, c.start) || denied(c, c.start)) {
        return true;
    }
    let start = cue_start(c);
    // `a partir de` and `más tarde de` open two words before the time.
    let opens = (start..c.end.min(c.start + 2)).take_while(|&k| cue_word(c, k)).any(|k| relation_word(c, k));
    opens && denied(c, start)
        || rests_in_a_barred_bound(node, c)
        || rests_in_a_barred_range(node, c)
        || ends_a_barred_bound(node, c, start)
        || part_of_a_barred_end(node, c)
}

/// The dimensions of a range from one time to another.
const SPANS: [Dim; 3] = [RANGE, TRANGE, LRANGE];

/// Whether the mention opens inside a range that a negation bars (`el
/// viernes` in `nunca desde el lunes hasta el viernes`). A day after a
/// clock stands on its own, as after a barred bound (`nunca desde las 9
/// del 15 hasta las 11`), but the end of the range does not.
fn rests_in_a_barred_range(node: &Node, c: &Ctx<'_>) -> bool {
    let day = matches!(node.dim, DATE | HOL | WD | DOM);
    let after_clock = |from: usize| {
        let end = (from + 1..c.start).rev().find(|&i| c.word(i) == "hasta");
        (end.unwrap_or(from)..c.start)
            .any(|i| [CLOCK, TPOINT, ATPOINT].iter().any(|&dim| c.nodes_at(i, dim).any(|n| n.end as usize <= c.start)))
    };
    (c.start.saturating_sub(BOUND_REACH)..=c.start).any(|k| {
        barred_from(c, k)
            && SPANS.iter().any(|&dim| c.nodes_at(k, dim).any(|range| range.end as usize > c.start))
            && !(day && after_clock(k))
    })
}

/// Whether the mention gives a barred bound its other end, where the two
/// make no range (`hasta las 11:30` in `nunca desde navidad hasta las
/// 11:30`). It opens at `start` with its relation words.
fn ends_a_barred_bound(node: &Node, c: &Ctx<'_>, start: usize) -> bool {
    barred_bound_around(c, |_, bound| {
        let end = bound.end as usize;
        (start..node.end as usize).contains(&end) && c.word(end) == "hasta"
    })
}

/// Whether the mention is a later part of the date that ends a barred
/// range: its hour, its part of the day (`a las 11` in `nunca desde las 9
/// hasta el viernes a las 11`) or its month.
fn part_of_a_barred_end(node: &Node, c: &Ctx<'_>) -> bool {
    let part = [BARE, CLOCK, TPOINT, ATPOINT, PARTD, DTP, MONTHD, PERIOD].contains(&node.dim);
    let holds = |at: usize, dims: &[Dim], end: usize| {
        dims.iter().any(|&dim| c.nodes_at(at, dim).any(|time| time.end as usize >= end))
    };
    // Whether a barred time runs up to the `hasta` at lexeme `end`.
    let barred_until = |end: usize| {
        (end.saturating_sub(BOUND_REACH)..end).any(|k| {
            barred_from(c, k) && (cue_open(c, k)..end).any(|at| holds(at, &[MODED, RANGE, TRANGE, LRANGE], end))
        })
    };
    // `viernes` in `viernes a mediodía`, `mayo de 2020` before `a las 9`.
    let follows_a_date = |day: usize| {
        [DATE, HOL, WD, MONTHD].iter().any(|&dim| {
            c.nodes_at(day, dim).any(|date| {
                let end = date.end as usize;
                end < c.start && (end..c.start).all(|i| matches!(c.word(i), "a" | "al" | "de" | "del" | "la" | "las"))
            })
        })
    };
    part && (c.start.saturating_sub(BOUND_REACH)..c.start).any(|day| {
        (holds(day, &[DATE, DT, DTP], node.end as usize) || follows_a_date(day))
            && on_one_line(c, day, c.start)
            && !(day..c.start).any(|i| c.is_punct(i, ','))
            && (0..day)
                .rev()
                .take_while(|&k| cue_word(c, k))
                .any(|k| c.word(k) == "hasta" && (barred_from(c, k) || barred_until(k)))
    })
}

/// Whether a negation bars the time that opens at lexeme `k`, before the
/// relation words that lead to it (`nunca desde el`).
fn barred_from(c: &Ctx<'_>, k: usize) -> bool {
    let open = cue_open(c, k);
    (open..k + 2).take_while(|&i| cue_word(c, i)).any(|i| relation_word(c, i)) && denied(c, open)
}

/// The most lexemes from a relation word to the last time in its bound
/// (`desde el 5 de mayo de 2020 a las 9 de la mañana hasta las 11`).
const BOUND_REACH: usize = 16;

/// Whether the mention is a later part of the time that a barred bound
/// takes (`2020` in `nunca antes de mayo de 2020`). A day after a clock
/// stands on its own (`nunca antes de 9:30 hoy`), without its part of the
/// day.
fn rests_in_a_barred_bound(node: &Node, c: &Ctx<'_>) -> bool {
    barred_bound_around(c, |clock, bound| {
        bound.end >= node.end
            && !(clock
                && (DAYS.contains(&node.dim) || node.dim == DOM)
                && !matches!(node.dim, DTP | PARTD | OF_PART | AMPM))
    })
}

/// Whether the day in figures is the last word of a bound on a clock that a
/// negation bars, as the 15th is in `nunca antes de las 9 del 15`: the hour
/// is refused and its day stands.
pub(super) fn day_of_a_barred_clock(node: &Node, c: &Ctx<'_>) -> bool {
    barred_bound_around(c, |clock, bound| clock && bound.end == node.end)
}

/// Whether a barred bound that opens before the mention passes `test`,
/// which is told whether a clock ends between its relation word and the
/// mention.
fn barred_bound_around(c: &Ctx<'_>, test: impl Fn(bool, &Node) -> bool) -> bool {
    let ends_at = |from: usize, end: usize| {
        (from..end)
            .any(|i| [CLOCK, TPOINT, ATPOINT].iter().any(|&dim| c.nodes_at(i, dim).any(|n| n.end as usize <= end)))
    };
    (c.start.saturating_sub(BOUND_REACH)..c.start).rev().any(|k| {
        // `a partir de` and `más tarde de` open a word before.
        let open = k.saturating_sub(usize::from(matches!(c.word(k), "partir" | "tarde")));
        relation_word(c, k)
            && denied(c, cue_open(c, open))
            && c.nodes_at(open, MODED).any(|bound| test(ends_at(k + 1, c.start), bound))
    })
}
