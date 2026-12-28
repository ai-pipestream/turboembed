//! Bounded and modified points: `antes de lunes`, `más de 3 días después de
//! hoy`, `desde mañana`, `a partir del viernes`, and reservations that keep
//! overlapping day ranges intact when a headed move reaches across their start.

use crate::engine::rule::opt_separator;
use crate::engine::{Ctx, Dim, Item, Parser, Rule, node, opt_glued_word, opt_word, word};
use crate::value::Value;

use super::super::{ADPOINT, ART, DE, DUR, LRANGE, MODED, RANGE, SHIFT_LENGTH, TRANGE};
use super::{en, rr};

/// `más tarde de este mes` is its end; `más tarde de las diez`, after.
fn b_later_or_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::b_later(v, c).or_else(|| en::b_after(v, c))
}

/// Whether the rule reads a headed move into the range tail: the `mas
/// de` / `menos de` moves and the cue-table heads before a moved point,
/// which the `before` macro names `moded_<head>_dt`.
fn is_headed_move(name: &str) -> bool {
    matches!(
        name,
        "moded_more_from"
            | "range_less_from"
            | "moded_more_after"
            | "range_less_after"
            | "moded_more_before"
            | "range_less_before"
    ) || name.starts_with("moded_") && name.ends_with("_dt")
}

/// Reserve a day range when a headed `<head> <length> a partir de /
/// despues de / antes de <point>` move overlaps its start, so real
/// ranges (`a partir del lunes hasta el viernes`, `despues del lunes
/// hasta el viernes`) stay intact while non-range phrases (`a la venta`,
/// `al cliente`, `hasta aquí`, `- urgente`) still bind as one move. A
/// bare length still binds as one range: only a headed move reserves
/// the tail.
pub(in crate::lang::es::time) fn tail_range_reservation(parser: &Parser, id: u32, ctx: &Ctx<'_>) -> Option<u32> {
    let chart = parser.chart();
    let node = &chart.nodes[id as usize];
    if node.dim != RANGE {
        return None;
    }
    let a_partir = ctx.start + 1 < ctx.end && ctx.word(ctx.start) == "a" && ctx.word(ctx.start + 1) == "partir";
    let despues_range = matches!(ctx.word(ctx.start), "despues" | "antes");
    if !a_partir && !despues_range {
        return None;
    }
    let rules = parser.grammar().rules();
    let headed = (0..ctx.start)
        .filter(|&pos| {
            matches!(ctx.word(pos), "mas" | "menos" | "no" | "al" | "por" | "como" | "minimo" | "maximo" | "un")
        })
        .any(|pos| {
            chart.starting_at(pos).any(|(_, m)| {
                m.dim != Dim::DEAD
                    && m.end > node.start
                    && m.end < node.end
                    && is_headed_move(super::super::rule_name(rules, m))
                    && super::super::keep(rules, m, &Ctx { start: m.start as usize, end: m.end as usize, ..*ctx })
            })
        });
    headed.then(|| ctx.lexeme(ctx.end - 1).end)
}

/// Reserve a `desde` range when a `<head> <length> desde <point>` move
/// overlaps its start, so real ranges (`desde el lunes hasta el viernes`)
/// stay intact while non-range phrases (`a la venta`, `al cliente`,
/// `hasta aquí`, `- urgente`) still bind as one move.
pub(in crate::lang::es::time) fn desde_range_reservation(parser: &Parser, id: u32, ctx: &Ctx<'_>) -> Option<u32> {
    let chart = parser.chart();
    let node = &chart.nodes[id as usize];
    if !matches!(node.dim, RANGE | TRANGE | LRANGE) || ctx.word(ctx.start) != "desde" {
        return None;
    }
    let rules = parser.grammar().rules();
    let overlaps_since = (0..ctx.start).filter(|&pos| matches!(ctx.word(pos), "mas" | "menos" | "no")).any(|pos| {
        chart.starting_at(pos).any(|(_, m)| {
            m.dim != Dim::DEAD
                && m.end > node.start
                && m.end < node.end
                && matches!(
                    super::super::rule_name(rules, m),
                    "moded_more_since" | "moded_no_less_since" | "range_less_since"
                )
                && super::super::keep(rules, m, &Ctx { start: m.start as usize, end: m.end as usize, ..*ctx })
        })
    });
    overlaps_since.then(|| ctx.lexeme(ctx.end - 1).end)
}

// `no menos de 3 horas después de hoy` and its joinings: a separator or
// hyphen in either gap.
#[rustfmt::skip]
const NO_LESS_AFTER: &[Item] = &[
    word("no"), opt_separator(), Item::GluedDash, word("menos"), opt_separator(), opt_glued_word("-"), word("de"), node(SHIFT_LENGTH),
    word("despues"), node(DE), node(ADPOINT),
];
#[rustfmt::skip]
const LESS_AFTER: &[Item] = &[word("menos"), opt_separator(), opt_glued_word("-"), word("de"), node(SHIFT_LENGTH), word("despues"), node(DE), node(ADPOINT)];
// Keep the joinings of a bare negated length when "desde" moves it.
// The query negates "más de" outside the move, as for the spaced form.
#[rustfmt::skip]
const NO_LESS_SINCE: &[Item] = &[
    word("no"), opt_separator(), Item::GluedDash, word("menos"), opt_separator(), opt_glued_word("-"), word("de"),
    node(SHIFT_LENGTH), word("desde"), node(ADPOINT),
];
const MENOS_DE_ANTES: &[Item] =
    &[word("menos"), word("de"), node(SHIFT_LENGTH), word("antes"), node(DE), node(ADPOINT)];
/// `no antes de los próximos 3 días`: from the stretch on, as the query
/// negates `antes`; `no después de` runs until the stretch's end.
const NO_ANTES_ART_COUNTED: &[Item] = &[word("no"), word("antes"), node(DE), node(ART), node(RANGE)];
const NO_DESPUES_ART_COUNTED: &[Item] = &[word("no"), word("despues"), node(DE), node(ART), node(RANGE)];

const NO_A_PARTIR: &[Item] = &[word("no"), word("a"), word("partir"), node(DE), node(ADPOINT)];
const NO_MAS_TARDE_DE: &[Item] = &[word("no"), word("mas"), word("tarde"), node(DE), node(ADPOINT)];

pub(super) static RULES: &[Rule] = &[
    rr("moded_antes", MODED, &[word("antes"), node(DE), node(ADPOINT)], en::b_before),
    rr("moded_antes_counted", MODED, &[word("antes"), node(DE), node(RANGE)], en::b_before),
    rr("moded_antes_art_counted", MODED, &[word("antes"), node(DE), node(ART), node(RANGE)], en::b_before),
    rr("moded_no_antes", MODED, &[word("no"), word("antes"), node(DE), node(ADPOINT)], en::b_negated_before),
    rr("moded_no_antes_counted", MODED, &[word("no"), word("antes"), node(DE), node(RANGE)], en::b_negated_before),
    rr("moded_no_antes_art_counted", MODED, NO_ANTES_ART_COUNTED, en::b_negated_before),
    rr("moded_anterior", MODED, &[word("anterior"), node(DE), node(ADPOINT)], en::b_before),
    rr("moded_anterior_a", MODED, &[word("anterior"), word("a"), node(ADPOINT)], en::b_before),
    rr("moded_hasta", MODED, &[word("hasta"), node(ADPOINT)], en::b_before),
    rr(
        "moded_no_mas_tarde",
        MODED,
        &[word("no"), word("mas"), word("tarde"), word("que"), node(ADPOINT)],
        en::b_before,
    ),
    // Include the shifted day itself for `no menos de`.
    rr("moded_no_less_after", MODED, NO_LESS_AFTER, en::b_no_less_after),
    rr("moded_despues", MODED, &[word("despues"), node(DE), node(ADPOINT)], en::b_after),
    rr("moded_despues_counted", MODED, &[word("despues"), node(DE), node(RANGE)], en::b_after),
    rr("moded_despues_art_counted", MODED, &[word("despues"), node(DE), node(ART), node(RANGE)], en::b_after),
    rr("moded_no_despues", MODED, &[word("no"), word("despues"), node(DE), node(ADPOINT)], en::b_negated_after),
    rr("moded_no_despues_counted", MODED, &[word("no"), word("despues"), node(DE), node(RANGE)], en::b_negated_after),
    rr("moded_no_despues_art_counted", MODED, NO_DESPUES_ART_COUNTED, en::b_negated_after),
    // `más de 3 días después de hoy` bounds the day it lands on, and
    // `menos de 3 días después de hoy` is the days between the point and
    // the moved day, as in English, so `más de 3 días después` does not
    // read alone. `no menos de 3 días después de hoy` is the day the move
    // lands on or later.
    rr(
        "moded_more_after",
        MODED,
        &[word("mas"), word("de"), node(SHIFT_LENGTH), word("despues"), node(DE), node(ADPOINT)],
        en::b_more_after,
    ),
    rr(
        "moded_more_from",
        MODED,
        &[word("mas"), word("de"), node(SHIFT_LENGTH), word("a"), word("partir"), node(DE), node(ADPOINT)],
        en::b_more_after,
    ),
    rr(
        "moded_more_before",
        MODED,
        &[word("mas"), word("de"), node(SHIFT_LENGTH), word("antes"), node(DE), node(ADPOINT)],
        en::b_more_before,
    ),
    rr("range_less_after", RANGE, LESS_AFTER, en::b_less_after),
    rr(
        "range_less_from",
        RANGE,
        &[word("menos"), word("de"), node(SHIFT_LENGTH), word("a"), word("partir"), node(DE), node(ADPOINT)],
        en::b_less_after,
    ),
    // After a head, `desde` can only count the days since the point, so it
    // moves the point forward as `a partir de` does: `más de 3 días desde
    // hoy`. Bare, `3 días desde hoy` moves the same way (`dt_since`).
    rr(
        "moded_more_since",
        MODED,
        &[
            word("mas"),
            opt_separator(),
            opt_glued_word("-"),
            word("de"),
            node(SHIFT_LENGTH),
            word("desde"),
            node(ADPOINT),
        ],
        en::b_more_after,
    ),
    rr("moded_no_less_since", MODED, NO_LESS_SINCE, en::b_no_less_after),
    rr(
        "range_less_since",
        RANGE,
        &[word("menos"), word("de"), node(SHIFT_LENGTH), word("desde"), node(ADPOINT)],
        en::b_less_after,
    ),
    rr(
        "moded_no_less_before",
        MODED,
        &[
            word("no"),
            opt_separator(),
            Item::GluedDash,
            word("menos"),
            opt_separator(),
            opt_glued_word("-"),
            word("de"),
            node(DUR),
            word("antes"),
            node(DE),
            node(ADPOINT),
        ],
        en::b_no_less_before,
    ),
    rr("moded_posterior", MODED, &[word("posterior"), node(DE), node(ADPOINT)], en::b_after),
    rr("moded_posterior_a", MODED, &[word("posterior"), word("a"), node(ADPOINT)], en::b_after),
    rr("moded_posterior_al", MODED, &[word("posterior"), word("al"), node(ADPOINT)], en::b_after),
    rr("moded_anterior_al", MODED, &[word("anterior"), word("al"), node(ADPOINT)], en::b_before),
    rr("range_less_before", RANGE, MENOS_DE_ANTES, en::b_less_before),
    rr("moded_mas_tarde_de", MODED, &[word("mas"), word("tarde"), node(DE), node(ADPOINT)], b_later_or_after),
    rr("moded_mas_tarde_que", MODED, &[word("mas"), word("tarde"), word("que"), node(ADPOINT)], en::b_after),
    rr("moded_desde", MODED, &[word("desde"), node(ADPOINT)], en::b_since),
    rr("moded_a_partir", MODED, &[word("a"), word("partir"), node(DE), node(ADPOINT)], en::b_since),
    // The negated cues say in a document what the query reads in them.
    rr("moded_no_desde", MODED, &[word("no"), word("desde"), node(ADPOINT)], en::b_negated_since),
    rr("moded_no_a_partir", MODED, NO_A_PARTIR, en::b_negated_since),
    rr("moded_no_hasta", MODED, &[word("no"), word("hasta"), node(ADPOINT)], en::b_negated_before),
    rr("moded_no_mas_tarde_de", MODED, NO_MAS_TARDE_DE, en::b_negated_after),
    rr("moded_no_posterior", MODED, &[word("no"), word("posterior"), node(DE), node(ADPOINT)], en::b_negated_after),
    rr("moded_no_posterior_a", MODED, &[word("no"), word("posterior"), word("a"), node(ADPOINT)], en::b_negated_after),
    rr(
        "moded_no_posterior_al",
        MODED,
        &[word("no"), word("posterior"), word("al"), node(ADPOINT)],
        en::b_negated_after,
    ),
    rr("moded_no_anterior", MODED, &[word("no"), word("anterior"), node(DE), node(ADPOINT)], en::b_negated_before),
    rr("moded_no_anterior_a", MODED, &[word("no"), word("anterior"), word("a"), node(ADPOINT)], en::b_negated_before),
    rr("moded_no_anterior_al", MODED, &[word("no"), word("anterior"), word("al"), node(ADPOINT)], en::b_negated_before),
    rr("moded_tan_pronto", MODED, &[word("tan"), word("pronto"), word("como"), node(ADPOINT)], en::b_since),
    rr(
        "moded_tan_temprano",
        MODED,
        &[word("tan"), word("temprano"), word("como"), opt_word("a"), node(ADPOINT)],
        en::b_since,
    ),
    rr("moded_tan_tarde", MODED, &[word("tan"), word("tarde"), word("como"), node(ADPOINT)], en::b_until),
];

/// The bounded-point rules for the query grammar, which reads `hasta` as
/// an inclusive period end.
pub(super) fn query_rules() -> &'static [Rule] {
    static UNTIL: std::sync::OnceLock<Vec<Rule>> = std::sync::OnceLock::new();
    crate::lang::rebuild_rules(&UNTIL, RULES, &[("moded_hasta", en::b_until_period)])
}
