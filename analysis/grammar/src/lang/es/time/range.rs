//! Ranges and modified readings: `de 2014 a 2018`, `entre el 1 de
//! diciembre y el 4 de febrero`, `de 1 a 7 de mayo`, `de las 5 a las 6 de
//! la tarde`, `lunes 8-9 a.m.`, `los próximos tres días`, `dentro de 9
//! meses`, `antes de 2018`, `a partir de mañana`, `a finales de 2000`,
//! `más tarde esta semana`, `alrededor de las 2 p.m.`.

use turbo_analysis_layers::{Portion, Relation, TimeGrain};

use crate::engine::rule::opt_separator;
use crate::engine::{Build, Ctx, Dim, Item, Parser, Rule, node, opt_glued_word, opt_word, word};
use crate::lang::en::time::date::unit_grain;
use crate::lang::en::time::range::{self as en, signed_bound};
use crate::lang::en::time::{date_of, r, tval};
use crate::time::spec::{DateSpec, TimeValue, YearRef};
use crate::value::Value;

use super::{
    ADPOINT, AMOUNT, ART, ATPOINT, BARE, CLOCK, DATE, DE, DIG, DPOINT, DT, DTP, DUR, HOL, HOUR_ART, LRANGE, MDAY,
    MODED, MONTH, MONTHD, PARTD, PERIOD, RANGE, RELW, SHIFT_LENGTH, TO, TPOINT, TRANGE, UNIT, YEAR,
};

mod hour_bounds;
mod invalid_iso;

pub(super) use hour_bounds::both_hour_bounds;
use hour_bounds::{b_hour_bound, b_lrange, b_trange, unit_follows};
pub(super) use invalid_iso::cued_invalid_iso;

mod counted;
use counted::{
    COUNTS_A_PARTIR, COUNTS_ANTES, COUNTS_DESPUES, DE_COUNTS_A_PARTIR, DE_COUNTS_ANTES, DE_COUNTS_DESPUES,
    DESDE_COUNTS_A_PARTIR, DESDE_COUNTS_ANTES, DESDE_COUNTS_DESPUES, ENTRE_COUNTS_A_PARTIR, ENTRE_COUNTS_ANTES,
    ENTRE_COUNTS_DESPUES, HACE_COUNTS, HACE_DE_COUNTS, HACE_ENTRE_COUNTS, counts, counts_back, entre_counts,
    entre_counts_back, hace_counts, hace_entre_counts,
};

fn b_approx(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    crate::time::comparison::horizontal_gaps(c, c.start).then_some(())?;
    en::b_approx(v, c)
}

/// A date and a modified clock. An approximate clock stays on its own
/// line (`lunes\ncerca de las tres` is two readings); a signed or worded
/// bound may follow the date on the next line (`lunes\n< las 15:00`).
fn b_date_moded(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let approximate = matches!(
        tval(c, v.last()?)?,
        TimeValue::Point { modifier, .. } if modifier.relation == Relation::Approx
    );
    if approximate && !crate::time::comparison::horizontal_gaps(c, c.start) {
        return None;
    }
    en::b_date_moded(v, c)
}

/// The children with the connector and articles left out: the values
/// that are time readings. Of the connectors only `hasta` may take the
/// optional `el` before the second day (`del 1 hasta el 3 de julio`, not
/// `a el`, `al el`, `- el` or `~ el`). An `el` after any other word is
/// the rule's own to place.
fn days_of(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let after_other_connector = |i: usize| c.word(i) == "el" && matches!(c.word(i - 1), "a" | "al" | "-" | "~");
    if v.len() == 5 && (c.start + 1..c.end).any(after_other_connector) {
        return None;
    }
    // MDAY, TO, MDAY, DE, DPOINT or MDAY, MDAY, DE, DPOINT.
    let first = v[0];
    let month = *v.last()?;
    let second = if v.len() == 5 { v[2] } else { v[1] };
    en::b_days_of(&[first, second, month], c)
}

/// `5 próximos años`, `2 días siguientes`: a count, a unit and the
/// relative word in either order.
fn b_n_unit_next(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    // An explicit anchor displaces the reference time. Keep the duration.
    if matches!(c.word(c.end - 1), "anterior" | "anteriores" | "siguiente" | "siguientes")
        && super::event_follows(c, c.end - 1)
    {
        return None;
    }
    en::b_n_next(&[v[0], v[2], v[1]], c)
}

/// `principios de año`, `inicio de mes`: a part of the reference's own
/// period.
fn b_start_of_unit(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if unit_grain(v.last()?) == Some(TimeGrain::Day) {
        return None;
    }
    en::this_period(c, v.last()?, Portion::Start, false)
}

fn b_end_of_unit(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::b_end_of_unit(&v[v.len() - 1..], c)
}

/// Whether `fin de ...` names an end: `fin de mes`, `fin de 2024`. `fin
/// de semana` is the weekend, not the end of this week.
fn not_weekend(c: &Ctx<'_>) -> bool {
    !(c.end - c.start == 3 && c.word(c.start + 1) == "de" && c.word(c.start + 2) == "semana")
}

/// Two bounds of a kind that can run from one to the other: a day of an
/// open year does not run to a bare year (`31-dic-1994` is one date).
fn b_range(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (a, b) = (date_of(c, &v[0]), date_of(c, v.last()?));
    if let (Some(DateSpec::Cal { year: YearRef::Any, day: 1.., .. }), Some(DateSpec::Cal { month: 0, day: 0, .. })) =
        (a, b)
    {
        return None;
    }
    // A weekday and a month make no range: `de lunes a mar` runs to
    // Tuesday.
    let weekday = |d: Option<DateSpec>| matches!(d, Some(DateSpec::Cal { month: 0, day: 0, weekday: 1.., .. }));
    let month = |d: Option<DateSpec>| matches!(d, Some(DateSpec::Cal { month: 1.., day: 0, weekday: 0, .. }));
    if (weekday(a) && month(b)) || (month(a) && weekday(b)) {
        return None;
    }
    en::b_range(v, c)
}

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
pub(super) fn tail_range_reservation(parser: &Parser, id: u32, ctx: &Ctx<'_>) -> Option<u32> {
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
                    && is_headed_move(super::rule_name(rules, m))
                    && super::keep(rules, m, &Ctx { start: m.start as usize, end: m.end as usize, ..*ctx })
            })
        });
    headed.then(|| ctx.lexeme(ctx.end - 1).end)
}

/// Reserve a `desde` range when a `<head> <length> desde <point>` move
/// overlaps its start, so real ranges (`desde el lunes hasta el viernes`)
/// stay intact while non-range phrases (`a la venta`, `al cliente`,
/// `hasta aquí`, `- urgente`) still bind as one move.
pub(super) fn desde_range_reservation(parser: &Parser, id: u32, ctx: &Ctx<'_>) -> Option<u32> {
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
                && matches!(super::rule_name(rules, m), "moded_more_since" | "moded_no_less_since" | "range_less_since")
                && super::keep(rules, m, &Ctx { start: m.start as usize, end: m.end as usize, ..*ctx })
        })
    });
    overlaps_since.then(|| ctx.lexeme(ctx.end - 1).end)
}

/// `> las 3`: after a sign, `la` or `las` and a bare hour are a clock
/// only where the clause ends (see [`super::symbolic_bare_allowed`]), so
/// `> las 3 en stock` and `> el 3%` compare nothing.
fn signed_bare(v: &[Value], c: &Ctx<'_>, article: usize, bound: crate::engine::Build) -> Option<Value> {
    super::symbolic_bare_allowed(c, c.start + article).then_some(())?;
    signed_bound(v, c, bound)
}

const fn rr(name: &'static str, dim: crate::engine::Dim, items: &'static [Item], build: crate::engine::Build) -> Rule {
    r(name, dim, 0, items, build)
}

// `no menos de 3 horas después de hoy` and its joinings: a separator or
// hyphen in either gap.
#[rustfmt::skip]
const NO_LESS_AFTER: &[Item] = &[
    word("no"), opt_separator(), opt_glued_word("-"), word("menos"), opt_separator(), opt_glued_word("-"), word("de"), node(SHIFT_LENGTH),
    word("despues"), node(DE), node(ADPOINT),
];
#[rustfmt::skip]
const LESS_AFTER: &[Item] = &[word("menos"), opt_separator(), opt_glued_word("-"), word("de"), node(SHIFT_LENGTH), word("despues"), node(DE), node(ADPOINT)];
const NO_LESS_SINCE: &[Item] =
    &[word("no"), opt_glued_word("-"), word("menos"), word("de"), node(SHIFT_LENGTH), word("desde"), node(ADPOINT)];
const MENOS_DE_ANTES: &[Item] =
    &[word("menos"), word("de"), node(SHIFT_LENGTH), word("antes"), node(DE), node(ADPOINT)];
const COMENZANDO: &[Item] = &[word("comenzando"), opt_word("el"), node(ADPOINT)];
const EMPEZANDO: &[Item] = &[word("empezando"), opt_word("el"), node(ADPOINT)];

const fn starting_rules(build: Build) -> [Rule; 2] {
    [rr("moded_comenzando", MODED, COMENZANDO, build), rr("moded_empezando", MODED, EMPEZANDO, build)]
}

const COMPAT_STARTING: [Rule; 2] = starting_rules(en::b_after);
const QUERY_STARTING: [Rule; 2] = starting_rules(en::b_since);

/// Keep rule order identical for both consumers; only the starting builders and `hasta` differ.
pub(super) fn rule_parts(query: bool) -> [&'static [Rule]; 3] {
    static UNTIL: std::sync::OnceLock<Vec<Rule>> = std::sync::OnceLock::new();
    let until = || crate::lang::rebuild_rules(&UNTIL, BEFORE_STARTING, &[("moded_hasta", en::b_until_period)]);
    let (before, starting) =
        if query { (until(), &QUERY_STARTING[..]) } else { (BEFORE_STARTING, &COMPAT_STARTING[..]) };
    [before, starting, AFTER_STARTING]
}

static BEFORE_STARTING: &[Rule] = &[
    rr("to_a", TO, &[word("a")], en::b_empty),
    rr("to_al", TO, &[word("al")], en::b_empty),
    rr("to_hasta", TO, &[word("hasta")], en::b_empty),
    rr("to_dash", TO, &[word("-")], en::b_empty),
    rr("to_tilde", TO, &[word("~")], en::b_empty),
    // Bounds.
    rr("dpoint_date", DPOINT, &[node(DATE)], en::b_point),
    rr("dpoint_month", DPOINT, &[node(MONTHD)], en::b_point),
    rr("dpoint_period", DPOINT, &[node(PERIOD)], en::b_point),
    rr("dpoint_hol", DPOINT, &[node(HOL)], en::b_point),
    rr("dpoint_dt", DPOINT, &[node(DT)], en::b_point),
    rr("dpoint_dtp", DPOINT, &[node(DTP)], en::b_point),
    rr("dpoint_clock", DPOINT, &[node(CLOCK)], en::b_point),
    rr("dpoint_partd", DPOINT, &[node(PARTD)], en::b_point),
    rr("dpoint_edge", DPOINT, &[node(MODED)], en::b_edge_point),
    rr("tpoint_clock", TPOINT, &[node(CLOCK)], en::b_tpoint),
    // A shorter range must not skip the article in "el 15 hasta las 20".
    rr("tpoint_bare", TPOINT, &[node(BARE)], |v, c| {
        if c.before().is_some_and(|i| matches!(c.word(i), "el" | "los" | "del" | "al")) || unit_follows(c) {
            return None;
        }
        en::b_tpoint(v, c)
    }),
    rr("adpoint", ADPOINT, &[node(DPOINT)], en::b_point),
    rr("adpoint_art", ADPOINT, &[node(ART), node(DPOINT)], |v, c| en::b_point(&v[1..], c)),
    rr("adpoint_art_bare", ADPOINT, &[node(HOUR_ART), node(BARE)], |v, c| {
        (!unit_follows(c)).then(|| en::b_point(&v[1..], c))?
    }),
    rr("atpoint", ATPOINT, &[node(TPOINT)], en::b_tpoint),
    // A named clock can take a masculine article (el mediodía). Only a
    // bare number needs la or las to identify it as an hour.
    rr("atpoint_art_clock", ATPOINT, &[node(ART), node(CLOCK)], |v, c| en::b_tpoint(&v[1..], c)),
    rr("atpoint_art_bare", ATPOINT, &[node(HOUR_ART), node(BARE)], |v, c| {
        (!unit_follows(c)).then(|| en::b_tpoint(&v[1..], c))?
    }),
    rr("atpoint_hora", ATPOINT, &[node(ART), node(DIG), word("hora")], b_hour_bound),
    rr("atpoint_horas", ATPOINT, &[node(ART), node(DIG), word("horas")], b_hour_bound),
    rr("atpoint_h", ATPOINT, &[node(ART), node(DIG), word("h")], b_hour_bound),
    // Date ranges.
    rr("range", RANGE, &[node(DPOINT), node(TO), node(ADPOINT)], b_range),
    rr("range_de", RANGE, &[word("de"), node(ADPOINT), node(TO), node(ADPOINT)], b_range),
    rr("range_del", RANGE, &[word("del"), node(ADPOINT), node(TO), node(ADPOINT)], b_range),
    rr("range_desde", RANGE, &[word("desde"), node(ADPOINT), node(TO), node(ADPOINT)], b_range),
    // `despues` and `antes` open a day range as `desde` does: `despues
    // del lunes hasta el viernes` is the Monday to Friday range.
    rr("range_despues", RANGE, &[word("despues"), node(RANGE)], |v, _| Some(*v.last()?)),
    rr("range_antes", RANGE, &[word("antes"), node(RANGE)], |v, _| Some(*v.last()?)),
    // `a partir de` opens a range as `desde` does: `a partir de hoy hasta el
    // viernes`.
    rr(
        "range_a_partir",
        RANGE,
        &[word("a"), word("partir"), node(DE), node(ADPOINT), node(TO), node(ADPOINT)],
        |v, c| b_range(&v[1..], c),
    ),
    rr("range_entre", RANGE, &[word("entre"), node(ADPOINT), word("y"), node(ADPOINT)], b_range),
    rr("range_entre_to", RANGE, &[word("entre"), node(ADPOINT), node(TO), node(ADPOINT)], b_range),
    // The second day may take its article after the connector: `del 1
    // hasta el 3 de julio`.
    rr("range_days_of", RANGE, &[node(MDAY), node(TO), opt_word("el"), node(MDAY), node(DE), node(DPOINT)], days_of),
    rr(
        "range_de_days_of",
        RANGE,
        &[word("de"), node(MDAY), node(TO), opt_word("el"), node(MDAY), node(DE), node(DPOINT)],
        days_of,
    ),
    rr(
        "range_del_days_of",
        RANGE,
        &[word("del"), node(MDAY), node(TO), opt_word("el"), node(MDAY), node(DE), node(DPOINT)],
        days_of,
    ),
    rr(
        "range_desde_days_of",
        RANGE,
        &[word("desde"), node(MDAY), node(TO), opt_word("el"), node(MDAY), node(DE), node(DPOINT)],
        days_of,
    ),
    // `a partir del 1 al 3 de julio` opens a day range as `desde` does.
    rr(
        "range_a_partir_days_of",
        RANGE,
        &[
            word("a"),
            word("partir"),
            node(DE),
            node(MDAY),
            node(TO),
            opt_word("el"),
            node(MDAY),
            node(DE),
            node(DPOINT),
        ],
        |v, c| days_of(&v[1..], c),
    ),
    rr(
        "range_entre_days_of",
        RANGE,
        &[word("entre"), node(MDAY), word("y"), node(MDAY), node(DE), node(DPOINT)],
        days_of,
    ),
    rr("range_month_days", RANGE, &[node(MONTH), node(MDAY), node(TO), node(MDAY)], en::b_month_days),
    rr(
        "range_month_days_year",
        RANGE,
        &[node(MONTH), node(MDAY), node(TO), node(MDAY), opt_word(","), node(YEAR)],
        en::b_month_days,
    ),
    // A counted move: `de 3 a 5 días después de hoy`.
    rr("range_counts_despues", RANGE, COUNTS_DESPUES, counts),
    rr("range_de_counts_despues", RANGE, DE_COUNTS_DESPUES, counts),
    rr("range_desde_counts_despues", RANGE, DESDE_COUNTS_DESPUES, counts),
    rr("range_counts_a_partir", RANGE, COUNTS_A_PARTIR, counts),
    rr("range_de_counts_a_partir", RANGE, DE_COUNTS_A_PARTIR, counts),
    rr("range_desde_counts_a_partir", RANGE, DESDE_COUNTS_A_PARTIR, counts),
    rr("range_entre_counts_despues", RANGE, ENTRE_COUNTS_DESPUES, entre_counts),
    rr("range_entre_counts_a_partir", RANGE, ENTRE_COUNTS_A_PARTIR, entre_counts),
    rr("range_counts_antes", RANGE, COUNTS_ANTES, counts_back),
    rr("range_de_counts_antes", RANGE, DE_COUNTS_ANTES, counts_back),
    rr("range_desde_counts_antes", RANGE, DESDE_COUNTS_ANTES, counts_back),
    rr("range_entre_counts_antes", RANGE, ENTRE_COUNTS_ANTES, entre_counts_back),
    rr("range_hace_counts", RANGE, HACE_COUNTS, hace_counts),
    rr("range_hace_de_counts", RANGE, HACE_DE_COUNTS, hace_counts),
    rr("range_hace_entre_counts", RANGE, HACE_ENTRE_COUNTS, hace_entre_counts),
    // Clock ranges.
    rr("trange", TRANGE, &[node(TPOINT), node(TO), node(ATPOINT)], b_trange),
    rr("trange_de", TRANGE, &[word("de"), node(ATPOINT), node(TO), node(ATPOINT)], b_trange),
    rr("trange_desde", TRANGE, &[word("desde"), node(ATPOINT), node(TO), node(ATPOINT)], b_trange),
    rr("trange_entre", TRANGE, &[word("entre"), node(ATPOINT), word("y"), node(ATPOINT)], b_trange),
    rr("trange_entre_to", TRANGE, &[word("entre"), node(ATPOINT), node(TO), node(ATPOINT)], b_trange),
    rr("lrange", LRANGE, &[node(TPOINT), node(TO), node(ATPOINT)], b_lrange),
    rr("lrange_de", LRANGE, &[word("de"), node(ATPOINT), node(TO), node(ATPOINT)], b_lrange),
    rr("lrange_desde", LRANGE, &[word("desde"), node(ATPOINT), node(TO), node(ATPOINT)], b_lrange),
    rr("lrange_entre", LRANGE, &[word("entre"), node(ATPOINT), word("y"), node(ATPOINT)], b_lrange),
    rr("lrange_entre_to", LRANGE, &[word("entre"), node(ATPOINT), node(TO), node(ATPOINT)], b_lrange),
    rr("trange_part", TRANGE, &[node(TRANGE), node(PARTD)], en::b_trange_date),
    rr("trange_lpart", TRANGE, &[node(LRANGE), node(PARTD)], en::b_trange_date),
    r("range_date_trange", RANGE, 2, &[node(DATE), opt_word(","), node(TRANGE)], en::b_date_trange),
    r("range_date_lrange", RANGE, 2, &[node(DATE), opt_word(","), node(LRANGE)], en::b_date_trange),
    rr("range_dtp_trange", RANGE, &[node(DTP), node(TRANGE)], en::b_date_trange),
    rr("range_dtp_lrange", RANGE, &[node(DTP), node(LRANGE)], en::b_date_trange),
    rr("range_trange_date", RANGE, &[node(TRANGE), opt_word("el"), node(DATE)], en::b_trange_date),
    rr("range_lrange_date", RANGE, &[node(LRANGE), opt_word("el"), node(DATE)], en::b_trange_date),
    rr("range_trange_de_date", RANGE, &[node(TRANGE), node(DE), node(DATE)], en::b_trange_date),
    rr("range_lrange_de_date", RANGE, &[node(LRANGE), node(DE), node(DATE)], en::b_trange_date),
    rr("range_trange_dtp", RANGE, &[node(TRANGE), opt_word("de"), node(DTP)], en::b_trange_date),
    rr("range_lrange_dtp", RANGE, &[node(LRANGE), opt_word("de"), node(DTP)], en::b_trange_date),
    // Stretches from the reference.
    rr("range_next_n", RANGE, &[node(RELW), node(AMOUNT), node(UNIT)], en::b_next_n),
    rr("range_art_next_n", RANGE, &[node(ART), node(RELW), node(AMOUNT), node(UNIT)], |v, c| en::b_next_n(&v[1..], c)),
    rr("range_n_next", RANGE, &[node(AMOUNT), node(RELW), node(UNIT)], en::b_n_next),
    rr("range_n_unit_next", RANGE, &[node(AMOUNT), node(UNIT), node(RELW)], b_n_unit_next),
    rr("range_next_dur", RANGE, &[node(RELW), node(DUR)], en::b_next_dur),
    rr("range_next_unit", RANGE, &[node(RELW), node(UNIT)], en::b_next_unit),
    rr("range_within", RANGE, &[word("dentro"), word("de"), node(DUR)], en::b_within),
    rr("range_within_next", RANGE, &[word("dentro"), word("de"), node(RELW), node(DUR)], en::b_within),
    rr(
        "range_within_clock_working_days",
        RANGE,
        &[word("dentro"), word("de"), node(DUR), opt_word(","), word("y"), node(DUR)],
        en::b_within_clock_working_days,
    ),
    rr(
        "range_within_clock_working_days_comma",
        RANGE,
        &[word("dentro"), word("de"), node(DUR), word(","), node(DUR)],
        en::b_within_clock_working_days,
    ),
    rr(
        "range_within_next_clock_working_days",
        RANGE,
        &[word("dentro"), word("de"), node(RELW), node(DUR), opt_word(","), word("y"), node(DUR)],
        en::b_within_clock_working_days,
    ),
    rr(
        "range_within_next_clock_working_days_comma",
        RANGE,
        &[word("dentro"), word("de"), node(RELW), node(DUR), word(","), node(DUR)],
        en::b_within_clock_working_days,
    ),
    // Bounded and modified points.
    rr("moded_antes", MODED, &[word("antes"), node(DE), node(ADPOINT)], en::b_before),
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
    // `más de 3 días después de hoy` bounds the day it lands on, and
    // `menos de 3 días después de hoy` is the days between the point and
    // the moved day, as in English, so `más de 3 días después` does not
    // read alone.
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
    // hoy`. Bare, `3 días desde hoy` can name three days from today and
    // stays a duration and a bound.
    rr(
        "moded_more_since",
        MODED,
        &[word("mas"), word("de"), node(SHIFT_LENGTH), word("desde"), node(ADPOINT)],
        en::b_more_after,
    ),
    rr("moded_no_less_since", MODED, NO_LESS_SINCE, en::b_no_less_after),
    rr(
        "range_less_since",
        RANGE,
        &[word("menos"), word("de"), node(SHIFT_LENGTH), word("desde"), node(ADPOINT)],
        en::b_less_after,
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
    rr("moded_tan_pronto", MODED, &[word("tan"), word("pronto"), word("como"), node(ADPOINT)], en::b_since),
    rr(
        "moded_tan_temprano",
        MODED,
        &[word("tan"), word("temprano"), word("como"), opt_word("a"), node(ADPOINT)],
        en::b_since,
    ),
    rr("moded_tan_tarde", MODED, &[word("tan"), word("tarde"), word("como"), node(ADPOINT)], en::b_until),
];

static AFTER_STARTING: &[Rule] = &[
    rr("moded_ge", MODED, &[word(">"), word("="), node(DPOINT)], |v, c| signed_bound(v, c, en::b_since)),
    rr("moded_ge_art", MODED, &[word(">"), word("="), node(ART), node(DPOINT)], |v, c| signed_bound(v, c, en::b_since)),
    rr("moded_ge_sym", MODED, &[word("\u{2265}"), node(DPOINT)], |v, c| signed_bound(v, c, en::b_since)),
    rr("moded_ge_sym_art", MODED, &[word("\u{2265}"), node(ART), node(DPOINT)], |v, c| signed_bound(v, c, en::b_since)),
    rr("moded_ge_slant", MODED, &[word("\u{2a7e}"), node(DPOINT)], |v, c| signed_bound(v, c, en::b_since)),
    rr("moded_ge_slant_art", MODED, &[word("\u{2a7e}"), node(ART), node(DPOINT)], |v, c| {
        signed_bound(v, c, en::b_since)
    }),
    rr("moded_le", MODED, &[word("<"), word("="), node(DPOINT)], |v, c| signed_bound(v, c, en::b_until)),
    rr("moded_le_art", MODED, &[word("<"), word("="), node(ART), node(DPOINT)], |v, c| signed_bound(v, c, en::b_until)),
    rr("moded_le_sym", MODED, &[word("\u{2264}"), node(DPOINT)], |v, c| signed_bound(v, c, en::b_until)),
    rr("moded_le_sym_art", MODED, &[word("\u{2264}"), node(ART), node(DPOINT)], |v, c| signed_bound(v, c, en::b_until)),
    rr("moded_le_slant", MODED, &[word("\u{2a7d}"), node(DPOINT)], |v, c| signed_bound(v, c, en::b_until)),
    rr("moded_le_slant_art", MODED, &[word("\u{2a7d}"), node(ART), node(DPOINT)], |v, c| {
        signed_bound(v, c, en::b_until)
    }),
    rr("moded_gt", MODED, &[word(">"), node(DPOINT)], |v, c| signed_bound(v, c, en::b_after)),
    rr("moded_gt_art", MODED, &[word(">"), node(ART), node(DPOINT)], |v, c| signed_bound(v, c, en::b_after)),
    rr("moded_lt", MODED, &[word("<"), node(DPOINT)], |v, c| signed_bound(v, c, en::b_before)),
    rr("moded_lt_art", MODED, &[word("<"), node(ART), node(DPOINT)], |v, c| signed_bound(v, c, en::b_before)),
    rr("moded_ge_art_bare", MODED, &[word(">"), word("="), node(HOUR_ART), node(BARE)], |v, c| {
        signed_bare(v, c, 2, en::b_since)
    }),
    rr("moded_ge_sym_art_bare", MODED, &[word("\u{2265}"), node(HOUR_ART), node(BARE)], |v, c| {
        signed_bare(v, c, 1, en::b_since)
    }),
    rr("moded_ge_slant_art_bare", MODED, &[word("\u{2a7e}"), node(HOUR_ART), node(BARE)], |v, c| {
        signed_bare(v, c, 1, en::b_since)
    }),
    rr("moded_le_art_bare", MODED, &[word("<"), word("="), node(HOUR_ART), node(BARE)], |v, c| {
        signed_bare(v, c, 2, en::b_until)
    }),
    rr("moded_le_sym_art_bare", MODED, &[word("\u{2264}"), node(HOUR_ART), node(BARE)], |v, c| {
        signed_bare(v, c, 1, en::b_until)
    }),
    rr("moded_le_slant_art_bare", MODED, &[word("\u{2a7d}"), node(HOUR_ART), node(BARE)], |v, c| {
        signed_bare(v, c, 1, en::b_until)
    }),
    rr("moded_gt_art_bare", MODED, &[word(">"), node(HOUR_ART), node(BARE)], |v, c| signed_bare(v, c, 1, en::b_after)),
    rr("moded_lt_art_bare", MODED, &[word("<"), node(HOUR_ART), node(BARE)], |v, c| signed_bare(v, c, 1, en::b_before)),
    rr("moded_y_mas_tarde", MODED, &[node(DPOINT), word("y"), word("mas"), word("tarde")], en::b_since_after),
    rr("moded_o_mas_tarde", MODED, &[node(DPOINT), word("o"), word("mas"), word("tarde")], en::b_since_after),
    rr("moded_y_despues", MODED, &[node(DPOINT), word("y"), word("despues")], en::b_since_after),
    rr("moded_o_despues", MODED, &[node(DPOINT), word("o"), word("despues")], en::b_since_after),
    rr("moded_o_posterior", MODED, &[node(DPOINT), word("o"), word("posterior")], en::b_since_after),
    rr("moded_alrededor", MODED, &[word("alrededor"), node(DE), node(ADPOINT)], b_approx),
    rr("moded_cerca", MODED, &[word("cerca"), node(DE), node(ADPOINT)], b_approx),
    rr("moded_date", MODED, &[node(DATE), node(MODED)], b_date_moded),
    // Portions.
    rr("moded_principios", MODED, &[word("principios"), node(DE), node(ADPOINT)], en::b_start),
    rr("moded_inicios", MODED, &[word("inicios"), node(DE), node(ADPOINT)], en::b_start),
    rr("moded_inicio", MODED, &[word("inicio"), node(DE), node(ADPOINT)], en::b_start),
    rr("moded_comienzos", MODED, &[word("comienzos"), node(DE), node(ADPOINT)], en::b_start),
    rr("moded_mediados", MODED, &[word("mediados"), node(DE), node(ADPOINT)], en::b_mid),
    rr("moded_medianos", MODED, &[word("medianos"), node(DE), node(ADPOINT)], en::b_mid),
    rr("moded_finales", MODED, &[word("finales"), node(DE), node(ADPOINT)], en::b_end),
    rr("moded_ultimos", MODED, &[word("ultimos"), node(DE), node(ADPOINT)], en::b_end),
    rr("moded_final", MODED, &[word("final"), node(DE), node(ADPOINT)], en::b_end),
    rr("moded_fin", MODED, &[word("fin"), node(DE), node(ADPOINT)], |v, c| not_weekend(c).then(|| en::b_end(v, c))?),
    rr("moded_al_final", MODED, &[word("al"), word("final"), node(DE), node(ADPOINT)], en::b_end_of_day_date),
    rr("moded_al_fin", MODED, &[word("al"), word("fin"), node(DE), node(ADPOINT)], en::b_end_of_day_date),
    rr("moded_mas_tarde", MODED, &[word("mas"), word("tarde"), node(DPOINT)], en::b_later),
    rr("moded_mas_temprano", MODED, &[word("mas"), word("temprano"), node(DPOINT)], en::b_earlier),
    rr("moded_mas_temprano_de", MODED, &[word("mas"), word("temprano"), node(DE), node(ADPOINT)], en::b_earlier),
    rr("moded_mas_tarde_en", MODED, &[word("mas"), word("tarde"), word("en"), node(ART), node(UNIT)], |v, c| {
        en::b_later_in_the(&v[1..], c)
    }),
    rr("moded_mas_temprano_en", MODED, &[word("mas"), word("temprano"), word("en"), node(ART), node(UNIT)], |v, c| {
        en::b_earlier_in_the(&v[1..], c)
    }),
    rr("moded_principios_unit", MODED, &[word("principios"), node(DE), node(UNIT)], b_start_of_unit),
    rr("moded_inicio_unit", MODED, &[word("inicio"), node(DE), node(UNIT)], b_start_of_unit),
    rr("moded_comienzos_unit", MODED, &[word("comienzos"), node(DE), node(UNIT)], b_start_of_unit),
    rr("moded_fin_unit", MODED, &[word("fin"), node(DE), node(UNIT)], |v, c| {
        not_weekend(c).then(|| b_end_of_unit(v, c))?
    }),
    rr("moded_final_unit", MODED, &[word("final"), node(DE), node(UNIT)], b_end_of_unit),
    rr("moded_finales_unit", MODED, &[word("finales"), node(DE), node(UNIT)], b_end_of_unit),
    rr("moded_final_de_la_unit", MODED, &[word("final"), node(DE), node(ART), node(UNIT)], b_end_of_unit),
    rr("moded_end_of_day", MODED, &[word("al"), word("final"), word("del"), word("dia")], en::b_end_of_day),
    rr(
        "moded_end_of_day_date",
        MODED,
        &[word("al"), word("final"), word("del"), word("dia"), node(ADPOINT)],
        en::b_end_of_day_date,
    ),
    rr(
        "moded_end_of_day_de_date",
        MODED,
        &[word("al"), word("final"), word("del"), word("dia"), node(DE), node(ADPOINT)],
        en::b_end_of_day_date,
    ),
    rr("moded_fin_de_dia", MODED, &[word("fin"), word("de"), word("dia")], en::b_end_of_day),
    rr("moded_el_fin_de_dia", MODED, &[word("el"), word("fin"), word("de"), word("dia")], en::b_end_of_day),
];
