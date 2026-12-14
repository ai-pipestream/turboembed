//! Ranges and modified readings: `de 2014 a 2018`, `entre el 1 de
//! diciembre y el 4 de febrero`, `de 1 a 7 de mayo`, `de las 5 a las 6 de
//! la tarde`, `lunes 8-9 a.m.`, `los próximos tres días`, `dentro de 9
//! meses`, `antes de 2018`, `a partir de mañana`, `a finales de 2000`,
//! `más tarde esta semana`, `alrededor de las 2 p.m.`.

use turbo_analysis_layers::{Portion, Relation, TimeGrain};

use crate::engine::{Build, Ctx, Item, Node, Rule, node, opt_glued_word, opt_word, word};
use crate::lang::en::time::date::unit_grain;
use crate::lang::en::time::range::{self as en, signed_bound};
use crate::lang::en::time::{date_of, emit_clock, r, term, tval};
use crate::time::spec::{Clock, DateSpec, Meridiem, Shown, TimeValue, YearRef};
use crate::value::Value;

use super::{
    ADPOINT, AMOUNT, ART, ATPOINT, BARE, CLOCK, DATE, DE, DIG, DPOINT, DT, DTP, DUR, HOL, LRANGE, MDAY, MODED, MONTH,
    MONTHD, PARTD, PERIOD, RANGE, RELW, TO, TPOINT, TRANGE, UNIT, YEAR,
};

/// Whether a promoting cue fronts a range over a fully invalid ISO
/// date: an approximate cue (`cerca de`, `alrededor de`) or a
/// since/start cue (`desde`, `a partir de`), reached through the
/// articles and `de`/`del`. The date never resolves, and keeping the
/// coarser fallback would match a whole year. A valid date, a partial
/// date, and a lenient day the calendar rolls (`2026-02-30`, a
/// day-grain point) are not this shape.
pub(super) fn cued_invalid_iso(ctx: &Ctx<'_>, node: &Node) -> bool {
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
        break word.eq_ignore_ascii_case("cerca")
            || word.eq_ignore_ascii_case("alrededor")
            || word.eq_ignore_ascii_case("desde")
            || (word.eq_ignore_ascii_case("partir") && at >= 2 && ctx.word(at - 2).eq_ignore_ascii_case("a"));
    };
    let relational = ctx.word(ctx.start).eq_ignore_ascii_case("desde")
        || (ctx.start >= 2
            && ctx.word(ctx.start - 1).eq_ignore_ascii_case("partir")
            && ctx.word(ctx.start - 2).eq_ignore_ascii_case("a"));
    if !cue && !relational {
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
/// that are time readings.
fn days_of(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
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

fn hour_unit(word: &str) -> bool {
    matches!(word, "hora" | "horas" | "h")
}

/// The article and unit make a range endpoint. Outside a range this
/// reading cannot turn `de las 9 horas de viaje` into a clock.
fn b_hour_bound(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if !matches!(c.word(c.start), "la" | "las")
        || !matches!(c.word(c.before()?), "de" | "desde" | "entre" | "a" | "hasta" | "y")
        || crate::lang::en::time::clock::dig_len(&v[1]) > 2
        || term(&v[1]).0 > 23
        || c.lexeme(c.end - 1).glued
        || part_follows(c)
        || super::same_line_half_past(c, c.end - 1)
    {
        return None;
    }
    let hour = term(&v[1]).0 as u8;
    // An end bound `las 2 horas` after `9 de la mañana` can still be
    // 14:00, as `las 2` is; the range reads it against its start.
    let end = matches!(c.word(c.before()?), "a" | "hasta" | "y");
    let padded = crate::lang::en::time::clock::dig_len(&v[1]) == 2 && hour < 10;
    let meridiem = if end && (1..=12).contains(&hour) && !padded { Meridiem::Unknown } else { Meridiem::Day };
    emit_clock(c, Clock::new(hour, 0, 0, Shown::Hour, meridiem)?)
}

/// `las 2 h de la tarde` is a clock with its part of the day, which the
/// clock rules read; an hour bound would leave the part to the range.
fn part_follows(c: &Ctx<'_>) -> bool {
    c.after().is_some_and(|de| part_at(c, de))
}

/// Whether `de la tarde` (or another part of the day) starts at `de`.
fn part_at(c: &Ctx<'_>, de: usize) -> bool {
    de + 2 < c.lexed.len()
        && c.word(de) == "de"
        && matches!(c.word(de + 1), "la" | "las")
        && matches!(c.word(de + 2), "mañana" | "manana" | "tarde" | "noche" | "madrugada")
}

/// A comparison or range cannot stop just before the unit in `las 9 horas`.
/// A lone bound after `desde` or `hasta` is still a clock (`hasta las 14
/// horas`), unless the other bound with its own unit is next to it.
fn unit_follows(c: &Ctx<'_>) -> bool {
    let Some(unit) = c.after().filter(|&i| hour_unit(c.word(i))) else { return false };
    // `las 2 h de la tarde` is read by the clock rules, as on its own.
    if part_at(c, unit + 1) {
        return false;
    }
    // `2h y media` is one half-past clock, or a duration when the hours
    // are counted. A bare `hasta las 2` must not outrank that reading.
    if super::same_line_half_past(c, unit) {
        return true;
    }
    // Only digits can be a bound with its unit, and only an hour is one
    // (`b_hour_bound`).
    let digits = |i: usize| (c.word(i).len() <= 2).then(|| c.word(i).parse::<u8>().ok()).flatten();
    if digits(unit - 1).is_none() {
        return false;
    }
    let hour = |i: usize| digits(i).is_some_and(|h| h <= 23);
    // Without an article no hour bound can take the unit in: `de 9 a 14 h`.
    let article = |i: usize| matches!(c.word(i), "la" | "las");
    if !article(c.start) && !c.before().is_some_and(article) {
        return false;
    }
    let Some(before) = c.before() else { return true };
    let Some(cue) = (if matches!(c.word(before), "la" | "las") { before.checked_sub(1) } else { Some(before) }) else {
        return true;
    };
    // The other bound only counts when the whole range is on one line,
    // where it can form (`paired`).
    let one_line = |from: usize, to: usize| {
        to < c.lexed.len()
            && (from..to).all(|i| {
                c.text[c.lexeme(i).end as usize..c.lexeme(i + 1).start as usize]
                    .chars()
                    .all(crate::time::comparison::horizontal_space)
            })
    };
    // The word after the unit joins the bounds; `y` does after `entre`.
    let joins = |and: bool| {
        unit + 1 < c.lexed.len() && (matches!(c.word(unit + 1), "a" | "hasta") || (and && c.word(unit + 1) == "y"))
    };
    match c.word(cue) {
        "desde" => {
            let join = unit + 1;
            let end = if join + 1 < c.lexed.len() && article(join + 1) { join + 2 } else { join + 1 };
            hour(unit - 1) && join < c.lexed.len() && matches!(c.word(join), "hasta" | "a") && one_line(cue, end)
        }
        // `desde las 9 horas hasta las 14 horas`: the start is a bound with
        // its unit, not a count of hours or a clock (`9 horas hasta las 14 horas`).
        "hasta" => {
            cue >= 4
                && hour_unit(c.word(cue - 1))
                && !c.lexeme(cue - 1).glued
                && hour(cue - 2)
                && article(cue - 3)
                && matches!(c.word(cue - 4), "de" | "desde" | "entre")
                && one_line(cue - 4, unit)
        }
        // The start of a range: its join comes after the unit.
        "de" | "entre" if hour(unit - 1) && joins(c.word(cue) == "entre") => true,
        // The end of a range: the start comes before the join.
        "a" | "y" if cue >= 1 && (hour_unit(c.word(cue - 1)) || hour(cue - 1)) => true,
        // After any other cue a lone bound is a clock as well (`antes de
        // las 19 h`), unless the words after the unit count its hours
        // (`después de las 9 horas de viaje`).
        _ => super::counted_after(c, unit),
    }
}

pub(super) fn both_hour_bounds(c: &Ctx<'_>) -> bool {
    let Some(start) = (c.start..c.end - 1).find(|&i| hour_unit(c.word(i))) else { return false };
    // Two joined units are clocks, never counts: `de 9h a 14h de verano`.
    hour_unit(c.word(c.end - 1)) && !(c.lexeme(start).glued && c.lexeme(c.end - 1).glued)
}

/// Whether a clock range says its bounds alike: `a las` in the middle
/// (`5 a las 7`) wants `las` or a `de` before the start, as in `de las 5
/// a las 7`; otherwise the `a las` starts a time of its own.
fn paired(c: &Ctx<'_>) -> bool {
    // Only a range whose start names its unit (`las 9 horas`) keeps to
    // one line.
    // That is the start bound: the unit comes before the word that joins
    // the bounds.
    let unit_bound = |i: usize| hour_unit(c.word(i)) && !c.lexeme(i).glued && matches!(c.word(i - 2), "la" | "las");
    let join = (c.start + 1..c.end).find(|&i| matches!(c.word(i), "a" | "hasta" | "y")).unwrap_or(c.end);
    if (c.start + 2..join).any(unit_bound) && !crate::time::comparison::horizontal_gaps(c, c.start) {
        return false;
    }
    if matches!(c.word(c.start), "las" | "la" | "de" | "desde" | "entre") || super::after_article(c) {
        return true;
    }
    !(c.start..c.end.saturating_sub(1)).any(|i| c.word(i) == "a" && matches!(c.word(i + 1), "las" | "la"))
}

fn b_trange(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    paired(c).then(|| en::b_trange(v, c))?
}

fn b_lrange(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    paired(c).then(|| en::b_lrange(v, c))?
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

const NO_LESS_AFTER: &[Item] =
    &[word("no"), opt_glued_word("-"), word("menos"), word("de"), node(DUR), word("despues"), node(DE), node(ADPOINT)];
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
    rr("tpoint_bare", TPOINT, &[node(BARE)], |v, c| (!unit_follows(c)).then(|| en::b_tpoint(v, c))?),
    rr("adpoint", ADPOINT, &[node(DPOINT)], en::b_point),
    rr("adpoint_art", ADPOINT, &[node(ART), node(DPOINT)], |v, c| en::b_point(&v[1..], c)),
    rr("adpoint_art_bare", ADPOINT, &[node(ART), node(BARE)], |v, c| {
        (!unit_follows(c)).then(|| en::b_point(&v[1..], c))?
    }),
    rr("atpoint", ATPOINT, &[node(TPOINT)], en::b_tpoint),
    rr("atpoint_art", ATPOINT, &[node(ART), node(TPOINT)], |v, c| en::b_tpoint(&v[1..], c)),
    rr("atpoint_hora", ATPOINT, &[node(ART), node(DIG), word("hora")], b_hour_bound),
    rr("atpoint_horas", ATPOINT, &[node(ART), node(DIG), word("horas")], b_hour_bound),
    rr("atpoint_h", ATPOINT, &[node(ART), node(DIG), word("h")], b_hour_bound),
    // Date ranges.
    rr("range", RANGE, &[node(DPOINT), node(TO), node(ADPOINT)], b_range),
    rr("range_de", RANGE, &[word("de"), node(ADPOINT), node(TO), node(ADPOINT)], b_range),
    rr("range_del", RANGE, &[word("del"), node(ADPOINT), node(TO), node(ADPOINT)], b_range),
    rr("range_desde", RANGE, &[word("desde"), node(ADPOINT), node(TO), node(ADPOINT)], b_range),
    rr("range_entre", RANGE, &[word("entre"), node(ADPOINT), word("y"), node(ADPOINT)], b_range),
    rr("range_entre_to", RANGE, &[word("entre"), node(ADPOINT), node(TO), node(ADPOINT)], b_range),
    rr("range_days_of", RANGE, &[node(MDAY), node(TO), node(MDAY), node(DE), node(DPOINT)], days_of),
    rr("range_de_days_of", RANGE, &[word("de"), node(MDAY), node(TO), node(MDAY), node(DE), node(DPOINT)], days_of),
    rr("range_del_days_of", RANGE, &[word("del"), node(MDAY), node(TO), node(MDAY), node(DE), node(DPOINT)], days_of),
    rr(
        "range_desde_days_of",
        RANGE,
        &[word("desde"), node(MDAY), node(TO), node(MDAY), node(DE), node(DPOINT)],
        days_of,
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
    // `menos de 3 días después de hoy` is the span from the point, as
    // in English, so `más de 3 días después` does not read alone.
    rr(
        "moded_more_after",
        MODED,
        &[word("mas"), word("de"), node(DUR), word("despues"), node(DE), node(ADPOINT)],
        en::b_more_after,
    ),
    rr(
        "moded_more_before",
        MODED,
        &[word("mas"), word("de"), node(DUR), word("antes"), node(DE), node(ADPOINT)],
        en::b_more_before,
    ),
    rr(
        "range_less_after",
        RANGE,
        &[word("menos"), word("de"), node(DUR), word("despues"), node(DE), node(ADPOINT)],
        en::b_less_after,
    ),
    rr("moded_posterior", MODED, &[word("posterior"), node(DE), node(ADPOINT)], en::b_after),
    rr("moded_posterior_a", MODED, &[word("posterior"), word("a"), node(ADPOINT)], en::b_after),
    rr("moded_posterior_al", MODED, &[word("posterior"), word("al"), node(ADPOINT)], en::b_after),
    rr("moded_anterior_al", MODED, &[word("anterior"), word("al"), node(ADPOINT)], en::b_before),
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
    rr("moded_ge_art_bare", MODED, &[word(">"), word("="), node(ART), node(BARE)], |v, c| {
        signed_bare(v, c, 2, en::b_since)
    }),
    rr("moded_ge_sym_art_bare", MODED, &[word("\u{2265}"), node(ART), node(BARE)], |v, c| {
        signed_bare(v, c, 1, en::b_since)
    }),
    rr("moded_ge_slant_art_bare", MODED, &[word("\u{2a7e}"), node(ART), node(BARE)], |v, c| {
        signed_bare(v, c, 1, en::b_since)
    }),
    rr("moded_le_art_bare", MODED, &[word("<"), word("="), node(ART), node(BARE)], |v, c| {
        signed_bare(v, c, 2, en::b_until)
    }),
    rr("moded_le_sym_art_bare", MODED, &[word("\u{2264}"), node(ART), node(BARE)], |v, c| {
        signed_bare(v, c, 1, en::b_until)
    }),
    rr("moded_le_slant_art_bare", MODED, &[word("\u{2a7d}"), node(ART), node(BARE)], |v, c| {
        signed_bare(v, c, 1, en::b_until)
    }),
    rr("moded_gt_art_bare", MODED, &[word(">"), node(ART), node(BARE)], |v, c| signed_bare(v, c, 1, en::b_after)),
    rr("moded_lt_art_bare", MODED, &[word("<"), node(ART), node(BARE)], |v, c| signed_bare(v, c, 1, en::b_before)),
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
