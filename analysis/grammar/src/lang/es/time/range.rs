//! Spanish date, clock and duration ranges, counted moves, and modified
//! readings such as `de 2014 a 2018` and `alrededor de las 2 p.m.`.

use turbo_analysis_layers::{Portion, Relation, TimeGrain};

use crate::engine::{Build, Ctx, Item, Rule, node, opt_word, word};
use crate::lang::en::time::date::unit_grain;
use crate::lang::en::time::range::{self as en, signed_bound, signed_gt_lt};
use crate::lang::en::time::{date_of, r, term, tval};
use crate::time::spec::{DateSpec, TimeValue, YearRef};
use crate::value::Value;

use super::{
    ADPOINT, AMOUNT, ART, ATPOINT, BARE, CLOCK, DATE, DE, DIG, DPOINT, DT, DTP, DUR, HOL, HOUR_ART, LRANGE, MDAY,
    MODED, MONTH, MONTHD, PARTD, PERIOD, RANGE, RELW, TO, TPOINT, TRANGE, UNIT, YEAR,
};

mod bare;
mod bounds;
mod clock_cue;
mod hour_bounds;
mod invalid_iso;

use bare::{b_bare_range, b_mday_point_range, b_point_mday_range};
pub(super) use bounds::{desde_range_reservation, tail_range_reservation};
pub(super) use clock_cue::takes_clock_cue;

pub(super) use hour_bounds::both_hour_bounds;
use hour_bounds::{b_hour_bound, b_lrange, b_trange, unit_follows};
pub(super) use invalid_iso::cued_invalid_iso;

mod counted;
mod signed;

fn b_declined_tail(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    use crate::engine::Grammar;
    en::declined_tail(v, c, super::SPANISH_TIMES.lexicon(), UNIT)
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

/// In `desde hoy hasta las 6` the day also supplies the start. A lone
/// `hoy hasta las 6` still modifies only the upper clock. A moved clock
/// uses the first reading of its hour, just as it does on its own.
fn b_day_until_clock(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    use crate::lang::en::time::{emit, plain};
    use crate::time::duration::{Duration, Unit};
    use crate::time::spec::{Clock, Meridiem, Point, Range, TimeOfDay};

    let date @ DateSpec::Rel { grain: TimeGrain::Day, .. } = date_of(c, &v[0])? else { return None };
    let Point { date: DateSpec::None, time: TimeOfDay::Clock(clock), shift } = plain(c, v.last()?)? else {
        return None;
    };
    if !shift.parts().iter().all(|(unit, _)| unit.is_clock()) {
        return None;
    }
    // Do not take a prefix of a clock with its own date, as in
    // `desde hoy hasta las 3 del lunes`.
    let hasta = (c.start + 2..c.end).find(|&i| c.word(i) == "hasta")?;
    if !super::bare_hour_stands(c)
        || c.nodes_at(hasta + 1, ADPOINT).any(|n| {
            let longer = Ctx { end: n.end as usize, ..*c };
            longer.end > c.end
                && plain(c, &n.value).is_some_and(|p| p.date != DateSpec::None)
                && !longer.has_paragraph_break()
                && !longer.has_skipped_address()
        })
    {
        return None;
    }
    let (hours, _) = clock.hours();
    let seconds = clock.seconds_at(hours[0]);
    let length = Duration::units(Unit::Second, seconds as i32)?.then(&shift)?;
    if length.millis() <= 0 {
        return None;
    }
    let midnight = Clock::new(0, 0, 0, clock.shown, Meridiem::Day)?;
    let start = Point { time: TimeOfDay::Clock(midnight), ..Point::date(date) };
    emit(c, TimeValue::range(Range::For { start, length }))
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

/// `entre [el] 1 y [el] 3 de julio`. A spelled `treinta` with `y` and a
/// unit word, no article between, is one number: `treinta y uno` is the
/// 31st and `treinta y dos` is no day, never the 30th and another day.
fn entre_days_of(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let first = c.start + 1 + usize::from(c.word(c.start + 1) == "el");
    let unit = matches!(
        c.word(first + 2),
        "uno" | "un" | "una" | "dos" | "tres" | "cuatro" | "cinco" | "seis" | "siete" | "ocho" | "nueve"
    );
    if term(&v[0]).0 == 30 && c.word(first) == "treinta" && unit {
        return None;
    }
    let range = days_of(v, c)?;
    // Days that descend in one month build no `entre` range when either
    // day takes an article or the last is `uno` after `y`, so the last
    // day keeps its own reading: `entre 31 y el 2 de julio` reads `2 de
    // julio`, and `entre 30 y uno de julio` reads as `entre el 30 y el 1
    // de julio` does. Any other descending pair (`entre 31 y 2 de julio`,
    // `entre 31 y dos de julio`) is the range the query refuses whole.
    // The yearless February 29 pairing is no descent.
    let article =
        c.word(c.start + 1) == "el" || (c.start + 1..c.end - 1).any(|i| c.word(i) == "y" && c.word(i + 1) == "el");
    let uno = (c.start + 1..c.end.saturating_sub(2)).any(|i| {
        c.word(i) == "y" && matches!(c.word(i + 1), "uno" | "un" | "una") && matches!(c.word(i + 2), "de" | "del")
    });
    use crate::time::day_pair::{BackwardsDays, backwards_days};
    // A year the grammar attaches to the month belongs to the date
    // (`de febrero de 2032`, `de febrero, 2032`, `de febrero en 2032`), so
    // a yearless leap pairing that stops short of it builds nothing either
    // and the year stays on the last day. A number the month does not take
    // as its year (`de febrero 10 kg`, `de febrero 12:30`) leaves the
    // pairing alone.
    let year_follows = || {
        let dated = |n: &crate::engine::Node| {
            matches!(c.time_of(&n.value), Some(TimeValue::Point { point, .. })
                if matches!(point.date, DateSpec::Cal { year: YearRef::Abs(_) | YearRef::Short(_), .. }))
        };
        (c.start + 1..c.end).any(|p| {
            c.nodes_at(p, MONTHD).any(|n| n.end as usize == c.end)
                && c.nodes_at(p, MONTHD).any(|n| n.end as usize > c.end && dated(n))
        })
    };
    let descends = match tval(c, &range).and_then(backwards_days) {
        Some(BackwardsDays::Inverted(_)) => true,
        Some(BackwardsDays::Leap) => year_follows(),
        None => false,
    };
    if descends && (article || uno) {
        return None;
    }
    Some(range)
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
    if let (
        Some(DateSpec::Cal { year: YearRef::Any, day: 1.., .. }),
        Some(DateSpec::Cal { month: 0, day: 0, weekday: 0, .. }),
    ) = (a, b)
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

const HEADS: en::Heads = en::Heads {
    joins: &["a", "al", "hasta", "-", "\u{2013}"],
    nouns: &[
        "principios",
        "comienzos",
        "inicios",
        "inicio",
        "mediados",
        "medianos",
        "finales",
        "fines",
        "fin",
        "final",
        "ultimos",
    ],
    links: &["de", "del", "el", "la"],
    bounds: &["antes", "hasta", "despues", "desde", "partir", "tardar", "tarde"],
};

/// `2016 o anterior`, `mañana o antes`: the suffix stays on the line of
/// its point and ends the clause, and leaves a range or a portion whole
/// (`del 1 al 5 de julio`, `finales de julio`).
fn b_o_anterior(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if !crate::time::comparison::horizontal_gaps(c, c.start)
        || c.after().is_some_and(|a| c.lexeme(a).kind != crate::engine::Kind::Punct)
    {
        return None;
    }
    en::until_first(v, c, &HEADS)
}

const fn rr(name: &'static str, dim: crate::engine::Dim, items: &'static [Item], build: crate::engine::Build) -> Rule {
    r(name, dim, 0, items, build)
}

const COMENZANDO: &[Item] = &[word("comenzando"), opt_word("el"), node(ADPOINT)];
const EMPEZANDO: &[Item] = &[word("empezando"), opt_word("el"), node(ADPOINT)];

const fn starting_rules(build: Build) -> [Rule; 2] {
    [rr("moded_comenzando", MODED, COMENZANDO, build), rr("moded_empezando", MODED, EMPEZANDO, build)]
}

const COMPAT_STARTING: [Rule; 2] = starting_rules(en::b_after);
const QUERY_STARTING: [Rule; 2] = starting_rules(en::b_since);

/// Keep rule order identical for both consumers; only the starting builders and `hasta` differ.
/// The signed bounds open the rules after the starting ones.
pub(super) fn rule_parts(query: bool) -> [&'static [Rule]; 3] {
    static BEFORE: std::sync::OnceLock<Vec<Rule>> = std::sync::OnceLock::new();
    static BEFORE_QUERY: std::sync::OnceLock<Vec<Rule>> = std::sync::OnceLock::new();
    static AFTER: std::sync::OnceLock<Vec<Rule>> = std::sync::OnceLock::new();
    let (before, starting) = if query {
        (
            crate::lang::concat_rules(
                &BEFORE_QUERY,
                &[BEFORE_COUNTED, counted::RULES, AFTER_COUNTED, bounds::query_rules()],
            ),
            &QUERY_STARTING[..],
        )
    } else {
        (
            crate::lang::concat_rules(&BEFORE, &[BEFORE_COUNTED, counted::RULES, AFTER_COUNTED, bounds::RULES]),
            &COMPAT_STARTING[..],
        )
    };
    [before, starting, crate::lang::concat_rules(&AFTER, &[signed::RULES, AFTER_STARTING])]
}

static BEFORE_COUNTED: &[Rule] = &[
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
    // A dotted clock with no article takes its cue the way `después de
    // 15:30` does: `después de 3.30`, `hasta 3.30`. Only a dotted raw
    // reaches here as a clock; a plain decimal reaches no reading, since
    // a DPOINT stands only in a range or after a cue, and only where
    // the figure ends its phrase (`desde 3.30 euros` is a price). After
    // an article the dotted hour stays on the bare path, which asks where
    // the clause ends (`> las 15.00 personas` counts, as that rule already
    // holds), and a masculine article keeps its named-clock reading only.
    rr("dpoint_dot", DPOINT, &[node(BARE)], |v, c| {
        if !c.raw(c.start).contains('.')
            || c.before().is_some_and(|p| matches!(c.word(p), "el" | "los" | "del" | "al" | "la" | "las"))
            || !super::phrase_end::dotted_point_stands(c)
        {
            return None;
        }
        en::b_point(v, c)
    }),
    rr("dpoint_clock", DPOINT, &[node(CLOCK)], en::b_point),
    rr("dpoint_partd", DPOINT, &[node(PARTD)], en::b_point),
    rr("dpoint_edge", DPOINT, &[node(MODED)], en::b_edge_point),
    rr("range_moded", RANGE, &[node(MODED)], en::b_range_moded),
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
    // `hasta el mes de octubre` keeps its cue on October. Bare `el mes
    // de octubre` still reads `octubre` alone: ADPOINT never stands out.
    rr("adpoint_mes_de", ADPOINT, &[word("el"), word("mes"), word("de"), node(MONTHD)], en::b_point),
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
    rr("atpoint_hrs", ATPOINT, &[node(ART), node(DIG), word("hrs")], b_hour_bound),
    rr("atpoint_hs", ATPOINT, &[node(ART), node(DIG), word("hs")], b_hour_bound),
    // Date ranges.
    rr("range", RANGE, &[node(DPOINT), node(TO), node(ADPOINT)], b_bare_range),
    // A bare day beside a full date: `del 5 al 15/06`, `del 15/06 al 31`.
    rr("range_mday_point", RANGE, &[node(MDAY), node(TO), node(ADPOINT)], b_mday_point_range),
    rr("range_point_mday", RANGE, &[node(DPOINT), node(TO), node(MDAY)], b_point_mday_range),
    rr("range_de_mday_point", RANGE, &[word("de"), node(MDAY), node(TO), node(ADPOINT)], b_mday_point_range),
    rr("range_de_point_mday", RANGE, &[word("de"), node(DPOINT), node(TO), node(MDAY)], b_point_mday_range),
    rr("range_del_mday_point", RANGE, &[word("del"), node(MDAY), node(TO), node(ADPOINT)], b_mday_point_range),
    rr("range_del_point_mday", RANGE, &[word("del"), node(DPOINT), node(TO), node(MDAY)], b_point_mday_range),
    rr("range_desde_mday_point", RANGE, &[word("desde"), node(MDAY), node(TO), node(ADPOINT)], b_mday_point_range),
    rr("range_desde_point_mday", RANGE, &[word("desde"), node(DPOINT), node(TO), node(MDAY)], b_point_mday_range),
    rr("range_de", RANGE, &[word("de"), node(ADPOINT), node(TO), node(ADPOINT)], b_range),
    rr("range_del", RANGE, &[word("del"), node(ADPOINT), node(TO), node(ADPOINT)], b_range),
    rr("range_day_until_clock", RANGE, &[word("desde"), node(DATE), word("hasta"), node(ADPOINT)], b_day_until_clock),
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
    // Either day may take its article: `entre el 1 y el 3 de julio`.
    rr(
        "range_entre_days_of",
        RANGE,
        &[word("entre"), opt_word("el"), node(MDAY), word("y"), opt_word("el"), node(MDAY), node(DE), node(DPOINT)],
        entre_days_of,
    ),
    // `desde el 1 al 3 de julio`: the first day takes its article, and the
    // second may take one after `hasta`.
    rr(
        "range_desde_el_days_of",
        RANGE,
        &[word("desde"), word("el"), node(MDAY), node(TO), opt_word("el"), node(MDAY), node(DE), node(DPOINT)],
        days_of,
    ),
    rr("range_month_days", RANGE, &[node(MONTH), node(MDAY), node(TO), node(MDAY)], en::b_month_days),
    rr(
        "range_month_days_year",
        RANGE,
        &[node(MONTH), node(MDAY), node(TO), node(MDAY), opt_word(","), node(YEAR)],
        en::b_month_days,
    ),
];

static AFTER_COUNTED: &[Rule] = &[
    // Clock ranges.
    rr("trange", TRANGE, &[node(TPOINT), node(TO), node(ATPOINT)], b_trange),
    rr("trange_de", TRANGE, &[word("de"), node(ATPOINT), node(TO), node(ATPOINT)], b_trange),
    rr("trange_desde", TRANGE, &[word("desde"), node(ATPOINT), node(TO), node(ATPOINT)], b_trange),
    rr(
        "trange_a_partir",
        TRANGE,
        &[word("a"), word("partir"), node(DE), node(ATPOINT), node(TO), node(ATPOINT)],
        |v, c| b_trange(&v[1..], c),
    ),
    rr("trange_entre", TRANGE, &[word("entre"), node(ATPOINT), word("y"), node(ATPOINT)], b_trange),
    rr("trange_entre_to", TRANGE, &[word("entre"), node(ATPOINT), node(TO), node(ATPOINT)], b_trange),
    rr("lrange", LRANGE, &[node(TPOINT), node(TO), node(ATPOINT)], b_lrange),
    rr("lrange_de", LRANGE, &[word("de"), node(ATPOINT), node(TO), node(ATPOINT)], b_lrange),
    rr("lrange_desde", LRANGE, &[word("desde"), node(ATPOINT), node(TO), node(ATPOINT)], b_lrange),
    rr(
        "lrange_a_partir",
        LRANGE,
        &[word("a"), word("partir"), node(DE), node(ATPOINT), node(TO), node(ATPOINT)],
        |v, c| b_lrange(&v[1..], c),
    ),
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
];

static AFTER_STARTING: &[Rule] = &[
    rr("moded_y_mas_tarde", MODED, &[node(DPOINT), word("y"), word("mas"), word("tarde")], en::b_since_after),
    rr("moded_o_mas_tarde", MODED, &[node(DPOINT), word("o"), word("mas"), word("tarde")], en::b_since_after),
    rr("moded_y_despues", MODED, &[node(DPOINT), word("y"), word("despues")], en::b_since_after),
    rr("moded_o_despues", MODED, &[node(DPOINT), word("o"), word("despues")], en::b_since_after),
    rr("moded_o_posterior", MODED, &[node(DPOINT), word("o"), word("posterior")], en::b_since_after),
    rr("moded_o_anterior", MODED, &[node(DPOINT), word("o"), word("anterior")], b_o_anterior),
    rr("moded_o_antes", MODED, &[node(DPOINT), word("o"), word("antes")], b_o_anterior),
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
    // The tail of a declined `dentro de` conjunction goes with it.
    rr(
        "range_within_declined_from",
        RANGE,
        &[node(RANGE), opt_word(","), word("desde"), node(ADPOINT)],
        b_declined_tail,
    ),
    rr(
        "range_within_declined_from_partir",
        RANGE,
        &[node(RANGE), opt_word(","), word("a"), word("partir"), word("de"), node(ADPOINT)],
        b_declined_tail,
    ),
    rr("range_within_declined_and", RANGE, &[node(RANGE), opt_word(","), word("y"), node(DUR)], b_declined_tail),
];

/// Spanish relation words that bound an extended timestamp, which
/// [`crate::time::iso`] reads outside the chart: `antes de`, also
/// written `antes del`, as the chart's `moded_antes` reads it before a
/// point (#4730). A `no` before the phrase leaves the timestamp
/// unsigned.
pub(crate) static ISO_RELATIONS: &[(&[&str], Relation)] =
    &[(&["antes", "de"], Relation::Before), (&["antes", "del"], Relation::Before)];
