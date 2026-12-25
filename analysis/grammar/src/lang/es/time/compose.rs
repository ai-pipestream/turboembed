//! Dates with times of day: `mañana a las 8:00 a.m.`, `el viernes a las
//! 5`, `13:00 28 de febrero de 2013`, `siete del 15`, `esta tarde`,
//! `mañana por la noche`, `anoche a las 8`; the present (`ahora`); and
//! points moved by a duration: `en 5 minutos`, `hace 30 minutos`, `dos
//! días después de hoy`.

use turbo_analysis_layers::{Modifier, TimeGrain};

use crate::engine::{Ctx, Grammar, Item, Kind, Rule, node, opt_word, word};
use crate::lang::en::time::compared::{after, before};
use crate::lang::en::time::compose as en;
use crate::lang::en::time::{clock_of, date_of, plain, r, term};
use crate::time::TimeValue;
use crate::time::spec::{DateSpec, Part, TimeOfDay, YearRef};
use crate::value::Value;

use super::day_period::{described_month, month_has, named_month, names_follow, period_after};
use super::lexicon::LAST_NIGHT;
use super::{
    ADPOINT, ART, BARE, CLOCK, DATE, DAYWORD, DE, DT, DTP, DUR, HOL, HOUR_ART, MDAY, MODED, MONTHD, PART, PARTD,
    PERIOD, RELW, SHIFT_LENGTH, after_article,
};

/// A clock said with `las` or `la` before it, which an hour needs.
fn clock_said(c: &Ctx<'_>, v: &Value, bare_first: bool) -> Option<()> {
    clock_of(c, v)?;
    (!bare_first || after_article(c)).then_some(())
}

/// Whether `v` is a clock, `ahora` or a point already moved, which the
/// rules for a plain day do not take.
fn moved_or_clock(c: &Ctx<'_>, v: &Value) -> bool {
    plain(c, v).is_some_and(|p| p.time != TimeOfDay::None || !p.shift.is_zero())
}

/// The words that join the two ends of a Spanish range.
const TO: &[&str] = &["a", "al", "hasta", "-", "\u{2013}", "~"];

/// Whether the match opens on the last part of a longer length, after an
/// amount, a unit and `y` or `e`: `3 horas` in `1 día y 3 horas` and in
/// `un día y 3 horas`. The whole length keeps its own reading, so the
/// tail moves nothing. A unit with no joining word ends a phrase of its
/// own (`semana 3 días después de hoy`), and so does a unit with no
/// amount (`semana y 3 días después de hoy`). A tail with no exact length
/// still tries its move (`1,5 años` in `1 mes y 1,5 años después de
/// hoy`): no move reads it, so the whole phrase stays free text, as it
/// does alone.
fn opens_inside_a_length(c: &Ctx<'_>) -> bool {
    let Some(join) = c.before().filter(|&i| matches!(c.word(i), "y" | "e")) else { return false };
    let Some(unit) = join.checked_sub(1) else { return false };
    let amount = |i: usize| crate::lang::es::counts(c, i) || matches!(c.word(i), "medio" | "media");
    super::SPANISH_TIMES.lexicon().lookup(c.word(unit)).iter().any(|e| e.dim == super::UNIT)
        && unit.checked_sub(1).is_some_and(amount)
}

/// `N después de <punto>` and `N a partir de <punto>`, unless the point
/// starts a range: `3 horas después de las 5 hasta las 7` keeps its
/// length and its bounds.
fn b_moved_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (!opens_inside_a_length(c) || crate::lang::en::time::range::has_no_exact_length(v, c))
        .then(|| crate::lang::en::time::range::moved_after(v, c, TO))?
}

/// `N antes de <punto>`.
fn b_moved_before(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (!opens_inside_a_length(c) || crate::lang::en::time::range::has_no_exact_length(v, c))
        .then(|| crate::lang::en::time::range::moved_before(v, c, TO))?
}

/// `N desde <punto>` moves as `después de` and `a partir de` do. `desde`
/// also opens a range, so every move gives way to a connector after the
/// point, a move in whole days too: `3 días desde hoy hasta el viernes`
/// is a length and a range. `dentro de 3 días desde mañana` keeps its
/// window and its bound as well. A length with no span from a day (`1,5
/// meses`) moves nothing, so `menos de 1,5 meses desde 2026-07-01` keeps
/// its length, its head and its bound, as it did before `desde` moved.
fn b_moved_since(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let range = crate::lang::en::time::range::after_within(c) || c.after().is_some_and(|i| TO.contains(&c.word(i)));
    if range || !crate::lang::en::time::range::has_span(c, &v[0]) {
        return None;
    }
    b_moved_after(v, c)
}

/// Whether the match says `del`, which names a day: `a las 6 del 15`.
fn names_day(c: &Ctx<'_>) -> bool {
    (c.start..c.end).any(|i| c.word(i) == "del")
}

/// Whether the clock before `del` is an hour with its unit: `18 horas
/// del 15`.
fn hour_unit_said(c: &Ctx<'_>) -> bool {
    (c.start + 1..c.end).find(|&i| c.word(i) == "del").is_some_and(|i| matches!(c.word(i - 1), "h" | "hora" | "horas"))
}

/// Whether a number before lexeme `i` counts the days of a week or a
/// year, not of a month: `3 de la próxima semana`, `15 del año pasado`,
/// `15 del próximo año`, `15 del año 2025`. Words that describe the week
/// or the year may stand before it: `3 de la muy próxima semana`, `15 del
/// ya pasado año`.
fn of_week_or_year(c: &Ctx<'_>, i: usize) -> bool {
    let any = |to: usize, word: &str| (i + 1..=to).any(|k| k < c.lexed.len() && c.word(k) == word);
    let described = |unit: &str| period_after(c, i).is_some_and(|k| c.word(k) == unit);
    i < c.lexed.len()
        && (c.word(i) == "de" && any(i + 3, "semana")
            || matches!(c.word(i), "de" | "del") && any(i + 2, "año")
            || described("semana")
            || described("año"))
}

/// `de este año`, `del año actual`, `de este mismo año`: the year that
/// holds the next such day.
fn of_this_year(c: &Ctx<'_>, i: usize) -> bool {
    i + 2 < c.lexed.len()
        && (c.word(i + 1) == "este" && period_after(c, i).is_some_and(|k| c.word(k) == "año")
            || c.word(i + 1) == "año" && matches!(c.word(i + 2), "actual" | "en"))
}

/// Whether a month named from the reference, or a year in figures, follows
/// at lexeme `i`: `del mes pasado`, `de este mes`, `de 2025`.
fn of_named_month_or_year(c: &Ctx<'_>, i: usize) -> bool {
    let word = |k: usize| if k < c.lexed.len() { c.word(k) } else { "" };
    let year = word(i + 1).len() == 4 && word(i + 1).bytes().all(|b| b.is_ascii_digit());
    matches!(word(i), "de" | "del")
        && (year || word(i + 1) == "mes" || word(i + 2) == "mes" && !matches!(word(i + 1), "cada" | "un" | "otro"))
}

/// Whether the hour goes on to a numbered day that makes no date with it
/// (`18 horas del 3 de la semana`, `18 horas del 1º del próximo año`). The
/// day counts no hours either.
pub(super) fn numbered_day_apart(c: &Ctx<'_>) -> bool {
    c.after().is_some_and(|del| {
        // An ordinal's suffix is glued to its digits: `1º`, `1.º`, `1er`.
        let suffix = (del + 2..c.lexed.len()).take_while(|&i| c.lexeme(i).glued).count();
        c.word(del) == "del"
            && del + 1 < c.lexed.len()
            && (c.lexeme(del + 1).kind == Kind::Numeral || super::counted_number(c, del + 1))
            && of_week_or_year(c, del + 2 + suffix)
    })
}

/// Whether the words after the day say which month, week or year it is
/// counted in, so that the clock and the day alone would name another date.
fn day_stands_apart(c: &Ctx<'_>) -> bool {
    let hours = hour_unit_said(c);
    c.after().is_some_and(|a| of_week_or_year(c, a) && !of_this_year(c, a) || !hours && of_named_month_or_year(c, a))
}

/// `siete del 15`, `6:30 del quince`: an hour of a day of the month.
/// A digit, ordinal, or spelled cardinal after a bare `de` (`a las 6 de una
/// cirugía`, `de dos dosis`, `de 15 dosis`) counts something; only `del`
/// names the day.
fn b_clock_of_day(v: &[Value], c: &Ctx<'_>, bare_first: bool) -> Option<Value> {
    clock_said(c, &v[0], bare_first)?;
    let day = u8::try_from(term(v.last()?).0).ok()?;
    // `9 del 3 del muy próximo mes`, `9 del 3 del caluroso mes de agosto`:
    // the day of the month that is named, where the month has it.
    let after = c.after().filter(|_| names_day(c));
    if let Some(months) = after.and_then(|a| described_month(c, a)) {
        let date = crate::lang::en::time::emit_date(c, DateSpec::RelMonthDayIfAny { months, day })?;
        return en::b_clock_date(&[v[0], date], c);
    }
    let named = after.and_then(|a| named_month(c, a));
    if let Some((month, year)) = named.filter(|&(m, y)| month_has(m, day, y)) {
        let year = year.map_or(YearRef::Any, YearRef::Abs);
        return en::at(c, DateSpec::Cal { year, month, day, weekday: 0 }, clock_of(c, &v[0])?);
    }
    // A named month without the day leaves the day of an open month.
    (names_day(c) && (named.is_some() || !day_stands_apart(c))).then_some(())?;
    let date = DateSpec::Cal { year: YearRef::Any, month: 0, day, weekday: 0 };
    en::at(c, date, clock_of(c, &v[0])?)
}

/// `las 6 del 1 de este mes`: an hour of a day of the month named by
/// `este`, `próximo` or `pasado`.
fn b_clock_of_day_this_month(v: &[Value], c: &Ctx<'_>, bare_first: bool) -> Option<Value> {
    clock_said(c, &v[0], bare_first)?;
    let date = crate::lang::en::time::date::b_rel_month_day(&[v[1], v[3]], c)?;
    en::b_clock_date(&[v[0], date], c)
}

/// `9 del 3 del mes de mayo`, `9 del 3 del mes de mayo de 2025`: an hour
/// of a day of the month that is named, as `9 del 3 de mayo` is.
fn b_clock_of_day_named_month(v: &[Value], c: &Ctx<'_>, bare_first: bool) -> Option<Value> {
    clock_said(c, &v[0], bare_first)?;
    let (year, crate::time::spec::MonthRef::Abs(month)) = crate::lang::en::time::date::month_of(c, &v[2])? else {
        return None;
    };
    let day = u8::try_from(term(&v[1]).0).ok()?;
    let stated = if let YearRef::Abs(y) = year { Some(y) } else { None };
    // The longest month is the one meant: `febrero de 2025`, not its `febrero`.
    (month_has(month, day, stated) && !names_follow(c, c.end)).then_some(())?;
    en::at(c, DateSpec::Cal { year, month, day, weekday: 0 }, clock_of(c, &v[0])?)
}

/// `9 del 15 del mes pasado`, `9 del 15 del mes que viene`, `9 del 15 del mes`.
fn b_clock_of_day_relative_month(v: &[Value], c: &Ctx<'_>, bare_first: bool) -> Option<Value> {
    clock_said(c, &v[0], bare_first)?;
    en::b_clock_date(&[v[0], day_of_relative_month(c, &v[1], &v[2])?], c)
}

/// `15 del mes pasado`: the day `day` of a month named from the reference.
pub(super) fn day_of_relative_month(c: &Ctx<'_>, day: &Value, month: &Value) -> Option<Value> {
    let (_, month) = crate::lang::en::time::date::month_of(c, month)?;
    let crate::time::spec::MonthRef::Rel(months) = month else { return None };
    let day = u8::try_from(term(day).0).ok()?;
    crate::lang::en::time::emit_date(c, DateSpec::RelMonthDay { months, day })
}

/// `6 de mayo`, `6 del 1º`: an hour of a date. A day with no month after a
/// bare `de` (`a las 6 de 1ª dosis`, `de 2º turno`) counts something, as in
/// [`b_clock_of_day`].
fn b_clock_de_date(v: &[Value], c: &Ctx<'_>, bare_first: bool) -> Option<Value> {
    clock_said(c, &v[0], bare_first)?;
    let day_alone = matches!(date_of(c, v.last()?)?, DateSpec::Cal { month: 0, day: 1.., .. });
    (!day_alone || names_day(c) && !day_stands_apart(c)).then_some(())?;
    en::b_clock_date(v, c)
}

fn b_bare_date(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    clock_said(c, &v[0], true)?;
    en::b_clock_date(v, c)
}

fn b_bare_dtp(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    clock_said(c, &v[0], true)?;
    en::b_clock_dtp(v, c)
}

/// `anoche`: last night.
fn b_last_night(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (term(&v[0]).1 == LAST_NIGHT)
        .then(|| en::day_part(c, DateSpec::Rel { grain: TimeGrain::Day, n: -1 }, Part::Night, Modifier::NONE))?
}

/// `esta noche`, `esta tarde`; `estas noches` recur.
fn b_rel_part(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::b_rel_part(v, c)
}

/// `este pasado mediodía`: this afternoon.
fn b_this_afternoon(_: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::day_part(c, en::today(), Part::Afternoon, Modifier::NONE)
}

fn b_late_this_afternoon(_: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::day_part(c, en::today(), Part::Afternoon, Modifier::portion(turbo_analysis_layers::Portion::End))
}

/// `la noche del 21 de septiembre`.
fn b_part_of_date(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let p = crate::lang::en::time::clock::part(&v[0])?;
    if term(&v[0]).1 & super::PLURAL != 0 {
        return None;
    }
    let d = date_of(c, v.last()?).filter(|d| d.is_day())?;
    en::day_part(c, d, p, Modifier::NONE)
}

fn b_ago(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::b_ago(&v[v.len() - 1..], c)
}

/// `mañana alrededor de las 10 de la mañana`: the date and clock, said
/// approximately, as `cerca de` is through `moded_date`.
fn b_date_around(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    crate::lang::en::time::range::b_approx(&[en::b_date_clock(v, c)?], c)
}

const fn rr(name: &'static str, dim: crate::engine::Dim, items: &'static [Item], build: crate::engine::Build) -> Rule {
    r(name, dim, 0, items, build)
}

pub(super) static RULES: &[Rule] = &[
    // A date and a clock time.
    rr("dt_date_clock", DT, &[node(DATE), opt_word(","), node(CLOCK)], en::b_date_clock),
    rr("dt_date_a_clock", DT, &[node(DATE), opt_word(","), word("a"), node(ART), node(CLOCK)], en::b_date_clock),
    rr("dt_date_a_bare", DT, &[node(DATE), opt_word(","), word("a"), node(HOUR_ART), node(BARE)], en::b_date_clock),
    rr("dt_date_around", DT, &[node(DATE), word("alrededor"), node(DE), node(ART), node(CLOCK)], b_date_around),
    rr(
        "dt_date_around_bare",
        DT,
        &[node(DATE), word("alrededor"), node(DE), node(HOUR_ART), node(BARE)],
        b_date_around,
    ),
    rr("dt_clock_date", DT, &[node(CLOCK), opt_word(","), node(DATE)], en::b_clock_date),
    rr("dt_clock_de_date", DT, &[node(CLOCK), node(DE), node(DATE)], |v, c| b_clock_de_date(v, c, false)),
    rr("dt_bare_de_date", DT, &[node(BARE), node(DE), node(DATE)], |v, c| b_clock_de_date(v, c, true)),
    // A numbered date can include the connector itself: a las 9 del día 3.
    rr("dt_bare_del_dia", DT, &[node(BARE), node(DATE)], |v, c| {
        if c.end - c.start < 4 || c.word(c.start + 1) != "del" || c.word(c.start + 2) != "dia" {
            return None;
        }
        b_bare_date(v, c)
    }),
    rr("dt_clock_el_date", DT, &[node(CLOCK), word("el"), node(DATE)], en::b_clock_date),
    rr(
        "dt_bare_del_day_this_month",
        DT,
        &[node(BARE), word("del"), node(MDAY), node(DE), node(RELW), word("mes")],
        |v, c| b_clock_of_day_this_month(v, c, true),
    ),
    rr(
        "dt_clock_del_day_this_month",
        DT,
        &[node(CLOCK), word("del"), node(MDAY), node(DE), node(RELW), word("mes")],
        |v, c| b_clock_of_day_this_month(v, c, false),
    ),
    rr(
        "dt_bare_del_day_relative_month",
        DT,
        &[node(BARE), word("del"), node(MDAY), word("del"), node(PERIOD)],
        |v, c| b_clock_of_day_relative_month(v, c, true),
    ),
    rr(
        "dt_clock_del_day_relative_month",
        DT,
        &[node(CLOCK), word("del"), node(MDAY), word("del"), node(PERIOD)],
        |v, c| b_clock_of_day_relative_month(v, c, false),
    ),
    rr(
        "dt_bare_del_day_named_month",
        DT,
        &[node(BARE), word("del"), node(MDAY), word("del"), word("mes"), word("de"), node(MONTHD)],
        |v, c| b_clock_of_day_named_month(v, c, true),
    ),
    rr(
        "dt_clock_del_day_named_month",
        DT,
        &[node(CLOCK), word("del"), node(MDAY), word("del"), word("mes"), word("de"), node(MONTHD)],
        |v, c| b_clock_of_day_named_month(v, c, false),
    ),
    rr("dt_bare_de_day", DT, &[node(BARE), node(DE), node(MDAY)], |v, c| b_clock_of_day(v, c, true)),
    rr("dt_clock_de_day", DT, &[node(CLOCK), node(DE), node(MDAY)], |v, c| b_clock_of_day(v, c, false)),
    // A clock in a day's part.
    rr("dt_dtp_clock", DT, &[node(DTP), opt_word(","), node(CLOCK)], en::b_dtp_clock),
    rr("dt_dtp_a_clock", DT, &[node(DTP), word("a"), node(ART), node(CLOCK)], en::b_dtp_clock),
    rr("dt_dtp_a_bare", DT, &[node(DTP), word("a"), node(HOUR_ART), node(BARE)], en::b_dtp_clock),
    rr("dt_clock_dtp", DT, &[node(CLOCK), opt_word(","), node(DTP)], en::b_clock_dtp),
    rr("dt_bare_dtp", DT, &[node(BARE), opt_word(","), node(DTP)], b_bare_dtp),
    rr("dt_bare_de_dtp", DT, &[node(BARE), node(DE), node(DTP)], b_bare_dtp),
    rr("dt_clock_de_dtp", DT, &[node(CLOCK), node(DE), node(DTP)], en::b_clock_dtp),
    // A day and a part of it.
    rr("dtp_date_part", DTP, &[node(DATE), node(PARTD)], en::b_date_part),
    rr("dtp_rel_part", DTP, &[node(RELW), node(PART)], b_rel_part),
    rr("dtp_part_of_date", DTP, &[node(PART), node(DE), node(DATE)], b_part_of_date),
    rr("dtp_anoche", DTP, &[node(DAYWORD)], b_last_night),
    rr("dtp_early_rel", DTP, &[word("temprano"), node(RELW), node(PART)], en::b_early_rel_part),
    rr("dtp_later_rel", DTP, &[word("mas"), word("tarde"), node(RELW), node(PART)], en::b_late_rel_part),
    rr("dtp_end_rel", DTP, &[word("fin"), node(DE), node(RELW), node(PART)], |v, c| en::b_late_rel_part(&v[1..], c)),
    rr("dtp_this_afternoon", DTP, &[word("este"), word("pasado"), word("mediodia")], b_this_afternoon),
    rr(
        "dtp_later_this_afternoon",
        DTP,
        &[word("mas"), word("tarde"), word("este"), word("pasado"), word("mediodia")],
        b_late_this_afternoon,
    ),
    // The present.
    rr("dt_now", DT, &[word("ahora")], en::b_now),
    rr("dt_right_now", DT, &[word("ahora"), word("mismo")], en::b_now),
    // Shifts.
    rr("dt_in", DT, &[word("en"), node(SHIFT_LENGTH)], en::b_in),
    rr("dt_ago", DT, &[word("hace"), node(SHIFT_LENGTH)], b_ago),
    rr("dt_later", DT, &[node(SHIFT_LENGTH), word("despues")], en::b_later),
    // `más tarde` moves a length stated in days or longer from now, as
    // `después` does (`3 días más tarde`); a clock length keeps main's
    // plain reading (`3 horas más tarde`), where `tarde` also names the
    // part of day.
    rr("dt_mas_tarde", DT, &[node(SHIFT_LENGTH), word("mas"), word("tarde")], |v, c| match c.time_of(&v[0]) {
        Some(TimeValue::Duration { length, .. }) if !length.parts().iter().any(|(unit, _)| unit.is_clock()) => {
            en::b_later(v, c)
        }
        _ => None,
    }),
    rr("dt_from_now", DT, &[node(SHIFT_LENGTH), word("a"), word("partir"), word("de"), word("ahora")], en::b_later),
    rr("dt_after", DT, &[node(SHIFT_LENGTH), word("despues"), node(DE), node(DATE)], b_moved_after),
    rr("dt_from", DT, &[node(SHIFT_LENGTH), word("a"), word("partir"), node(DE), node(DATE)], b_moved_after),
    rr("dt_since", DT, &[node(SHIFT_LENGTH), word("desde"), node(DATE)], b_moved_since),
    rr("dt_before", DT, &[node(SHIFT_LENGTH), word("antes"), node(DE), node(DATE)], b_moved_before),
    rr("dt_after_hol", DT, &[node(SHIFT_LENGTH), word("despues"), node(DE), node(HOL)], b_moved_after),
    rr("dt_after_hol_art", DT, &[node(SHIFT_LENGTH), word("despues"), node(DE), node(ART), node(HOL)], b_moved_after),
    rr("dt_before_hol", DT, &[node(SHIFT_LENGTH), word("antes"), node(DE), node(HOL)], b_moved_before),
    rr("dt_before_hol_art", DT, &[node(SHIFT_LENGTH), word("antes"), node(DE), node(ART), node(HOL)], b_moved_before),
    // `a partir de` moves a holiday forward as `después de` does: `3 días
    // a partir de navidad`.
    rr("dt_from_hol", DT, &[node(SHIFT_LENGTH), word("a"), word("partir"), node(DE), node(HOL)], b_moved_after),
    rr(
        "dt_from_hol_art",
        DT,
        &[node(SHIFT_LENGTH), word("a"), word("partir"), node(DE), node(ART), node(HOL)],
        b_moved_after,
    ),
    rr("dt_since_hol", DT, &[node(SHIFT_LENGTH), word("desde"), node(HOL)], b_moved_since),
    // A clock or a day already moved (`de las 5`, `de hace 2 días`); a
    // plain day or holiday is read by the rules above.
    rr("dt_after_point", DT, &[node(SHIFT_LENGTH), word("despues"), node(DE), node(ADPOINT)], |v, c| {
        moved_or_clock(c, v.last()?).then(|| b_moved_after(v, c))?
    }),
    rr("dt_before_point", DT, &[node(SHIFT_LENGTH), word("antes"), node(DE), node(ADPOINT)], |v, c| {
        moved_or_clock(c, v.last()?).then(|| b_moved_before(v, c))?
    }),
    rr("dt_from_point", DT, &[node(SHIFT_LENGTH), word("a"), word("partir"), node(DE), node(ADPOINT)], |v, c| {
        moved_or_clock(c, v.last()?).then(|| b_moved_after(v, c))?
    }),
    rr("dt_since_point", DT, &[node(SHIFT_LENGTH), word("desde"), node(ADPOINT)], |v, c| {
        moved_or_clock(c, v.last()?).then(|| b_moved_since(v, c))?
    }),
    rr("dt_in_since", DT, &[word("en"), node(SHIFT_LENGTH), word("desde"), node(ADPOINT)], b_moved_since),
];

/// The Spanish heads of the cue table, by the words the grammar reads
/// them as.
macro_rules! spanish_heads {
    ($rules:ident $(, $arg:literal)*) => {
        $rules!(
            $($arg,)*
            ["al", "menos"],
            ["no", "menos"],
            ["no", "menos", "de"],
            ["como", "minimo"],
            ["como", "maximo"],
            ["maximo", "de"],
            ["minimo", "de"],
            ["por", "lo", "menos"],
            ["un", "maximo", "de"],
            ["un", "minimo", "de"],
        )
    };
}

/// A comparator head bounds the move: `al menos 3 días después de hoy`.
pub(super) static HEADS: &[Rule] = spanish_heads!(before);
/// `hace al menos 3 días`: a head after `hace`.
pub(super) static HACE: &[Rule] = spanish_heads!(after, "hace", true);
/// `en al menos 3 días`: a head after `en`.
pub(super) static EN: &[Rule] = spanish_heads!(after, "en", false);

/// The English strict upper heads of the cue table, after the Spanish
/// move word: `hace under 3 días` reads the window `hace menos de
/// 3 días` reads, and `no under` meets it on the moved day, as `no
/// menos` does. The cue table states the inequality; the list only
/// says which word sequences may start such a match.
macro_rules! strict_uppers {
    ($move:literal, $past:literal) => {
        after!(
            $move,
            $past,
            ["under"],
            ["below"],
            ["fewer", "than"],
            ["lower", "than"],
            ["no", "under"],
            ["not", "under"],
            ["no", "below"],
            ["not", "below"],
            ["no", "fewer", "than"],
            ["not", "fewer", "than"],
            ["no", "lower", "than"],
            ["not", "lower", "than"],
        )
    };
}
/// `hace under 3 días`: a strict upper head after `hace`.
pub(super) static HACE_STRICT: &[Rule] = strict_uppers!("hace", true);
/// `en under 3 días`: a strict upper head after `en`.
pub(super) static EN_STRICT: &[Rule] = strict_uppers!("en", false);

/// `hace no más de 3 días`: the negated duration link after `hace`,
/// read as the negated head it states. Before a moved point the
/// duration rules read `más de 3 días`, so the link is read after the
/// move word only.
pub(super) static HACE_NEGATED: &[Rule] = after!("hace", true, ["no", "mas", "de"], ["no", "menos", "de"]);
/// `en no más de 3 días`: the negated link after `en`.
pub(super) static EN_NEGATED: &[Rule] = after!("en", false, ["no", "mas", "de"], ["no", "menos", "de"]);

/// The Spanish heads and the negated link before a length nothing moves:
/// `como máximo 3 días`, `no más de 3 días`.
pub(super) static LENGTHS: &[Rule] = crate::lang::en::time::compared::length::lengths!(
    negated: ["no", "mas", "de"],
        ["no", "menos", "de"];
    plain: ["al", "menos"],
        ["por", "lo", "menos"],
        ["como", "minimo"],
        ["minimo", "de"],
        ["un", "minimo", "de"],
        ["como", "maximo"],
        ["maximo", "de"],
        ["un", "maximo", "de"],
);
