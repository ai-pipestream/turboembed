//! Dates with times of day: `morgen 8:00`, `vandaag om 9:00`, `20.30
//! vandaag`, `dinsdag in de ochtend`, `morgenavond`, `vanmiddag`, `deze
//! avond`, `afgelopen nacht om 8`; the present (`nu`); and points moved
//! by a duration: `over 5 minuten`, `een paar maanden geleden`, `twee
//! dagen na vandaag`.

use turbo_analysis_layers::{Modifier, TimeGrain};

use crate::engine::{Ctx, Grammar, Item, Rule, glued, node, opt_word, word};
use crate::lang::en::time::compose as en;
use crate::lang::en::time::lexicon::rel;
use crate::lang::en::time::{clock_of, r, term};
use crate::time::TimeValue;
use crate::time::spec::{DateSpec, Shown};
use crate::value::Value;

use super::{BARE, CLOCK, DATE, DPOINT, DT, DTP, DUR, GENITIVE, HOL, MODED, PART, PARTD, RELW, SHIFT_LENGTH};

pub(super) static COMPARISONS: &[Rule] = crate::lang::en::time::compared::before!(
    ["ten", "minste"],
    ["minstens"],
    ["minimaal"],
    ["ten", "hoogste"],
    ["hoogstens"],
    ["hooguit"],
    ["maximaal"],
);

/// The same heads and the negated comparisons before a length nothing
/// moves: `niet meer dan 3 dagen`, `hooguit 3 uur`.
pub(super) static LENGTHS: &[Rule] = crate::lang::en::time::compared::length::lengths!(
    negated: ["niet", "meer", "dan"],
        ["niet", "langer", "dan"],
        ["niet", "minder", "dan"],
        ["niet", "korter", "dan"];
    plain: ["ten", "minste"],
        ["minstens"],
        ["minimaal"],
        ["ten", "hoogste"],
        ["hoogstens"],
        ["hooguit"],
        ["maximaal"],
);

fn non_genitive_part(v: &Value) -> Option<crate::time::spec::Part> {
    (term(v).1 & GENITIVE == 0).then(|| en::single_part(v))?
}

/// A day and a part of it written as one word: `morgenavond`,
/// `maandagmiddag`, `maandagmorgen`.
fn b_date_glued_part(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::day_part(c, en::day_of(c, &v[0])?, non_genitive_part(&v[1])?, Modifier::NONE)
}

/// `vanavond`, `vanochtend`, `vanmorgen`: today's part.
fn b_today_part(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::day_part(c, en::today(), non_genitive_part(&v[0])?, Modifier::NONE)
}

/// `deze avond`, `deze morgen`, `komende avond`, `afgelopen nacht`.
fn b_rel_part(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (n, kind) = term(&v[0]);
    let n = match kind {
        rel::THIS => 0,
        rel::NEXT | rel::COMING | rel::UPCOMING | rel::LAST | rel::PAST => n,
        _ => return None,
    };
    let p = non_genitive_part(&v[1])?;
    en::day_part(c, DateSpec::Rel { grain: TimeGrain::Day, n: n as i16 }, p, Modifier::NONE)
}

/// An hour before a day's part written as one word or after a comma: `8
/// vanmorgen`, `10, vanavond`, not `gebouw 4 deze middag`.
fn b_bare_dtp(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let comma = c.word(c.start + 1) == ",";
    let from = if comma { c.start + 2 } else { c.start + 1 };
    let one_word = (from + 1..c.end).all(|i| c.lexeme(i).glued);
    (comma || one_word || clock_of(c, &v[0])?.shown != Shown::Hour).then(|| en::b_clock_dtp(v, c))?
}

const fn rr(name: &'static str, dim: crate::engine::Dim, items: &'static [Item], build: crate::engine::Build) -> Rule {
    r(name, dim, 0, items, build)
}

pub(super) static RULES: &[Rule] = &[
    // A date and a clock time.
    rr("dt_date_clock", DT, &[node(DATE), opt_word(","), node(CLOCK)], en::b_date_clock),
    rr("dt_date_at_clock", DT, &[node(DATE), opt_word(","), word("om"), node(CLOCK)], en::b_date_clock),
    rr("dt_date_at_bare", DT, &[node(DATE), opt_word(","), word("om"), node(BARE)], en::b_date_clock),
    rr("dt_date_around_clock", DT, &[node(DATE), word("rond"), node(CLOCK)], en::b_date_clock),
    rr("dt_date_around_bare", DT, &[node(DATE), word("rond"), node(BARE)], en::b_date_clock),
    rr("dt_date_dash_clock", DT, &[node(DATE), word("-"), node(CLOCK)], en::b_date_clock),
    rr("dt_date_bare", DT, &[node(DATE), node(BARE)], en::b_date_bare_minutes),
    rr("dt_clock_date", DT, &[node(CLOCK), opt_word(","), opt_word("op"), node(DATE)], en::b_clock_date),
    // A clock in a day's part.
    rr("dt_dtp_clock", DT, &[node(DTP), opt_word("om"), node(CLOCK)], en::b_dtp_clock),
    rr("dt_dtp_at_bare", DT, &[node(DTP), word("om"), node(BARE)], en::b_dtp_clock),
    rr("dt_dtp_around_clock", DT, &[node(DTP), word("rond"), node(CLOCK)], en::b_dtp_clock),
    rr("dt_dtp_around_bare", DT, &[node(DTP), word("rond"), node(BARE)], en::b_dtp_clock),
    rr("dt_clock_dtp", DT, &[node(CLOCK), opt_word(","), node(DTP)], en::b_clock_dtp),
    rr("dt_bare_dtp", DT, &[node(BARE), opt_word(","), node(DTP)], b_bare_dtp),
    // A day and a part of it.
    rr("dtp_date_part", DTP, &[node(DATE), node(PARTD)], en::b_date_part),
    rr("dtp_part_date", DTP, &[node(PARTD), opt_word("van"), node(DATE)], en::b_part_date),
    rr("dtp_date_glued_part", DTP, &[node(DATE), glued(PART)], b_date_glued_part),
    rr("dtp_today_part", DTP, &[word("van"), glued(PART)], b_today_part),
    rr("dtp_rel_part", DTP, &[node(RELW), node(PART)], b_rel_part),
    // The present.
    rr("dt_now", DT, &[word("nu")], en::b_now),
    rr("dt_right_now", DT, &[word("op"), word("dit"), word("moment")], en::b_now),
    rr("dt_currently", DT, &[word("momenteel")], en::b_now),
    // Shifts.
    rr("dt_in", DT, &[word("over"), node(DUR)], en::b_in),
    rr("dt_in_in", DT, &[word("in"), node(DUR)], en::b_in),
    rr("dt_later", DT, &[node(DUR), word("later")], en::b_later),
    // `daarna` moves a length stated in days or longer from now (`3
    // dagen daarna`); a clock length keeps its plain reading.
    rr("dt_daarna", DT, &[node(DUR), word("daarna")], |v, c| match c.time_of(&v[0]) {
        Some(TimeValue::Duration { length, .. }) if !length.parts().iter().any(|(unit, _)| unit.is_clock()) => {
            en::b_later(v, c)
        }
        _ => None,
    }),
    rr("dt_from_now", DT, &[node(DUR), word("vanaf"), word("nu")], en::b_later),
    rr("dt_ago", DT, &[node(DUR), word("geleden")], en::b_ago),
    rr("dt_zero_from_now", DT, &[node(SHIFT_LENGTH), word("vanaf"), word("nu")], en::b_later),
    rr("dt_zero_ago", DT, &[node(SHIFT_LENGTH), word("geleden")], en::b_ago),
    rr("dt_after", DT, &[node(DUR), word("na"), node(DATE)], b_moved_after),
    rr("dt_from", DT, &[node(DUR), word("vanaf"), node(DATE)], b_moved_after),
    rr("dt_counted_from", DT, &[node(DUR), word("gerekend"), word("vanaf"), node(DATE)], b_moved_after),
    rr("dt_before", DT, &[node(DUR), word("voor"), node(DATE)], b_moved_before),
    rr("dt_after_hol", DT, &[node(DUR), word("na"), node(HOL)], b_moved_after),
    rr("dt_before_hol", DT, &[node(DUR), word("voor"), node(HOL)], b_moved_before),
    rr("dt_from_hol", DT, &[node(DUR), word("vanaf"), node(HOL)], b_moved_from_holiday),
    rr("dt_after_dt", DT, &[node(DUR), word("na"), node(DT)], b_moved_after),
    rr("dt_before_dt", DT, &[node(DUR), word("voor"), node(DT)], b_moved_before),
    rr("dt_from_dt", DT, &[node(DUR), word("vanaf"), node(DT)], b_moved_after),
    rr("dt_after_clock", DT, &[node(DUR), word("na"), node(CLOCK)], b_moved_after),
    rr("dt_before_clock", DT, &[node(DUR), word("voor"), node(CLOCK)], b_moved_before),
    rr("dt_from_clock", DT, &[node(DUR), word("vanaf"), node(CLOCK)], b_moved_after),
    rr("dt_after_part", DT, &[node(DUR), word("na"), node(DPOINT)], |v, c| {
        en::part_of_day(c, v.last()?).then(|| b_moved_after(v, c))?
    }),
    rr("dt_before_part", DT, &[node(DUR), word("voor"), node(DPOINT)], |v, c| {
        en::part_of_day(c, v.last()?).then(|| b_moved_before(v, c))?
    }),
    rr("dt_from_part", DT, &[node(DUR), word("vanaf"), node(DPOINT)], |v, c| {
        en::part_of_day(c, v.last()?).then(|| b_moved_after(v, c))?
    }),
];

/// The words that join the two ends of a Dutch range; `t` starts `t/m`.
const TO: &[&str] = &["tot", "t", "-", "\u{2013}", "~"];

/// Whether the match opens on the last part of a longer Dutch length,
/// after an amount, a unit and any join the length rule `dur_sum` takes:
/// `en`, a comma, both, or nothing. That is `30 minuten` in `2 uur en 30
/// minuten`, `een uur en 30 minuten`, `2 uur 30 minuten`, `2 uur, 30
/// minuten` and `1 dag, 2 uur en 30 minuten`. The whole length keeps its
/// own reading, so the tail moves nothing and no part of the phrase
/// reads alone (`hooguit 2 uur` with `30 minuten na vandaag` is none of
/// it). A unit with no amount ends a phrase of its own (`week 3 dagen na
/// vandaag`), and so does a line break before the tail (`1 minuut en\n\n0,5
/// seconde na 17:00` is no compound length). A tail with no exact length
/// still tries its move, as in Spanish: no rule reads it, so the whole
/// phrase stays free text, as it does alone.
fn opens_inside_a_length(c: &Ctx<'_>) -> bool {
    let Some(mut unit) = c.before() else { return false };
    if c.word(unit) == "en" {
        let Some(before_en) = unit.checked_sub(1) else { return false };
        unit = before_en;
    }
    if c.is_punct(unit, ',') {
        let Some(before_comma) = unit.checked_sub(1) else { return false };
        unit = before_comma;
    }
    // A break before the tail ends the length (`1 minuut en\n\n0,5
    // seconde na 17:00` is no compound), and so does an address.
    if !(unit + 1..=c.start).all(|i| c.joins_previous(i)) {
        return false;
    }
    let amount = |i: usize| {
        c.lexeme(i).kind == crate::engine::Kind::Numeral
            || super::super::DUTCH.lexicon().lookup(c.word(i)).iter().any(|e| {
                matches!(
                    e.dim,
                    super::super::UNIT
                        | super::super::TEEN
                        | super::super::TENS
                        | super::super::HUNDRED
                        | super::super::SCALE
                )
            })
    };
    super::DUTCH_TIMES.lexicon().lookup(c.word(unit)).iter().any(|e| e.dim == super::UNIT)
        && unit.checked_sub(1).is_some_and(amount)
}

/// `N na <punt>` and `N vanaf <punt>`, unless the point starts a range:
/// `30 minuten na 17:00 tot 19:00` keeps its length and its range.
fn b_moved_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (!opens_inside_a_length(c) || crate::lang::en::time::range::has_no_exact_length(v, c))
        .then(|| crate::lang::en::time::range::moved_after(v, c, TO))?
}

/// `N vanaf <feestdag>` moves as `N na <feestdag>` does. It is new beside
/// the reading with two mentions, so `binnen 3 dagen vanaf kerstmis`
/// keeps its window and its bound.
fn b_moved_from_holiday(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if crate::lang::en::time::range::after_within(c) {
        return None;
    }
    b_moved_after(v, c)
}

/// `N voor <punt>`.
fn b_moved_before(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (!opens_inside_a_length(c) || crate::lang::en::time::range::has_no_exact_length(v, c))
        .then(|| crate::lang::en::time::range::moved_before(v, c, TO))?
}
