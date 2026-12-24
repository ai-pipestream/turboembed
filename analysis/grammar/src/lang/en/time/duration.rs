//! Durations: `3 minutes`, `3.5years`, `an hour`, `a few days`, `all
//! week`, `one hour and a half`, `1 hour and 30 minutes`, `more than 4
//! days`.

mod summed;

use turbo_analysis_layers::{Modifier, Relation};

use crate::engine::{Ctx, Dim, Grammar, Item, Lexicon, Rule, glued_word, node, opt_word, word};
use crate::time::TimeValue;
use crate::time::duration::{Duration, MILLI, Unit};
use crate::value::Value;

use super::super::{ARTICLE, NUM, VULGAR};
use super::lexicon::{self, NIGHT};
use super::{AMOUNT, DPOINT, DUR, PLURAL, SHIFT_LENGTH, UNIT, emit, r, term, term_value, tval};
pub(super) use summed::moves_unread_sum;
use summed::same_unit_under_head;

/// An amount said with an article, which a lone `a second` is not.
pub(crate) const ARTICLE_AMOUNT: u8 = 1;
/// An amount said vaguely: `a few`, `some`, `several`.
pub(crate) const VAGUE: u8 = 1 << 1;

pub(crate) const UNITS: [Unit; 10] = [
    Unit::Year,
    Unit::Month,
    Unit::Week,
    Unit::Weekend,
    Unit::BusinessDay,
    Unit::Weekday,
    Unit::Day,
    Unit::Hour,
    Unit::Minute,
    Unit::Second,
];

/// The unit a `UNIT` word counts in and how many of it the word is: a
/// decade is ten years, a quarter three months.
pub(crate) fn unit_of(v: &Value) -> Option<(Unit, i32)> {
    let u = term(v).0;
    Some((*UNITS.get(usize::try_from(u & 255).ok()?)?, i32::try_from(u >> 8).ok()?))
}

/// `amount` thousandths of the unit word `v`.
pub(crate) fn length(amount: i64, v: &Value) -> Option<Duration> {
    let (unit, times) = unit_of(v)?;
    let milli = i32::try_from(amount).ok()?.checked_mul(times)?;
    (milli > 0).then(|| Duration::of(unit, milli))
}

/// A child's duration when it carries no modifier.
pub(crate) fn duration_of(c: &Ctx<'_>, v: &Value) -> Option<Duration> {
    match tval(c, v)? {
        TimeValue::Duration { length, modifier } if modifier.is_none() => Some(length),
        _ => None,
    }
}

pub(crate) fn emit_duration(c: &Ctx<'_>, length: Duration, modifier: Modifier) -> Option<Value> {
    emit(c, TimeValue::Duration { length, modifier })
}

// Amounts, in thousandths.

pub(crate) fn b_amount_num(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let n = v[0].num()?.value;
    if n.is_negative() || n.is_zero() {
        return None;
    }
    term_value(n.shift(3)?.to_i64()?, 0)
}

pub(crate) fn b_amount_article(_: &[Value], _: &Ctx<'_>) -> Option<Value> {
    term_value(i64::from(MILLI), ARTICLE_AMOUNT)
}

pub(crate) fn b_amount_three(_: &[Value], _: &Ctx<'_>) -> Option<Value> {
    term_value(3000, VAGUE)
}

pub(crate) fn b_amount_two(_: &[Value], _: &Ctx<'_>) -> Option<Value> {
    term_value(2000, VAGUE)
}

pub(crate) fn b_amount_half(_: &[Value], _: &Ctx<'_>) -> Option<Value> {
    term_value(500, ARTICLE_AMOUNT)
}

/// `one and half`: a number and a half the number rules leave apart.
pub(crate) fn b_amount_and_half(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let (n, _) = term(&v[0]);
    (n % 1000 == 0).then(|| term_value(n + 500, 0))?
}

// Durations.

pub(crate) fn b_dur(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (amount, flags) = term(&v[0]);
    let (unit, _) = unit_of(&v[1])?;
    // `a second` is an ordinal more often than a duration; only a move
    // past a point (`a second after 5pm`) takes it as one second (#4059).
    if flags & ARTICLE_AMOUNT != 0 && unit == Unit::Second && amount == 1000 && !moves_a_point(c) {
        return None;
    }
    // `one night` counts days, but `a night` is a part of the day.
    if term(&v[1]).1 & NIGHT != 0 && flags & ARTICLE_AMOUNT != 0 {
        return None;
    }
    // `some day` is one day not named, not some days.
    if flags & VAGUE != 0 && c.word(c.start) == "some" && term(&v[1]).1 & PLURAL == 0 {
        return None;
    }
    emit_duration(c, length(amount, &v[1])?, Modifier::NONE)
}

/// Whether an `after` or `before` and a point follow the match, the one
/// shape where `a second` is a move, not an ordinal. The parse runs right
/// to left, so the point node is already in the chart when `b_dur` builds.
fn moves_a_point(c: &Ctx<'_>) -> bool {
    let Some(next) = c.after() else { return false };
    if !c.joins_previous(next) || !matches!(c.word(next), "after" | "before") {
        return false;
    }
    c.nodes_at(next + 1, DPOINT).next().is_some()
}

/// `3h`, `10d`, `2w`, `3y`: a number and a unit letter.
pub(crate) fn b_dur_letter(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (amount, _) = term(&v[0]);
    let unit = match c.word(c.end - 1) {
        "h" => Unit::Hour,
        "d" => Unit::Day,
        "w" => Unit::Week,
        "y" => Unit::Year,
        _ => return None,
    };
    emit_duration(c, Duration::of(unit, i32::try_from(amount).ok()?), Modifier::NONE)
}

/// `all day`, `another day`: one of the unit.
pub(crate) fn b_dur_one(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if term(v.last()?).1 & PLURAL != 0 {
        return None;
    }
    emit_duration(c, length(i64::from(MILLI), v.last()?)?, Modifier::NONE)
}

/// `for the hour`.
pub(crate) fn b_dur_the_hour(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (term(&v[0]).0 == lexicon::unit(lexicon::HOUR, 1)).then(|| b_dur_one(v, c))?
}

/// Only plain durations supply a shift length. Bind comparisons directly
/// to the shift so they also cover sums with written zero components.
pub(crate) fn b_shift_length(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    duration_of(c, &v[0])?;
    Some(v[0])
}

/// A written zero can move a point by zero units. Keep it out of standalone
/// durations and recurrences, where a length must be positive.
pub(crate) fn b_zero_shift(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    v[0].num()?.value.is_zero().then_some(())?;
    let (unit, _) = unit_of(&v[1])?;
    emit_duration(c, Duration::of(unit, 0), Modifier::NONE)
}

pub(crate) fn b_dur_sum(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    dur_sum_of_own_words(v, c, HeadWords::English, super::ENGLISH_TIMES.lexicon(), UNIT)
}

/// Which language's comparison heads may license a same-unit sum in a
/// grammar: only heads that grammar and the query layer state as a
/// comparison on the summed length itself.
#[derive(Copy, Clone)]
pub(crate) enum HeadWords {
    English,
    Spanish,
    Dutch,
}

/// A sum of two lengths, in the grammar whose `words` lexicon and
/// `unit` dimension are given.
pub(crate) fn dur_sum_of_own_words(
    v: &[Value],
    c: &Ctx<'_>,
    heads: HeadWords,
    words: &Lexicon,
    unit: Dim,
) -> Option<Value> {
    let (a, b) = (duration_of(c, &v[0])?, duration_of(c, &v[1])?);
    // Largest unit first: `1 hour and 30 minutes`, not `30 minutes 1 hour`.
    // Two parts in one unit read apart as two lengths, except under one
    // comparison head of this grammar's own language joined to the sum,
    // where they can only be the one length it compares (`less than
    // 2 days and 3 days` is a 5-day length, not a 2-day one).
    let (finest, first) = (a.finest()?, b.parts().first()?.0);
    if finest > first || c.has_paragraph_break() {
        return None;
    }
    if finest == first && !same_unit_under_head(v, c, heads, words, unit) {
        return None;
    }
    emit_duration(c, a.summed(&b)?, Modifier::NONE)
}

/// `one hour and a half`: a fraction more of the duration's one unit.
pub(crate) fn and_fraction(c: &Ctx<'_>, v: &Value, milli: i32) -> Option<Value> {
    let d = duration_of(c, v)?;
    let &[(unit, n)] = d.parts() else { return None };
    emit_duration(c, Duration::of(unit, n.checked_add(milli)?), Modifier::NONE)
}

fn independent_count(c: &Ctx<'_>) -> bool {
    let last = c.end - 1;
    crate::lang::half_starts_count(c.word(last), &c.text[c.lexeme(last).end as usize..])
}

/// The full phrase disambiguates `a second` from the ordinal.
fn b_second_and_half(_: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if independent_count(c) {
        return None;
    }
    emit_duration(c, Duration::of(Unit::Second, MILLI + MILLI / 2), Modifier::NONE)
}

pub(crate) fn b_dur_and_half(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if independent_count(c) {
        return None;
    }
    // A fortnight is stored as two weeks, so its half adds one week.
    let fortnight =
        (c.start..c.end).any(|i| matches!(c.word(i), "fortnight" | "fortnights" | "quincena" | "quincenas"));
    and_fraction(c, &v[0], if fortnight { MILLI } else { MILLI / 2 })
}

/// Whether the next word, or the word after an `a` or `an` there, is a
/// `unit` word of `words`: `week` in `half a day and half a week`,
/// `día` in `medio día y medio día`, `jaar` in `een halve dag en een half jaar`.
fn unit_follows(c: &Ctx<'_>, words: &Lexicon, unit: Dim) -> bool {
    let Some(mut next) = c.after() else {
        return false;
    };
    if matches!(c.word(next), "a" | "an") {
        let Some(after) = (next + 1 < c.lexed.len()).then_some(next + 1) else {
            return false;
        };
        next = after;
    }
    words.lookup(c.word(next)).iter().any(|e| e.dim == unit)
}

/// `a day and a half`, unless the half opens a length right after it:
/// in `half a day and half a week`, `medio día y media semana`,
/// `medio día y medio día` and `een halve dag en een half jaar` the
/// second half belongs to the following unit, not to the first length.
/// `words` and `unit` are the grammar's lexicon and unit dimension.
pub(crate) fn and_half_of_own_unit(v: &[Value], c: &Ctx<'_>, words: &Lexicon, unit: Dim) -> Option<Value> {
    if unit_follows(c, words, unit) {
        return None;
    }
    b_dur_and_half(v, c)
}

pub(crate) fn b_dur_and_quarter(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    and_fraction(c, &v[0], 250)
}

pub(crate) fn modified(c: &Ctx<'_>, v: &Value, relation: Relation) -> Option<Value> {
    crate::time::comparison::horizontal_gaps(c, c.start).then_some(())?;
    emit_duration(c, duration_of(c, v)?, Modifier::relation(relation))
}

pub(crate) fn b_more(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    modified(c, v.last()?, Relation::More)
}

pub(crate) fn b_less(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    modified(c, v.last()?, Relation::Less)
}

/// A sign before a duration compares the length: `> 3 days` is `More`,
/// `<= the 3 days` is `Until`, as the query's boundary step reads them.
/// The sign must compare (not quote or bracket the text) and take the
/// article on its own line, as a sign before a point does. A length a
/// `starting` or `beginning` phrase follows keeps its own reading
/// (`< 2 hours starting now` is the plain length beside the window), as
/// the comparison heads hold it.
pub(crate) fn b_signed_duration(v: &[Value], c: &Ctx<'_>, relation: Relation) -> Option<Value> {
    if c.after().is_some_and(|next| matches!(c.word(next), "starting" | "beginning")) {
        return None;
    }
    crate::time::comparison::is_time_comparison(c).then(|| modified(c, v.last()?, relation))?
}

/// `business day`: a working day.
pub(crate) fn b_business(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let (u, f) = term(&v[0]);
    (u == lexicon::unit(lexicon::DAY, 1)).then(|| term_value(lexicon::unit(lexicon::BUSINESS_DAY, 1), f))?
}

const fn rr(name: &'static str, dim: crate::engine::Dim, items: &'static [Item], build: crate::engine::Build) -> Rule {
    r(name, dim, 0, items, build)
}

pub(super) static RULES: &[Rule] = &[
    rr("unit_business", UNIT, &[word("business"), node(UNIT)], b_business),
    rr("unit_working", UNIT, &[word("working"), node(UNIT)], b_business),
    rr("amount_num", AMOUNT, &[node(NUM)], b_amount_num),
    rr("amount_vulgar", AMOUNT, &[node(VULGAR)], b_amount_num),
    rr("amount_article", AMOUNT, &[node(ARTICLE)], b_amount_article),
    rr("amount_few", AMOUNT, &[word("few")], b_amount_three),
    rr("amount_a_few", AMOUNT, &[word("a"), word("few")], b_amount_three),
    rr("amount_some", AMOUNT, &[word("some")], b_amount_three),
    rr("amount_several", AMOUNT, &[word("several")], b_amount_three),
    rr("amount_couple", AMOUNT, &[word("couple"), opt_word("of")], b_amount_two),
    rr("amount_a_couple", AMOUNT, &[word("a"), word("couple"), opt_word("of")], b_amount_two),
    rr("amount_half_a", AMOUNT, &[word("half"), node(ARTICLE)], b_amount_half),
    rr("amount_and_half", AMOUNT, &[node(AMOUNT), word("and"), word("half")], b_amount_and_half),
    rr("dur", DUR, &[node(AMOUNT), opt_word("-"), node(UNIT)], b_dur),
    rr("dur_letter_h", DUR, &[node(AMOUNT), glued_word("h")], b_dur_letter),
    rr("dur_letter_d", DUR, &[node(AMOUNT), glued_word("d")], b_dur_letter),
    rr("dur_letter_w", DUR, &[node(AMOUNT), glued_word("w")], b_dur_letter),
    rr("dur_letter_y", DUR, &[node(AMOUNT), glued_word("y")], b_dur_letter),
    rr("dur_all", DUR, &[word("all"), node(UNIT)], b_dur_one),
    rr("dur_another", DUR, &[word("another"), node(UNIT)], b_dur_one),
    rr("dur_the_hour", DUR, &[word("the"), node(UNIT)], b_dur_the_hour),
    rr("shift_length", SHIFT_LENGTH, &[node(DUR)], b_shift_length),
    rr("shift_more", SHIFT_LENGTH, &[word("more"), word("than"), node(SHIFT_LENGTH)], b_more),
    rr("shift_less", SHIFT_LENGTH, &[word("less"), word("than"), node(SHIFT_LENGTH)], b_less),
    rr("shift_zero", SHIFT_LENGTH, &[node(NUM), node(UNIT)], b_zero_shift),
    rr("shift_sum", SHIFT_LENGTH, &[node(SHIFT_LENGTH), opt_word(","), opt_word("and"), node(SHIFT_LENGTH)], b_dur_sum),
    rr("dur_sum", DUR, &[node(DUR), opt_word(","), opt_word("and"), node(DUR)], b_dur_sum),
    rr(
        "dur_second_half",
        DUR,
        &[word("a"), word("second"), word("and"), opt_word("a"), word("half")],
        b_second_and_half,
    ),
    rr("dur_and_half", DUR, &[node(DUR), word("and"), opt_word("a"), word("half")], |v, c| {
        and_half_of_own_unit(v, c, super::ENGLISH_TIMES.lexicon(), UNIT)
    }),
    rr("dur_and_quarter", DUR, &[node(DUR), word("and"), word("a"), word("quarter")], b_dur_and_quarter),
    rr("dur_more", DUR, &[word("more"), word("than"), node(DUR)], b_more),
    rr("dur_less", DUR, &[word("less"), word("than"), node(DUR)], b_less),
    rr("dur_gt", DUR, &[word(">"), opt_word("the"), node(DUR)], |v, c| b_signed_duration(v, c, Relation::More)),
    rr("dur_lt", DUR, &[word("<"), opt_word("the"), node(DUR)], |v, c| b_signed_duration(v, c, Relation::Less)),
    rr("dur_ge", DUR, &[word(">"), word("="), opt_word("the"), node(DUR)], |v, c| {
        b_signed_duration(v, c, Relation::Since)
    }),
    rr("dur_le", DUR, &[word("<"), word("="), opt_word("the"), node(DUR)], |v, c| {
        b_signed_duration(v, c, Relation::Until)
    }),
];
