//! Durations: `3 minutes`, `3.5years`, `an hour`, `a few days`, `all
//! week`, `one hour and a half`, `1 hour and 30 minutes`, `more than 4
//! days`.

use turbo_analysis_layers::{Modifier, Relation};

use crate::engine::{Ctx, Dim, Grammar, Item, Lexicon, Node, Rule, glued_word, node, opt_word, word};
use crate::time::TimeValue;
use crate::time::duration::{Duration, MILLI, Unit};
use crate::value::Value;

use super::super::{ARTICLE, NUM, VULGAR};
use super::lexicon::{self, NIGHT};
use super::{AMOUNT, DUR, PLURAL, SHIFT_LENGTH, UNIT, emit, r, term, term_value, tval};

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
    // `a second` is an ordinal more often than a duration.
    if flags & ARTICLE_AMOUNT != 0 && unit == Unit::Second && amount == 1000 {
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
    if finest == first && !same_unit_under_head(v, c, heads, words, unit, first) {
        return None;
    }
    emit_duration(c, a.summed(&b)?, Modifier::NONE)
}

/// Whether the two parts of a sum state one unit with one unit word
/// under a head that scopes over both.
fn same_unit_under_head(v: &[Value], c: &Ctx<'_>, heads: HeadWords, words: &Lexicon, unit: Dim, shared: Unit) -> bool {
    let part = |pos: usize| c.chart.starting_at(pos).any(|(_, n)| n.end as usize == c.end && n.value == v[1]);
    (c.start + 1..c.end).rev().find(|&pos| part(pos)).is_some_and(|second| {
        same_unit_word(c, second, words, unit) && !last_part_stands_apart(c, shared) && scoped_head(c, heads, second)
    })
}

/// Whether the words after the sum take its last part on their own:
/// `or less` and `or more` bound that part (`over 5 minutes and 10
/// minutes or less`), and `earlier`, `later` or `más tarde` belongs
/// with another event (`more than 2 weeks and 1 week later`), as
/// Dutch `in de toekomst` does. Spanish `después`, `antes` and
/// `a partir` do the same, and so do they before an event
/// (`después de la cirugía`, `antes de la fiesta`): only where a
/// day or a clock really starts after their `de`, `del` or the
/// article there (`después de hoy`, `después del lunes`) does the
/// summed length move from there instead. Such parts stay two
/// mentions. `shared` is the unit both parts state.
fn last_part_stands_apart(c: &Ctx<'_>, shared: Unit) -> bool {
    let word = |i: usize| if c.joins_previous(i) { c.word(i) } else { "" };
    let (first, next, third) = (word(c.end), word(c.end + 1), word(c.end + 2));
    let joined = matches!(third, "than" | "de" | "dan");
    match (first, next) {
        ("or", "less" | "more" | "fewer" | "longer" | "shorter") => !joined,
        ("o", "menos" | "más" | "mas") => !joined,
        ("of", "minder" | "meer" | "langer" | "korter") => !joined,
        ("earlier" | "later", _) => true,
        ("más" | "mas", "tarde") => true,
        ("in", "de") => third == "toekomst",
        ("a", "partir") => third != "de" || !moves_from_anchor(c, c.end + 2, shared),
        ("antes" | "después" | "despues", after) => {
            !matches!(after, "de" | "del") || !moves_from_anchor(c, c.end + 1, shared)
        }
        _ => false,
    }
}

/// Whether a day or a clock really starts after the `de` or `del`
/// at `link`, or the article there, so a summed length in `shared`
/// can move from it (`después de hoy`, `después de las 5`): a bound
/// reading opens at the cue and reaches past the link, or a point
/// or range reading opens right after it. An event there
/// (`después de la cirugía`) opens neither, and a bare clock
/// anchors no length stated in days or coarser. The last part
/// alone is not asked, since a part after the joining word is
/// never moved on its own.
fn moves_from_anchor(c: &Ctx<'_>, link: usize, shared: Unit) -> bool {
    [c.end, link + 1, link + 2].into_iter().filter(|&p| p < c.lexed.len()).any(|p| {
        c.chart
            .starting_at(p)
            .any(|(_, n)| n.end as usize > link + 1 && c.time_of(&n.value).is_some_and(|t| anchors(&t, shared)))
    })
}

/// Whether time value `t` states a point a length in `shared` can
/// move from, as the move rules take their anchor: a point dated
/// by a day, or, for a clock length, one timed by a clock alone.
/// A period there (`la próxima semana`) anchors no move.
fn anchors(t: &TimeValue, shared: Unit) -> bool {
    use crate::time::spec::{Point, TimeOfDay};
    let dated = |p: &Point| p.date.is_day();
    let timed = |p: &Point| dated(p) || !matches!(p.time, TimeOfDay::None);
    let TimeValue::Point { point, .. } = t else { return false };
    if shared.is_clock() { timed(point) } else { dated(point) }
}

/// Whether a comparison head of `heads` stands right before the sum
/// and is read with it, so that no sum stands where nothing compares
/// it. A head outside the closed set of its language (Dutch
/// `minstens`, Spanish `como mucho`, a head of another language)
/// licenses nothing, and neither does a `within` range head. `second`
/// is where the last part starts.
///
/// A sign licenses the sum only where the sign rules read it as a
/// comparison: not the `>` of a quoted line or a markup tag, not an
/// arrow, a bare `=` or the `<` of a bracketed `<2 days and 3 days>`.
/// A word head stands on the line of the sum, spaced from it and
/// written in spaced words: `less than` on the line above, `less-than`
/// and `at-least` are read with no length, so they license none. Only
/// a negated head is read across a hyphen or a line break
/// (`no-more-than 5 days`), and keeps the looser test, but its
/// negation joins the cue after it only as the query joins a negated
/// cue: a glued hyphen, or same-line whitespace and invisible
/// separators. A line break or a spaced hyphen right after `no` or
/// `not` leaves the negation unread there, so it licenses no sum
/// here either.
fn scoped_head(c: &Ctx<'_>, heads: HeadWords, second: usize) -> bool {
    let (from, to) = (c.lexeme(c.start).start as usize, c.lexeme(c.end - 1).end as usize);
    if crate::time::comparison_sign(c.text, from, to).is_some() {
        return true;
    }
    let (words, starts, found) = head_words_at(c);
    let (words, starts) = (&words[..found], &starts[..found]);
    let Some((taken, lengths_only)) = head_taken(words, heads) else { return false };
    let first = starts[starts.len() - taken];
    let joined = Ctx { start: first, end: c.start + 1, ..*c };
    let spaced =
        (first..c.start).all(|i| c.lexeme(i).is_alnum()) && crate::time::comparison::horizontal_gaps(&joined, first);
    let negated = matches!(words[words.len() - taken], "no" | "not");
    let loose = negated
        && negation_joins_cue(c, words, starts, taken)
        && !joined.has_paragraph_break()
        && !joined.has_skipped_address();
    if !spaced && !loose {
        return false;
    }
    // `longer than` and `shorter than` compare a length and never a
    // moved day (`longer than 5 days ago` leaves the head unread).
    // Where the words after the sum move its last part (`longer than
    // 2 days and 3 days ago`), the parts stay apart: the head keeps
    // the first and the last moves, as without the sum.
    let moved = |n: &Node| n.end as usize > c.end && matches!(c.time_of(&n.value), Some(TimeValue::Point { .. }));
    !(lengths_only && c.chart.starting_at(second).any(|(_, n)| moved(n)))
}

/// Whether the gap between a negated head's negation and the cue
/// word after it joins them, by the gap test the query uses for a
/// negated cue: one glued hyphen, same-line whitespace and invisible
/// separators, or one comparison dash before `less` or `menos`. A
/// line break or a spaced hyphen in that gap joins nothing.
fn negation_joins_cue(c: &Ctx<'_>, words: &[&str], starts: &[usize], taken: usize) -> bool {
    let first = words.len() - taken;
    let Some(&next) = starts.get(first + 1) else { return false };
    let gap = &c.text[c.lexeme(starts[first]).end as usize..c.lexeme(next).start as usize];
    gap == "-"
        || gap.chars().all(|ch| {
            crate::time::comparison::horizontal_space(ch) || matches!(ch, '\u{200b}' | '\u{2060}' | '\u{feff}')
        })
        || (gap.strip_prefix(crate::engine::lexer::comparison_dash) == Some("")
            && crate::time::negated_less(words[first], words[first + 1]))
}

/// Whether candidate `node` moves a day or opens a window by a
/// same-unit sum that only `longer than` or `shorter than` licensed.
/// Those heads compare a length alone, so the reading would leave the
/// head unread (`longer than 2 days and 3 days before christmas`).
/// Without it the head compares the summed length and the words after
/// it read on their own, as they do after one length.
pub(super) fn moves_unread_sum(rules: &[Rule], node: &Node, c: &Ctx<'_>) -> bool {
    let than =
        c.before().is_some_and(|p| c.word(p) == "than" && p > 0 && matches!(c.word(p - 1), "longer" | "shorter"));
    if !than || c.time_of(&node.value).is_none_or(|t| matches!(t, TimeValue::Duration { .. })) {
        return false;
    }
    let nodes = &c.chart.nodes;
    let part = |id: Option<&u32>| id.and_then(|&id| duration_of(c, &nodes[id as usize].value));
    let mut stack: Vec<u32> =
        c.chart.starting_at(c.start).filter(|(_, n)| std::ptr::eq(*n, node)).map(|(id, _)| id).collect();
    while let Some(id) = stack.pop() {
        let (n, kids) = (&nodes[id as usize], c.chart.children(id));
        let sums = matches!(rules.get(usize::from(n.rule)).map(|r| r.name), Some("dur_sum" | "shift_sum"));
        if sums
            && n.start as usize == c.start
            && let (Some(a), Some(b)) = (part(kids.first()), part(kids.last()))
            && a.finest() == b.parts().first().map(|p| p.0)
        {
            return true;
        }
        stack.extend_from_slice(kids);
    }
    false
}

/// How many of the words before the sum a scoping head of `heads`
/// takes, when one ends there, and whether that head compares lengths
/// only.
fn head_taken(words: &[&str], heads: HeadWords) -> Option<(usize, bool)> {
    const SPANISH: &[&str] = &["al", "como", "de", "lo", "mas", "maximo", "menos", "minimo", "más", "por", "un"];
    const DUTCH: &[&str] = &["hoogste", "hoogstens", "hooguit", "maximaal", "minimaal", "minste", "minstens", "ten"];
    match heads {
        HeadWords::English => {
            if let Some((taken, _)) = crate::time::comparison_cue(words) {
                let cue = &words[words.len() - taken..];
                // `min` is also the minute of the amount before it
                // (`10 min 2 hours and 3 hours`), so it licenses
                // nothing; `minimum` does. A Spanish or Dutch cue is
                // a head of another language here and licenses
                // nothing either.
                if !cue.iter().any(|w| SPANISH.contains(w) || DUTCH.contains(w)) && cue != ["min"] {
                    return Some((taken, false));
                }
            }
            // `comparison_cue` does not read `longer than` and
            // `shorter than`, but the query layer states them as
            // comparison heads, so they license the sum as `more
            // than` and `less than` do. Any other word before
            // `than` (`rather than`, `other than`, `better than`)
            // states no comparison and licenses nothing.
            matches!(words, [.., "longer" | "shorter", "than"]).then_some((2, true))
        }
        HeadWords::Spanish => {
            if let Some((taken, _)) = crate::time::comparison_cue(words) {
                let cue = &words[words.len() - taken..];
                if cue.iter().any(|w| SPANISH.contains(w)) {
                    return Some((taken, false));
                }
            }
            matches!(words, [.., "más" | "mas" | "menos", "de"]).then_some((2, false))
        }
        HeadWords::Dutch => matches!(words, [.., "meer" | "minder" | "langer" | "korter", "dan"]).then_some((2, false)),
    }
}

/// Up to three words right before the match, oldest first, with the
/// lexeme each starts at, as `compose::head_words` walks them. The
/// count says how many of each array the walk found.
fn head_words_at<'a>(c: &Ctx<'a>) -> ([&'a str; 3], [usize; 3], usize) {
    let (mut words, mut starts, mut n) = ([""; 3], [0; 3], 0);
    let mut i = c.start;
    while i > 0 && n < 3 {
        i -= 1;
        if c.lexeme(i).is_alnum() {
            let w = c.word(i);
            if w.chars().next().is_some_and(char::is_alphabetic) {
                words[n] = w;
                starts[n] = i;
                n += 1;
                continue;
            }
            break;
        }
        if i > 0
            && i + 1 < c.lexed.len()
            && c.lexeme(i).glued
            && c.lexeme(i + 1).glued
            && c.punct(i).is_some_and(crate::engine::lexer::comparison_dash)
            && crate::time::negated_less(c.word(i - 1), c.word(i + 1))
        {
            continue;
        }
        if !matches!(c.punct(i), Some('-' | '\u{200b}' | '\u{2060}' | '\u{feff}')) {
            break;
        }
    }
    words[..n].reverse();
    starts[..n].reverse();
    (words, starts, n)
}

/// Whether the two parts of a sum state their shared unit with the same
/// unit word, singular or plural (`2 days and 3 days`, `1 day and 3
/// days`), so the second part is more of the same stated length. A
/// different word for the unit keeps its own reading: `3 months and a
/// quarter` is the and-a-quarter fraction, not 6 months.
fn same_unit_word(c: &Ctx<'_>, second: usize, words: &Lexicon, unit: Dim) -> bool {
    let mut first = second;
    let mut joined = false;
    while first > c.start && (matches!(c.word(first - 1), "and" | "y" | "en") || c.is_punct(first - 1, ',')) {
        first -= 1;
        joined |= !c.is_punct(first, ',');
    }
    // Only a joining word adds the parts up. A comma or a space alone
    // lists lengths: `trips over 7 days, 10 days`, `under 5 days,
    // 3 days ago`.
    if first == c.start || !joined {
        return false;
    }
    if c.word(first - 1) == c.word(c.end - 1) {
        return true;
    }
    // The singular and the plural state one word (PLURAL apart), but
    // another word of the unit (a night for a day) does not.
    let stated = |w: &str| words.lookup(w).iter().filter(|e| e.dim == unit).map(|e| (e.value, e.flags & !PLURAL));
    stated(c.word(first - 1)).any(|value| stated(c.word(c.end - 1)).any(|other| other == value))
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
];
