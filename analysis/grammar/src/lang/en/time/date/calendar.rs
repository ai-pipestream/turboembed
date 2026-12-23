use super::*;

use crate::engine::{Dim, Grammar, Lexicon};
use crate::lang::en::time::ENGLISH_TIMES;

// Years.

/// Whether an ISO week tail (`-W29`, two digits) is glued to the match:
/// the digits before it are the week date's year, never a bare year, and
/// a week number no year has reserves the whole form.
fn iso_week_tail(c: &Ctx<'_>) -> bool {
    let glued = |i: usize| c.lexed.lexemes.get(i).is_some_and(|l| l.glued);
    glued(c.end)
        && c.is_punct(c.end, '-')
        && glued(c.end + 1)
        && c.word(c.end + 1) == "w"
        && glued(c.end + 2)
        && c.lexeme(c.end + 2).kind == Kind::Numeral
        && c.raw(c.end + 2).len() == 2
}

pub(in crate::lang) fn b_year_digits(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if iso_week_tail(c) {
        return None;
    }
    let (y, _) = term(&v[0]);
    (dig_len(&v[0]) == 4 && !dig_zero(&v[0]) && (1000..3000).contains(&y)).then(|| term_value(y, 0))?
}

pub(in crate::lang) fn b_year_short(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    (dig_len(&v[0]) == 2).then(|| term_value(term(&v[0]).0, SHORT))?
}

pub(in crate::lang) fn spelled(v: &Value) -> Option<i64> {
    let n = v.num()?;
    (n.has(crate::value::flag::SPELLED) && !n.has(crate::value::flag::DIGITS) && n.value.is_integer()).then_some(())?;
    n.value.to_i64()
}

pub(in crate::lang) fn b_year_spelled(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let y = spelled(&v[0])?;
    (1000..3000).contains(&y).then(|| term_value(y, SPELLED))?
}

/// `nineteen ninety six`: two spelled pairs of digits.
pub(in crate::lang) fn b_year_pairs(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let (a, b) = (spelled(&v[0])?, spelled(&v[1])?);
    ((10..30).contains(&a) && (10..100).contains(&b)).then(|| term_value(a * 100 + b, SPELLED))?
}

/// A year that stands for itself: four digits, or words after `in`.
pub(in crate::lang) fn full_year(v: &Value) -> Option<YearRef> {
    (term(v).1 & SHORT == 0).then(|| year_ref(v))
}

// Days of the month.

pub(in crate::lang) fn b_mday_digits(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let d = term(&v[0]).0;
    (dig_len(&v[0]) <= 2 && (1..=31).contains(&d)).then(|| term_value(d, 0))?
}

pub(in crate::lang) fn b_mday_ordinal(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let d = i64::from(nth(&v[0])?);
    (1..=31).contains(&d).then(|| term_value(d, ORDINAL))?
}

/// Whether the ordinal just matched heads a period unit, as in `the first
/// quarter`, `the 21st century` and `el 1º trimestre`: it counts periods
/// and names no day of the month. A unit is a word of category `unit` in
/// `words` that spans a week or more, or one of `nouns`. A hyphen may join
/// them; a paragraph break parts them.
pub(in crate::lang) fn heads_period(c: &Ctx<'_>, words: &Lexicon, unit: Dim, nouns: &[&str]) -> bool {
    let Some(mut next) = c.after() else { return false };
    if c.is_punct(next, '-') && next + 1 < c.lexed.len() {
        next += 1;
    }
    let word = c.word(next);
    !(Ctx { end: next + 1, ..*c }).has_paragraph_break()
        && (nouns.contains(&word)
            || words.lookup(word).iter().any(|e| e.dim == unit && e.value & 255 <= i64::from(lexicon::WEEKEND)))
}

/// Whether an English ordinal heads a period: `the first quarter`.
pub(in crate::lang) fn heads_en_period(c: &Ctx<'_>) -> bool {
    heads_period(c, ENGLISH_TIMES.lexicon(), UNIT, &["century", "centuries", "half"])
}

/// Whether the match is `a second`, a length and never the 2nd: the lone
/// word `second` after an indefinite article in the same paragraph. A
/// longer ordinal keeps its day (`a twenty-second of august`), and so
/// does any other ordinal after an article (`a fourth of july`). The
/// word `day` after it in the same paragraph names the day (`a second
/// day of august`).
pub(in crate::lang) fn a_second(c: &Ctx<'_>) -> bool {
    let day_after = c.after().is_some_and(|n| c.word(n) == "day" && c.joins_previous(n));
    c.end == c.start + 1 && c.word(c.start) == "second" && !day_after && indefinite_before(c)
}

/// Whether the match is `a 2nd`, the numeric spelling of `a second`: the
/// digits `2` after an indefinite article in the same paragraph. The
/// word `day` after it names the day, as it does after `second`, and
/// so does a range it opens.
pub(in crate::lang) fn a_2nd(c: &Ctx<'_>) -> bool {
    let day_after = c.after().is_some_and(|n| c.word(n) == "day" && c.joins_previous(n));
    matches!(c.raw(c.start), "2" | "02") && !day_after && !opens_day_range(c) && indefinite_before(c)
}

/// Whether the ordinal opens a range of days (`a 2nd-5th of august`,
/// `a 2nd to the 5th of august`, `un segundo a quinto de agosto`): a
/// joiner and a second day follow it in the same paragraph, so it
/// names a day and no length. Its own month and year may stand before
/// the joiner (`a 2nd august to 5th september`), and a weekday and an
/// article before the second day (`a 2nd to friday the 7th of august`).
/// The second day is an ordinal, or a number beside its month (`a 2nd
/// to 5 august`, `a 2nd to august 5`), spelled as the number rules
/// spell it (`a 2nd to five august`).
pub(in crate::lang) fn opens_day_range(c: &Ctx<'_>) -> bool {
    let joins = |i: usize| c.joins_previous(i);
    let word_at = |i: usize, words: &[&str]| joins(i) && words.contains(&c.word(i));
    let numeral = |i: usize| joins(i) && c.lexeme(i).kind == Kind::Numeral;
    let past = |i: usize, dim: Dim| c.nodes_at(i, dim).map(|n| n.end as usize).max().filter(|_| joins(i));
    // The lexeme past a month at `i` or past `of` or `de` and a month.
    let month = |i: usize| past(i + usize::from(word_at(i, &["of", "de"])), MONTH);
    let ordinal = |i: usize| {
        let endings = ["st", "nd", "rd", "th", "o", "\u{ba}", "do", "to", "er", "ro", "mo", "vo", "no"];
        past(i, ORD).is_some() || numeral(i) && word_at(i + 1, &endings) && c.lexeme(i + 1).glued
    };
    let number = |i: usize| if numeral(i) { (c.raw(i).len() <= 2).then_some(i + 1) } else { past(i, INT) };
    let Some(after) = c.after() else { return false };
    let own = month(after).map_or(after, |m| m + usize::from(numeral(m) && c.raw(m).len() == 4));
    if !word_at(own, &["-", "\u{2013}", "~", "to", "through", "thru", "till", "til", "until", "a", "al", "hasta"]) {
        return false;
    }
    let day = past(own + 1, WEEKDAY).unwrap_or(own + 1);
    let day = day + usize::from(word_at(day, &["the", "el"]));
    ordinal(day)
        || number(day).is_some_and(|n| month(n).is_some())
        || past(day, MONTH).is_some_and(|m| ordinal(m) || number(m).is_some())
}

/// Whether an indefinite article stands before the match in its own
/// paragraph: directly (`a second`), glued to it by a dash (`a-second`),
/// or across one adjective that sizes a length (`a full second`).
fn indefinite_before(c: &Ctx<'_>) -> bool {
    let glued = |i: usize| c.lexeme(i).end == c.lexeme(i + 1).start;
    let article = |i: usize| matches!(c.word(i), "a" | "an");
    let Some(p) = c.before().filter(|_| c.joins_previous(c.start)) else { return false };
    article(p)
        || (c.is_punct(p, '-') && glued(p) && p.checked_sub(1).is_some_and(|a| article(a) && glued(a)))
        || (crate::lang::sizes_a_second(c.word(p))
            && p.checked_sub(1).is_some_and(|a| article(a) && c.joins_previous(p)))
}

/// `2th`, `21th`: digits and any ordinal ending.
pub(in crate::lang) fn b_mday_suffix(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let d = term(&v[0]).0;
    (dig_len(&v[0]) <= 2 && (1..=31).contains(&d)).then(|| term_value(d, ORDINAL))?
}

pub(in crate::lang) fn b_mday_spelled(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let d = spelled(&v[0])?;
    (1..=31).contains(&d).then(|| term_value(d, SPELLED))?
}

pub(super) fn day_fits(month: i64, day: i64) -> bool {
    let max = match month {
        2 => 30,
        4 | 6 | 9 | 11 => 30,
        1..=12 => 31,
        _ => 0,
    };
    (1..=max).contains(&day)
}

/// Keep the unresolved endpoint, including its own year, ahead of
/// shorter readings that would reuse its words. A bare February 29 can
/// still resolve in a leap year. Do not change numeric date selection.
/// A DATE reserves its whole span even with no range around it, so no
/// valid fragment can reuse the impossible day's words; an MD keeps the
/// historical competition (`May 30 Feb`) unless joined to a range.
pub(in crate::lang::en::time) fn impossible_named_day_with_join(c: &Ctx<'_>, value: &Value, need_join: bool) -> bool {
    let Some(DateSpec::Cal { year, month: m @ 1..=12, day: d @ 29..=31, .. }) = date_of(c, value) else { return false };
    let year = if let YearRef::Abs(y) = year { i32::from(y) } else { 2000 };
    // A day whose number starts a unit or amount is no date at all.
    if c.lexed.lexemes.get(c.end).is_some_and(|_| {
        c.joins_previous(c.end)
            && (crate::lang::english_count_unit(c.word(c.end)) || matches!(c.word(c.end), "%" | "°"))
    }) {
        return false;
    }
    // Away from a range or a second date leave the competition alone
    // (`May 30 Feb`, `Feb 30 days`). A bare day after the connector is
    // a day pair, not a second date (`feb 30 to 28` stays one range).
    let join = |i| c.word(i) == "and" || c.chart.starting_at(i).any(|(_, n)| n.dim == super::super::TO);
    let month_in = |n: &crate::engine::Node| {
        (n.start..n.end).any(|l| ENGLISH_TIMES.lexicon().lookup(c.word(l as usize)).iter().any(|e| e.dim == MONTH))
    };
    let other_date = |i| c.chart.starting_at(i).any(|(_, n)| matches!(n.dim, DATE | MONTHD) && month_in(n));
    turbo_analysis_layers::Date::new(year, m, d).is_none()
        && (!need_join || c.before().is_some_and(join) || c.after().is_some_and(|i| join(i) && other_date(i + 1)))
        && (c.start..c.end).any(|i| ENGLISH_TIMES.lexicon().lookup(c.word(i)).iter().any(|e| e.dim == MONTH))
}

/// `Feb 30 kg`: a February 30 that starts a unit is no date at all, and
/// `April 31 May 2`: a day-first month-day whose digits complete an
/// impossible date with the month before it yields (a year makes it a
/// complete date of its own: `April 31 May 2026` keeps both readings).
pub(in crate::lang::en::time) fn impossible_md(c: &Ctx<'_>, value: &Value) -> bool {
    let Some(DateSpec::Cal { year, month: m @ 1..=12, day: d @ 29..=31, .. }) = date_of(c, value) else { return false };
    if turbo_analysis_layers::Date::new(2000, m, d).is_none()
        && c.lexed.lexemes.get(c.end).is_some_and(|_| {
            c.joins_previous(c.end)
                && (crate::lang::english_count_unit(c.word(c.end)) || matches!(c.word(c.end), "%" | "°"))
        })
    {
        return true;
    }
    if !matches!(year, YearRef::Any) || ENGLISH_TIMES.lexicon().lookup(c.word(c.start)).iter().any(|e| e.dim == MONTH) {
        return false;
    }
    let Some(prev) = c.start.checked_sub(1) else { return false };
    c.joins_previous(c.start) && crate::lang::impossible_month_day(c.word(prev), c.word(c.start))
}

/// Day 31 of a short month never builds a DATE. Don't select a range
/// ending on that month or starting on just its month or year: let the
/// chart return the other endpoint independently.
pub(in crate::lang::en::time) fn clipped_range(c: &Ctx<'_>, value: &Value) -> bool {
    use crate::lang::{impossible_month_day, is_ordinal_suffix, is_thirty_first};
    use crate::time::spec::Range;
    let Some(TimeValue::Range { range: Range::Between { start, end, .. }, .. }) = c.time_of(value) else {
        return false;
    };
    // A month-range whose day endpoint no year can hold never resolves
    // (`between Jan and Feb 30`); refusing it frees the month-range end.
    // Day-to-day pairs stay the unresolved range they are (`feb 30 to 28`).
    let month_end = |date: DateSpec| matches!(date, DateSpec::Cal { day: 0, .. });
    let impossible = |date: DateSpec| match date {
        DateSpec::Cal { year, month: m @ 1..=12, day: d @ 29..=31, .. } => {
            let y = if let YearRef::Abs(v) = year { i32::from(v) } else { 2000 };
            turbo_analysis_layers::Date::new(y, m, d).is_none()
        }
        _ => false,
    };
    if impossible(start.date) && month_end(end.date) || impossible(end.date) && month_end(start.date) {
        return true;
    }
    if matches!(end.date, DateSpec::Cal { day: 0, month: 1.., .. }) && c.joins_previous(c.end) {
        let month = c.end - 1;
        // `June the 31st`, `June, 31st`: the day sits behind `the` or
        // a comma or dot; walk to the digits before asking the calendar.
        let mut day = c.end;
        while c.joins_previous(day) && (c.word(day) == "the" || c.is_punct(day, ',') || c.is_punct(day, '.')) {
            day += 1;
        }
        let next = day + 1;
        let spelled = c.joins_previous(next) && is_thirty_first(c.word(day), c.word(next));
        if c.lexed.lexemes.get(day).is_some()
            && c.joins_previous(day)
            && impossible_month_day(c.word(month), if spelled { "31" } else { c.word(day) })
        {
            // An ordinal ending names the day (`June 31st`, `June thirty
            // first`): it counts no unit, and its bare day is no other date.
            let suffixed = spelled || c.joins_previous(next) && c.lexeme(next).glued && is_ordinal_suffix(c.word(next));
            let past = next + usize::from(suffixed);
            // The number may instead start a duration, quantity or the
            // next date (`between March and April 31 May 2026`).
            return !c.joins_previous(next)
                || !(!suffixed
                    && (crate::lang::english_count_unit(c.word(next)) || matches!(c.word(next), "%" | "°"))
                    || c.chart
                        .starting_at(day)
                        .any(|(_, n)| (n.dim == DATE || n.dim == super::super::DUR) && n.end as usize > past));
        }
    }
    // `from 5 May to 31st June`: the end day resolved against the
    // start's month while a month right after the node cannot hold it.
    if let DateSpec::Cal { month: end_month, day: end_day @ 1.., .. } = end.date
        && month_cannot_hold(c, c.end, end_day, end_month)
    {
        return true;
    }
    if !matches!(start.date, DateSpec::Cal { day: 0, .. }) || !c.joins_previous(c.start) {
        return false;
    }
    let mut prev = c.start - 1;
    if c.lexeme(c.start).kind != Kind::Numeral {
        // `the 31st of June to July 5`: the day's digits sit behind
        // `of` and the glued ordinal ending.
        if c.word(prev) == "of" && c.joins_previous(prev) {
            prev -= 1;
        }
        if prev > 0 && c.lexeme(prev).glued && is_ordinal_suffix(c.word(prev)) {
            prev -= 1;
        }
        return impossible_month_day(c.word(c.start), c.word(prev));
    }
    if c.is_punct(prev, ',') && c.joins_previous(prev) {
        prev -= 1;
    }
    c.joins_previous(prev)
        && (impossible_month_day(c.word(prev - 1), c.word(prev))
            || impossible_month_day(c.word(prev), c.word(prev - 1)))
}

pub(in crate::lang) fn cal(year: YearRef, month: i64, day: i64, weekday: u8) -> Option<DateSpec> {
    (month == 0 || day == 0 || day_fits(month, day)).then_some(())?;
    Some(DateSpec::Cal { year, month: u8::try_from(month).ok()?, day: u8::try_from(day).ok()?, weekday })
}

pub(in crate::lang) fn md(c: &Ctx<'_>, month: i64, day: i64) -> Option<Value> {
    emit_date(c, cal(YearRef::Any, month, day, 0)?)
}

/// `one may` is no date: a month with another sense after a day takes
/// the day in digits or as an ordinal.
pub(super) fn plain_words(month: &Value, day: &Value) -> bool {
    term(month).1 & crate::lang::en::time::AMBIG != 0 && term(day).1 & SPELLED != 0
}

/// `Apr. 1st`; a dot after a full month name ends a sentence.
pub(in crate::lang) fn b_md_month_day(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (month, flags) = term(&v[0]);
    if flags & ABBR == 0 && (c.start..c.end).any(|i| c.is_punct(i, '.')) {
        return None;
    }
    md(c, month, term(&v[1]).0)
}

pub(in crate::lang) fn b_md_day_month(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if plain_words(&v[1], &v[0]) {
        return None;
    }
    md(c, term(&v[1]).0, term(&v[0]).0)
}

pub(in crate::lang) fn b_md_month_digits(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (dig_len(&v[1]) <= 2).then(|| md(c, term(&v[0]).0, term(&v[1]).0))?
}

/// `11/20`, or `22/04` when the first number cannot be a month. After a
/// number or before `of` it is a fraction: `21 1/4`, `3/4 of a point`.
pub(in crate::lang) fn b_md_slash(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let fraction =
        c.before().is_some_and(|p| c.lexeme(p).kind == Kind::Numeral) || c.after().is_some_and(|a| c.word(a) == "of");
    if fraction || dig_len(&v[0]) > 2 || dig_len(&v[1]) > 2 {
        return None;
    }
    let (a, b) = (term(&v[0]).0, term(&v[1]).0);
    if a > 12 { md(c, b, a) } else { md(c, a, b) }
}

/// `5.12`, `7.6`: a month and a day written as a decimal.
pub(super) fn dot_md(raw: &str) -> Option<(i64, i64)> {
    let (m, d) = raw.split_once('.')?;
    if m.is_empty()
        || m.len() > 2
        || d.is_empty()
        || d.len() > 2
        || !(m.bytes().chain(d.bytes())).all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let (m, d) = (m.parse().ok()?, d.parse().ok()?);
    ((1..=12).contains(&m) && day_fits(m, d)).then_some((m, d))
}

fn range_connector(word: &str) -> bool {
    matches!(word, "to" | "-" | "–" | "~" | "through" | "thru" | "till" | "til" | "until" | "and")
}

/// Whether the decimal that ends at `c.end` counts a unit: `1.5 days`, or
/// the lower end of a counted range, `1.5 to 3 days`, `1.5 - 3 days`,
/// `between 1.5 and 3 days`.
fn counts_unit(c: &Ctx<'_>) -> bool {
    let end = c.end;
    // The chart to the right is complete. Read a whole UNIT, including
    // `business days` and `working days`, rather than guessing from its
    // first word. A calendar date in another paragraph is independent.
    let unit_at = |i| {
        c.nodes_at(i, UNIT).any(|unit| {
            let span = Ctx { end: unit.end as usize, ..*c };
            !span.has_paragraph_break() && !span.has_skipped_address()
        })
    };
    if unit_at(end) {
        return true;
    }
    if end >= c.lexed.len() || !range_connector(c.word(end)) {
        return false;
    }
    let before = c.before().filter(|_| c.joins_previous(c.start)).map(|i| c.word(i));
    let dash = matches!(c.word(end), "-" | "–") && !c.lexeme(end).glued;
    // Preserve the original one-word rule, including "a day" and
    // descending counts. A spelled number can have a lexicon entry
    // without a standalone NUM node.
    if end + 2 < c.lexed.len()
        && (c.lexeme(end + 1).kind == Kind::Numeral
            || !crate::lang::en::ENGLISH.lexicon().lookup(c.word(end + 1)).is_empty())
        && unit_at(end + 2)
        && c.nodes_at(end + 2, UNIT).any(|u| u.end as usize == end + 3)
    {
        return true;
    }
    // Preserve an already complete dotted range only after ruling
    // out shared units, as in "rose from 1.5 to 2.5 - 3 hours".
    if dash && ends_dotted_range(c) {
        return false;
    }
    // Beyond simple shared units ("after 1.5 and 3 hours"), require
    // "between" for "and". Otherwise a following duration can erase
    // a date in "since 5.12 and several days of logs".
    if c.word(end) == "and" && before != Some("between") {
        return false;
    }
    // A moved point can also end an explicit calendar range, as in
    // "from 5.12 until seven business days ago". Its magnitude says
    // nothing about the month. Use the range syntax and the anchor.
    // Match the same optional prepositions as the start-bound rules.
    let mut cue = c.start;
    for prep in ["on", "from"] {
        if c.joins_previous(cue) && c.word(cue - 1) == prep {
            cue -= 1;
        }
    }
    if c.joins_previous(cue) && matches!(c.word(cue - 1), "since" | "starting" | "beginning") {
        return false;
    }
    let opener = matches!(before, Some("from" | "between"));
    let calendar_link = matches!(c.word(end), "until" | "through" | "thru" | "till" | "til");
    let explicit = opener || matches!(before, Some("on" | "by" | "until" | "till")) || calendar_link;
    let date_comment = dash && before == Some("on");
    // dot_md has already verified that both fields are ASCII digits.
    let Some((whole, part)) = c.raw(c.start).split_once('.') else { return false };
    let lower = crate::dec::Dec::from_digits(whole.as_bytes(), part.as_bytes());
    let fraction = matches!(part, "5" | "25");
    let amount_start = end + 1;
    c.nodes_at(amount_start, AMOUNT).chain(c.nodes_at(amount_start, crate::lang::en::NUM)).any(|amount| {
        let i = amount.end as usize;
        let unit_start = if i < c.lexed.len() && c.is_punct(i, '-') && c.lexeme(i).glued { i + 1 } else { i };
        let vague = amount.dim == AMOUNT && term(&amount.value).1 & crate::lang::en::time::duration::VAGUE != 0;
        // Compare actual values even for halves and quarters. AMOUNT
        // stores thousandths, including the estimate for "a few".
        let upper = if amount.dim == AMOUNT {
            crate::dec::Dec::new(i128::from(term(&amount.value).0), 3)
        } else {
            amount.value.num().map(|n| n.value)
        };
        if !upper.is_some_and(|n| n.is_zero() || n > lower) || (!fraction && (explicit || vague)) {
            return false;
        }
        c.nodes_at(unit_start, UNIT).any(|unit| {
            let tail = unit.end as usize;
            let span = Ctx { end: tail, ..*c };
            if span.has_paragraph_break() || span.has_skipped_address() {
                return false;
            }
            if date_comment && vague {
                return false;
            }
            let mut moves = c.nodes_at(amount_start, DT).filter(|dt| dt.end as usize > tail);
            let Some(point) = moves.next() else {
                // A spaced dash can introduce an independent comment.
                // Prefer a date unless the first number looks like a
                // half or quarter and the second is a definite count.
                if !dash {
                    // An unresolved "until" bound can leave an independent
                    // start date. "Plan on 1.5 to 3 business days" instead
                    // shares the unit between both counts.
                    return !calendar_link;
                }
                // A query window may end immediately after the unit,
                // before the rest of a deadline comment is visible.
                if matches!(before, Some("before" | "than" | "until" | "till" | "til" | "through" | "thru")) {
                    return false;
                }
                let continued = c.joins_previous(tail) && c.lexeme(tail).is_alnum();
                let elapsed = before == Some("after") && continued && c.word(tail) == "of";
                return fraction && !vague && !date_comment && (!continued || elapsed);
            };
            // Only a relative day or the present instant supplies a
            // count anchor here. Named dates, holidays and modified
            // periods all keep the calendar reading.
            let relative = crate::lang::en::time::plain(c, &point.value).is_some_and(|p| {
                matches!(p.date, DateSpec::Rel { grain: TimeGrain::Day, .. } | DateSpec::CurrentDate)
                    || matches!(p.time, crate::time::spec::TimeOfDay::Now)
            });
            relative
                && match c.word(tail) {
                    "from" | "after" | "before" | "later" => true,
                    "ago" => !date_comment && !opener,
                    _ => false,
                }
        })
    })
}

/// A second dotted date already closes a range before a spaced dash.
/// The earlier date has not been added to the chart yet.
pub(in crate::lang) fn ends_dotted_range(c: &Ctx<'_>) -> bool {
    let i = c.start;
    if i < 2 || !range_connector(c.word(i - 1)) || (c.word(i - 1) == "and" && (i < 3 || c.word(i - 3) != "between")) {
        return false;
    }
    let range = Ctx { start: i - 2, end: i + 1, ..*c };
    dot_md(c.raw(i - 2)).is_some()
        && dot_md(c.raw(i)).is_some()
        && !range.has_paragraph_break()
        && !range.has_skipped_address()
}

pub(in crate::lang) fn b_md_dot(_: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (m, d) = dot_md(c.raw(c.start))?;
    if counts_unit(c) {
        return None;
    }
    md(c, m, d)
}

pub(in crate::lang) fn b_weekday_dot(_: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (m, d) = dot_md(c.raw(c.end - 1))?;
    md(c, m, d)
}

/// The child that holds the value, the rule's others being words.
pub(in crate::lang) fn b_same(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    Some(v[0])
}

/// A month and day with the year from the last child.
pub(in crate::lang) fn b_md_year(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let DateSpec::Cal { year: YearRef::Any, month, day, weekday } = date_of(c, &v[0])? else { return None };
    // `11/20, 12 of Nov` lists two days.
    let comma = (c.start..c.end).any(|i| c.word(i) == ",");
    if day == 0 || (comma && term(v.last()?).1 & SHORT != 0) {
        return None;
    }
    emit_date(c, DateSpec::Cal { year: year_ref(v.last()?), month, day, weekday })
}

pub(in crate::lang) fn numeric_year(v: &Value) -> Option<YearRef> {
    match dig_len(v) {
        4 => Some(YearRef::Abs(i16::try_from(term(v).0).ok()?)),
        2 => Some(year_ref(&Value::Term { value: term(v).0, flags: SHORT })),
        _ => None,
    }
}

/// `5/3/18`, `01/22/2016`, or `13/04/21` when the first number cannot be
/// a month.
pub(in crate::lang) fn b_mdy(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if dig_len(&v[0]) > 2 || dig_len(&v[1]) > 2 {
        return None;
    }
    let (a, b) = (term(&v[0]).0, term(&v[1]).0);
    let (m, d) = if a > 12 { (b, a) } else { (a, b) };
    emit_date(c, cal(numeric_year(&v[2])?, m, d, 0)?)
}

/// `23.04.2022`: day first.
pub(in crate::lang) fn b_dmy(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if dig_len(&v[0]) > 2 || dig_len(&v[1]) > 2 {
        return None;
    }
    let (a, b) = (term(&v[0]).0, term(&v[1]).0);
    let (m, d) = if b > 12 { (a, b) } else { (b, a) };
    emit_date(c, cal(numeric_year(&v[2])?, m, d, 0)?)
}

pub(in crate::lang) fn b_ymd(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if dig_len(&v[0]) != 4 || dig_len(&v[1]) > 2 || dig_len(&v[2]) > 2 {
        return None;
    }
    emit_date(c, cal(YearRef::Abs(i16::try_from(term(&v[0]).0).ok()?), term(&v[1]).0, term(&v[2]).0, 0)?)
}

/// `20161016`.
pub(in crate::lang) fn b_yyyymmdd(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if dig_len(&v[0]) != 8 {
        return None;
    }
    let n = term(&v[0]).0;
    let y = n / 10_000;
    if !(1900..2100).contains(&y) {
        return None;
    }
    emit_date(c, cal(YearRef::Abs(y as i16), n / 100 % 100, n % 100, 0)?)
}

pub(in crate::lang) fn year_digits(v: &Value) -> Option<YearRef> {
    (dig_len(v) == 4).then(|| YearRef::Abs(term(v).0 as i16))
}

pub(in crate::lang) fn small(v: &Value) -> Option<i64> {
    (dig_len(v) <= 2).then(|| term(v).0)
}

// `2019/aug/01`, `05-aug-2016`, `sep-23-2020` and the other orders of a
// year, a month name and a day.
pub(in crate::lang) fn b_y_mon_d(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit_date(c, cal(year_digits(&v[0])?, term(&v[2]).0, small(&v[4])?, 0)?)
}

pub(in crate::lang) fn b_d_mon_y(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit_date(c, cal(year_digits(&v[4])?, term(&v[2]).0, small(&v[0])?, 0)?)
}

pub(in crate::lang) fn b_mon_d_y(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit_date(c, cal(year_digits(&v[4])?, term(&v[0]).0, small(&v[2])?, 0)?)
}

pub(in crate::lang) fn b_mon_y_d(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit_date(c, cal(year_digits(&v[2])?, term(&v[0]).0, small(&v[4])?, 0)?)
}

pub(in crate::lang) fn b_y_d_mon(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit_date(c, cal(year_digits(&v[0])?, term(&v[4]).0, small(&v[2])?, 0)?)
}

pub(in crate::lang) fn b_d_y_mon(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit_date(c, cal(year_digits(&v[2])?, term(&v[4]).0, small(&v[0])?, 0)?)
}

/// `2016 10 16`.
pub(in crate::lang) fn b_ymd_spaced(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if dig_len(&v[1]) != 2 || dig_len(&v[2]) != 2 {
        return None;
    }
    emit_date(c, cal(year_digits(&v[0])?, term(&v[1]).0, term(&v[2]).0, 0)?)
}

/// A weekday before a full date says nothing more: `Tue May 9`.
pub(in crate::lang) fn b_weekday_date(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if term(&v[0]).1 & PLURAL != 0 {
        return None;
    }
    match date_of(c, v.last()?)? {
        DateSpec::Cal { month, day, .. } if month > 0 && day > 0 => Some(*v.last()?),
        _ => None,
    }
}
