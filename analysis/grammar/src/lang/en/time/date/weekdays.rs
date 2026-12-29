use super::*;

// Weekdays.

/// Whether `prefix` before the weekday word `weekday` names a holiday or
/// a day of the year (`black friday`, `cyber monday`, `ash wednesday`,
/// super bowl's `bowl sunday`) rather than this week's weekday. The
/// grammar reads the ones it knows as holidays; the others stay free text.
/// Both words are lowercase.
pub fn holiday_weekday(prefix: &str, weekday: &str) -> bool {
    match weekday {
        "monday" => matches!(prefix, "black" | "cyber" | "whit" | "holy" | "blue" | "plough"),
        "tuesday" => matches!(prefix, "black" | "giving" | "fat" | "shrove" | "pancake" | "holy"),
        "wednesday" => matches!(prefix, "black" | "ash" | "spy" | "holy"),
        "thursday" => matches!(prefix, "black" | "maundy" | "holy"),
        "friday" => matches!(prefix, "black" | "good"),
        "saturday" => matches!(prefix, "black" | "holy" | "business"),
        "sunday" => matches!(prefix, "black" | "palm" | "bowl" | "whit" | "trinity" | "mothering" | "remembrance"),
        _ => false,
    }
}

/// Whether `c` joins the words of a holiday's name as a hyphen does
/// (`black-friday`): the ASCII hyphen, a Unicode hyphen (U+2010), an en
/// dash (U+2013) or an em dash (U+2014).
pub fn holiday_name_dash(c: char) -> bool {
    matches!(c, '-' | '\u{2010}' | '\u{2013}' | '\u{2014}')
}

pub(in crate::lang) fn weekday(v: &Value) -> Option<u8> {
    let (w, f) = term(v);
    (f & PLURAL == 0).then_some(w as u8)
}

pub(in crate::lang) fn b_wd(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit_date(c, DateSpec::Cal { year: YearRef::Any, month: 0, day: 0, weekday: weekday(&v[0])? })
}

pub(super) fn rel_weekday(c: &Ctx<'_>, rel_v: &Value, wd: u8) -> Option<Value> {
    let (n, kind) = term(rel_v);
    emit_date(
        c,
        match kind {
            rel::PAST => DateSpec::WeekdayPast { weekday: wd },
            rel::UPCOMING | rel::THIS => DateSpec::WeekdayRel { weekday: wd, weeks: 0 },
            _ => DateSpec::WeekdayRel { weekday: wd, weeks: n as i8 },
        },
    )
}

pub(in crate::lang) fn b_wd_rel(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    rel_weekday(c, &v[0], weekday(&v[1])?)
}

pub(in crate::lang) fn b_wd_this_rel(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if !matches!(term(&v[0]).1, rel::PAST | rel::UPCOMING) {
        return None;
    }
    rel_weekday(c, &v[0], weekday(&v[1])?)
}

pub(in crate::lang) fn b_wd_day(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    crate::time::comparison::horizontal_gaps(c, c.start).then_some(())?;
    emit_date(c, DateSpec::WeekdayDay { weekday: weekday(&v[0])?, day: term(&v[1]).0 as u8, this_month: false })
}

pub(in crate::lang) fn b_wd_the_day(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit_date(c, DateSpec::WeekdayDay { weekday: weekday(&v[0])?, day: term(&v[1]).0 as u8, this_month: true })
}

pub(super) fn weeks(v: &Value) -> i8 {
    match term(v).1 {
        rel::THIS | rel::UPCOMING => 0,
        _ => term(v).0 as i8,
    }
}

/// `next week Wednesday`.
pub(in crate::lang) fn b_week_wd(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit_date(c, DateSpec::WeekdayRel { weekday: weekday(&v[1])?, weeks: weeks(&v[0]) })
}

/// `Tuesday of next week`.
pub(in crate::lang) fn b_wd_of_week(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit_date(c, DateSpec::WeekdayRel { weekday: weekday(&v[0])?, weeks: weeks(&v[1]) })
}

pub(in crate::lang) fn b_dom(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit_date(c, cal(YearRef::Any, 0, term(&v[0]).0, 0)?)
}

pub(in crate::lang) fn b_dom_ordinal(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (term(&v[0]).1 & ORDINAL != 0).then(|| b_dom(v, c))?
}

// Days named from the reference.

pub(in crate::lang) fn b_dayword(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (n, f) = term(&v[0]);
    (f & TONIGHT == 0).then(|| emit_date(c, DateSpec::Rel { grain: TimeGrain::Day, n: n as i16 }))?
}

pub(in crate::lang) fn day_rel(c: &Ctx<'_>, n: i16) -> Option<Value> {
    emit_date(c, DateSpec::Rel { grain: TimeGrain::Day, n })
}

/// Leave `next` to the following date in `a day after next Monday`.
pub(super) fn b_day_after_next(_: &[Value], c: &Ctx<'_>) -> Option<Value> {
    use crate::{ENGLISH_TIMES, Grammar};
    if let Some(i) = c.after()
        && ENGLISH_TIMES
            .lexicon()
            .lookup(c.word(i))
            .iter()
            .any(|e| matches!(e.dim, WEEKDAY | UNIT | MONTH | SEASON | HOLIDAY))
    {
        return None;
    }
    day_rel(c, 2)
}

/// `next business day`, `the following working day`: one working day after
/// today, skipping weekends.
pub(super) fn b_next_business_day(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if term(&v[0]).1 != rel::NEXT {
        return None;
    }
    let (unit, flags) = term(&v[1]);
    if unit != lexicon::unit(lexicon::BUSINESS_DAY, 1) || flags != 0 {
        return None;
    }
    emit_date(c, DateSpec::NextBusinessDay)
}

pub(in crate::lang) fn b_rel_month_day(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let months = match v.get(1) {
        Some(r) => weeks(r),
        None => 0,
    };
    emit_date(c, DateSpec::RelMonthDay { months, day: term(&v[0]).0 as u8 })
}

/// The month a child names, and its year: `July`, `July 2016`, `next
/// month`.
pub(in crate::lang) fn month_of(c: &Ctx<'_>, v: &Value) -> Option<(YearRef, MonthRef)> {
    match date_of(c, v)? {
        DateSpec::Cal { year, month, day: 0, weekday: 0 } if month > 0 => Some((year, MonthRef::Abs(month))),
        DateSpec::Rel { grain: TimeGrain::Month, n } => Some((YearRef::Rel(0), MonthRef::Rel(n as i8))),
        _ => None,
    }
}

/// The year a child names: `2016`, `next year`.
pub(in crate::lang) fn year_of(c: &Ctx<'_>, v: &Value) -> Option<YearRef> {
    match date_of(c, v)? {
        DateSpec::Cal { year, month: 0, day: 0, weekday: 0 } => Some(year),
        DateSpec::Rel { grain: TimeGrain::Year, n } => Some(YearRef::Rel(n)),
        _ => None,
    }
}

/// The position an ordinal names. A plural (`seconds`, `thirds`,
/// `segundos`, `tweeden`) is a unit or a denominator, never a position.
pub(in crate::lang) fn nth(v: &Value) -> Option<u8> {
    match v {
        Value::Ordinal(o) if !o.has(crate::value::flag::PLURAL) => u8::try_from(o.value).ok(),
        _ => None,
    }
}

pub(in crate::lang) fn b_nth_weekday(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (year, month) = month_of(c, &v[2])?;
    emit_date(c, DateSpec::NthWeekday { year, month, weekday: weekday(&v[1])?, n: nth(&v[0])? })
}

pub(in crate::lang) fn b_last_weekday(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (year, month) = month_of(c, &v[1])?;
    emit_date(c, DateSpec::NthWeekday { year, month, weekday: weekday(&v[0])?, n: 0 })
}

/// `1st week of Oct. on Friday`.
pub(in crate::lang) fn b_nth_week_weekday(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let month = MonthRef::Abs(term(&v[1]).0 as u8);
    emit_date(c, DateSpec::NthWeekday { year: YearRef::Any, month, weekday: weekday(&v[2])?, n: nth(&v[0])? })
}

// Months.

pub(in crate::lang) fn b_month(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit_date(c, cal(YearRef::Any, term(&v[0]).0, 0, 0)?)
}

pub(in crate::lang) fn b_rel_month(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (n, kind) = term(&v[0]);
    if !matches!(kind, rel::THIS | rel::NEXT | rel::LAST) {
        return None;
    }
    emit_date(c, cal(YearRef::Rel(n as i16), term(&v[1]).0, 0, 0)?)
}

/// `April 2017`, `June of 1992`, `April of 87`: two digits only after
/// `of`.
pub(in crate::lang) fn b_month_year(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let y = v.last()?;
    if term(y).1 & SHORT != 0 && c.word(c.start + 1) != "of" {
        return None;
    }
    emit_date(c, cal(year_ref(y), term(&v[0]).0, 0, 0)?)
}

pub(in crate::lang) fn b_month_sep_year(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit_date(c, cal(full_year(&v[2])?, term(&v[0]).0, 0, 0)?)
}

pub(in crate::lang) fn b_year_month(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit_date(c, cal(full_year(&v[0])?, term(&v[1]).0, 0, 0)?)
}

/// `2015-3`, `2015-12`. A day glued on by a dash (`2015-12-03`,
/// `2015-12-03T15:00`) makes a full date, which reads the day, so the year
/// and month alone would only add nodes the day outranks. A year glued on
/// instead starts the second month of a span (`2024-01-2024-06`), which
/// needs this one.
pub(in crate::lang) fn b_ym_digits(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let touches = |i: usize| i < c.lexed.len() && c.lexeme(i - 1).end == c.lexeme(i).start;
    if c.after().is_some_and(|next| {
        touches(next)
            && c.word(next) == "-"
            && touches(next + 1)
            && matches!(c.word(next + 1).bytes().take_while(u8::is_ascii_digit).count(), 1..=2)
    }) {
        return None;
    }
    let m = small(&v[2])?;
    ((1..=12).contains(&m)).then(|| emit_date(c, cal(year_digits(&v[0])?, m, 0, 0)?))?
}

/// `12-2015`.
pub(in crate::lang) fn b_my_digits(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let m = small(&v[0])?;
    ((1..=12).contains(&m)).then(|| emit_date(c, cal(year_digits(&v[1])?, m, 0, 0)?))?
}

/// `the third month of 2021`.
pub(in crate::lang) fn b_nth_month(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let m = i64::from(nth(&v[0])?);
    emit_date(c, cal(year_of(c, &v[1])?, m, 0, 0)?)
}

// Periods.

pub(in crate::lang) fn b_period_year(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if term(&v[0]).1 & (SHORT | SPELLED) != 0 {
        return None;
    }
    emit_date(c, cal(year_ref(&v[0]), 0, 0, 0)?)
}

pub(in crate::lang) fn b_period_year_spelled(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if term(&v[0]).1 & SPELLED == 0 {
        return None;
    }
    emit_date(c, cal(year_ref(&v[0]), 0, 0, 0)?)
}

pub(in crate::lang) fn b_year_word(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    // English, Spanish and Dutch accept `=2019`. A comparison or another
    // operator owns its equals sign, even when the comparison is refused.
    // A dash glued after the year opens a dashed date, quarter or range
    // that reads without the `=` (`=2026-Q3` is the quarter, not the
    // year up to an open quarter).
    if c.is_punct(c.start, '=')
        && (c.after().is_some_and(|a| c.lexeme(a).glued && matches!(c.punct(a), Some('-' | '\u{2013}')))
            || crate::time::year_equality_prefix(&c.text[..c.lexeme(c.start + 1).start as usize])
                != Some(c.lexeme(c.start).start as usize))
    {
        return None;
    }
    emit_date(c, cal(full_year(&v[0])?, 0, 0, 0)?)
}

/// Either end of "from the Monday to the Friday" or "between the Monday
/// and the Friday" can take an article. The chart fills from the right,
/// so look up the earlier weekday in the lexicon.
fn weekday_article(c: &Ctx<'_>, before: usize) -> bool {
    let cue = c.word(before);
    if matches!(cue, "after" | "before" | "from") {
        return true;
    }
    if cue == "between" {
        return c.after().is_some_and(|i| c.joins_previous(i) && range_connector(c.word(i)));
    }
    if !range_connector(cue) || !c.joins_previous(before) {
        return false;
    }
    let mut start = before - 1;
    if !ENGLISH_TIMES.lexicon().lookup(c.word(start)).iter().any(|e| e.dim == WEEKDAY) {
        return false;
    }
    // "Monday and the Friday show" has no range opener.
    if cue != "and" {
        return true;
    }
    if c.joins_previous(start) && matches!(c.word(start - 1), "the" | "a") {
        start -= 1;
    }
    c.joins_previous(start) && c.word(start - 1) == "between"
}

/// Keep the date beside its weekday in "the Monday, August 10". "This
/// Monday" already has a determiner and "the sun" names no weekday.
pub(super) fn b_article_wd(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if !c.joins_previous(c.start) || !weekday_article(c, c.before()?) {
        return None;
    }
    let wd = Ctx { start: c.start + 1, ..*c };
    if c.word(c.start) == "a" {
        // "A Monday" starts directly with the weekday, unlike "the next Monday".
        c.nodes_at(wd.start, WEEKDAY).next()?;
    }
    if matches!(date_of(c, &v[0]), Some(DateSpec::Cal { month: 1.., day: 1.., .. })) {
        // A month and day disambiguate "Sun, August 16".
        c.nodes_at(wd.start, WEEKDAY).next()?;
    } else {
        if c.word(wd.start) == "this" || super::super::starts_ambiguous(&wd, WEEKDAY) {
            return None;
        }
        c.nodes_at(wd.start, WD).find(|n| n.end as usize == c.end && n.value == v[0])?;
    }
    b_same(v, c)
}
