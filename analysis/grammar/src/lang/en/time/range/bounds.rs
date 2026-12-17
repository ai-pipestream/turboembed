use super::*;

/// Whether the match ends in a bare `the <unit>` that the next word goes
/// on naming, so the bound declines and the longer point reads alone.
fn bare_unit_goes_on(date: DateSpec, c: &Ctx<'_>) -> bool {
    if !matches!(date, DateSpec::Rel { n: 0, .. } | DateSpec::Fortnight { n: 0 }) || c.end < 2 {
        return false;
    }
    let Some(next) = c.after() else { return false };
    match c.word(c.end - 2) {
        "the" => matches!(c.word(next), "of" | "after"),
        "de" | "het" => c.word(next) == "van" || c.lexeme(next).kind == Kind::Numeral,
        _ => false,
    }
}

pub(super) enum DateCue {
    Until,
    By,
}

impl DateCue {
    /// Until includes any whole period. By includes only a single day,
    /// including the day reached by a move without a clock part.
    pub(super) fn relation(self, c: &Ctx<'_>, v: &Value) -> Option<Relation> {
        let TimeValue::Point { point, modifier, clip } = tval(c, v)? else { return None };
        if matches!(self, Self::Until) && bare_unit_goes_on(point.date, c) {
            return None;
        }
        let whole = point.date != DateSpec::None
            && point.time == TimeOfDay::None
            && !point.shift.parts().iter().any(|(unit, _)| unit.is_clock())
            && modifier.portion == Portion::Whole
            && !clip;
        let include = whole && (matches!(self, Self::Until) || point.date.is_day() || !point.shift.is_zero());
        Some(if include { Relation::Until } else { Relation::Before })
    }
}

// Connectors.

pub(in crate::lang) fn b_empty(_: &[Value], _: &Ctx<'_>) -> Option<Value> {
    Some(Value::Empty)
}

/// A child that is a point, carried up as it is.
pub(in crate::lang) fn b_point(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    any_point(c, &v[0]).map(|_| v[0])
}

/// A decade with its article, as a range bound: `from the 80s to the
/// 90s`, `between the 1980s and the 1990s`.
pub(in crate::lang) fn b_the_decade(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (point, modifier) = any_point(c, &v[0])?;
    (modifier.is_none() && point.shift.is_zero() && matches!(point.date, DateSpec::Decade { .. })).then_some(v[0])
}

/// A clock time or an hour, as a bound of a clock range.
pub(in crate::lang) fn b_tpoint(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    clock_of(c, &v[0]).map(|_| v[0])
}

/// A point modified only by a portion, which a range bound reads as its
/// edge: `the end of 2008`.
pub(in crate::lang) fn b_edge_point(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (_, m) = any_point(c, &v[0])?;
    (m.relation == Relation::None && matches!(m.portion, Portion::Start | Portion::Mid | Portion::End)).then_some(v[0])
}

// Date ranges.

/// A day of an open month, `the 21st`, which is a time only after `on`.
pub(in crate::lang) fn open_day(d: DateSpec) -> bool {
    matches!(d, DateSpec::Cal { month: 0, day: 1.., weekday: 0, .. })
}

/// A range bound that names a date or a period: the point and the edge
/// it takes. A day moved by whole days, weeks, months or years is a bound
/// too (`9 days from today`); a clock move is not.
pub(super) fn date_bound(c: &Ctx<'_>, v: &Value) -> Option<(Point, Edge)> {
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v)? else { return None };
    let moved_day = point.time == TimeOfDay::None
        && point.date.is_day()
        && point.shift.parts().iter().all(|(unit, _)| !unit.is_clock());
    if !(point.shift.is_zero() || moved_day) || modifier.relation != Relation::None {
        return None;
    }
    match (point.date, point.time) {
        (DateSpec::None, TimeOfDay::Now) | (_, TimeOfDay::None) => {}
        _ => return None,
    }
    if matches!(point.date, DateSpec::Undefined { .. }) || open_day(point.date) {
        return None;
    }
    let edge = match modifier.portion {
        Portion::Whole => Edge::Start,
        Portion::Start => Edge::ExplicitStart,
        Portion::Mid => Edge::Mid,
        Portion::End => Edge::End,
        _ => return None,
    };
    Some((point, edge))
}

/// The start's year, when the text gives it only with the end: `May to
/// Oct 2020`, `Nov-Feb 2017` (the November before).
pub(super) fn with_end_year(start: DateSpec, end: DateSpec) -> DateSpec {
    let (DateSpec::Cal { year: YearRef::Any, month, day, weekday }, DateSpec::Cal { year, month: em, day: ed, .. }) =
        (start, end)
    else {
        return start;
    };
    if month == 0 || em == 0 {
        return start;
    }
    let before = (month, day) > (em, ed);
    let year = match year {
        YearRef::Abs(y) => YearRef::Abs(if before { y - 1 } else { y }),
        YearRef::Rel(n) => YearRef::Rel(if before { n - 1 } else { n }),
        _ => return start,
    };
    DateSpec::Cal { year, month, day, weekday }
}

/// A weekday that ends a range falls in the start's week: `from next
/// Monday to Friday`.
pub(super) fn in_start_week(start: DateSpec, end: DateSpec) -> DateSpec {
    match (start, end) {
        (DateSpec::WeekdayRel { weeks, .. }, DateSpec::Cal { year: YearRef::Any, month: 0, day: 0, weekday })
            if weekday > 0 =>
        {
            DateSpec::WeekdayRel { weekday, weeks }
        }
        _ => end,
    }
}

/// A clock time or the present, as a bound of a range with the other:
/// `between now and eight o'clock`.
pub(super) fn time_bound(c: &Ctx<'_>, v: &Value) -> Option<Point> {
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v)? else { return None };
    let fits = modifier.is_none() && point.shift.is_zero() && point.date == DateSpec::None;
    (fits && matches!(point.time, TimeOfDay::Clock(_) | TimeOfDay::Now)).then_some(point)
}

pub(super) fn between(c: &Ctx<'_>, a: &Value, b: &Value) -> Option<Value> {
    if let (Some(s), Some(e)) = (plain(c, a), plain(c, b)) {
        let now_to_shift = s.date == DateSpec::None
            && s.time == TimeOfDay::Now
            && s.shift.is_zero()
            && e.date == DateSpec::None
            && e.time == TimeOfDay::Now
            && !e.shift.is_zero();
        let dt_to_clock = s.date.is_day()
            && matches!(s.time, TimeOfDay::Clock(_))
            && s.shift.is_zero()
            && e.date == DateSpec::None
            && matches!(e.time, TimeOfDay::Clock(_))
            && e.shift.is_zero();
        if now_to_shift || dt_to_clock {
            let range = Range::Between { start: s, start_edge: Edge::Start, end: e, end_edge: Edge::Start };
            return emit(c, TimeValue::range(range));
        }
    }
    if let (Some(s), Some(e)) = (time_bound(c, a), time_bound(c, b))
        && (s.time == TimeOfDay::Now) != (e.time == TimeOfDay::Now)
    {
        let range = Range::Between { start: s, start_edge: Edge::Start, end: e, end_edge: Edge::Start };
        return emit(c, TimeValue::range(range));
    }
    let (mut sp, se) = date_bound(c, a)?;
    let (mut ep, ee) = date_bound(c, b)?;
    sp.date = with_end_year(sp.date, ep.date);
    ep.date = in_start_week(sp.date, ep.date);
    let range = Range::Between { start: sp, start_edge: se, end: ep, end_edge: ee };
    emit(c, TimeValue::range(range))
}

pub(in crate::lang) fn b_range(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    between(c, &v[0], v.last()?)
}

/// Whether a point starts a bare `to date` range. A relative year does
/// not: `this year to date` is the year to date, and `last year to date`
/// keeps last year. Neither does another kind of year.
pub(in crate::lang) fn bare_to_date_start(c: &Ctx<'_>, v: &Value) -> bool {
    !any_point(c, v).is_some_and(|(p, _)| {
        matches!(p.date, DateSpec::Rel { grain: TimeGrain::Year, .. } | DateSpec::OtherYear { .. })
    })
}

/// `month to date`, `week to date`, `quarter to date`: the reference
/// period from its first day to the reference day.
pub(in crate::lang) fn b_period_word_to_date(c: &Ctx<'_>, grain: TimeGrain) -> Option<Value> {
    let start = Point::date(DateSpec::Rel { grain, n: 0 });
    let range = Range::Between {
        start,
        start_edge: Edge::Start,
        end: Point::date(DateSpec::CurrentDate),
        end_edge: Edge::Start,
    };
    emit(c, TimeValue::range(range))
}

/// `since 2024 to date`, `after 2024 to date`: a lower bound closed by
/// the reference day, as `from 2024 to date` reads. `since` starts at
/// the point, `after` past it; any other bound stays open.
pub(in crate::lang) fn b_moded_to_date(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if date_of(c, v.last()?) != Some(DateSpec::CurrentDate) {
        return None;
    }
    let TimeValue::Point { point, modifier, clip: false } = tval(c, &v[0])? else { return None };
    let start_edge = match modifier.relation {
        Relation::Since => Edge::Start,
        Relation::After => Edge::End,
        _ => return None,
    };
    if modifier.portion != Portion::Whole || !point.shift.is_zero() {
        return None;
    }
    let (date, TimeOfDay::None) = (point.date, point.time) else { return None };
    if matches!(date, DateSpec::Undefined { .. }) || open_day(date) {
        return None;
    }
    let mut start = point;
    start.date = with_end_year(date, DateSpec::CurrentDate);
    let range = Range::Between { start, start_edge, end: Point::date(DateSpec::CurrentDate), end_edge: Edge::Start };
    emit(c, TimeValue::range(range))
}

/// `2 weeks starting the year to date`: the length starts on January 1
/// and covers the whole phrase, as without the article.
pub(in crate::lang) fn b_for_the_year_to_date(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let length = duration_of(c, &v[0])?;
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v.last()?)? else { return None };
    if !modifier.is_none() || !point.shift.is_zero() || point.date != DateSpec::YearToDate {
        return None;
    }
    emit(c, TimeValue::range(Range::For { start: point, length }))
}

/// `from 4-23 in next month`, `between 3 and 12 of Sept`: two days of
/// the month that follows.
pub(in crate::lang) fn days_of(c: &Ctx<'_>, d1: &Value, d2: &Value, month: &Value) -> Option<Value> {
    let (year, m) = month_of(c, month)?;
    let day = |d: &Value| -> Option<DateSpec> {
        let d = u8::try_from(term(d).0).ok()?;
        Some(match m {
            MonthRef::Abs(month) => DateSpec::Cal { year, month, day: d, weekday: 0 },
            MonthRef::Rel(months) => DateSpec::RelMonthDay { months, day: d },
        })
    };
    let (s, e) = (Point::date(day(d1)?), Point::date(day(d2)?));
    emit(c, TimeValue::range(Range::Between { start: s, start_edge: Edge::Start, end: e, end_edge: Edge::Start }))
}

pub(in crate::lang) fn b_days_of(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    // The connector is a child unless it is `and`.
    days_of(c, &v[0], &v[v.len() - 2], v.last()?)
}

/// `November 18-19`, `april 9th through 17th`, with a year after.
pub(in crate::lang) fn b_month_days(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let month = u8::try_from(term(&v[0]).0).ok()?;
    let year = match v.get(4) {
        Some(y) => year_ref(y),
        None => YearRef::Any,
    };
    let day =
        |d: &Value| Some(Point::date(DateSpec::Cal { year, month, day: u8::try_from(term(d).0).ok()?, weekday: 0 }));
    let range = Range::Between { start: day(&v[1])?, start_edge: Edge::Start, end: day(&v[3])?, end_edge: Edge::Start };
    emit(c, TimeValue::range(range))
}

/// `3 to 5 days from today`, `3 to 5 days before today`, `de 3 a 5 días
/// después de hoy`: the window from where the nearer count moves the point
/// to the end of where the farther one does, or the mirror window for a
/// move back (`before`, `antes de`). Each count is in the one unit. A
/// reversed pair (`5 to 3 days`) reads as the ordered one. A fraction
/// moves by its exact length ([`Duration::exact`]: `1.5 days` is 36
/// hours), and one with no fixed length (`1.5 months`) names no range. A
/// day moves by any unit, a move in clock units from it starting at its
/// 00:00, or from now when the day is today (`3 to 5 hours from today`);
/// a clock moves by clock units only.
pub(in crate::lang) fn counted_move(
    c: &Ctx<'_>,
    lower: &Value,
    upper: &Value,
    unit: &Value,
    point: &Value,
    back: bool,
) -> Option<Value> {
    let point = plain(c, point)?;
    let day = point.time == TimeOfDay::None && point.date.is_day();
    if !point.shift.is_zero() || !(day || matches!(point.time, TimeOfDay::Clock(_))) {
        return None;
    }
    // Clock units from a day followed by a part of it (`3 to 5 hours from
    // tomorrow morning`) do not start at its 00:00, as one such move does
    // not (`3 hours after tomorrow morning`).
    if day && unit_of(unit)?.0.is_clock() && super::modifiers::part_of_day_follows(c) {
        return None;
    }
    counted(c, lower, upper, unit, point, back)
}

/// `3 to 5 days ago`, `hace de 3 a 5 días`: a counted move back from
/// today, or from now in clock units, as `5 days ago` and `5 hours ago`
/// move.
pub(in crate::lang) fn counted_ago(c: &Ctx<'_>, lower: &Value, upper: &Value, unit: &Value) -> Option<Value> {
    let clock = unit_of(unit)?.0.is_clock();
    let point = if clock {
        Point { time: TimeOfDay::Now, ..Point::default() }
    } else {
        Point::date(DateSpec::Rel { grain: TimeGrain::Day, n: 0 })
    };
    counted(c, lower, upper, unit, point, true)
}

fn counted(c: &Ctx<'_>, lower: &Value, upper: &Value, unit: &Value, point: Point, back: bool) -> Option<Value> {
    let ((a, a_flags), (b, b_flags)) = (term(lower), term(upper));
    if a_flags != 0 || b_flags != 0 {
        return None;
    }
    let (near, far) = (length(a.min(b), unit)?.exact()?, length(a.max(b), unit)?.exact()?);
    // A clock moves by clock units only: test the written unit, not the
    // exacted length, so `1.5 to 2.5 days from 5pm` forms no window.
    let clock_unit = unit_of(unit)?.0.is_clock();
    if point.time != TimeOfDay::None && !clock_unit {
        return None;
    }
    let (start, end) = if back { (far.negated(), near.negated()) } else { (near, far) };
    // A count in clock units moves as one such move does (`moved_point`),
    // from now when the day is today. A count in days stays a move in
    // days even when its fraction comes to hours (`1.5 to 3 days`).
    let at = |shift: Duration| {
        if clock_unit { super::modifiers::moved_point(point, &shift) } else { Some(Point { shift, ..point }) }
    };
    let (start, end) = (at(start)?, at(end)?);
    emit(c, TimeValue::range(Range::Between { start, start_edge: Edge::Start, end, end_edge: Edge::Start }))
}

/// The lexeme after the cue word at `at`, past a hyphen when one follows
/// it and past any invisible separator lexemes (U+200B, U+2060, U+FEFF),
/// which join a negation to its relation word like the hyphen does. The
/// rule's item takes only a hyphen glued to the cue word or a separator;
/// the word after a hyphen must be glued to it too, so `later- than` is
/// no cue.
pub(super) fn past_cue_hyphen(c: &Ctx<'_>, at: usize) -> Option<usize> {
    let mut i = at + 1;
    while c
        .lexed
        .lexemes
        .get(i)
        .is_some_and(|l| crate::engine::lexer::invisible_separator(c.text, l.start, l.end, l.kind))
    {
        i += 1;
    }
    if !c.is_punct(i, '-') {
        return Some(i);
    }
    // A separator before the hyphen leaves it touching the separator, not the cue.
    (i == at + 1 && c.lexeme(i + 1).glued).then_some(i + 1)
}
