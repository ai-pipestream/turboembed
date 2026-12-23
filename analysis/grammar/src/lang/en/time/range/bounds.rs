use super::*;
use turbo_analysis_layers::Date;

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

/// A counted stretch a sign or relation word bounds passes through with
/// the relation the rule set, so it surfaces as a range mention.
pub(in crate::lang) fn b_range_moded(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    matches!(tval(c, &v[0])?, TimeValue::Range { .. }).then_some(v[0])
}

/// A decade with its article, as a range bound: `from the 80s to the
/// 90s`, `between the 1980s and the 1990s`.
pub(in crate::lang) fn b_the_decade(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (point, modifier) = any_point(c, &v[0])?;
    (modifier.is_none() && point.shift.is_zero() && matches!(point.date, DateSpec::Decade { .. })).then_some(v[0])
}

/// A season with its year and its article, as a bound: `from the summer of
/// 2025 to the fall of 2025`, `through the next summer`. A season with no
/// year is no bound.
pub(in crate::lang) fn b_the_season(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    matches!(date_of(c, &v[0])?, DateSpec::Season { year: YearRef::Abs(_) | YearRef::Rel(_), .. }).then_some(v[0])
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

/// Dutch month words that name a bare `de` or `het` unit after it: full
/// names and unambiguous abbreviations, as the Dutch month lexicon spells
/// them. The Dutch keep guard reads the same list.
pub(in crate::lang) const NL_MONTHS: &[&str] = &[
    "januari",
    "februari",
    "maart",
    "april",
    "mei",
    "juni",
    "juli",
    "augustus",
    "september",
    "oktober",
    "november",
    "december",
    "feb",
    "febr",
    "mrt",
    "apr",
    "jun",
    "jul",
    "aug",
    "sep",
    "sept",
    "okt",
    "nov",
    "dec",
];

/// Whether the match ends in a bare unit of the reference that the next
/// word goes on naming, so a bound declines and the longer point reads
/// with the cue or alone. The article names the language: `the` takes
/// `of`, `after` and `before`; `de` and `het` take `van`, `na`, `erna`,
/// `daarna`, a number and a month name; `el` and `la` take `de`, `del`,
/// `después` and a number. `el fin de semana` ends in `de semana`, so
/// it is recognized before the article.
pub(in crate::lang) fn bare_unit_goes_on(date: DateSpec, c: &Ctx<'_>) -> bool {
    if !matches!(date, DateSpec::Rel { n: 0, .. } | DateSpec::Fortnight { n: 0 }) || c.end < 2 {
        return false;
    }
    let Some(next) = c.after().filter(|&next| c.joins_previous(next)) else { return false };
    let exact = match date.grain() {
        Some(TimeGrain::Year) => c.word(next).parse::<i64>().is_ok_and(|year| (1000..3000).contains(&year)),
        Some(TimeGrain::Week) => c.word(next).len() <= 2,
        _ => true,
    };
    let numbered =
        c.word(c.end - 1) != "quincena" && exact && super::through::numbers_the_unit(c, date, next, super::NUMBERED);
    // The Spanish lexer folds accents, so `después` reads as `despues`.
    let spanish_after = || numbered || matches!(c.word(next), "de" | "del" | "despues");
    if c.word(c.end - 2) == "de" && c.end >= 4 && c.word(c.end - 3) == "fin" && c.word(c.end - 4) == "el" {
        return spanish_after();
    }
    match c.word(c.end - 2) {
        "the" => matches!(c.word(next), "of" | "after" | "before"),
        "de" | "het" => {
            numbered || matches!(c.word(next), "van" | "na" | "erna" | "daarna") || NL_MONTHS.contains(&c.word(next))
        }
        "el" | "la" => spanish_after(),
        _ => false,
    }
}

// Date ranges.

/// A day of an open month, `the 21st`, which is a time only after `on`.
pub(in crate::lang) fn open_day(d: DateSpec) -> bool {
    matches!(d, DateSpec::Cal { month: 0, day: 1.., weekday: 0, .. })
}

/// A range bound that names a date or a period: the point and the edge
/// it takes. A day moved by whole days, weeks, months or years is a bound
/// too (`9 days from today`); a clock move is not, nor a move by a
/// fraction (`1.5 days after today` names 12:00 tomorrow, not a day).
/// A whole-hour fraction bounds the range at its instant instead
/// (`fractional_between` in the fractional module), while `36 hours after today` still
/// declines and each phrase reads on its own.
pub(in crate::lang) fn date_bound(c: &Ctx<'_>, v: &Value) -> Option<(Point, Edge)> {
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v)? else { return None };
    if open_day(point.date) {
        return None;
    }
    bound_edge(&point, &modifier).map(|edge| (point, edge))
}

/// A bound moved by whole days from an open day of the month: `de hoy a
/// 9 días después de 15` runs to the day nine days after the next 15th,
/// the day the move lands on, as `el día 15` resolves on its own. The
/// month of the other bound fills first ([`filled_day_bound`]); only with
/// no month to fill from does the open day bind at the reference.
fn moved_open_day_bound(c: &Ctx<'_>, v: &Value) -> Option<(Point, Edge)> {
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v)? else { return None };
    if !open_day(point.date) || point.shift.is_zero() {
        return None;
    }
    bound_edge(&point, &modifier).map(|edge| (point, edge))
}

/// The edge a bound point takes once its date is known to name a day.
/// A bare day takes its month from the other bound first, so this runs
/// after that fill.
fn bound_edge(point: &Point, modifier: &Modifier) -> Option<Edge> {
    let moved_day = point.time == TimeOfDay::None
        && point.date.is_day()
        && point.shift.is_whole()
        && point.shift.parts().iter().all(|(unit, _)| !unit.is_clock());
    if !(point.shift.is_zero() || moved_day) || modifier.relation != Relation::None {
        return None;
    }
    match (point.date, point.time) {
        (DateSpec::None, TimeOfDay::Now) | (_, TimeOfDay::None) => {}
        _ => return None,
    }
    if matches!(point.date, DateSpec::Undefined { .. }) {
        return None;
    }
    match modifier.portion {
        Portion::Whole => Some(Edge::Start),
        Portion::Start => Some(Edge::ExplicitStart),
        Portion::Mid => Some(Edge::Mid),
        Portion::End => Some(Edge::End),
        _ => None,
    }
}

/// Whether the month and day name a real date in the year `year`
/// pins them to. A year the text leaves open is tested in a leap year,
/// as an impossible date is; a relative year keeps its own leap years
/// unknown, so February 29 never takes one.
fn bound_day_fits(year: YearRef, month: u8, day: u8) -> bool {
    if (month, day) == (2, 29) {
        return match year {
            YearRef::Abs(y) => Date::new(i32::from(y), 2, 29).is_some(),
            // Both occurrences have to exist: 1900 was no leap year.
            YearRef::Short(y) => y % 4 == 0 && y != 0,
            YearRef::Any => true,
            YearRef::Rel(_) => false,
        };
    }
    let year = match year {
        YearRef::Abs(y) => i32::from(y),
        YearRef::Short(y) => 2000 + i32::from(y),
        YearRef::Any | YearRef::Rel(_) => 2000,
    };
    Date::new(year, month, day).is_some()
}

/// A bare day bound with its month filled from a full date on the other
/// side: `del 5 al 15/06` starts on June 5. A day the other month has
/// not falls in the month beside it (`del 15/06 al 31` ends on July 31),
/// which always keeps the range forward. A day that fits neither month,
/// or that runs the range backward, binds nothing, as before.
fn filled_day(other: DateSpec, day: u8, first: bool) -> Option<DateSpec> {
    let DateSpec::Cal { year, month: m @ 1..=12, day: dd @ 1..=31, .. } = other else { return None };
    if bound_day_fits(year, m, day) {
        let forward = if first { day <= dd } else { day >= dd };
        return forward.then_some(DateSpec::Cal { year, month: m, day, weekday: 0 });
    }
    let month = if first { m - 1 } else { m + 1 };
    bound_day_fits(year, month, day).then_some(DateSpec::Cal { year, month, day, weekday: 0 })
}

/// A bare day bound filled from the full date on the other side, with
/// the edge it takes. Only a bare day fills; any other bound `date_bound`
/// refuses still binds nothing.
pub(in crate::lang) fn filled_day_bound(c: &Ctx<'_>, v: &Value, other: DateSpec, first: bool) -> Option<(Point, Edge)> {
    let TimeValue::Point { mut point, modifier, clip: false } = tval(c, v)? else { return None };
    if !open_day(point.date) {
        return None;
    }
    let DateSpec::Cal { day, .. } = point.date else { return None };
    point.date = filled_day(other, day, first)?;
    bound_edge(&point, &modifier).map(|edge| (point, edge))
}

/// A descending pair of real days in one month keeps the written year
/// so the chart can refuse it. Keep the established February 29 pairing.
fn descending_days(year: YearRef, start: (u8, u8), end: (u8, u8)) -> bool {
    start.0 == end.0 && start.1 > end.1 && end.1 > 0 && start != (2, 29) && bound_day_fits(year, start.0, start.1)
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
    let before = (month, day) > (em, ed) && !descending_days(year, (month, day), (em, ed));
    let year = match year {
        YearRef::Abs(y) => YearRef::Abs(if before { y - 1 } else { y }),
        YearRef::Rel(n) => YearRef::Rel(if before { n - 1 } else { n }),
        _ => return start,
    };
    DateSpec::Cal { year, month, day, weekday }
}

/// The end's year, when the text gives it only with the start: `from
/// June 15 2026 to July 3` ends in 2026. A backward end keeps its own
/// roll (`from June 15 2026 to January 3` ends in 2027), as does
/// February 29 without a leap year to name.
pub(super) fn with_start_year(end: DateSpec, start: DateSpec) -> DateSpec {
    let DateSpec::Cal { month: em @ 1..=12, day: ed @ 1..=31, .. } = end else { return end };
    if !matches!(end, DateSpec::Cal { year: YearRef::Any, .. }) {
        return end;
    }
    let DateSpec::Cal { year, month: sm @ 1..=12, day: sd @ 1..=31, .. } = start else { return end };
    if matches!(year, YearRef::Any)
        || (em, ed) < (sm, sd) && !descending_days(year, (sm, sd), (em, ed))
        || !bound_day_fits(year, em, ed)
    {
        return end;
    }
    DateSpec::Cal { year, month: em, day: ed, weekday: 0 }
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
    if let Some(value) = super::fractional::fractional_between(c, a, b) {
        return Some(value);
    }
    let (mut sp, se) = date_bound(c, a)
        .or_else(|| filled_day_bound(c, a, date_of(c, b)?, true))
        .or_else(|| moved_open_day_bound(c, a))?;
    let (mut ep, ee) = date_bound(c, b)
        .or_else(|| filled_day_bound(c, b, date_of(c, a)?, false))
        .or_else(|| moved_open_day_bound(c, b))?;
    sp.date = with_end_year(sp.date, ep.date);
    ep.date = with_start_year(ep.date, sp.date);
    ep.date = in_start_week(sp.date, ep.date);
    let range = Range::Between { start: sp, start_edge: se, end: ep, end_edge: ee };
    emit(c, TimeValue::range(range))
}

pub(in crate::lang) fn b_range(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    // In "from 5.1 to 5.3 - a few days later", the longer
    // competing range starting at 5.3 would steal the May endpoint.
    if c.start + 2 < c.end
        && matches!(c.word(c.start + 1), "-" | "–")
        && !c.lexeme(c.start + 1).glued
        && crate::lang::en::time::date::ends_dotted_range(c)
        && c.nodes_at(c.start + 2, DT).any(|dt| dt.end as usize == c.end)
    {
        return None;
    }
    let end = date_of(c, v.last()?);
    if end.is_some_and(|end| bare_unit_goes_on(end, c)) {
        return None;
    }
    // `the winter of 2025-2026` is one winter (`b_winter_years`).
    if let Some(DateSpec::Season { year: YearRef::Abs(from), season: Season::Winter }) = date_of(c, &v[0])
        && end == Some(DateSpec::Cal { year: YearRef::Abs(from + 1), month: 0, day: 0, weekday: 0 })
        && matches!(c.word(c.end - 2), "-" | "\u{2013}")
    {
        return None;
    }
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

/// Whether an English relation word or sign takes `the` before `year to
/// date`. `since the year to date` is the year to date, read from `since
/// the year` and `to date` ([`b_moded_to_date`]), so the article rules
/// leave that point alone.
pub(in crate::lang) fn the_year_to_date(v: &[Value], c: &Ctx<'_>) -> bool {
    v.last().and_then(|point| date_of(c, point)) == Some(DateSpec::YearToDate)
        && (c.start..c.end).any(|i| c.word(i).eq_ignore_ascii_case("the"))
}

/// A bound that a relation word takes across `the` (`before the next
/// week`), unless the point is [`the_year_to_date`].
pub(in crate::lang) fn article_bound(v: &[Value], c: &Ctx<'_>, bound: crate::engine::Build) -> Option<Value> {
    (!the_year_to_date(v, c)).then(|| bound(v, c))?
}

/// `any time from X` stays one lower bound only while no range opens at
/// its `from` and runs past X. `any time from 3pm to 5pm` reads as the
/// range `from 3pm to 5pm` in a document, as in a query (#4764), and
/// `any time from 3pm` keeps its whole surface as a lower bound (#4749).
pub(in crate::lang) fn b_any_time_from(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let from = c.start + 2;
    // `to date` after the point closes the bound itself (`any time from
    // the year to date`), so a range that opens at `from` there yields.
    let to_date = c.nodes_at(c.end, DATE).any(|node| date_of(c, &node.value) == Some(DateSpec::CurrentDate));
    if !to_date
        && [RANGE, TRANGE, LRANGE].into_iter().any(|dim| c.nodes_at(from, dim).any(|node| node.end as usize > c.end))
    {
        return None;
    }
    article_bound(v, c, b_since)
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
/// and covers the whole phrase, as without the article. A comparison
/// before a clock length compares the length, as before any other period
/// (`less than 2 hours starting the year to date`).
pub(in crate::lang) fn b_for_the_year_to_date(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let length = duration_of(c, &v[0])?;
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v.last()?)? else { return None };
    if !modifier.is_none() || !point.shift.is_zero() || point.date != DateSpec::YearToDate {
        return None;
    }
    if compares_the_length(c, point, &length) {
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

/// A date followed by a day in a named month: both month mentions
/// belong to the same range in `May 31 to 2 in May`.
pub(super) fn day_in_month(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (year, MonthRef::Abs(month)) = month_of(c, &v[3])? else { return None };
    let day = u8::try_from(term(&v[2]).0).ok()?;
    let end = crate::lang::en::time::emit_date(c, DateSpec::Cal { year, month, day, weekday: 0 })?;
    between(c, &v[0], &end)
}

pub(super) const RANGE_MONTH_DAYS: &[Item] =
    &[node(MONTH), opt_word("."), opt_word(","), opt_word("the"), node(MDAY), node(TO), opt_word("the"), node(MDAY)];

pub(super) const RANGE_MONTH_DAYS_YEAR: &[Item] = &[
    node(MONTH),
    opt_word("."),
    opt_word(","),
    opt_word("the"),
    node(MDAY),
    node(TO),
    opt_word("the"),
    node(MDAY),
    opt_word(","),
    opt_word("in"),
    node(YEAR),
];

/// `November 18-19`, `april 9th through 17th`, with a year after.
pub(in crate::lang) fn b_month_days(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    // A dot belongs to a month abbreviation; a full name ends the sentence.
    if c.is_punct(c.start + 1, '.') && term(&v[0]).1 & crate::lang::en::time::ABBR == 0 {
        return None;
    }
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
/// a clock moves by clock units only. Yearless named dates take their
/// own upcoming occurrence, as the single move reads them.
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
    if !point.shift.is_zero() || !(day || matches!(point.time, TimeOfDay::Clock(_) | TimeOfDay::Now)) {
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
    let clock_unit = unit_of(unit)?.0.is_clock();
    if point.time != TimeOfDay::None && !clock_unit {
        return None;
    }
    let (near, far) = (length(a.min(b), unit)?.exact()?, length(a.max(b), unit)?.exact()?);
    let (start, end) = if back { (far.negated(), near.negated()) } else { (near, far) };
    // A count in clock units moves as one such move does (`moved_point`),
    // from now when the day is today. A count in days stays a move in
    // days even when its fraction comes to hours (`1.5 to 3 days`).
    let at =
        |shift: Duration| if clock_unit { super::moved_point(point, &shift) } else { Some(Point { shift, ..point }) };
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
    if !c.raw(i).starts_with(crate::engine::lexer::comparison_dash) {
        return Some(i);
    }
    // A separator before the hyphen leaves it touching the separator, not the cue.
    (i == at + 1 && c.lexeme(i + 1).glued).then_some(i + 1)
}
