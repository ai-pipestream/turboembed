use super::*;

/// The grain a unit word names as a period: `week`, `quarter`, `decade`.
pub(in crate::lang) fn unit_grain(v: &Value) -> Option<TimeGrain> {
    let u = term(v).0;
    Some(match (u & 255, u >> 8) {
        (0, 1) => TimeGrain::Year,
        (0, 10) => TimeGrain::Decade,
        (0, 100) => TimeGrain::Century,
        (1, 1) => TimeGrain::Month,
        (1, 3) => TimeGrain::Quarter,
        (2, 1) => TimeGrain::Week,
        (2, 2) => TimeGrain::Week,
        (3, 1) => TimeGrain::Weekend,
        (6, 1) => TimeGrain::Day,
        _ => return None,
    })
}

pub(super) fn is_fortnight(v: &Value) -> bool {
    term(v).0 == lexicon::unit(lexicon::WEEK, 2)
}

pub(super) fn period(c: &Ctx<'_>, unit: &Value, n: i16) -> Option<Value> {
    if term(unit).1 & PLURAL != 0 {
        return None;
    }
    if is_fortnight(unit) {
        return emit_date(c, DateSpec::Fortnight { n: n as i8 });
    }
    let grain = unit_grain(unit)?;
    emit_date(c, DateSpec::Rel { grain, n })
}

pub(in crate::lang) fn b_period_rel(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let n = term(&v[0]).0 as i16;
    if unit_grain(&v[1]) == Some(TimeGrain::Day) {
        return None;
    }
    period(c, &v[1], n)
}

pub(in crate::lang) fn b_period_the(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    period(c, &v[0], 0)
}

/// `the week of tomorrow`, Dutch `de maand van gisteren`. Only a single
/// week qualifies. A fortnight also has week grain.
pub(in crate::lang) fn b_period_of_day(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let unit = v.first()?;
    let grain = unit_grain(unit)?;
    if !matches!(grain, TimeGrain::Week | TimeGrain::Month | TimeGrain::Year)
        || is_fortnight(unit)
        || term(unit).1 & PLURAL != 0
    {
        return None;
    }
    let DateSpec::Rel { grain: TimeGrain::Day, n } = date_of(c, v.last()?)? else {
        return None;
    };
    if n == 0 {
        return period(c, unit, 0);
    }
    emit_date(c, DateSpec::PeriodOfDay { grain, days: n })
}

/// A following range starts on the day itself, as in `today until Friday`.
pub(in crate::lang) fn b_the_unit_of_day(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if c.after().is_some_and(|a| crate::lang::en::time::opens_range_end(c, a)) {
        return None;
    }
    b_period_of_day(v, c)
}

pub(in crate::lang) fn b_weekend(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (unit_grain(&v[0]) == Some(TimeGrain::Weekend)).then(|| period(c, &v[0], 0))?
}

pub(in crate::lang) fn b_week_after_next(_: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit_date(c, DateSpec::Rel { grain: TimeGrain::Week, n: 2 })
}

pub(in crate::lang) fn b_period_after_next(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if unit_grain(&v[0]) == Some(TimeGrain::Day) {
        return None;
    }
    period(c, &v[0], 2)
}

/// `the same week`, `that weekend`: a period the text does not place.
pub(in crate::lang) fn b_undefined(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if term(&v[0]).1 & PLURAL != 0 {
        return None;
    }
    let grain = unit_grain(&v[0])?;
    if !matches!(grain, TimeGrain::Week | TimeGrain::Weekend | TimeGrain::Month | TimeGrain::Year)
        || is_fortnight(&v[0])
    {
        return None;
    }
    let point = Point::date(DateSpec::Undefined { grain });
    emit(c, TimeValue::Point { point, modifier: Modifier::portion(Portion::Undefined), clip: false })
}

/// The year and week of an ISO week date: a four-digit year and a
/// two-digit week.
fn iso_week_parts(year: &Value, week: &Value) -> Option<(YearRef, u8)> {
    let y = term(year).0;
    if dig_len(year) != 4 || dig_zero(year) || !(1000..3000).contains(&y) || dig_len(week) != 2 {
        return None;
    }
    let w = term(week).0;
    ((1..=53).contains(&w)).then_some((YearRef::Abs(y as i16), w as u8))
}

/// `2026-W29`: an ISO week date is that week, not its year. A glued
/// weekday tail (`-2`) belongs to the weekday form, valid or not.
pub(in crate::lang) fn b_iso_week(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let glued = |i: usize| c.lexed.lexemes.get(i).is_some_and(|l| l.glued);
    if glued(c.end)
        && c.is_punct(c.end, '-')
        && glued(c.end + 1)
        && c.lexeme(c.end + 1).kind == Kind::Numeral
        && c.raw(c.end + 1).len() == 1
    {
        return None;
    }
    let (year, week) = iso_week_parts(&v[0], &v[1])?;
    emit_date(c, DateSpec::Week { year, week })
}

/// `2026-W29-2`: the written weekday of an ISO week date.
pub(in crate::lang) fn b_iso_week_day(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (year, week) = iso_week_parts(&v[0], &v[1])?;
    let weekday = term(&v[2]).0;
    if dig_len(&v[2]) != 1 || !(1..=7).contains(&weekday) {
        return None;
    }
    emit_date(c, DateSpec::WeekDay { year, week, weekday: weekday as u8 })
}

pub(in crate::lang) fn b_week_n(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    // `week 2 keer` counts times, so the number is no week. A glued,
    // next-paragraph or address-separated `keer` is not that complement.
    if c.after().is_some_and(|a| c.word(a) == "keer" && c.joins_previous(a) && !c.lexeme(a).glued) {
        return None;
    }
    let w = small(&v[0])?;
    let year = match v.get(1) {
        Some(y) => year_of(c, y)?,
        None => YearRef::Rel(0),
    };
    ((1..=53).contains(&w)).then(|| emit_date(c, DateSpec::Week { year, week: w as u8 }))?
}

/// Whether the lexeme at `pos` opens a moved date (`3 days from today`,
/// `3 dagen vanaf vandaag`) that `grammar` keeps as a mention. Every node
/// starting at `pos` is final once any earlier rule is
/// built or checked.
pub(in crate::lang) fn opens_moved_date(
    c: &Ctx<'_>,
    pos: usize,
    grammar: &dyn Grammar,
    moved: Dim,
    duration: Dim,
) -> bool {
    let stands = |m: &Node| grammar.keep(Output::Time, m, &Ctx { start: pos, end: m.end as usize, ..*c });
    c.nodes_at(pos, moved).any(|m| c.nodes_at(pos, duration).any(|d| d.end < m.end) && stands(m))
}

/// `week 3`, `the week 3`: that week of the year, read by `b_week_n`,
/// unless the number opens a moved date that `grammar` reads (`the week 3
/// days from today`, `semana 3 días después de hoy`): then it counts that
/// date's duration and names no week. Any other words after the number
/// keep the week (`week 3 day 2`, `week 3 days from the list`, `week 3
/// days before lunch`), and so does a moved date the grammar would not
/// keep as a mention, such as one across a paragraph break. `moved` is the
/// grammar's category of moved dates and `duration` its durations; a moved
/// date that starts at the number and runs past a duration starting there
/// is one the number counts. Every node starting at the number is final
/// when this rule is built.
pub(in crate::lang) fn week_number(
    v: &[Value],
    c: &Ctx<'_>,
    grammar: &dyn Grammar,
    moved: Dim,
    duration: Dim,
) -> Option<Value> {
    if opens_moved_date(c, c.end - 1, grammar, moved, duration) {
        return None;
    }
    b_week_n(v, c)
}

/// [`week_number`] with the English moved dates (`3 days from today`).
pub(in crate::lang) fn b_week_number(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    week_number(v, c, &crate::lang::en::time::ENGLISH_TIMES, DT, DUR)
}

pub(super) fn week_of(c: &Ctx<'_>, n: u8, of: &Value) -> Option<Value> {
    if let Some(year) = year_of(c, of) {
        return emit_date(c, DateSpec::Week { year, week: n });
    }
    let (year, month) = month_of(c, of)?;
    emit_date(c, DateSpec::MonthWeek { year, month, week: n })
}

pub(in crate::lang) fn b_nth_week(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let n = nth(&v[0])?;
    (1..=5).contains(&n).then(|| week_of(c, n, &v[1]))?
}

pub(in crate::lang) fn b_last_week(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    week_of(c, 0, &v[0])
}

// Quarters, halves, decades, centuries.

pub(in crate::lang) fn b_qtr(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    let q = small(&v[0])?;
    ((1..=4).contains(&q)).then(|| term_value(q, 0))?
}

pub(in crate::lang) fn quarter(c: &Ctx<'_>, year: YearRef, q: i64) -> Option<Value> {
    emit_date(c, DateSpec::Quarter { year, quarter: q as u8 })
}

pub(in crate::lang) fn b_quarter(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    quarter(c, YearRef::Any, term(&v[0]).0)
}

pub(in crate::lang) fn b_year_quarter(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    quarter(c, full_year(&v[0])?, term(v.last()?).0)
}

pub(in crate::lang) fn b_quarter_year(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    quarter(c, full_year(v.last()?)?, term(&v[0]).0)
}

pub(super) fn nth_quarter(v: &Value) -> Option<i64> {
    let q = i64::from(nth(v)?);
    (1..=4).contains(&q).then_some(q)
}

pub(in crate::lang) fn b_nth_quarter_of(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if term(&v[1]).0 != lexicon::unit(lexicon::MONTH_U, 3) {
        return None;
    }
    quarter(c, year_of(c, &v[2])?, nth_quarter(&v[0])?)
}

pub(in crate::lang) fn b_nth_quarter_the_year(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if term(&v[1]).0 != lexicon::unit(lexicon::MONTH_U, 3) {
        return None;
    }
    quarter(c, YearRef::Any, nth_quarter(&v[0])?)
}

/// `the first quarter`: of no year said. Before `of` the quarter is part
/// of what follows (`of 2027`, `of the game`), which longer rules read.
pub(in crate::lang) fn b_the_nth_quarter(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if c.after().is_some_and(|a| c.word(a) == "of") {
        return None;
    }
    b_nth_quarter_the_year(v, c)
}

/// `next year's first quarter`. `the year's first quarter` names no year,
/// as `the first quarter of the year` does not.
pub(in crate::lang) fn b_years_quarter(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if term(&v[2]).0 != lexicon::unit(lexicon::MONTH_U, 3) {
        return None;
    }
    let the_year =
        c.word(c.start) == "the" && c.word(c.start + 1) == "year" && c.lexeme(c.start + 2).kind == Kind::Punct;
    let year = if the_year { YearRef::Any } else { year_of(c, &v[0])? };
    quarter(c, year, nth_quarter(&v[1])?)
}

pub(in crate::lang) fn b_year_half(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let h = small(v.last()?)?;
    ((1..=2).contains(&h))
        .then(|| emit_date(c, DateSpec::Half { year: full_year(&v[0])?, half: h as u8, nearest: false }))?
}

/// `H1 2020`, `h2-2019`: the half before its year.
pub(in crate::lang) fn b_half_year(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let h = small(&v[0])?;
    ((1..=2).contains(&h))
        .then(|| emit_date(c, DateSpec::Half { year: full_year(v.last()?)?, half: h as u8, nearest: false }))?
}

pub(in crate::lang) fn b_nth_half_of(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let h = nth(&v[0])?;
    ((1..=2).contains(&h))
        .then(|| emit_date(c, DateSpec::Half { year: year_of(c, &v[1])?, half: h, nearest: false }))?
}

pub(in crate::lang) fn b_decade(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let y = term(&v[0]).0;
    if y % 10 != 0 {
        return None;
    }
    let year = match dig_len(&v[0]) {
        4 if !dig_zero(&v[0]) => YearRef::Abs(y as i16),
        2 => YearRef::Short(y as u8),
        _ => return None,
    };
    emit_date(c, DateSpec::Decade { year })
}

pub(in crate::lang) fn b_decade_word(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit_date(c, DateSpec::Decade { year: YearRef::Short(term(&v[0]).0 as u8) })
}

/// `nineteen eighties`: a spelled century and a decade word.
pub(in crate::lang) fn b_century_decade(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let century = spelled(&v[0])?;
    let year = century * 100 + term(&v[1]).0;
    ((10..30).contains(&century)).then(|| emit_date(c, DateSpec::Decade { year: YearRef::Abs(year as i16) }))?
}

pub(in crate::lang) fn b_century(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let n = nth(&v[0])?;
    (1..=30).contains(&n).then(|| emit_date(c, DateSpec::Century { n }))?
}

pub(in crate::lang) fn b_workweek(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let n = match term(&v[0]).1 {
        rel::THIS | rel::UPCOMING => 0,
        rel::NEXT | rel::LAST => term(&v[0]).0 as i8,
        _ => return None,
    };
    emit_date(c, DateSpec::WorkWeek { n })
}

pub(in crate::lang) fn b_year_slice(v: &[Value], c: &Ctx<'_>, last: bool) -> Option<Value> {
    let year = year_of(c, &v[2])?;
    let m = term(&v[0]).0;
    if m <= 0 || m % 1000 != 0 {
        return None;
    }
    let count = u8::try_from(m / 1000).ok()?;
    let (u, f) = term(&v[1]);
    if f & PLURAL == 0 {
        return None;
    }
    let unit = match (u & 255, u >> 8) {
        (1, 1) => crate::time::duration::Unit::Month,
        (2, 1) => crate::time::duration::Unit::Week,
        (6, 1) => crate::time::duration::Unit::Day,
        _ => return None,
    };
    emit_date(c, DateSpec::YearSlice { year, unit, count, last })
}
