use super::*;

// Seasons and other years.

pub(super) const SEASONS: [Season; 4] = [Season::Spring, Season::Summer, Season::Fall, Season::Winter];

pub(super) fn season(v: &Value) -> Option<Season> {
    SEASONS.get(usize::try_from(term(v).0).ok()?).copied()
}

pub(in crate::lang) fn b_season(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if term(&v[0]).1 & crate::lang::en::time::AMBIG != 0 {
        return None;
    }
    emit_date(c, DateSpec::Season { year: YearRef::Any, season: season(&v[0])? })
}

/// `this summer`, `next winter`, `last fall`: the season of this year, of
/// the next or of the last. `coming`, `upcoming` and `past` name the
/// nearest season, which a year offset does not give (`the coming fall`
/// in July is this year's), so the season stays without bounds there.
pub(in crate::lang) fn b_rel_season(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (offset, word) = term(&v[0]);
    if matches!(word, rel::COMING | rel::UPCOMING | rel::PAST) {
        return None;
    }
    emit_date(c, DateSpec::Season { year: YearRef::Rel(offset as i16), season: season(&v[1])? })
}

pub(in crate::lang) fn b_season_year(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit_date(c, DateSpec::Season { year: full_year(v.last()?)?, season: season(&v[0])? })
}

/// `winter 2025-2026`, `winter of 2025/26`: one winter, named by the two
/// years it falls in. No other season runs over New Year.
pub(in crate::lang) fn b_winter_years(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (YearRef::Abs(from), Season::Winter) = (full_year(v.get(1)?)?, season(&v[0])?) else { return None };
    let (next, (to, flags)) = (i64::from(from) + 1, term(v.last()?));
    let (year, season) = (YearRef::Abs(from), Season::Winter);
    (to == next || flags & SHORT != 0 && to == next % 100).then(|| emit_date(c, DateSpec::Season { year, season }))?
}

pub(super) fn other(c: &Ctx<'_>, kind: YearKind, year: YearRef) -> Option<Value> {
    emit_date(c, DateSpec::OtherYear { kind, year })
}

pub(super) fn year_kind(c: &Ctx<'_>, i: usize) -> Option<YearKind> {
    match c.word(i) {
        "fiscal" | "fy" => Some(YearKind::Fiscal),
        "school" | "sy" => Some(YearKind::School),
        _ => None,
    }
}

pub(in crate::lang) fn b_other_year(_: &[Value], c: &Ctx<'_>) -> Option<Value> {
    other(c, year_kind(c, c.start)?, YearRef::Any)
}

pub(in crate::lang) fn b_other_year_n(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    other(c, year_kind(c, c.start)?, full_year(&v[0])?)
}

pub(in crate::lang) fn b_rel_other_year(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    other(c, year_kind(c, c.start + 1)?, YearRef::Rel(term(&v[0]).0 as i16))
}

/// `sy18`, `cy18`: two digits glued to the letters.
pub(super) fn short_year(v: &Value) -> Option<YearRef> {
    (dig_len(v) == 2).then(|| year_ref(&Value::Term { value: term(v).0, flags: SHORT }))
}

pub(in crate::lang) fn b_other_year_glued(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    other(c, year_kind(c, c.start)?, short_year(&v[0])?)
}

pub(in crate::lang) fn b_calendar_year_glued(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit_date(c, cal(short_year(&v[0])?, 0, 0, 0)?)
}

pub(in crate::lang) fn b_rel_calendar_year(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit_date(c, DateSpec::Rel { grain: TimeGrain::Year, n: term(&v[0]).0 as i16 })
}

// Holidays.

pub(super) fn holiday(i: i64) -> Option<Holiday> {
    lexicon::HOLIDAYS.get(usize::try_from(i).ok()?).copied()
}

pub(in crate::lang) fn hol(c: &Ctx<'_>, i: i64) -> Option<Value> {
    emit_date(c, DateSpec::Holiday { holiday: holiday(i)?, year: YearRef::Any })
}

pub(in crate::lang) fn b_holiday(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    hol(c, term(&v[0]).0)
}

pub(super) fn holiday_of(c: &Ctx<'_>, v: &Value) -> Option<Holiday> {
    match date_of(c, v)? {
        DateSpec::Holiday { holiday, year: YearRef::Any } => Some(holiday),
        _ => None,
    }
}

pub(in crate::lang) fn b_holiday_year(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit_date(c, DateSpec::Holiday { holiday: holiday_of(c, &v[0])?, year: full_year(v.last()?)? })
}

pub(in crate::lang) fn b_holiday_of_year(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit_date(c, DateSpec::Holiday { holiday: holiday_of(c, &v[0])?, year: year_of(c, &v[1])? })
}

/// `last christmas`, `afgelopen kerst`, `aanstaande pasen`: a word that
/// points back or forward names the last or the next date. A year said
/// after the holiday names it (`afgelopen kerst 2024` is Christmas 2024):
/// there the word joins the mention and moves nothing.
pub(in crate::lang) fn b_holiday_near(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let future = crate::lang::en::time::range::direction(&v[0])?;
    match date_of(c, &v[1])? {
        DateSpec::Holiday { holiday, year: YearRef::Any } => emit_date(c, DateSpec::HolidayNear { holiday, future }),
        dated @ DateSpec::Holiday { .. } => emit_date(c, dated),
        _ => None,
    }
}

/// English `hol_near`: `past` before a holiday is most often the
/// preposition (`stay past easter`), so it makes no `hol_near` reading and
/// the holiday keeps its bare one.
pub(in crate::lang) fn b_holiday_near_en(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if term(&v[0]).1 == rel::PAST {
        return None;
    }
    b_holiday_near(v, c)
}

pub(in crate::lang) fn b_holiday_weekend(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    match date_of(c, v.last()?)? {
        DateSpec::Holiday { holiday, year } => emit_date(c, DateSpec::HolidayWeekend { holiday, year }),
        DateSpec::HolidayNear { holiday, future } => emit_date(c, DateSpec::HolidayWeekendNear { holiday, future }),
        _ => None,
    }
}

pub(in crate::lang) fn b_holiday_weekend_year(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let holiday = holiday_of(c, &v[0])?;
    let year = match v.get(1) {
        Some(y) => full_year(y)?,
        None => YearRef::Any,
    };
    emit_date(c, DateSpec::HolidayWeekend { holiday, year })
}

/// `the week of April 10th`, `w/c Feb 4`, `la semana del 4 de febrero`:
/// the week holding a fixed calendar date. A holiday keeps its own reading,
/// as it does for a movable holiday such as Easter.
pub(in crate::lang) fn b_week_of(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    match date_of(c, v.last()?)? {
        DateSpec::Cal { year: YearRef::Any, month, day, weekday: 0 } if day > 0 => {
            emit_date(c, DateSpec::WeekOf { month, day })
        }
        _ => None,
    }
}

pub(in crate::lang) fn b_sep(_: &[Value], _: &Ctx<'_>) -> Option<Value> {
    Some(Value::Empty)
}
