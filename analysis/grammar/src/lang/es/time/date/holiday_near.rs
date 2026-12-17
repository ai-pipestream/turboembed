//! A holiday with a relative word beside it: `la próxima navidad`,
//! `semana santa pasada`, `el viernes santo que viene`.

use super::builders::holy_week;
use super::*;

/// `semana santa pasada`, `la próxima semana santa`: the last Holy Week
/// to have ended or the next to start.
pub(super) fn holy_week_near(c: &Ctx<'_>, rel: &Value) -> Option<Value> {
    let future = crate::lang::en::time::range::direction(rel)?;
    let holiday = crate::time::spec::Holiday::Easter { days: -7 };
    emit_date(c, DateSpec::HolidayDaysNear { holiday, days: 8, future })
}

/// `la próxima semana santa de 2028`: the dated run, with the relative
/// word joining the mention and moving nothing, as for a single-day
/// holiday (`la próxima navidad de 2027`).
pub(super) fn holy_week_near_dated(c: &Ctx<'_>, rel: &Value, year: YearRef) -> Option<Value> {
    if !matches!(term(rel).1, rel::NEXT | rel::LAST) {
        return None;
    }
    holy_week(c, year)
}

/// `la próxima navidad`, `el pasado viernes santo`: the holiday's next
/// or last date. A year said after the holiday names it (`la próxima
/// navidad de 2027` is Christmas 2027): there the relative word joins
/// the mention and moves nothing.
pub(super) fn b_holiday_near(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    match crate::lang::en::time::date_of(c, &v[1])? {
        DateSpec::Holiday { year: YearRef::Any, .. } => en::b_holiday_near(v, c),
        dated @ DateSpec::Holiday { .. } if matches!(term(&v[0]).1, rel::NEXT | rel::LAST) => emit_date(c, dated),
        _ => None,
    }
}

/// `la navidad pasada`, `el viernes santo que viene`: the relative word
/// after the holiday. A holiday that has its year takes no word after
/// it (`la navidad de 2028 pasada`).
pub(super) fn b_holiday_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let bare = matches!(crate::lang::en::time::date_of(c, &v[0])?, DateSpec::Holiday { year: YearRef::Any, .. });
    bare.then(|| en::b_holiday_near(&[*v.last()?, v[0]], c))?
}
