//! Dates and periods: `3 de enero del 2019`, `27/11`, `31-dic-1994`,
//! `el día 18`, `viernes 6 de julio`, `el lunes que viene`, `marzo de
//! 2015`, `la semana pasada`, `el primer trimestre de 2017`, `los años
//! noventa`, `el año fiscal 2008`, holidays and seasons. Days come before
//! months in digits: `3/5/2018` is the third of May.

use turbo_analysis_layers::{Date, TimeGrain};

use crate::engine::{Ctx, Grammar, Item, Kind, Rule, glued, glued_word, node, opt_word, word};
use crate::lang::en::time::clock::dig_len;
use crate::lang::en::time::date as en;
use crate::lang::en::time::lexicon::{self as words, rel};
use crate::lang::en::time::{emit_date, r, term, term_value, year_ref};
use crate::time::spec::{DateSpec, YearKind, YearRef};
use crate::value::Value;

use crate::lang::en::time::lexicon::{BLACK_FRIDAY, EARTH, INDEPENDENCE, PATRICK, VALENTINE, WORKERS};
use crate::lang::es::time::{
    ABBR, AMOUNT, ART, DATE, DAYWORD, DE, DIG, DOM, HOL, HOLIDAY, KIND, MD, MDAY, MONTH, MONTHD, PERIOD, PLURAL, QTR,
    RELW, SEASON, SEP, SHORT, UNIT, WD, WEEKDAY, YEAR,
};
use crate::lang::es::{INT, ORD, TENS};

/// Keep the unresolved day whole so a relation or range cannot swallow
/// it and hide a valid endpoint or expose a nested month or year.
pub(super) fn impossible_day(value: &Value, ctx: &Ctx<'_>, query: bool) -> bool {
    let Some(DateSpec::Cal { year, month, day: day @ 29..=31, .. }) = crate::lang::en::time::date_of(ctx, value) else {
        return false;
    };
    // Only named months need the extra February check. Numeric dates
    // have their own rules for how much of a comparison to retain.
    if month == 0 {
        return false;
    }
    // The document grammar keeps a following clock in one unresolved
    // datetime (Spanish DateTimeModel case 586).
    if day != 31 {
        let named = |i| super::SPANISH_TIMES.lexicon().lookup(ctx.word(i)).iter().any(|entry| entry.dim == MONTH);
        if !query || month != 2 || !(ctx.start..ctx.end).any(named) {
            return false;
        }
    }
    // With no fixed year, test possibility in a leap year. Resolution
    // chooses the actual occurrence of February 29 against the reference.
    let year = match year {
        YearRef::Abs(y) => i32::from(y),
        YearRef::Short(y) => 2000 + i32::from(y),
        YearRef::Any | YearRef::Rel(_) => 2000,
    };
    Date::new(year, month, day).is_none()
}

mod builders;
use builders::*;

mod rules;
pub(super) use rules::RULES;
