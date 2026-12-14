//! Dates and periods: `3 de enero del 2019`, `27/11`, `31-dic-1994`,
//! `el día 18`, `viernes 6 de julio`, `el lunes que viene`, `marzo de
//! 2015`, `la semana pasada`, `el primer trimestre de 2017`, `los años
//! noventa`, `el año fiscal 2008`, holidays and seasons. Days come before
//! months in digits: `3/5/2018` is the third of May.

use turbo_analysis_layers::{Date, TimeGrain};

use crate::engine::{Ctx, Grammar, Item, Kind, Mention, Parser, Rule, glued, glued_word, node, opt_word, word};
use crate::lang::en::time::clock::dig_len;
use crate::lang::en::time::date as en;
use crate::lang::en::time::lexicon::{self as words, rel};
use crate::lang::en::time::{emit_date, r, term, term_value, year_ref};
use crate::time::spec::{DateSpec, Point, Range, TimeOfDay, TimeValue, YearKind, YearRef};
use crate::value::Value;

use crate::lang::en::time::lexicon::{BLACK_FRIDAY, EARTH, INDEPENDENCE, PATRICK, VALENTINE, WORKERS};
use crate::lang::es::time::{
    ABBR, AMOUNT, ART, DATE, DAYWORD, DE, DIG, DOM, HOL, HOLIDAY, KIND, MD, MDAY, MONTH, MONTHD, PERIOD, PLURAL, QTR,
    RELW, SEASON, SEP, SHORT, UNIT, WD, WEEKDAY, YEAR,
};
use crate::lang::es::{INT, ORD, TENS};

/// Keep the unresolved day whole so a relation or range cannot swallow
/// it and hide a valid endpoint or expose a nested month or year.
pub(super) fn priority(parser: &Parser, id: u32, ctx: &Ctx<'_>, query: bool) -> bool {
    let node = &parser.chart().nodes[id as usize];
    if query && node.dim == super::RANGE {
        // Protect the range whenever splitting it needs the calendar fields
        // of both ends. A standalone day would lose its inherited year.
        return range_parts(parser, id).is_some();
    }
    if node.dim != DATE && !(query && node.dim == super::DT) {
        return false;
    }
    let Some(point) = crate::lang::en::time::plain(ctx, &node.value) else { return false };
    let DateSpec::Cal { month, day: day @ 29..=31, .. } = point.date else {
        return false;
    };
    // Only named months need the extra February check. Numeric dates
    // have their own rules for how much of a comparison to retain.
    if month == 0 {
        return false;
    }
    // A query needs the same priority for a date with a clock as for
    // the date alone. Otherwise the clock becomes a separate filter.
    if day != 31 {
        let named = |i| super::SPANISH_TIMES.lexicon().lookup(ctx.word(i)).iter().any(|entry| entry.dim == MONTH);
        if !query || month != 2 || !(ctx.start..ctx.end).any(named) {
            return false;
        }
    }
    impossible(point.date)
}

fn impossible(date: DateSpec) -> bool {
    let DateSpec::Cal { year, month: month @ 1.., day: day @ 29..=31, .. } = date else { return false };
    // With no fixed year, test possibility in a leap year. Resolution
    // chooses the actual occurrence of February 29 against the reference.
    let year = match year {
        YearRef::Abs(y) => i32::from(y),
        YearRef::Short(y) => 2000 + i32::from(y),
        YearRef::Any | YearRef::Rel(_) => 2000,
    };
    Date::new(year, month, day).is_none()
}

fn mixed_days(value: Option<TimeValue>) -> Option<(Point, Point)> {
    let TimeValue::Range { range: Range::Between { start, end, .. }, .. } = value? else { return None };
    let february = |p: Point| matches!(p.date, DateSpec::Cal { month: 2, .. });
    if !february(start) && !february(end) {
        return None;
    }
    let day = |p: Point| {
        p.time == TimeOfDay::None && p.shift.is_zero() && matches!(p.date, DateSpec::Cal { month: 1.., day: 1.., .. })
    };
    (day(start) && day(end) && (impossible(start.date) || impossible(end.date))).then_some((start, end))
}

/// Use the calendar fields assigned by the range builder while keeping
/// the source words of each day. A bare first day takes only its digits.
fn range_parts(parser: &Parser, id: u32) -> Option<[(u32, Point); 2]> {
    let chart = parser.chart();
    let node = &chart.nodes[id as usize];
    if node.dim != super::RANGE {
        return None;
    }
    let (start, end) = mixed_days(parser.times().get(&node.value))?;
    let kids = chart.children(id);
    let first = *kids.first()?;
    let left = &chart.nodes[first as usize];
    let second = if left.dim == MDAY {
        // MDAY, [TO], MDAY, DE, DPOINT.
        let [.., second, _, _] = kids else { return None };
        *second
    } else {
        // The range builder has already applied the end year, including
        // the previous year when the range crosses New Year.
        let TimeValue::Point { point, .. } = parser.times().get(&left.value)? else { return None };
        if !matches!(point.date, DateSpec::Cal { year: YearRef::Any, .. }) || start.date == point.date {
            return None;
        }
        *kids.last()?
    };
    Some([(first, start), (second, end)])
}

pub(super) fn split_range(parser: &Parser, id: u32) -> Option<[Mention; 2]> {
    let [(first, start), (second, end)] = range_parts(parser, id)?;
    let chart = parser.chart();
    let lex = &parser.lexed().lexemes;
    let part = |node: u32, until: u32, point| Mention {
        start: lex[chart.nodes[node as usize].start as usize].start,
        end: lex[until as usize - 1].end,
        node,
        value: parser.times().intern(TimeValue::point(point)),
    };
    Some([part(first, chart.nodes[first as usize].end, start), part(second, chart.nodes[id as usize].end, end)])
}

mod builders;
use builders::*;

mod rules;
pub(super) use rules::RULES;
