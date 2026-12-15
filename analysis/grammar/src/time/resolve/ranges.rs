//! Ranges: between two points, from a point for a duration, the coming
//! or past stretch of time, and the time within a duration from the
//! reference.

use turbo_analysis_layers::{Date, DateTime, Modifier, TimeGrain, TimeKind};

use super::super::calendar::weekday_of_week;
use super::super::duration::{Duration, MILLI, Unit};
use super::super::spec::{Clock, DateSpec, Edge, Meridiem, Point, Range, Shown, TimeOfDay, YearRef};
use super::super::timex::{Timex, TimexDate, TimexPoint, TimexTime, TimexYear};
use super::dates::{Choice, DateTimex, Dated, dates, plus, relative};
use super::points::{at, moment, point_timex, shift};
use super::{Instant, Moment, Resolution, Resolved, Span, finish};

mod yearless;

pub(super) fn resolve(r: &Range, modifier: Modifier, now: DateTime) -> Option<Resolved> {
    let (kind, grain, ms) = match *r {
        Range::Between { start, start_edge, end, end_edge } => between(&start, start_edge, &end, end_edge, now)?,
        Range::For { start, length } => for_length(&start, &length, now)?,
        Range::Next { length, align } => next(&length, align, now)?,
        Range::Within { length } => within(&length, now)?,
    };
    let mut resolved = finish(kind, grain, modifier, &ms);
    // A day range with no year on either bound counts in the
    // reference's year: when that reading is entirely past it stays
    // there instead of rolling to next year. The alternatives and
    // their pairing do not change, only which one is preferred, and
    // a reading that starts in another year (a December-to-January
    // range seen from January, a leap-day range in a non-leap year)
    // keeps the future preference.
    if let Range::Between { start, end, .. } = r
        && yearless_day(start)
        && yearless_day(end)
        && let Some(i) = resolved.alternatives.iter().position(|a| {
            matches!(a.value, Resolution::Range { start: Some(Instant::Date(d)), .. } if d.year() == now.date().year())
        })
    {
        resolved.preferred = i;
    }
    // A decade without its century at either bound reads as one does alone: the start is the last
    // such decade that starts by the reference, and the end the first that holds or follows it.
    if let Range::Between { start, end, .. } = r
        && (short_decade(start) || short_decade(end))
        && let Some(i) =
            ms.iter().find(|m| !m.future).and_then(|m| resolved.alternatives.iter().position(|a| *a == m.alternative()))
    {
        resolved.preferred = i;
    }
    Some(resolved)
}

/// Whether a point names a decade without its century (`the eighties`).
fn short_decade(p: &Point) -> bool {
    matches!(p.date, DateSpec::Decade { year: YearRef::Short(_) })
}

/// Whether a point names a month and day with no year (`July 10`).
fn yearless_day(p: &Point) -> bool {
    matches!(p.date, DateSpec::Cal { year: YearRef::Any, month: 1..=12, day: 1..=31, .. })
}

/// A duration of `seconds` in hours, minutes and seconds: `PT2H30M`.
fn clock_duration(seconds: i64) -> Option<Duration> {
    if seconds < 0 {
        return None;
    }
    let mut d = Duration::ZERO;
    for (unit, size) in [(Unit::Hour, 3600), (Unit::Minute, 60), (Unit::Second, 1)] {
        let n = seconds / size % if size == 3600 { i64::MAX } else { 60 };
        if n > 0 {
            d = d.plus(&Duration::units(unit, i32::try_from(n).ok()?)?)?;
        }
    }
    Some(d)
}

/// Whole days, months or years from `a` to `b`, in the unit the bounds'
/// grains call for.
fn date_duration(a: Date, b: Date, unit: Unit) -> Option<Duration> {
    let n = match unit {
        Unit::Year => b.year().checked_sub(a.year())?,
        Unit::Month => i32::try_from(
            (i64::from(b.year()) - i64::from(a.year())) * 12 + i64::from(b.month()) - i64::from(a.month()),
        )
        .ok()?,
        _ => i32::try_from(b.epoch_day() - a.epoch_day()).ok()?,
    };
    Duration::units(unit, n)
}

fn day_timex(d: Date, open_year: bool) -> TimexPoint {
    let year = if open_year { TimexYear::Any } else { TimexYear::Year(d.year()) };
    TimexPoint { date: TimexDate::Ymd { year, month: Some(d.month()), day: Some(d.day()) }, time: TimexTime::None }
}

/// Whether a reading leaves its year open (`XXXX-05`).
fn open_year(d: &Dated) -> bool {
    let date = match d.timex {
        DateTimex::Date(t) => t,
        DateTimex::Range(s, _, _) => s,
    };
    matches!(date, TimexDate::Ymd { year: TimexYear::Any, .. } | TimexDate::MonthWeek { year: TimexYear::Any, .. })
}

/// The instant of a period an edge takes: its start, its middle (the
/// 16th of a month, July 2 of a year) or its end.
fn edge_of(span: (Date, Date), edge: Edge, grain: TimeGrain) -> Option<Date> {
    let (s, e) = span;
    match edge {
        Edge::Start | Edge::ExplicitStart => Some(s),
        Edge::End => Some(e),
        Edge::Mid => match grain {
            TimeGrain::Month => Date::new(s.year(), s.month(), 16),
            TimeGrain::Year => Date::new(s.year(), 7, 2),
            _ => s.plus_days((e.epoch_day() - s.epoch_day()) / 2),
        },
    }
}

/// The date of a point that names only a date, or `now`'s.
fn date_choice(p: &Point, now: DateTime) -> Option<Choice> {
    match (p.date, p.time) {
        (DateSpec::None, TimeOfDay::Now) => {
            relative(TimeGrain::Day, 0, now.date()).map(|d| Choice { past: d, future: d })
        }
        (date, TimeOfDay::None) if p.shift.is_zero() => dates(date, now),
        _ => None,
    }
}

fn coarse(g: TimeGrain) -> bool {
    matches!(g, TimeGrain::Month | TimeGrain::Quarter | TimeGrain::Half | TimeGrain::Year)
}

fn between(
    start: &Point,
    se: Edge,
    end: &Point,
    ee: Edge,
    now: DateTime,
) -> Option<(TimeKind, TimeGrain, Vec<Moment>)> {
    if !start.shift.is_zero() || !end.shift.is_zero() {
        return clock_range(start, end, now);
    }
    if let (Some(cs), Some(ce)) = (date_choice(start, now), date_choice(end, now)) {
        let gs = if start.time == TimeOfDay::Now { TimeGrain::Day } else { start.date.grain()? };
        let ge = if end.time == TimeOfDay::Now { TimeGrain::Day } else { end.date.grain()? };
        return date_range(&cs, se, gs, &ce, ee, ge).map(|ms| (TimeKind::DateRange, gs.min(ge), ms));
    }
    clock_range(start, end, now)
}

fn date_range(cs: &Choice, se: Edge, gs: TimeGrain, ce: &Choice, ee: Edge, ge: TimeGrain) -> Option<Vec<Moment>> {
    if cs.past.span.is_none() || ce.past.span.is_none() {
        let (DateTimex::Date(ds), DateTimex::Date(de)) = (cs.past.timex, ce.past.timex) else { return None };
        let timex = Timex::UnresolvedRange(
            TimexPoint { date: ds, time: TimexTime::None },
            TimexPoint { date: de, time: TimexTime::None },
        );
        return Some(vec![Moment { timex, span: None, future: true, first: true, whole_end: false }]);
    }
    let unit = if gs == TimeGrain::Year && ge == TimeGrain::Year && se == Edge::Start && ee == Edge::Start {
        Unit::Year
    } else if coarse(gs) && coarse(ge) {
        Unit::Month
    } else {
        Unit::Day
    };
    let bound = |d: &Dated, edge: Edge, g: TimeGrain| edge_of(d.span?, edge, g);
    let (ps, pe) = (bound(&cs.past, se, gs)?, bound(&ce.past, ee, ge)?);
    let (fs, fe) = (bound(&cs.future, se, gs)?, bound(&ce.future, ee, ge)?);
    let (os, oe) = (open_year(&cs.past), open_year(&ce.past));
    // The end of an end decade that starts at `e` and still holds `s`: the
    // 90s in `from 1995 to the 90s`. Such a range ends with that decade, so
    // it is not inverted. Other end periods keep their next reading.
    let holding = |s: Date, e: Date| {
        let end = [ce.past.span, ce.future.span].into_iter().flatten().find(|&(a, _)| a == e)?.1;
        (ge == TimeGrain::Decade && ee == Edge::Start && e < s && s < end).then_some(end)
    };
    // A range whose end comes before its start takes the end's later
    // reading in the past and the start's earlier one in the future.
    let [past, future] = if let Some(pairs) = yearless::pairs(cs, se, ce, ee) {
        pairs
    } else if let Some(pairs) = weekday_in_start_week(cs, se, gs, ce, ee, ge) {
        pairs
    } else {
        [
            if pe < ps && holding(ps, pe).is_none() { (ps, bound(&ce.future, ee, ge)?) } else { (ps, pe) },
            if fe < fs && holding(fs, fe).is_none() { (bound(&cs.past, se, gs)?, fe) } else { (fs, fe) },
        ]
    };
    let mut out = Vec::with_capacity(2);
    for (is_future, (s, e)) in [(false, past), (true, future)] {
        // A holding decade's end already closes the decade.
        let (e, whole_end) = match holding(s, e) {
            Some(end) => (end, true),
            None if e < s => return None,
            None => (e, false),
        };
        let timex = Timex::Range(day_timex(s, os), day_timex(e, oe), date_duration(s, e, unit)?);
        let span = Some(Span::Range(Some(Instant::Date(s)), Some(Instant::Date(e))));
        out.push(Moment { timex, span, future: is_future, first: true, whole_end });
    }
    Some(out)
}

/// A bare weekday whose own readings both fall before a concrete start
/// belongs to the start's week: `desde el próximo día hábil hasta el
/// viernes` ends on that Monday's Friday, as `hasta el viernes` does
/// after `próximo lunes`. A weekday that still has a reading on or after
/// the start keeps that reading.
fn weekday_in_start_week(
    cs: &Choice,
    se: Edge,
    gs: TimeGrain,
    ce: &Choice,
    ee: Edge,
    ge: TimeGrain,
) -> Option<[(Date, Date); 2]> {
    let DateTimex::Date(TimexDate::Weekday(wd)) = ce.past.timex else { return None };
    if !(1..=7).contains(&wd) {
        return None;
    }
    let start = edge_of(cs.future.span?, se, gs)?;
    if edge_of(cs.past.span?, se, gs)? != start {
        return None;
    }
    let end_past = edge_of(ce.past.span?, ee, ge)?;
    let end_future = edge_of(ce.future.span?, ee, ge)?;
    if end_past >= start || end_future >= start {
        return None;
    }
    let end_day = weekday_of_week(start, wd)?;
    let end = edge_of((end_day, end_day.plus_days(1)?), ee, ge)?;
    (end >= start).then_some([(start, end), (start, end)])
}

/// Whether a clock says which half of the day it is in.
fn known(c: &Clock) -> bool {
    c.meridiem != Meridiem::Unknown || c.hour > 12 || c.hour == 0
}

/// The readings of a clock range as seconds after midnight, the end on
/// the next day when it comes before the start: the halves of the day an
/// open bound reads in follow from the other bound, and two open bounds
/// read in both halves.
fn clock_pairs(s: &Clock, e: &Clock) -> Vec<(u32, u32, u8, u8)> {
    let secs = |c: &Clock, h: u8| c.seconds_at(h);
    let after = |c: &Clock, from: u32| -> (u32, u8) {
        let (hours, n) = c.hours();
        let mut best: Option<(u32, u8)> = None;
        for &h in &hours[..n] {
            for wrap in [0, 86_400] {
                let t = secs(c, h) + wrap;
                if t > from && best.is_none_or(|(b, _)| t < b) {
                    best = Some((t, h));
                }
            }
        }
        best.unwrap_or((secs(c, hours[0]) + 86_400, hours[0]))
    };
    let (sh, sn) = s.hours();
    match (known(s) || sn == 1, known(e)) {
        (true, true) => {
            let eh = e.hours().0[0];
            let et = secs(e, eh);
            let st = secs(s, sh[0]);
            let et = if et <= st { et + 86_400 } else { et };
            vec![(st, et, sh[0], eh)]
        }
        (false, true) => {
            let eh = e.hours().0[0];
            let et = secs(e, eh);
            // Hour 24 is the end of the day, so every reading of an open
            // start falls before it. Keep the first reading: `9h` to `24h`
            // is 09:00 to 24:00.
            let pick = if eh == 24 {
                sh[0]
            } else {
                sh[..sn].iter().copied().filter(|&h| secs(s, h) < et).max_by_key(|&h| secs(s, h)).unwrap_or(sh[0])
            };
            let st = secs(s, pick);
            vec![(st, if et <= st { et + 86_400 } else { et }, pick, eh)]
        }
        (true, false) => {
            let st = secs(s, sh[0]);
            let (et, eh) = after(e, st);
            vec![(st, et, sh[0], eh)]
        }
        // `10:30 to 3`: a morning start and an afternoon end.
        (false, false) if s.hour > e.hour && e.hour < 12 && s.shown != Shown::Hour && e.shown == Shown::Hour => {
            let (st, eh) = (secs(s, sh[0]), e.hour + 12);
            vec![(st, secs(e, eh), sh[0], eh)]
        }
        (false, false) => sh[..sn]
            .iter()
            .map(|&h| {
                let st = secs(s, h);
                let (et, eh) = after(e, st);
                (st, et, h, eh)
            })
            .collect(),
    }
}

fn clock_of(p: &Point) -> Option<Clock> {
    match p.time {
        TimeOfDay::Clock(c) => Some(c),
        _ => None,
    }
}

/// The next day's form of a date's TIMEX3 value, for a range that ends
/// after midnight.
fn next_day(t: TimexDate, d: Date) -> TimexDate {
    match t {
        TimexDate::Weekday(w) => TimexDate::Weekday(w % 7 + 1),
        TimexDate::Ymd { year: TimexYear::Any, .. } => {
            TimexDate::Ymd { year: TimexYear::Any, month: Some(d.month()), day: Some(d.day()) }
        }
        _ => TimexDate::day(d),
    }
}

fn clock_timex(h: u8, c: &Clock) -> TimexTime {
    TimexTime::Clock { hour: h, minute: c.minute, second: c.second, shown: c.shown }
}

fn clock_range(start: &Point, end: &Point, now: DateTime) -> Option<(TimeKind, TimeGrain, Vec<Moment>)> {
    if !start.shift.is_zero() || !end.shift.is_zero() {
        return now_to_shift(start, end, now);
    }
    let today = || DateSpec::Rel { grain: TimeGrain::Day, n: 0 };
    let now_clock = |p: &Point| {
        (p.time == TimeOfDay::Now).then(|| Clock {
            hour: now.hour(),
            minute: now.minute(),
            second: now.second(),
            shown: Shown::Second,
            meridiem: Meridiem::Day,
        })
    };
    let s = clock_of(start).or_else(|| now_clock(start))?;
    let e = clock_of(end).or_else(|| now_clock(end))?;
    let date = match (start.date, end.date) {
        (DateSpec::None, DateSpec::None) if start.time == TimeOfDay::Now || end.time == TimeOfDay::Now => today(),
        (DateSpec::None, d) | (d, DateSpec::None) => d,
        (a, b) if a == b => a,
        _ => return None,
    };
    let pairs = clock_pairs(&s, &e);
    let grain = super::points::grain(start)?;
    let mut out = Vec::new();
    let length = |st: u32, et: u32| clock_duration(i64::from(et) - i64::from(st));
    if date == DateSpec::None {
        for (k, &(st, et, sh, eh)) in pairs.iter().enumerate() {
            let timex = Timex::Range(
                TimexPoint { date: TimexDate::None, time: clock_timex(sh, &s) },
                TimexPoint { date: TimexDate::None, time: clock_timex(eh, &e) },
                length(st, et)?,
            );
            // Hour 24 is 86400s, the next midnight. Folding that to 0 would
            // name the start of the same day.
            let end = if eh == 24 { 86_400 } else { et % 86_400 };
            let span = Some(Span::Range(Some(Instant::Time(st)), Some(Instant::Time(end))));
            out.push(Moment { timex, span, future: true, first: k == 0, whole_end: false });
        }
        return Some((TimeKind::TimeRange, grain, out));
    }
    let present = |p: &Point| p.time == TimeOfDay::Now;
    for (future, d) in dates(date, now)?.readings() {
        let DateTimex::Date(dt) = d.timex else { return None };
        let (day, _) = d.span?;
        for (k, &(st, et, sh, eh)) in pairs.iter().enumerate() {
            let (a, b) = (at(day, st)?, at(day, et)?);
            // Hour 24 already names the next midnight on the start's date
            // (`WXX-1T24`); moving its date too would name a day later.
            let end_date = if b.date() != day && eh != 24 { next_day(dt, b.date()) } else { dt };
            let sp = if present(start) {
                point_timex(TimexDate::Present, TimexTime::None)
            } else {
                point_timex(dt, clock_timex(sh, &s))
            };
            let ep = if present(end) {
                point_timex(TimexDate::Present, TimexTime::None)
            } else {
                point_timex(end_date, clock_timex(eh, &e))
            };
            let (Timex::Point(sp), Timex::Point(ep)) = (sp, ep) else { return None };
            let timex = Timex::Range(sp, ep, length(st, et)?);
            let span = Some(Span::Range(Some(Instant::DateTime(a)), Some(Instant::DateTime(b))));
            out.push(Moment { timex, span, future, first: k == 0, whole_end: false });
        }
    }
    Some((TimeKind::DateTimeRange, grain, out))
}

/// `from now until 3 min later`: now to a shifted now.
fn now_to_shift(start: &Point, end: &Point, now: DateTime) -> Option<(TimeKind, TimeGrain, Vec<Moment>)> {
    if start.time != TimeOfDay::Now || end.time != TimeOfDay::Now || !start.shift.is_zero() || end.shift.millis() < 0 {
        return None;
    }
    let b = shift(now, &end.shift)?;
    if b < now {
        return None;
    }
    let end_timex = TimexPoint { date: TimexDate::day(b.date()), time: TimexTime::seconds(b.second_of_day()) };
    let timex = Timex::Range(TimexPoint { date: TimexDate::Present, time: TimexTime::None }, end_timex, end.shift);
    let span = Some(Span::Range(Some(Instant::DateTime(now)), Some(Instant::DateTime(b))));
    let grain = super::points::grain(end)?;
    Some((TimeKind::DateTimeRange, grain, vec![Moment { timex, span, future: true, first: true, whole_end: false }]))
}

fn datetime_timex(t: DateTime) -> TimexPoint {
    TimexPoint { date: TimexDate::day(t.date()), time: TimexTime::seconds(t.second_of_day()) }
}

fn for_length(start: &Point, length: &Duration, now: DateTime) -> Option<(TimeKind, TimeGrain, Vec<Moment>)> {
    if length.millis() < 0 {
        return None;
    }
    let grain = super::points::grain(start)?;
    match (start.date, start.time) {
        (DateSpec::None, TimeOfDay::Clock(c)) => {
            let (hours, n) = c.hours();
            let mut out = Vec::new();
            for (k, &h) in hours[..n].iter().enumerate() {
                let st = c.seconds_at(h);
                let et = i64::from(st).checked_add(length.millis() / 1000)?;
                let et = u32::try_from(et).ok()?;
                let timex = Timex::Range(
                    TimexPoint { date: TimexDate::None, time: clock_timex(h, &c) },
                    TimexPoint { date: TimexDate::None, time: TimexTime::seconds(et) },
                    clock_duration(i64::from(et) - i64::from(st))?,
                );
                let span = Some(Span::Range(Some(Instant::Time(st)), Some(Instant::Time(et % 86_400))));
                out.push(Moment { timex, span, future: true, first: k == 0, whole_end: false });
            }
            Some((TimeKind::TimeRange, grain, out))
        }
        (date, TimeOfDay::Clock(c)) => {
            let (hours, n) = c.hours();
            let clock_len = length.parts().iter().all(|(u, _)| u.is_clock());
            let mut out = Vec::new();
            for (future, d) in dates(date, now)?.readings() {
                let DateTimex::Date(dt) = d.timex else { return None };
                for (k, &h) in hours[..n].iter().enumerate() {
                    let a = at(d.span?.0, c.seconds_at(h))?;
                    let b = shift(a, length)?;
                    if b < a {
                        return None;
                    }
                    let end_date = if b.date() == a.date() { dt } else { next_day(dt, b.date()) };
                    let start_time = if clock_len { clock_timex(h, &c) } else { TimexTime::seconds(a.second_of_day()) };
                    let dur = if clock_len { clock_duration(b.local_seconds() - a.local_seconds())? } else { *length };
                    let timex = Timex::Range(
                        TimexPoint { date: dt, time: start_time },
                        TimexPoint { date: end_date, time: TimexTime::seconds(b.second_of_day()) },
                        dur,
                    );
                    let span = Some(Span::Range(Some(Instant::DateTime(a)), Some(Instant::DateTime(b))));
                    out.push(Moment { timex, span, future, first: k == 0, whole_end: false });
                }
            }
            Some((TimeKind::DateTimeRange, grain, out))
        }
        (date, TimeOfDay::None) if date.is_day() => {
            // A day the text gives no year for counts in the reference's
            // year: `2 weeks starting May 20th`.
            let date = match date {
                DateSpec::Cal { year: YearRef::Any, month, day, weekday } if month > 0 => {
                    DateSpec::Cal { year: YearRef::Rel(0), month, day, weekday }
                }
                d => d,
            };
            let choice = dates(date, now)?;
            let s = choice.future.span?.0;
            let e = window_end(s, length)?;
            if e < s {
                return None;
            }
            let timex = Timex::Range(day_timex(s, false), day_timex(e, false), *length);
            let span = Some(Span::Range(Some(Instant::Date(s)), Some(Instant::Date(e))));
            Some((TimeKind::DateRange, TimeGrain::Day, vec![moment(timex, span, true, true)]))
        }
        _ => None,
    }
}

/// Working days from `from`, `n` of them forward or back, skipping
/// Saturdays and Sundays: gives the first and the one past the last.
fn business_days(from: Date, n: i32) -> Option<(Date, Date)> {
    let last = super::dates::shift_business_days(from, i64::from(n))?;
    match n.cmp(&0) {
        std::cmp::Ordering::Greater => Some((super::dates::shift_business_days(from, 1)?, last.plus_days(1)?)),
        std::cmp::Ordering::Less => Some((last, from)),
        std::cmp::Ordering::Equal => None,
    }
}

// Relative clock ranges require a duration without a working-day count.
fn shift_relative_clock_range(now: DateTime, length: &Duration) -> Option<DateTime> {
    if length.parts().iter().any(|(unit, _)| matches!(unit, Unit::BusinessDay | Unit::Weekday)) {
        return None;
    }
    shift(now, length)
}

/// The end of a window of days that opens on `start` and lasts `length`.
/// A whole number of working days counts `start` when it is a weekday and
/// ends the day after the last of them, as `next 3 business days` does:
/// three of them from a Wednesday end on Saturday, and from a Saturday on
/// Thursday. Any other length ends `length` after `start`.
fn window_end(start: Date, length: &Duration) -> Option<Date> {
    match length.parts() {
        &[(Unit::BusinessDay, n)] | &[(Unit::Weekday, n)] if n > 0 && n % MILLI == 0 => {
            let remaining = i64::from(n / MILLI) - i64::from(start.day_of_week() <= 5);
            super::dates::shift_business_days(start, remaining)?.plus_days(1)
        }
        _ => plus(start, length),
    }
}

fn next(length: &Duration, align: TimeGrain, now: DateTime) -> Option<(TimeKind, TimeGrain, Vec<Moment>)> {
    let back = length.parts().first()?.1 < 0;
    let forward = if back { length.negated() } else { *length };
    if forward.millis() < 0 {
        return None;
    }
    let grain = super::unit_grain(length.finest()?);
    let one = |timex, span| vec![Moment { timex, span: Some(span), future: true, first: true, whole_end: false }];
    if length.parts().iter().any(|(u, _)| u.is_clock()) {
        let endpoint = shift_relative_clock_range(now, length)?;
        let (a, b) = if back { (endpoint, now) } else { (now, endpoint) };
        if b < a {
            return None;
        }
        let timex = Timex::Range(datetime_timex(a), datetime_timex(b), forward);
        let span = Span::Range(Some(Instant::DateTime(a)), Some(Instant::DateTime(b)));
        return Some((TimeKind::DateTimeRange, grain, one(timex, span)));
    }
    let today = now.date();
    let (s, e) = match (align, forward.parts()) {
        (TimeGrain::Quarter | TimeGrain::Decade, _) => {
            let this = relative(align, 0, today)?.span?.0;
            if back {
                (plus(this, length)?, this)
            } else {
                let s = relative(align, 1, today)?.span?.0;
                (s, plus(s, &forward)?)
            }
        }
        (_, &[(Unit::BusinessDay, n)]) | (_, &[(Unit::Weekday, n)]) => {
            if !forward.is_whole() {
                return None;
            }
            let days = n / MILLI;
            business_days(today, if back { -days } else { days })?
        }
        _ if back => (plus(today, length)?, today),
        _ => {
            let s = today.plus_days(1)?;
            (s, plus(s, &forward)?)
        }
    };
    if e < s {
        return None;
    }
    let timex = Timex::Range(day_timex(s, false), day_timex(e, false), forward);
    let span = Span::Range(Some(Instant::Date(s)), Some(Instant::Date(e)));
    Some((TimeKind::DateRange, grain, one(timex, span)))
}

fn within(length: &Duration, now: DateTime) -> Option<(TimeKind, TimeGrain, Vec<Moment>)> {
    if length.millis() < 0 {
        return None;
    }
    let grain = super::unit_grain(length.finest()?);
    let moment = |timex, span| vec![Moment { timex, span: Some(span), future: true, first: true, whole_end: false }];
    if length.parts().iter().any(|(u, _)| u.is_clock()) {
        let b = shift_relative_clock_range(now, length)?;
        if b < now {
            return None;
        }
        let timex = Timex::Range(datetime_timex(now), datetime_timex(b), *length);
        let span = Span::Range(Some(Instant::DateTime(now)), Some(Instant::DateTime(b)));
        return Some((TimeKind::DateTimeRange, grain, moment(timex, span)));
    }
    let s = now.date();
    let e = window_end(s, length)?;
    if e < s {
        return None;
    }
    let timex = Timex::Range(day_timex(s, false), day_timex(e, false), *length);
    let span = Span::Range(Some(Instant::Date(s)), Some(Instant::Date(e)));
    Some((TimeKind::DateRange, grain, moment(timex, span)))
}
