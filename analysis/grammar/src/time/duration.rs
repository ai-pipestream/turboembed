//! Lengths of time as a text states them: `3 hours 30 minutes`, `3.5
//! years`, `two weekends`, each unit kept as written so the TIMEX3 value
//! reads `PT3H30M`, `P3.5Y`, `P2WE`.

use std::fmt;

/// A unit a duration counts in.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Unit {
    Year,
    Month,
    Week,
    /// A Saturday and a Sunday: two days.
    Weekend,
    /// A working day, Monday to Friday.
    BusinessDay,
    /// A day of the working week: an amount of them counts working days
    /// like [`Unit::BusinessDay`], and a set repeats on them
    /// (`every weekday`).
    Weekday,
    Day,
    Hour,
    Minute,
    #[default]
    Second,
}

impl Unit {
    /// Its length in seconds, with a year of 365 days and a month of 30
    /// as Recognizers-Text counts them.
    pub fn seconds(self) -> i64 {
        match self {
            Unit::Year => 365 * 86_400,
            Unit::Month => 30 * 86_400,
            Unit::Week => 7 * 86_400,
            Unit::Weekend => 2 * 86_400,
            Unit::BusinessDay | Unit::Weekday | Unit::Day => 86_400,
            Unit::Hour => 3_600,
            Unit::Minute => 60,
            Unit::Second => 1,
        }
    }

    /// Whether TIMEX3 writes the unit after the `T`.
    pub fn is_clock(self) -> bool {
        matches!(self, Unit::Hour | Unit::Minute | Unit::Second)
    }

    fn letters(self) -> &'static str {
        match self {
            Unit::Year => "Y",
            Unit::Month => "M",
            Unit::Week => "W",
            Unit::Weekend => "WE",
            Unit::BusinessDay => "BD",
            Unit::Weekday => "WD",
            Unit::Day => "D",
            Unit::Hour => "H",
            Unit::Minute => "M",
            Unit::Second => "S",
        }
    }
}

/// Thousandths of a unit in one.
pub const MILLI: i32 = 1000;

/// Seconds in one day.
pub const SECONDS_PER_DAY: i64 = 86_400;

/// Up to three amounts of distinct units, largest unit first, each in
/// thousandths (`3.5 years` is 3500 of [`Unit::Year`]). A negative amount
/// counts back: `2 days ago` shifts by minus two days.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Duration {
    parts: [(Unit, i32); 3],
    len: u8,
}

impl Duration {
    pub const ZERO: Duration = Duration { parts: [(Unit::Second, 0); 3], len: 0 };

    /// `milli` thousandths of `unit`.
    pub fn of(unit: Unit, milli: i32) -> Duration {
        Duration { parts: [(unit, milli), (Unit::Second, 0), (Unit::Second, 0)], len: 1 }
    }

    /// `n` whole units.
    pub fn units(unit: Unit, n: i32) -> Option<Duration> {
        Some(Duration::of(unit, n.checked_mul(MILLI)?))
    }

    pub fn parts(&self) -> &[(Unit, i32)] {
        &self.parts[..usize::from(self.len)]
    }

    pub fn is_zero(&self) -> bool {
        self.len == 0
    }

    /// The sum of two durations whose units do not repeat and which hold
    /// three parts at most between them, largest unit first: `1 hour and
    /// 30 minutes`.
    pub fn plus(&self, other: &Duration) -> Option<Duration> {
        let mut out = *self;
        for &(u, n) in other.parts() {
            if out.parts().iter().any(|&(v, _)| v == u) || out.len == 3 {
                return None;
            }
            out.parts[usize::from(out.len)] = (u, n);
            out.len += 1;
        }
        out.parts[..usize::from(out.len)].sort_by_key(|&(u, _)| u);
        Some(out)
    }

    /// One move after another, as one move: amounts of the same unit add
    /// up and an amount that comes to nothing drops out, so `2 days ago`
    /// moved on by 3 days is 1 day. The parts of a move apply largest unit
    /// first, and a month, a year or a working day is a different length
    /// from a different day, so the two are one move only when that order
    /// is the order they were said in: a part of `other` may pass or join
    /// a part of `self` only when both are weeks, days or clock units.
    /// `1 month ago` and then 3 hours is one move, 3 hours and then a
    /// month back is not. `None` then, and when an amount overflows or
    /// more than three units remain.
    pub fn then(&self, other: &Duration) -> Option<Duration> {
        let fixed = |u: Unit| matches!(u, Unit::Week | Unit::Day) || u.is_clock();
        let mut out = *self;
        for &(u, n) in other.parts() {
            if self.parts().iter().any(|&(v, _)| v >= u && !(fixed(u) && fixed(v))) {
                return None;
            }
            let len = usize::from(out.len);
            match out.parts[..len].iter().position(|&(v, _)| v == u) {
                Some(i) => out.parts[i].1 = out.parts[i].1.checked_add(n)?,
                None if len < 3 => {
                    out.parts[len] = (u, n);
                    out.len += 1;
                }
                None => return None,
            }
        }
        let mut kept = Duration::ZERO;
        for &(u, n) in out.parts().iter().filter(|&&(_, n)| n != 0) {
            kept.parts[usize::from(kept.len)] = (u, n);
            kept.len += 1;
        }
        kept.parts[..usize::from(kept.len)].sort_by_key(|&(u, _)| u);
        Some(kept)
    }

    /// Zero parts do not set the grain of a mixed move. Keep the written
    /// units of an entirely zero move so `0 hours ago` still names a clock.
    pub(crate) fn for_shift(self) -> Self {
        if self.len < 2 {
            return self;
        }
        let mut shift = Self::ZERO;
        for &part in self.parts() {
            if part.1 != 0 {
                shift.parts[usize::from(shift.len)] = part;
                shift.len += 1;
            }
        }
        if shift.is_zero() { self } else { shift }
    }

    /// The same length counted back.
    pub fn negated(&self) -> Duration {
        let mut out = *self;
        for p in &mut out.parts[..usize::from(out.len)] {
            p.1 = p.1.saturating_neg();
        }
        out
    }

    /// Every amount times `k`.
    pub fn times(&self, k: i32) -> Option<Duration> {
        let mut out = *self;
        for p in &mut out.parts[..usize::from(out.len)] {
            p.1 = p.1.checked_mul(k)?;
        }
        Some(out)
    }

    /// Its length in milliseconds, months and years counted as
    /// [`Unit::seconds`] counts them.
    pub fn millis(&self) -> i64 {
        self.parts().iter().fold(0i64, |acc, &(u, n)| acc.saturating_add(u.seconds().saturating_mul(i64::from(n))))
    }

    /// Whether every amount is a whole number of its unit.
    pub fn is_whole(&self) -> bool {
        self.parts().iter().all(|&(_, n)| n % MILLI == 0)
    }

    /// The finest unit, if any.
    pub fn finest(&self) -> Option<Unit> {
        self.parts().last().map(|&(u, _)| u)
    }

    /// The same length moving an instant exactly. A fraction of a day or
    /// a week has a fixed length, so the days, weeks and clock units are
    /// written together in the coarsest clock unit that holds them whole:
    /// `1.5 days` is 36 hours, `1 week and 1.5 days` is 204 hours. A
    /// length without such a fraction is itself. `None` when a fraction
    /// has no fixed length (a month, a year, a weekend, a working day) or
    /// the fixed parts come to no whole number of seconds, or the result
    /// exceeds the three available parts or their numeric range.
    pub fn exact(&self) -> Option<Duration> {
        let fixed = |u: Unit| matches!(u, Unit::Week | Unit::Day) || u.is_clock();
        if self.parts().iter().any(|&(u, n)| !fixed(u) && n % MILLI != 0) {
            return None;
        }
        let whole_seconds = |u: Unit, n: i32| u.seconds().checked_mul(i64::from(n)).is_some_and(|ms| ms % 1000 == 0);
        if self.parts().iter().all(|&(u, n)| (u.is_clock() && whole_seconds(u, n)) || (!u.is_clock() && n % MILLI == 0))
        {
            return Some(*self);
        }
        let mut out = Duration::ZERO;
        let mut millis = 0i64;
        for &(u, n) in self.parts() {
            if fixed(u) {
                millis = millis.checked_add(u.seconds().checked_mul(i64::from(n))?)?;
            } else {
                out = out.plus(&Duration::of(u, n))?;
            }
        }
        if millis % 1000 != 0 {
            return None;
        }
        let unit = [Unit::Hour, Unit::Minute, Unit::Second].into_iter().find(|u| millis % (u.seconds() * 1000) == 0)?;
        if let Ok(amount) = i32::try_from(millis / unit.seconds()) {
            return out.plus(&Duration::of(unit, amount));
        }
        // A single scaled count can overflow even for 25.01 days.
        // Store complete hours and the exact remainder separately.
        // For larger spans, take whole days or weeks first.
        for larger in [Unit::Hour, Unit::Day, Unit::Week] {
            let width = larger.seconds() * 1000;
            let Some(part) = i32::try_from(millis / width).ok().and_then(|n| Duration::units(larger, n)) else {
                continue;
            };
            let result = out.plus(&part)?;
            let rest = millis % width;
            if rest == 0 {
                return Some(result);
            }
            return result.plus(&Duration::of(unit, i32::try_from(rest / unit.seconds()).ok()?));
        }
        None
    }

    /// The length without the fraction of a second its fixed parts
    /// (weeks, days and clock units) come to, and that fraction in
    /// milliseconds, signed as the length is: `1.5 seconds ago` is 1
    /// second back and 500 milliseconds more. Bounds are whole seconds,
    /// so a point moved by it reads the whole second that holds the
    /// instant (`1.5 seconds after 5pm` is 17:00:01 to 17:00:02).
    pub fn subsecond(&self) -> Option<(Duration, i64)> {
        let fixed = |u: Unit| matches!(u, Unit::Week | Unit::Day) || u.is_clock();
        let mut millis = 0i64;
        for &(unit, n) in self.parts().iter().filter(|&&(u, _)| fixed(u)) {
            millis = millis.checked_add(unit.seconds().checked_mul(i64::from(n))?)?;
        }
        let rest = millis % 1000;
        if rest == 0 {
            return Some((*self, 0));
        }
        Some((self.then(&Duration::of(Unit::Second, i32::try_from(-rest).ok()?))?, rest))
    }

    /// [`Duration::exact`], keeping the fraction of a second
    /// [`Duration::subsecond`] finds: `1.5 seconds` is itself, `1.5 days
    /// and 0.5 seconds` is 36 hours and 0.5 seconds. A point moves by it
    /// to an instant inside a second; a range has no such end.
    pub fn exact_to_the_milli(&self) -> Option<Duration> {
        let (whole, rest) = self.subsecond()?;
        if rest == 0 {
            return self.exact();
        }
        whole.exact()?.then(&Duration::of(Unit::Second, i32::try_from(rest).ok()?))
    }

    /// [`Duration::exact`] for a move from a day or an instant. A fraction
    /// of a day or a week next to a part with no fixed length (a month, a
    /// year, a weekend, a working day) moves nothing, so `two months and
    /// half a day ago` reads nothing, as `2 months and 0.5 days ago` does.
    /// A sum of fixed parts moves exactly: `1 week and 1.5 days ago` is
    /// 204 hours back.
    pub fn exact_move(&self) -> Option<Duration> {
        let fixed = |u: Unit| matches!(u, Unit::Week | Unit::Day) || u.is_clock();
        let fraction = self.parts().iter().any(|&(u, n)| matches!(u, Unit::Week | Unit::Day) && n % MILLI != 0);
        if fraction && self.parts().iter().any(|&(u, _)| !fixed(u)) {
            return None;
        }
        self.exact()
    }

    /// The same span in clock units when it is a whole number of days or
    /// weeks: `2 days` is 48 hours, `1 week and 2 days` is 216 hours.
    /// `None` when a part is no day or week, an amount is fractional,
    /// or the span is no whole number of hours. A span that already
    /// names clock units stays as written, so a zero clock part keeps
    /// the calendar reading it pins (`1 week and 0 hours ago`).
    pub fn clocked(&self) -> Option<Duration> {
        if self.parts().iter().any(|&(u, n)| !matches!(u, Unit::Week | Unit::Day) || n % MILLI != 0) {
            return None;
        }
        let millis = self.millis();
        let hours = millis / 3_600_000;
        if millis % 3_600_000 != 0 {
            return None;
        }
        Duration::units(Unit::Hour, i32::try_from(hours).ok()?)
    }
}

/// Writes a thousandths amount: `3`, `3.5`, `0.25`.
fn write_milli(f: &mut fmt::Formatter<'_>, n: i32) -> fmt::Result {
    let (whole, frac) = (n.unsigned_abs() / 1000, n.unsigned_abs() % 1000);
    if n < 0 {
        f.write_str("-")?;
    }
    if frac == 0 {
        return write!(f, "{whole}");
    }
    let digits = format!("{frac:03}");
    write!(f, "{whole}.{}", digits.trim_end_matches('0'))
}

/// Writes the TIMEX3 duration: `P3Y`, `PT1H30M`, `P1DT5H`, `P3.5Y`,
/// `P2WE`; `PT0S` for none.
impl fmt::Display for Duration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("P")?;
        if self.is_zero() {
            return f.write_str("T0S");
        }
        let mut in_time = false;
        for &(u, n) in self.parts() {
            if u.is_clock() && !in_time {
                f.write_str("T")?;
                in_time = true;
            }
            write_milli(f, n)?;
            f.write_str(u.letters())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(unit: Unit, n: i32) -> Duration {
        Duration::units(unit, n).unwrap()
    }

    #[test]
    fn durations_are_written_as_timex() {
        assert_eq!(d(Unit::Hour, 3).to_string(), "PT3H");
        assert_eq!(Duration::of(Unit::Year, 3500).to_string(), "P3.5Y");
        assert_eq!(Duration::of(Unit::Second, 123_450).to_string(), "PT123.45S");
        assert_eq!(d(Unit::Hour, 1).plus(&d(Unit::Minute, 30)).unwrap().to_string(), "PT1H30M");
        assert_eq!(d(Unit::Hour, 5).plus(&d(Unit::Day, 1)).unwrap().to_string(), "P1DT5H");
        let p3m2w2d = d(Unit::Month, 3).plus(&d(Unit::Week, 2)).unwrap().plus(&d(Unit::Day, 2)).unwrap();
        assert_eq!(p3m2w2d.to_string(), "P3M2W2D");
        assert_eq!(d(Unit::Weekend, 3).to_string(), "P3WE");
        assert_eq!(d(Unit::BusinessDay, 4).to_string(), "P4BD");
        assert_eq!(Duration::of(Unit::Year, 250).to_string(), "P0.25Y");
        assert_eq!(Duration::ZERO.to_string(), "PT0S");
    }

    #[test]
    fn lengths_and_arithmetic() {
        assert_eq!(Duration::of(Unit::Year, 3500).millis() / 1000, 110_376_000);
        assert_eq!(d(Unit::Weekend, 3).millis() / 1000, 518_400);
        assert_eq!(Duration::of(Unit::Second, 123_450).millis(), 123_450);
        assert!(d(Unit::Day, 1).plus(&d(Unit::Day, 2)).is_none());
        let three = d(Unit::Year, 1).plus(&d(Unit::Month, 1)).unwrap().plus(&d(Unit::Day, 1)).unwrap();
        assert!(three.plus(&d(Unit::Hour, 1)).is_none());
        assert_eq!(d(Unit::Day, 2).negated().parts(), &[(Unit::Day, -2000)]);
        assert_eq!(Duration::of(Unit::Day, i32::MIN).negated().parts(), &[(Unit::Day, i32::MAX)]);
        assert_eq!(d(Unit::Week, 2).times(3).unwrap(), d(Unit::Week, 6));
        assert!(d(Unit::Day, 2).is_whole() && !Duration::of(Unit::Hour, 1500).is_whole());
        assert_eq!(three.finest(), Some(Unit::Day));
        assert_eq!(Duration::ZERO.finest(), None);
    }

    #[test]
    fn moves_add_up() {
        let ago = d(Unit::Day, -2);
        assert_eq!(ago.then(&d(Unit::Day, 3)).unwrap(), d(Unit::Day, 1));
        assert_eq!(ago.then(&d(Unit::Day, 2)).unwrap(), Duration::ZERO);
        assert_eq!(ago.then(&d(Unit::Hour, 3)).unwrap().parts(), &[(Unit::Day, -2000), (Unit::Hour, 3000)]);
        assert_eq!(d(Unit::Month, -1).then(&d(Unit::Hour, 3)).unwrap().to_string(), "P-1MT3H");
        let three = d(Unit::Year, 1).plus(&d(Unit::Month, 1)).unwrap().plus(&d(Unit::Day, 1)).unwrap();
        assert!(three.then(&d(Unit::Hour, 1)).is_none());
        assert_eq!(three.then(&d(Unit::Day, -1)).unwrap().then(&d(Unit::Hour, 1)).unwrap().parts().len(), 3);
        assert!(Duration::of(Unit::Day, i32::MAX).then(&d(Unit::Day, 1)).is_none());
    }

    /// A month back from March 30 is February 28, and a day on is March
    /// 1: month first, as the parts apply. A day back and then a month on
    /// would apply the month first too, and land elsewhere.
    #[test]
    fn moves_are_one_only_in_the_order_said() {
        let month = d(Unit::Month, -1);
        assert_eq!(month.then(&d(Unit::Day, 1)).unwrap().parts(), &[(Unit::Month, -1000), (Unit::Day, 1000)]);
        assert_eq!(d(Unit::Year, 1).then(&month).unwrap().parts(), &[(Unit::Year, 1000), (Unit::Month, -1000)]);
        assert!(d(Unit::Day, -1).then(&d(Unit::Month, 1)).is_none());
        assert!(d(Unit::Hour, 3).then(&month).is_none());
        assert!(month.then(&d(Unit::Month, 1)).is_none());
        assert!(month.then(&d(Unit::Year, 1)).is_none());
        assert!(d(Unit::Year, 1).then(&d(Unit::Year, 1)).is_none());
        assert!(d(Unit::BusinessDay, 2).then(&d(Unit::BusinessDay, 1)).is_none());
        assert!(d(Unit::Day, 2).then(&d(Unit::BusinessDay, 1)).is_none());
        assert_eq!(d(Unit::BusinessDay, 2).then(&d(Unit::Day, 1)).unwrap().parts().len(), 2);
        assert_eq!(
            d(Unit::Hour, 3).then(&d(Unit::Week, 1)).unwrap().parts(),
            &[(Unit::Week, 1000), (Unit::Hour, 3000)]
        );
    }

    #[test]
    fn a_fraction_of_days_is_exact_in_clock_units() {
        let exact = |d: Duration| d.exact().map(|e| e.to_string());
        assert_eq!(exact(Duration::of(Unit::Day, 1500)).as_deref(), Some("PT36H"));
        assert_eq!(exact(Duration::of(Unit::Day, 1250)).as_deref(), Some("PT30H"));
        assert_eq!(exact(Duration::of(Unit::Week, 2500)).as_deref(), Some("PT420H"));
        assert_eq!(exact(Duration::of(Unit::Day, 10)).as_deref(), Some("PT864S"));
        let week_and_a_half_day = d(Unit::Week, 1).plus(&Duration::of(Unit::Day, 1500)).unwrap();
        assert_eq!(exact(week_and_a_half_day).as_deref(), Some("PT204H"));
        let with_minutes = Duration::of(Unit::Day, 1500).plus(&d(Unit::Minute, 30)).unwrap();
        assert_eq!(exact(with_minutes).as_deref(), Some("PT2190M"));
        let with_months = d(Unit::Month, 2).plus(&Duration::of(Unit::Day, 500)).unwrap();
        assert_eq!(exact(with_months).as_deref(), Some("P2MT12H"));
        assert_eq!(exact(Duration::of(Unit::Day, -1500)).as_deref(), Some("PT-36H"));
    }

    #[test]
    fn scaled_clock_overflow_preserves_the_exact_length_and_sign() {
        for (unit, count) in [
            (Unit::Day, 25_010),
            (Unit::Day, 30_010),
            (Unit::Day, 2_000_100),
            (Unit::Week, 213_300),
            (Unit::Day, 100_000_500),
            (Unit::Week, 400_000_500),
        ] {
            for signed in [count, -count] {
                let value = Duration::of(unit, signed);
                let exact = value.exact().unwrap();
                assert_eq!(exact.millis(), value.millis(), "{value}");
                assert!(exact.is_whole());
                assert_eq!(exact.exact(), Some(exact));
            }
        }
    }

    #[test]
    fn a_whole_length_is_itself_and_other_fractions_have_none() {
        let p1dt1_5h = d(Unit::Day, 1).plus(&Duration::of(Unit::Hour, 1500)).unwrap();
        for whole in [d(Unit::Day, 3), d(Unit::Month, 1), Duration::of(Unit::Hour, 1500), p1dt1_5h] {
            assert_eq!(whole.exact(), Some(whole));
        }
        for unit in [Unit::Year, Unit::Month, Unit::Weekend, Unit::BusinessDay, Unit::Weekday] {
            assert_eq!(Duration::of(unit, 1500).exact(), None, "{unit:?}");
        }
        // A thousandth of a day is 86.4 seconds.
        assert_eq!(Duration::of(Unit::Day, 1).exact(), None);
        // Clock fractions that do not come to whole seconds are refused.
        for subsecond in [
            Duration::of(Unit::Second, 500),
            Duration::of(Unit::Second, 1500),
            Duration::of(Unit::Second, 90_500),
            Duration::of(Unit::Minute, 1001),
            Duration::of(Unit::Hour, 1),
            d(Unit::Day, 1).plus(&Duration::of(Unit::Second, 1500)).unwrap(),
        ] {
            assert_eq!(subsecond.exact(), None, "{subsecond}");
        }
        assert_eq!(Duration::of(Unit::Minute, 1500).exact(), Some(Duration::of(Unit::Minute, 1500)));
    }

    #[test]
    fn a_move_takes_no_fraction_of_a_day_beside_a_calendar_part() {
        let sum = |a: (Unit, i32), b: (Unit, i32)| Duration::of(a.0, a.1).plus(&Duration::of(b.0, b.1)).unwrap();
        for refused in [
            sum((Unit::Month, 2000), (Unit::Day, 500)),
            sum((Unit::Year, 1000), (Unit::Week, 1500)),
            sum((Unit::Weekend, 1000), (Unit::Day, 1500)),
            sum((Unit::BusinessDay, 2000), (Unit::Day, 500)),
            Duration::of(Unit::Month, 1500),
        ] {
            assert_eq!(refused.exact_move(), None, "{refused}");
        }
        let week_and_a_half_day = sum((Unit::Week, 1000), (Unit::Day, 1500));
        assert_eq!(week_and_a_half_day.exact_move(), week_and_a_half_day.exact());
        let hours = sum((Unit::Month, 2000), (Unit::Hour, 12_000));
        assert_eq!(hours.exact_move(), Some(hours));
        let whole = sum((Unit::Month, 1000), (Unit::Day, 2000));
        assert_eq!(whole.exact_move(), Some(whole));
    }

    #[test]
    fn whole_days_and_weeks_have_a_clock_span() {
        let sum = |a: (Unit, i32), b: (Unit, i32)| Duration::of(a.0, a.1).plus(&Duration::of(b.0, b.1)).unwrap();
        for (span, hours) in [
            (Duration::of(Unit::Day, 2000), 48),
            (sum((Unit::Week, 1000), (Unit::Day, 2000)), 216),
            (Duration::of(Unit::Day, -2000), -48),
            (Duration::of(Unit::Day, 0), 0),
        ] {
            assert_eq!(span.clocked(), Duration::units(Unit::Hour, hours), "{span}");
            assert_eq!(span.clocked().unwrap().millis(), span.millis());
        }
        for kept in [
            Duration::of(Unit::Hour, 48_000),
            Duration::of(Unit::Week, 1500),
            sum((Unit::Week, 1000), (Unit::Hour, 0)),
            sum((Unit::Day, 1500), (Unit::Hour, 12_000)),
        ] {
            assert_eq!(kept.clocked(), None, "{kept}");
        }
    }
}
