//! A calendar day beside a counted offset: `2 years ago on christmas`,
//! `3 months ago on the 5th`, `hace 2 años el 4 de julio`. The day is one
//! of the period the offset lands in, so the offset keeps that period.
//! The value the time grammar gives such a day leaves its year open
//! (`XXXX-12-25`, `XXXX-XX-05`, `XXXX-WXX-5`); a day told from today or
//! from another day (`yesterday`, `the day before`) has a whole date.

use turbo_analysis_layers::{Date, TimeKind};

use super::offset_pointed_day::plain;
use crate::model::TemporalFilter;

/// Whether `f`, a filter with the words `surface`, is a day of the
/// calendar that an offset landing on `lands` keeps its period beside.
/// The very day the offset lands on is none (`3 weeks ago on june 23`,
/// `hace una semana el martes` on a Tuesday). An English count in
/// `digits` keeps its period beside every other day too, with a year or
/// without, except beside a day told from today (`2 years ago yesterday`).
pub(super) fn is_a_calendar_day(f: &TemporalFilter, surface: &str, lands: Date, digits: bool) -> bool {
    if matches!(f.kind, TimeKind::Time | TimeKind::TimeRange) || f.start_epoch_seconds.is_none() {
        return false;
    }
    let value = f.value_text.trim_start_matches('(');
    match value.strip_prefix("XXXX-") {
        Some(open) => !is_the_day(open, lands, digits),
        None => digits && !told_from_today(surface),
    }
}

/// Whether `open`, a value after its open year, is the day `lands`: its
/// month and day, its day of the month, or beside a written count its
/// weekday.
fn is_the_day(open: &str, lands: Date, digits: bool) -> bool {
    let open = open.split(['T', ',']).next().unwrap_or(open);
    let number = |text: &str| text.parse::<u8>().ok();
    match open.split_once('-') {
        Some(("WXX", weekday)) => !digits && number(weekday) == Some(lands.day_of_week()),
        Some(("XX", day)) => number(day) == Some(lands.day()),
        Some((month, day)) => number(month) == Some(lands.month()) && number(day) == Some(lands.day()),
        None => false,
    }
}

/// Whether an English day is told from today: `yesterday`, `tonight`,
/// `this morning`.
#[rustfmt::skip]
fn told_from_today(surface: &str) -> bool {
    let words = plain(surface);
    words.iter().any(|w| matches!(w.as_str(), "today" | "tonight" | "yesterday" | "tomorrow" | "now"))
        || words.windows(2).any(|w| {
            matches!(w[0].as_str(), "this" | "that" | "same" | "last")
                && matches!(
                    w[1].as_str(),
                    "day" | "date" | "moment" | "instant" | "hour" | "minute" | "second" | "morning" | "afternoon"
                        | "evening" | "night"
                )
        })
}

#[cfg(test)]
mod tests {
    use super::{Date, is_the_day, told_from_today};

    #[test]
    fn an_open_value_is_the_day_the_offset_lands_on() {
        // A Tuesday.
        let lands = Date::new(2026, 7, 7).unwrap();
        for open in ["07-07", "XX-07", "WXX-2", "WXX-2T17", "XX-07T09:00"] {
            assert!(is_the_day(open, lands, false), "{open}");
        }
        for open in ["12-07", "07-08", "XX-05", "WXX-5", "03-WXX-2-#1", "07"] {
            assert!(!is_the_day(open, lands, false), "{open}");
        }
        assert!(is_the_day("XX-07", lands, true) && !is_the_day("WXX-2", lands, true));
    }

    #[test]
    fn a_day_is_told_from_today() {
        for text in ["yesterday", "this morning", "last night", "the day after tomorrow"] {
            assert!(told_from_today(text), "{text}");
        }
        for text in ["last friday", "july 4 2024", "the day before"] {
            assert!(!told_from_today(text), "{text}");
        }
    }
}
