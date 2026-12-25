//! A calendar day beside a counted offset: `2 years ago on christmas`,
//! `3 months ago on the 5th`, `hace 2 años el 4 de julio`. The day is one
//! of the period the offset lands in, so the offset keeps that period. A
//! day with no year written resolves near today and so outside the
//! period; what the words say decides, not the dates they resolve to.

use turbo_analysis_layers::{DAY_SECONDS, Date, TimeKind};

use super::offset_pointed_day::plain;
use crate::model::TemporalFilter;

/// Whether `f`, a filter with the words `surface`, is a day of the
/// calendar that an offset landing on `lands` reads its period with. A
/// day told from today is none (`2 years ago yesterday`), and nor is one
/// that is the very day the offset lands on (`3 weeks ago on june 23`).
/// Beside a written count a year outside the period leaves the day too.
pub(super) fn is_a_calendar_day(f: &TemporalFilter, surface: &str, lands: Date, digits: bool) -> bool {
    if matches!(f.kind, TimeKind::Time | TimeKind::TimeRange) {
        return false;
    }
    let Some(day) = f.start_epoch_seconds.and_then(|s| Date::from_epoch_day(s.div_euclid(DAY_SECONDS))) else {
        return false;
    };
    let words = plain(surface);
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    // `of zo` is `or so`, not the short form of Sunday.
    if matches!(words.as_slice(), ["zo", ..] | ["of", "zo", ..]) {
        return false;
    }
    if told_from_today(&words) || !digits && (names_a_year(&words) || words.iter().any(|w| next_or_last(w))) {
        return false;
    }
    !(day.day() == lands.day() && (day.month() == lands.month() || only_a_number(&words)))
}

/// Whether the day is counted from today: `yesterday`, `tonight`, `this
/// morning`. `this christmas` and `that monday` are days of the calendar.
#[rustfmt::skip]
fn told_from_today(words: &[&str]) -> bool {
    let mut words = words;
    while let [opens, rest @ ..] = words
        && matches!(*opens, "at" | "on" | "by" | "from" | "the" | "a" | "el" | "de" | "op" | "van")
    {
        words = rest;
    }
    // `el lunes por la mañana` and `maandag morgen` name the morning.
    matches!(words, ["mañana" | "morgen" | "morgenochtend" | "morgenmiddag" | "morgenavond", ..])
        || words.iter().any(|w| matches!(
            *w,
            "today" | "tonight" | "yesterday" | "tomorrow" | "now"
                | "hoy" | "ayer" | "anteayer" | "anoche" | "ahora"
                | "vandaag" | "gisteren" | "gisteravond" | "gisternacht" | "eergisteren" | "overmorgen" | "nu"
                | "vanochtend" | "vanmorgen" | "vanmiddag" | "vanavond" | "vannacht"
        ))
        || words.windows(2).any(|w| {
            matches!(
                w[0],
                "this" | "that" | "same" | "last" | "esta" | "esa" | "aquella" | "este" | "ese" | "aquel" | "misma"
                    | "mismo" | "deze" | "die" | "dit" | "dat" | "dezelfde"
            ) && matches!(
                w[1],
                "day" | "date" | "moment" | "instant" | "hour" | "minute" | "second" | "morning" | "afternoon"
                    | "evening" | "night" | "noon"
                    | "día" | "fecha" | "momento" | "instante" | "hora" | "mañana" | "tarde" | "noche" | "madrugada"
                    | "mediodía"
                    | "dag" | "datum" | "ochtend" | "morgen" | "middag" | "avond" | "nacht" | "uur"
            )
        })
}

/// Words that tell a weekday or a holiday from today (`last friday`).
#[rustfmt::skip]
fn next_or_last(word: &str) -> bool {
    matches!(
        word,
        "last" | "next" | "past" | "coming"
            | "pasado" | "pasada" | "próximo" | "próxima" | "proximo" | "proxima" | "siguiente"
            | "vorige" | "afgelopen" | "volgende" | "komende" | "aankomende"
    )
}

/// Whether a year is written, in full or as the last part of a date in
/// figures (`2024-07-04`, `7/4/24`).
fn names_a_year(words: &[&str]) -> bool {
    words.iter().any(|w| {
        let parts: Vec<&str> = w.split(|c: char| !c.is_ascii_digit()).filter(|p| !p.is_empty()).collect();
        parts.len() == 3 || parts.iter().any(|p| p.len() == 4)
    })
}

/// Whether only the number of the day is written (`the 5th`, `el 5`).
fn only_a_number(words: &[&str]) -> bool {
    words.iter().all(|w| {
        let ordinal = w.trim_start_matches(|c: char| c.is_ascii_digit());
        ordinal.len() < w.len() && ordinal.chars().all(char::is_alphabetic)
            || matches!(*w, "on" | "the" | "el" | "día" | "dia" | "op" | "de" | "dag")
    })
}

#[cfg(test)]
mod tests {
    use super::{names_a_year, only_a_number, told_from_today};

    #[test]
    fn a_day_is_told_from_today_or_from_the_calendar() {
        for text in ["yesterday", "this morning", "that very day", "mañana por la mañana", "gisteren", "esta noche"] {
            let words: Vec<&str> = text.split(' ').filter(|w| *w != "very").collect();
            assert!(told_from_today(&words), "{text}");
        }
        for text in ["christmas", "this christmas", "the 5th", "el lunes por la mañana", "maandag morgen", "4 juli"] {
            assert!(!told_from_today(&text.split(' ').collect::<Vec<_>>()), "{text}");
        }
    }

    #[test]
    fn a_date_shows_what_is_written_of_it() {
        for text in ["july 4 2024", "2024-07-04", "7/4/24"] {
            assert!(names_a_year(&text.split(' ').collect::<Vec<_>>()), "{text}");
        }
        for text in ["july 4", "the 5th", "7/4"] {
            assert!(!names_a_year(&text.split(' ').collect::<Vec<_>>()), "{text}");
        }
        assert!(only_a_number(&["the", "5th"]) && only_a_number(&["el", "día", "5"]));
        assert!(!only_a_number(&["july", "4"]) && !only_a_number(&["7/4"]));
    }
}
