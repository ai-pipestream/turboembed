//! Words beside a counted offset that point at one moment, so that the
//! offset is the day it lands on and not its period: `this day a year
//! ago`, `a year ago at this time`, `hace un año a esta hora`, `rond deze
//! tijd een jaar geleden`, `today a year ago`, `exactly a year ago`.

use super::offset_clock_text::conjunction;
use crate::lang_model::compose_es_accents;

/// A word that points at the moment its noun names.
#[rustfmt::skip]
pub(super) fn points(word: &str) -> bool {
    matches!(
        word,
        "this" | "that" | "these" | "those" | "same"
            | "tal" | "este" | "esta" | "estos" | "estas" | "ese" | "esa" | "esos" | "esas" | "aquel" | "aquella"
            | "aquellos" | "aquellas" | "mismo" | "misma" | "mismos" | "mismas"
            | "deze" | "die" | "dit" | "dat" | "dezelfde" | "hetzelfde" | "diezelfde" | "datzelfde" | "ditzelfde"
    )
}

/// A noun for a moment or a day. The Spanish plurals name one too (`por
/// estas fechas`); `those days` and `these times` are a stretch of time.
#[rustfmt::skip]
fn moment(word: &str) -> bool {
    matches!(
        word,
        "day" | "date" | "time" | "hour" | "minute" | "second" | "moment" | "instant" | "point" | "stage" | "juncture"
            | "occasion"
            | "día" | "dia" | "días" | "dias" | "fecha" | "fechas" | "hora" | "horas" | "momento" | "momentos"
            | "instante" | "época" | "epoca" | "épocas" | "epocas" | "altura" | "alturas" | "noche" | "noches"
            | "mañana" | "mañanas" | "tarde" | "tardes" | "madrugada" | "minuto" | "segundo" | "punto" | "etapa" | "ocasión"
            | "dag" | "dagen" | "datum" | "tijd" | "uur" | "minuut" | "seconde" | "tijdstip" | "ogenblik" | "punt" | "gelegenheid"
            | "ochtend" | "middag" | "avond" | "nacht"
    )
}

/// A word that may stress the moment, between the pointing word and the
/// noun (`this very day`, `en este preciso momento`).
#[rustfmt::skip]
fn stresses(word: &str) -> bool {
    matches!(
        word,
        "very" | "exact" | "precise" | "particular" | "whole" | "entire"
            | "preciso" | "precisa" | "exacto" | "exacta" | "mismísimo" | "mismísima" | "mismisimo" | "mismisima"
            | "exacte" | "precieze" | "hele" | "gehele"
    )
}

/// A word that says the offset is counted to the day.
fn exactly(word: &str) -> bool {
    matches!(word, "exactly" | "precisely" | "exactamente" | "precisamente" | "justo" | "precies" | "exact")
}

/// A day named from today, which an offset beside it is counted to.
#[rustfmt::skip]
fn near_day(word: &str) -> bool {
    matches!(
        word,
        "today" | "yesterday" | "tomorrow"
            | "hoy" | "ayer" | "anteayer"
            | "vandaag" | "gisteren" | "eergisteren"
    )
}

/// `text` as words in lower case, with no punctuation on them. A sign
/// that lists (`this day & 2 years ago`) is a word too.
pub(super) fn plain(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| match w {
            "&" | "+" | "/" => w.to_owned(),
            _ => compose_es_accents(&w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase()).into_owned(),
        })
        .filter(|w| !w.is_empty())
        .collect()
}

/// Whether `rest`, the words after `this time`, make it a season (`of the
/// year`), which is no day.
fn season(rest: &[&str]) -> bool {
    matches!(rest, ["of", "year", ..] | ["of", "the", "year", ..] | ["del", "año", ..] | ["van", "het", "jaar", ..])
}

/// Whether `words` are nothing, or only say which part of the day an
/// English moment is in (`this hour of the morning`, `this time of day`)
/// or that it is one (`this point in time`).
fn part_of_day(words: &[&str]) -> bool {
    let part = |w: &str| matches!(w, "day" | "morning" | "afternoon" | "evening" | "night");
    match words {
        [] | ["in", "time"] => true,
        ["of" | "in", "the", w] | ["of" | "at", w] => part(w),
        _ => false,
    }
}

/// The places in `words` where a moment is named, each as its first word
/// and the word after it: a pointing word and a noun for a moment (`this
/// very day`), or a day like this one (`un día como hoy`).
fn moments<'a>(words: &'a [&'a str]) -> impl Iterator<Item = (usize, usize)> + 'a {
    (0..words.len()).filter_map(|i| {
        if let [noun, "like" | "como" | "als" | "zoals", "today" | "this" | "hoy" | "este" | "vandaag" | "deze", ..] =
            words[i..]
            && moment(noun)
        {
            return Some((i, i + 3));
        }
        if !points(words[i]) {
            return None;
        }
        let noun = (i + 1..words.len()).find(|&n| !points(words[n]) && !stresses(words[n]))?;
        (moment(words[noun]) && !season(&words[noun + 1..])).then_some((i, noun + 1))
    })
}

/// Whether `text`, the words before an offset, names the day the offset
/// is counted from. As with a clock, any words may stand between the
/// moment and the offset, and a conjunction right before the offset lists
/// the two (`this day and a year ago`). An English count in `digits` needs
/// the moment beside it. A day word alone is a noun of the search
/// (`release date 2 years ago`).
pub(super) fn named_before(text: &str, digits: bool, dutch: bool) -> bool {
    let words = plain(text);
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    let apart = text.trim_end().ends_with([',', ';']);
    match words.as_slice() {
        [.., last] if conjunction(last, dutch) => return false,
        [.., last] if exactly(last) => return true,
        // `today, 2 years ago` lists the two.
        [.., last] if near_day(last) && !apart => return true,
        // Alone they are tomorrow; `el lunes por la mañana` is a part of
        // its day, and so is `maandag morgen`.
        ["mañana" | "morgen"] if !apart || !digits => return true,
        ["mañana", "mismo"] | ["morgen", "nog" | "al"] if !digits => return true,
        // To the day: `op de kop af een jaar geleden`.
        [.., "op", "de", "dag" | "kop", "af"] => return true,
        // `el día de hace un año`.
        [.., "the", "day", "of"] | [.., "el", "día" | "dia", "de"] | [.., "de", "dag", "van"] => return true,
        _ => {}
    }
    // Any words may stand between such a day and a written count (`today,
    // a year ago`, `hoy mismo hace un año`).
    if !digits && words.iter().any(|w| near_day(w)) {
        return true;
    }
    // `the same time as 2 years ago`.
    let beside = |rest: &[&str]| part_of_day(rest) || matches!(rest, ["as" | "of"]);
    moments(&words).any(|(_, end)| !digits || beside(&words[end..]))
}

/// Whether `text`, the words after an offset, names the day the offset is
/// counted from (`a year ago on this day`, `hace un año a esta misma
/// hora`, `hace un año exacto`). After an English count in `digits` only
/// the words that open the moment may stand before it, and it ends the
/// query: `2 years ago in the same time zone` is that year.
pub(super) fn named_after(text: &str, digits: bool, dutch: bool) -> bool {
    if digits && text.trim_start().starts_with([',', ';']) {
        return false;
    }
    let words = plain(text);
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    // `a year ago or so at this time`.
    let words = match words.as_slice() {
        ["or", "so", rest @ ..] | ["of", "zo", rest @ ..] => rest,
        all => all,
    };
    match words {
        [first, ..] if conjunction(first, dutch) => return false,
        [first, rest @ ..] if exactly(first) => return !digits || rest.is_empty(),
        ["exacto" | "exacta" | "exactos" | "exactas", ..] | ["op", "de", "dag" | "kop", "af", ..] => return true,
        _ => {}
    }
    if !digits && words.iter().any(|w| near_day(w)) {
        return true;
    }
    let opens = |w: &&str| matches!(*w, "at" | "on" | "to" | "in" | "around" | "about" | "by" | "near" | "the" | "a");
    moments(words).any(|(start, end)| !digits || words[..start].iter().all(opens) && part_of_day(&words[end..]))
}

#[cfg(test)]
mod tests {
    use super::{named_after, named_before};

    /// The reading beside a written count and beside one in digits.
    fn before(text: &str) -> (bool, bool) {
        (named_before(text, false, false), named_before(text, true, false))
    }

    fn after(text: &str) -> (bool, bool) {
        (named_after(text, false, false), named_after(text, true, false))
    }

    #[test]
    fn a_pointed_moment_names_the_day_on_either_side() {
        for text in [
            "photos at this time ",
            "this very day ",
            "the same day; ",
            "on a day like today, ",
            "at this time of day ",
            "at this hour of the morning ",
            "at this point in time ",
            "the same time as ",
            "a esta misma hora ",
            "en este preciso momento ",
            "un día como hoy, ",
            "el día de ",
            "hoy ",
            "yesterday ",
            "ayer ",
            "gisteren ",
            "mañana ",
            "exactly ",
            "op de kop af ",
        ] {
            assert_eq!(before(text), (true, true), "{text}");
        }
        for text in [
            "",
            "release date ",
            "this release date ",
            "response time ",
            "this very long day ",
            "in those days ",
            "at the same hours ",
            "just in time ",
            "at this time of year ",
            "en esta época del año ",
            "el lunes por la mañana ",
            "maandag morgen ",
            "sales today and ",
            "at this time or ",
            "this day & ",
            "at this time + ",
            "this day / ",
            "la hora ",
        ] {
            assert_eq!(before(text), (false, false), "{text}");
        }
        for text in [
            " on this day",
            " at this very moment",
            " to this day",
            " at this point in time",
            " at this time of night",
            " or so at this time",
            " on a day like today",
            " exactly",
        ] {
            assert_eq!(after(text), (true, true), "{text}");
        }
        for text in [
            "",
            " at this conference",
            " at this time of year",
            " in those days",
            " or so",
            " and this time",
            " & this day",
        ] {
            assert_eq!(after(text), (false, false), "{text}");
        }
    }

    /// Any words may part the moment from a written count; a count in
    /// digits has it beside it.
    #[test]
    fn words_between_part_only_a_count_in_digits() {
        for text in [
            "sales today, ",
            "hoy mismo ",
            "gisteren nog ",
            "mañana mismo ",
            "at this time we met ",
            "en este momento preciso ",
            "a esta hora de la noche ",
            "that time zone ",
        ] {
            assert_eq!(before(text), (true, false), "{text}");
        }
        for text in [
            " in the same time zone",
            ", at this time",
            ", yesterday",
            " más o menos hoy",
            " exactly one meeting",
            " más o menos a estas alturas",
            " en este preciso momento",
        ] {
            assert_eq!(after(text), (true, false), "{text}");
        }
        assert!(named_before("om dit uur van de nacht ", false, true));
        assert!(!named_before("op dit moment en ", false, true));
        assert!(named_after(" en este momento", false, false));
        assert!(!named_after(" en deze dag", false, true));
    }
}
