//! Words beside a counted offset that point at one moment, so that the
//! offset is the day it lands on and not its period: `this day a year
//! ago`, `a year ago at this time`, `hace un año a esta hora`, `rond deze
//! tijd een jaar geleden`, `today a year ago`, `exactly a year ago`.

use crate::lang_model::compose_es_accents;

/// A word that points at the moment its noun names.
#[rustfmt::skip]
fn points(word: &str) -> bool {
    matches!(
        word,
        "this" | "that" | "these" | "those" | "same"
            | "tal" | "este" | "esta" | "estos" | "estas" | "ese" | "esa" | "esos" | "esas" | "aquel" | "aquella"
            | "aquellos" | "aquellas" | "mismo" | "misma" | "mismos" | "mismas"
            | "deze" | "die" | "dit" | "dat" | "dezelfde" | "hetzelfde" | "diezelfde" | "datzelfde" | "ditzelfde"
    )
}

/// A noun for a moment or a day.
#[rustfmt::skip]
fn moment(word: &str) -> bool {
    matches!(
        word,
        "day" | "days" | "date" | "dates" | "time" | "times" | "hour" | "hours" | "moment" | "point"
            | "día" | "dia" | "días" | "dias" | "fecha" | "fechas" | "hora" | "horas" | "momento" | "momentos"
            | "instante" | "época" | "epoca" | "épocas" | "epocas" | "alturas"
            | "dag" | "dagen" | "datum" | "tijd" | "uur" | "tijdstip" | "ogenblik"
    )
}

/// A word that may stress the moment, between the pointing word and the
/// noun (`this very day`, `dit exacte moment`).
fn stresses(word: &str) -> bool {
    matches!(word, "very" | "exact" | "precise" | "particular" | "exacte" | "precieze")
}

/// A word that says the offset is counted to the day.
fn exactly(word: &str) -> bool {
    matches!(word, "exactly" | "precisely" | "exactamente" | "precisamente" | "justo" | "precies" | "exact")
}

/// `words` in lower case, with no punctuation on them.
fn plain<'a>(words: impl Iterator<Item = &'a str>) -> Vec<String> {
    words
        .map(|w| compose_es_accents(&w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase()).into_owned())
        .filter(|w| !w.is_empty())
        .collect()
}

/// Whether `text`, the words before an offset, ends by naming the day the
/// offset is counted from. A day word alone is a noun of the search
/// (`release date 2 years ago`), and `this time of year` is a season.
pub(super) fn named_before(text: &str) -> bool {
    let words = plain(text.split_whitespace());
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    match words.as_slice() {
        [.., last] if exactly(last) => return true,
        // `today, a year ago` lists the two.
        [.., "today" | "hoy" | "vandaag"] if !text.trim_end().ends_with([',', ';']) => return true,
        // `op de dag af een jaar geleden`.
        [.., "op", "de", "dag", "af"] => return true,
        _ => {}
    }
    // `el mismo día de hace un año`, `the same time as a year ago`.
    let words = match words.as_slice() {
        [rest @ .., "de" | "que" | "of" | "as" | "van" | "als"] => rest,
        all => all,
    };
    let words = match words {
        [rest @ .., "of", "day"]
        | [rest @ .., "of", "the", "day"]
        | [rest @ .., "del", "día" | "dia"]
        | [rest @ .., "van", "de", "dag"] => rest,
        all => all,
    };
    match words {
        [.., pointer, stress, noun] if moment(noun) && stresses(stress) => points(pointer),
        [.., pointer, noun] => moment(noun) && points(pointer),
        _ => false,
    }
}

/// Whether `text`, the words after an offset, starts by naming the day
/// the offset is counted from (`on this day`, `at this time`, `a esta
/// misma hora`, `om deze tijd`). `digits` is an English count in digits,
/// which needs the words to end there: `2 years ago in the same time zone`
/// is that year.
pub(super) fn named_after(text: &str, digits: bool) -> bool {
    if digits && text.trim_start().starts_with([',', ';']) {
        return false;
    }
    let words = plain(text.split_whitespace().take(9));
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    let ends = |rest: &[&str]| !digits || matches!(rest, [] | ["of", "day"] | ["of", "the", "day"]);
    if let [first, rest @ ..] = words.as_slice()
        && exactly(first)
    {
        return ends(rest);
    }
    let mut words = words.as_slice();
    while let [first, rest @ ..] = words
        && opens(first)
    {
        words = rest;
    }
    if let [first, rest @ ..] = words
        && stresses(first)
    {
        words = rest;
    }
    let [first, rest @ ..] = words else { return false };
    if !points(first) {
        return false;
    }
    words = rest;
    while let [first, rest @ ..] = words
        && (points(first) || stresses(first))
    {
        words = rest;
    }
    let [noun, rest @ ..] = words else { return false };
    let season = matches!(
        rest,
        ["of", "year", ..] | ["of", "the", "year", ..] | ["del", "año", ..] | ["van", "het", "jaar", ..]
    );
    moment(noun) && !season && ends(rest)
}

/// A preposition or an article before a pointed moment.
#[rustfmt::skip]
fn opens(word: &str) -> bool {
    matches!(
        word,
        "at" | "on" | "in" | "around" | "about" | "by" | "near" | "the"
            | "a" | "en" | "por" | "sobre" | "hacia" | "de" | "el" | "la" | "los" | "las"
            | "om" | "op" | "rond" | "omstreeks" | "tegen" | "het"
    )
}

#[cfg(test)]
mod tests {
    use super::{named_after, named_before};

    #[test]
    fn a_pointed_moment_names_the_day_on_either_side() {
        for text in [
            "photos at this time ",
            "this very day ",
            "the same day; ",
            "at this time of day ",
            "the same time as ",
            "a esta hora ",
            "a esta misma hora ",
            "por estas fechas ",
            "el mismo día de ",
            "en este momento del día ",
            "rond deze tijd ",
            "op dat moment ",
            "hoy ",
            "exactly ",
            "op de dag af ",
        ] {
            assert!(named_before(text), "{text}");
        }
        for text in [
            "",
            "release date ",
            "this release date ",
            "response time ",
            "this very long day ",
            "at this time of year ",
            "sales today, ",
            "sales today and ",
            "la hora ",
            "van 5 uur ",
        ] {
            assert!(!named_before(text), "{text}");
        }
        for text in [
            " on this day",
            " at this very moment",
            " this time",
            " on the very same day",
            " a esta misma hora",
            " por estas fechas",
            " rond deze tijd",
            " tal día como hoy",
            " exactly",
        ] {
            assert!(named_after(text, false), "{text}");
        }
        for text in [
            "",
            " at this conference",
            " at the time",
            " at this time of year",
            " en esta época del año",
            " release date",
            " and this time",
        ] {
            assert!(!named_after(text, false), "{text}");
        }
        for text in [" in the same time zone", ", at this time", " exactly one meeting"] {
            assert!(named_after(text, false) && !named_after(text, true), "{text}");
        }
    }
}
