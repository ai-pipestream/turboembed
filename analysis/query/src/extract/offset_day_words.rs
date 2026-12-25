//! Words that name a time inside one day and that no time grammar reads:
//! `at sunset a year ago`, `a la hora de comer hace un año`, `in de spits
//! een jaar geleden`, `all day a year ago`, `on my birthday a year ago`.
//! Beside a counted offset they stand for the day it lands on, as a clock
//! does.
//!
//! A noun needs the word that makes it a time (`at sunset`), so that
//! `sunset photos a year ago` is a search for that year.

use super::offset_pointed_day::{plain, points};

/// Words that are such a time wherever they stand.
#[rustfmt::skip]
const PHRASES: &[&str] = &[
    // English
    "overnight", "all day", "all night", "whole day", "whole night", "entire day", "entire night",
    "during the day", "during the night", "by day", "by night", "at night", "start of the day", "start of day", "beginning of the day", "end of the day", "end of day", "at present", "small hours", "wee hours", "early hours",
    "dead of night", "dead of the night", "middle of the night", "broad daylight",
    "rush hour", "happy hour", "after hours",
    // Spanish
    "todo el día", "toda la noche", "toda la mañana", "toda la tarde", "toda la madrugada", "durante el día",
    "de noche", "de día", "de madrugada", "hora punta", "horas punta", "hora pico", "horas pico", "altas horas",
    "a primera hora", "a primeras horas", "a última hora", "a últimas horas", "en plena noche",
    // Dutch
    "hele dag", "hele nacht", "hele ochtend", "hele middag", "hele avond", "gehele dag", "gehele nacht",
    "overdag", "begin van de dag", "einde van de dag", "eind van de dag", "nachts", "ochtends", "morgens", "middags", "avonds", "in het donker", "in de kleine uurtjes",
];

/// Words that open a time (`at sunset`, `antes del amanecer`).
#[rustfmt::skip]
fn opens(word: &str) -> bool {
    matches!(
        word,
        "at" | "by" | "before" | "after" | "during" | "around" | "near" | "until" | "till" | "towards" | "toward" | "since"
            | "a" | "al" | "antes" | "después" | "despues" | "tras" | "hasta" | "desde" | "durante" | "hacia" | "sobre"
            | "en" | "por"
            | "bij" | "rond" | "omstreeks" | "tijdens" | "na" | "voor" | "vóór" | "tegen" | "in" | "om" | "sinds"
            | "vanaf" | "tot" | "op"
    )
}

/// Words that may stand between the opening word and the time.
#[rustfmt::skip]
fn fills(word: &str) -> bool {
    matches!(
        word,
        "the" | "about" | "around" | "just" | "right" | "shortly"
            | "el" | "la" | "las" | "los" | "de" | "del" | "a" | "al"
            | "het" | "een" | "aan"
    )
}

/// Words that say whose day it is (`on my birthday`).
#[rustfmt::skip]
fn owns(word: &str) -> bool {
    word.ends_with("'s")
        || word.ends_with("\u{2019}s")
        || matches!(
            word,
            "on" | "my" | "your" | "his" | "her" | "our" | "their"
                | "mi" | "tu" | "su" | "nuestro" | "nuestra" | "vuestro" | "vuestra"
                | "mijn" | "jouw" | "je" | "zijn" | "haar" | "ons" | "onze" | "jullie" | "hun"
        )
}

/// Whether `words`, after a word that opens a time, start with one.
#[rustfmt::skip]
fn time_of_day(words: &[&str]) -> bool {
    match words {
        // `at closing time`, `at lunch time`. A pointed one (`at this time
        // of year`) is not read here.
        [kind, "time", ..] => !points(kind),
        ["first" | "last", "light", ..] | ["close", "of", "business" | "play" | "day", ..] => true,
        ["peak" | "office" | "business" | "working" | "opening" | "closing" | "visiting" | "school", "hour" | "hours", ..] => true,
        ["puesta" | "salida", "de" | "del", "sol", ..] => true,
        // `a la hora de comer`, `a la hora del té`.
        ["hora", "de" | "del", _, ..] => true,
        ["salida" | "entrada", "de" | "del", "trabajo" | "colegio" | "cole" | "escuela" | "clase" | "oficina", ..] => true,
        ["empezar" | "comenzar" | "acabar" | "terminar", "el", "día", ..] => true,
        ["principio" | "comienzo" | "inicio" | "final" | "fin", "del", "día", ..] => true,
        [word, ..] => {
            matches!(
                *word,
                "sunset" | "sunrise" | "sundown" | "sunup" | "dawn" | "dusk" | "daybreak" | "nightfall" | "twilight"
                    | "daylight" | "midday" | "noontime" | "breakfast" | "brunch" | "supper" | "curfew"
                    | "amanecer" | "atardecer" | "anochecer" | "alba" | "ocaso" | "crepúsculo" | "mediodía"
                    | "noche" | "madrugada" | "desayuno" | "almuerzo" | "merienda" | "siesta"
                    | "zonsondergang" | "zonsopgang" | "zonsopkomst" | "dageraad" | "ochtendgloren" | "schemering"
                    | "schemer" | "avondschemering" | "ochtendschemering" | "spits" | "ochtendspits" | "avondspits"
                    | "spitsuur" | "borreluur" | "sluitingsuur" | "openingsuur" | "daglicht" | "ontbijt" | "avondeten"
                    | "slapengaan"
            )
            // `at bedtime`, `rond etenstijd`.
            || word.strip_suffix("time").is_some_and(|kind| kind.len() > 2)
            || word.strip_suffix("tijd").is_some_and(|kind| kind.len() > 2 && !matches!(kind, "zomer" | "winter"))
        }
        [] => false,
    }
}

/// Whether `words`, after `before` or `after`, start with what a day is
/// spent on (`after work`, `después del trabajo`, `na het werk`).
#[rustfmt::skip]
fn spends_the_day(words: &[&str]) -> bool {
    words.first().is_some_and(|w| {
        matches!(
            *w,
            "dark" | "work" | "school" | "class" | "church" | "bed" | "breakfast" | "lunch" | "dinner" | "tea"
                | "trabajo" | "trabajar" | "colegio" | "cole" | "escuela" | "clase" | "comer" | "comida" | "cenar"
                | "cena" | "desayunar" | "almorzar" | "dormir" | "acostarse"
                | "werk" | "les" | "eten" | "diner"
        )
    })
}

/// Whether `words`, after a word that owns a day, start with one that
/// comes once a year or once.
#[rustfmt::skip]
fn own_day(words: &[&str]) -> bool {
    match words {
        ["wedding" | "graduation" | "opening" | "launch" | "election" | "game" | "match" | "race", "day", ..] => true,
        [word, ..] => matches!(
            *word,
            "birthday" | "anniversary" | "wedding" | "graduation"
                | "cumpleaños" | "aniversario" | "boda" | "graduación"
                | "verjaardag" | "trouwdag" | "bruiloft" | "jubileum"
        ),
        [] => false,
    }
}

/// Whether `text` names a time inside one day.
pub(super) fn names_a_time_of_day(text: &str) -> bool {
    let words = plain(text);
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    let spaced = format!(" {} ", words.join(" "));
    if PHRASES.iter().any(|p| {
        spaced.match_indices(p).any(|(at, _)| spaced[..at].ends_with(' ') && spaced[at + p.len()..].starts_with(' '))
    }) {
        return true;
    }
    (0..words.len()).any(|i| {
        if owns(words[i]) && own_day(&words[i + 1..]) {
            return true;
        }
        if !opens(words[i]) {
            return false;
        }
        let rest = &words[i + 1..];
        let filled = rest.iter().take_while(|w| fills(w)).count();
        // `a la hora de comer` opens at `hora`, not at a word it fills.
        let rest = &rest[filled..];
        time_of_day(rest)
            || matches!(
                words[i],
                "before" | "after" | "antes" | "después" | "despues" | "tras" | "na" | "voor" | "vóór"
            ) && spends_the_day(rest)
    })
}

#[cfg(test)]
mod tests {
    use super::names_a_time_of_day;

    #[test]
    fn a_time_of_day_is_named_with_the_word_that_opens_it() {
        for text in [
            "photos at sunset ",
            "just before dawn",
            "at first light",
            "during rush hour",
            "at closing time",
            "at bedtime",
            "at close of business",
            "after work",
            "All Day",
            "on my birthday",
            "at John's wedding",
            "on her wedding day",
            "al amanecer",
            "antes del amanecer",
            "a la puesta del sol",
            "a la hora del té",
            "a primera hora",
            "a la salida del trabajo",
            "después del trabajo",
            "al empezar el día",
            "en mi cumpleaños",
            "bij zonsondergang",
            "rond etenstijd",
            "in de spits",
            "na het werk",
            "op onze trouwdag",
        ] {
            assert!(names_a_time_of_day(text), "{text}");
        }
        for text in [
            "",
            "sunset photos",
            "at the time",
            "at this time of year",
            "at work",
            "at this conference",
            "response time",
            "work laptop",
            "birthday cards",
            "fotos de la puesta de sol",
            "zonsondergang foto's",
            "op het werk",
            "altijd",
        ] {
            assert!(!names_a_time_of_day(text), "{text}");
        }
    }
}
