//! Words that name a time inside one day and that no time grammar reads:
//! `at sunset a year ago`, `a la hora de comer hace un año`, `in de spits
//! een jaar geleden`, `all day a year ago`.
//! Beside a counted offset they stand for the day it lands on, as a clock
//! does. A birthday or a wedding is a day of its own in the period, as a
//! holiday is, and leaves the offset its period.
//!
//! A noun needs the word that makes it a time (`at sunset`), so that
//! `sunset photos a year ago` is a search for that year.

use super::offset_periods::Language;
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
    "a primera hora", "a primeras horas", "a última hora", "a últimas horas", "en plena noche", "tomando café",
    "entrada la noche", "entrada la tarde", "entrada la madrugada", "con las primeras luces", "a plena luz del día",
    // Dutch
    "hele dag", "hele nacht", "hele ochtend", "hele middag", "hele avond", "gehele dag", "gehele nacht",
    "overdag", "begin van de dag", "einde van de dag", "eind van de dag", "nachts", "ochtends", "morgens", "middags", "avonds", "in het donker", "in de kleine uurtjes",
];

/// Words that open a time (`at sunset`, `antes del amanecer`), in the
/// language of the offset: `a` opens one in Spanish only.
#[rustfmt::skip]
fn opens(word: &str, language: Language) -> bool {
    match language {
        Language::English => matches!(
            word,
            "at" | "over" | "by" | "before" | "after" | "during" | "on" | "around" | "near" | "until" | "till" | "towards"
                | "toward" | "since"
        ),
        Language::Spanish => matches!(
            word,
            "a" | "al" | "antes" | "después" | "despues" | "tras" | "hasta" | "desde" | "durante" | "hacia" | "sobre"
                | "en" | "por"
        ),
        Language::Dutch => matches!(
            word,
            "bij" | "onder" | "rond" | "omstreeks" | "tijdens" | "na" | "voor" | "vóór" | "tegen" | "in" | "om" | "sinds"
                | "vanaf" | "tot" | "op"
        ),
    }
}

/// Words that may stand between the opening word and the time.
#[rustfmt::skip]
fn fills(word: &str) -> bool {
    matches!(
        word,
        "the" | "about" | "around" | "just" | "right" | "shortly"
            | "el" | "la" | "las" | "los" | "de" | "del" | "a" | "al"
            | "het" | "een" | "aan"
            | "my" | "your" | "his" | "her" | "our" | "their" | "mi" | "tu" | "su" | "nuestra" | "mijn" | "onze"
    )
}

/// Whether `word` is a Spanish infinitive for what starts or ends a part
/// of the day, with or without its pronoun (`despertar`, `acostarme`).
fn starts_or_ends_the_day(word: &str) -> bool {
    let bare = ["me", "te", "se", "nos", "os"].iter().find_map(|p| word.strip_suffix(p).filter(|v| v.ends_with('r')));
    matches!(
        bare.unwrap_or(word),
        "salir" | "llegar" | "volver" | "regresar" | "despertar" | "levantar" | "acostar" | "dormir"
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
        ["crack" | "break", "of", "dawn" | "day", ..] | ["golden" | "blue" | "magic", "hour", ..] => true,
        ["puesta" | "salida", "de" | "del", "sol", ..] => true,
        ["caer", "la", "noche" | "tarde", ..] | ["caer", "el", "sol", ..] => true,
        ["primeras", "luces", ..] | ["luz", "del", "día", ..] => true,
        // `bij het krieken van de dag`; `krieken` alone are cherries.
        ["krieken", "van", ..] => true,
        ["lunch" | "coffee" | "tea" | "dinner" | "school", "break" | "hour", ..] => true,
        ["waking" | "getting", "up", ..] | ["getting" | "coming", "home", ..] | ["going", "to", "bed" | "sleep" | "work", ..] => true,
        // `a la hora de comer`, `a la hora del té`.
        ["hora", "de" | "del", _, ..] => true,
        ["salida" | "entrada" | "vuelta", "de" | "del", place @ ..] => {
            let place = if let ["la", rest @ ..] = place { rest } else { place };
            matches!(place, ["trabajo" | "colegio" | "cole" | "escuela" | "clase" | "oficina", ..])
        }
        ["empezar" | "comenzar" | "acabar" | "terminar", "el", "día", ..] => true,
        ["principio" | "comienzo" | "inicio" | "final" | "fin", "del", "día", ..] => true,
        [word, ..] => {
            matches!(
                *word,
                "sunset" | "sunrise" | "sundown" | "sunup" | "dawn" | "dusk" | "daybreak" | "nightfall" | "twilight"
                    | "daylight" | "midday" | "noontime" | "breakfast" | "brunch" | "lunch" | "dinner" | "supper" | "coffee" | "drinks" | "curfew"
                    | "amanecer" | "atardecer" | "anochecer" | "alba" | "ocaso" | "crepúsculo" | "mediodía"
                    | "noche" | "madrugada" | "desayuno" | "almuerzo" | "comida" | "cena" | "merienda" | "sobremesa" | "siesta"
                    | "zonsondergang" | "zonsopgang" | "zonsopkomst" | "dageraad" | "ochtendgloren" | "schemering"
                    | "schemer" | "avondschemering" | "ochtendschemering" | "spits" | "ochtendspits" | "avondspits"
                    | "spitsuur" | "borreluur" | "sluitingsuur" | "openingsuur" | "daglicht" | "ontbijt" | "eten" | "avondeten" | "diner" | "koffie" | "borrel"
                    | "slapengaan" | "opstaan" | "ontwaken" | "thuiskomst" | "thuiskomen"
                    | "pausa" | "recreo" | "descanso" | "pauze"
                    | "aperitivo" | "entretiempo" | "siësta" | "nachtdienst" | "dagdienst" | "avonddienst"
                    | "ochtenddienst" | "middagdienst" | "vroegdienst"
            )
            // `al salir del trabajo`, `antes de acostarme`, `tijdens de lunchpauze`.
            || starts_or_ends_the_day(word)
            || word.ends_with("pauze")
            // `at bedtime`, `rond etenstijd`.
            || word.strip_suffix("time").is_some_and(|kind| kind.len() > 2)
            || word.strip_suffix("tijd").is_some_and(|kind| kind.len() > 2 && !matches!(kind, "zomer" | "winter"))
        }
        [] => false,
    }
}

/// Whether `words`, after `opener` and `filled` words, start with a part
/// of a working or a school day (`during my shift`, `on the school run`,
/// `at the end of the workday`, `en el medio tiempo`, `in de rust`). Most
/// of these words name other things too (`the shift to remote work`,
/// `a medio tiempo`, `in dienst`).
#[rustfmt::skip]
fn part_of_a_working_day(opener: &str, filled: usize, words: &[&str]) -> bool {
    let alone = |next: &[&str]| {
        !matches!(
            next,
            ["to" | "from" | "toward" | "towards" | "away" | "in" | "with" | "between" | "room" | "rooms" | "supervisor" | "manager" | "even" | "work", ..]
        )
    };
    match words {
        ["start" | "beginning" | "middle" | "end", "of", part @ ..] => {
            let part = &part[part.iter().take_while(|w| fills(w)).count()..];
            matches!(part, ["workday" | "night" | "evening" | "morning" | "afternoon", ..])
                || matches!(part, ["work" | "working" | "school", "day", ..])
                || part_of_a_working_day(opener, filled, part)
        }
        ["night" | "day" | "morning" | "evening" | "late" | "early" | "graveyard", "shift", next @ ..] => alone(next),
        ["shift" | "break" | "recess", next @ ..] => alone(next),
        // `on a workday` is a kind of day, as `on a tuesday` is.
        ["workday", ..] => opener != "on",
        ["school", "run" | "pickup" | "pick-up" | "dropoff" | "drop-off", ..]
        | ["school", "pick", "up", ..]
        | ["school", "drop", "off", ..] => true,
        // `at tea`; `deals at tea shops` is a search for shops.
        ["tea"] | ["tea", "with" | "and" | "at" | "on" | "in", ..] => matches!(opener, "at" | "over" | "during"),
        ["turno"] => opener != "por",
        ["turno", "de", part @ ..] => {
            matches!(part, ["noche" | "día" | "tarde" | "mañana" | "madrugada" | "trabajo", ..])
        }
        ["turno", ..] => opener == "durante",
        ["medio", "tiempo", ..] => !matches!(opener, "a" | "por"),
        ["vroege" | "late", "dienst", ..] => true,
        ["dienst", ..] => matches!(opener, "tijdens" | "na"),
        ["rust", ..] => opener == "tijdens" || filled > 0,
        _ => false,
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

/// Whether `text`, beside an offset in `language`, names a time inside
/// one day.
pub(super) fn names_a_time_of_day(text: &str, language: Language) -> bool {
    let words = plain(text);
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    let spaced = format!(" {} ", words.join(" "));
    if PHRASES.iter().any(|p| {
        spaced.match_indices(p).any(|(at, _)| spaced[..at].ends_with(' ') && spaced[at + p.len()..].starts_with(' '))
    }) {
        return true;
    }
    (0..words.len()).any(|i| {
        if !opens(words[i], language) {
            return false;
        }
        let rest = &words[i + 1..];
        let filled = rest.iter().take_while(|w| fills(w)).count();
        // `a la hora de comer` opens at `hora`, not at a word it fills.
        let rest = &rest[filled..];
        time_of_day(rest)
            || part_of_a_working_day(words[i], filled, rest)
            || matches!(
                words[i],
                "before" | "after" | "antes" | "después" | "despues" | "tras" | "na" | "voor" | "vóór"
            ) && spends_the_day(rest)
    })
}

#[cfg(test)]
mod tests {
    use super::{Language, names_a_time_of_day};

    #[test]
    fn a_time_of_day_is_named_with_the_word_that_opens_it() {
        for (language, texts) in [
            (
                Language::English,
                [
                    "photos at sunset ",
                    "just before dawn",
                    "at closing time",
                    "during my lunch break",
                    "after work",
                    "All Day",
                ],
            ),
            (
                Language::Spanish,
                [
                    "antes del amanecer",
                    "a la puesta del sol",
                    "a la hora del té",
                    "al salir del trabajo",
                    "antes de acostarme",
                    "en la pausa del almuerzo",
                ],
            ),
            (
                Language::Dutch,
                [
                    "bij zonsondergang",
                    "rond etenstijd",
                    "na het werk",
                    "tijdens de lunchpauze",
                    "bij thuiskomst",
                    "na het opstaan",
                ],
            ),
        ] {
            for text in texts {
                assert!(names_a_time_of_day(text, language), "{text}");
            }
        }
        for (language, text) in [
            (Language::English, ""),
            (Language::English, "sunset photos"),
            (Language::English, "during the shift to remote work"),
            (Language::English, "a book on tea"),
            (Language::English, "on a workday"),
            (Language::English, "notes on the shift supervisor"),
            (Language::English, "deals at tea shops"),
            (Language::Spanish, "empleo a medio tiempo"),
            (Language::Spanish, "en el turno de preguntas"),
            (Language::Spanish, "a la vuelta de la esquina"),
            (Language::Dutch, "in dienst"),
            (Language::Dutch, "in alle rust"),
            (Language::Dutch, "voor de dienst burgerzaken"),
            (Language::Dutch, "bij krieken"),
            (Language::English, "a sunset"),
            (Language::English, "a full time job"),
            (Language::English, "at the time"),
            (Language::English, "at this time of year"),
            (Language::English, "at work"),
            (Language::English, "response time"),
            (Language::English, "birthday cards"),
            (Language::English, "on my birthday"),
            (Language::English, "at John's wedding"),
            (Language::Spanish, "en mi cumpleaños"),
            (Language::Dutch, "op onze trouwdag"),
            (Language::Spanish, "fotos de la puesta de sol"),
            (Language::Spanish, "salir de fiesta"),
            (Language::Dutch, "zonsondergang foto's"),
            (Language::Dutch, "op het werk"),
            (Language::Dutch, "altijd"),
        ] {
            assert!(!names_a_time_of_day(text, language), "{text}");
        }
    }
}
