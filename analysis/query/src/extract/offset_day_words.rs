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
    "this eve", "this midday", "the following day", "the previous day", "today's date", "today’s date", "yesterday's", "yesterday’s",
    // Spanish
    "todo el día", "toda la noche", "toda la mañana", "toda la tarde", "toda la madrugada", "durante el día",
    "de noche", "de día", "de madrugada", "hora punta", "horas punta", "hora pico", "horas pico", "altas horas",
    "a primera hora", "a primeras horas", "a última hora", "a últimas horas", "en plena noche", "tomando café",
    "entrada la noche", "entrada la tarde", "entrada la madrugada", "con las primeras luces", "a plena luz del día",
    "al día siguiente", "anteanoche", "antenoche",
    // Dutch
    "hele dag", "hele nacht", "hele ochtend", "hele middag", "hele avond", "gehele dag", "gehele nacht",
    "overdag", "begin van de dag", "einde van de dag", "eind van de dag", "nachts", "ochtends", "morgens", "middags", "avonds", "in het donker", "in de kleine uurtjes",
    "begin van mijn dienst", "eind van mijn dienst", "einde van mijn dienst",
    "eergisteravond", "eergisternacht", "morgenvroeg",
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
        ["krieken", "van", "de" | "het", "dag" | "dageraad" | "ochtend" | "morgen", ..] => true,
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
                    | "siësta" | "nachtdienst" | "dagdienst" | "avonddienst"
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

/// Whether `words`, after `on` or `op`, start with a weekday or a date
/// (`on monday`, `on the 5th`).
#[rustfmt::skip]
fn dated(words: &[&str]) -> bool {
    let words = if let ["the" | "de", rest @ ..] = words { rest } else { words };
    words.first().is_some_and(|w| {
        w.starts_with(|c: char| c.is_ascii_digit())
            || matches!(
                *w,
                "monday" | "tuesday" | "wednesday" | "thursday" | "friday" | "saturday" | "sunday"
                    | "maandag" | "dinsdag" | "woensdag" | "donderdag" | "vrijdag" | "zaterdag" | "zondag"
            )
    })
}

/// Whether nothing follows a time in its text, or only words that tell
/// when it was (`tijdens de rust om 9 uur`, `after my shift on monday`).
#[rustfmt::skip]
fn stands_beside_a_time(next: &[&str]) -> bool {
    match next {
        ["on" | "op", rest @ ..] => dated(rest),
        [word, ..] => matches!(*word, "today" | "yesterday" | "om" | "toen" | "vandaag" | "gisteren"),
        [] => true,
    }
}

/// Whether a time stands alone or before a word that opens a phrase of
/// its own (`during my shift at the plant`). Any other word goes on with
/// the noun: `the shift key`, `the break of the season`, `the shift that
/// changed everything`, `the shift on immigration`.
#[rustfmt::skip]
fn stands_alone(next: &[&str]) -> bool {
    stands_beside_a_time(next)
        || matches!(
            next,
            ["at" | "for" | "before" | "after" | "until" | "till" | "around" | "during" | "when" | "while" | "and" | "this"
                | "last" | "bij" | "voor" | "na" | "tijdens", ..]
        )
}

/// Whether `words`, after `opener` and `filled` words, start with a part
/// of a working or a school day (`during my shift`, `on the school run`,
/// `at the end of the workday`, `en el medio tiempo`, `in de rust`). Most
/// of these words name other things too (`the shift to remote work`,
/// `a medio tiempo`, `in dienst`), so each takes only the words before
/// and after it that make it a time.
#[rustfmt::skip]
fn part_of_a_working_day(opener: &str, filled: usize, words: &[&str]) -> bool {
    // `sales by shift` and `over the break` name no time of day.
    let within = matches!(opener, "at" | "on" | "during" | "before" | "after" | "until" | "till" | "around");
    // `a su turno`, `por turno` and `sobre el turno` are no time.
    let en_turno = matches!(opener, "en" | "durante" | "antes" | "después" | "despues" | "tras" | "hasta" | "desde");
    match words {
        ["start" | "beginning" | "middle" | "end", "of", part @ ..] => {
            let part = &part[part.iter().take_while(|w| fills(w)).count()..];
            matches!(part, ["workday" | "night" | "evening" | "morning" | "afternoon", ..])
                || matches!(part, ["work" | "working" | "school", "day", ..])
                || part_of_a_working_day("during", filled, part)
        }
        ["principio" | "comienzo" | "inicio" | "mitad" | "final" | "fin", "de" | "del", part @ ..] => {
            let part = &part[part.iter().take_while(|w| fills(w)).count()..];
            matches!(part, ["jornada", ..]) || part_of_a_working_day("durante", filled, part)
        }
        ["night" | "day" | "morning" | "evening" | "late" | "early" | "graveyard", "shift", next @ ..]
        | ["shift" | "break" | "recess", next @ ..] => within && stands_alone(next),
        // `on a workday` is a kind of day, as `on a tuesday` is.
        ["workday", ..] => matches!(opener, "during" | "before" | "after"),
        ["school", "run" | "pickup" | "pick-up" | "dropoff" | "drop-off", ..]
        | ["school", "pick", "up", ..]
        | ["school", "drop", "off", ..] => true,
        // `at tea`; `deals at tea shops` is a search for shops.
        ["tea"] | ["tea", "with" | "and" | "at" | "on" | "in", ..] => matches!(opener, "at" | "over" | "during"),
        ["turno", "de", part @ ..] => {
            let part = if let ["la" | "el", rest @ ..] = part { rest } else { part };
            matches!(part, ["noche" | "día" | "tarde" | "mañana" | "madrugada", ..])
                || en_turno && matches!(part, ["trabajo", ..])
        }
        ["turno"] => en_turno,
        ["turno", ..] => opener == "durante",
        ["medio", "tiempo", ..] | ["entretiempo" | "aperitivo", ..] => !matches!(opener, "a" | "por" | "sobre"),
        ["vroege" | "late", "dienst", ..] => true,
        ["dienst", next @ ..] => matches!(opener, "tijdens" | "na") && stands_alone(next),
        ["rust", next @ ..] => {
            (opener == "tijdens" || filled > 0 && matches!(opener, "in" | "na" | "voor" | "vóór"))
                && stands_beside_a_time(next)
        },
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
            (Language::English, "after my shift on monday"),
            (Language::English, "on my break on the 5th"),
            (Language::English, "during my shift at the plant"),
            (Language::Dutch, "tijdens mijn dienst op vrijdag"),
            (Language::Dutch, "in de rust om 9 uur"),
            (Language::Spanish, "durante mi turno de trabajo"),
        ] {
            assert!(names_a_time_of_day(text, language), "{text}");
        }
        for (language, text) in [
            (Language::English, ""),
            (Language::English, "sunset photos"),
            (Language::English, "during the shift to remote work"),
            (Language::English, "a book on tea"),
            (Language::English, "on a workday"),
            (Language::English, "notes on the shift supervisor"),
            (Language::English, "sales by shift"),
            (Language::English, "layoffs at Workday"),
            (Language::English, "over the break"),
            (Language::English, "deals at tea shops"),
            (Language::Spanish, "empleo a medio tiempo"),
            (Language::Spanish, "en el turno de preguntas"),
            (Language::Spanish, "a la vuelta de la esquina"),
            (Language::Dutch, "in dienst"),
            (Language::Dutch, "in alle rust"),
            (Language::Dutch, "voor de dienst burgerzaken"),
            (Language::Dutch, "bij krieken"),
            (Language::Dutch, "in krieken van de markt"),
            (Language::Spanish, "a su turno"),
            (Language::Spanish, "libro sobre el aperitivo"),
            (Language::Dutch, "op de rust"),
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
