//! A time inside one day that no grammar reads (`at sunset`, `a la hora
//! de comer`, `in de spits`, `all day`) keeps a
//! written count on the day it lands on, on either side of it and in
//! every query language. Read on Tuesday 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, StructuredFilterPayload, TimeGrain};

/// The first day and the grain of the filter with this surface.
fn offset(language: &str, query: &str, surface: &str) -> (Option<i64>, TimeGrain) {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language(language)
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .find_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) if f.surface == surface => Some((t.start_epoch_seconds, t.grain)),
            _ => None,
        })
        .unwrap_or_else(|| panic!("{language} {query}: no {surface}"))
}

fn day(text: &str) -> Option<i64> {
    Some(DateTime::parse(&format!("{text}T00:00")).unwrap().local_seconds())
}

#[rustfmt::skip]
const ENGLISH: &[&str] = &[
    "at sunset", "at sunrise", "at dawn", "at dusk", "at daybreak", "at nightfall", "at first light", "at midday",
    "at bedtime", "at teatime", "at lunch time", "at rush hour", "during rush hour", "at happy hour",
    "at closing time", "at opening time", "at close of business", "in the small hours", "after dark", "after work",
    "after school", "before work", "overnight", "all day", "the whole day", "that whole day", "the entire day",
    "during the day", "at the start of the day", "at this instant", "at the same instant", "at this very second", "at this minute",
    "at that very minute", "at this stage", "at this juncture", "on that occasion", "during lunch break", "during my lunch break", "after waking up", "over lunch", "over dinner",
    "during dinner", "over breakfast", "over brunch", "over coffee", "over drinks",
    "at the crack of dawn", "by the crack of dawn", "at the break of day", "at golden hour", "during the golden hour",
    "at tea", "over tea", "at the end of the workday", "at the end of my shift", "at the start of the night shift",
    "during the workday", "during my shift", "on the night shift", "on the late shift", "on my break",
    "during the break", "during recess", "on the school run", "at school pickup", "at school drop-off",
    "during my shift at the plant", "on my break for lunch", "after the break", "after my shift yesterday", "towards the end of my shift",
    "this eve", "this midday", "the following day", "the previous day", "yesterday's",
];

#[rustfmt::skip]
const SPANISH: &[&str] = &[
    "al amanecer", "al atardecer", "al anochecer", "antes del amanecer", "a la puesta del sol", "a la salida del sol",
    "a la hora de desayunar", "a la hora de comer", "a la hora de cenar", "a la hora de la comida",
    "a la hora de la cena", "a la hora de la siesta", "a la hora del almuerzo", "a la hora del té",
    "a la hora de cierre", "en hora punta", "hora punta", "de noche", "durante la noche", "a primera hora",
    "a primera hora de la mañana", "a altas horas de la noche", "a la salida del trabajo", "después del trabajo",
    "esa noche", "aquella noche", "esa misma noche", "esa mañana", "aquella tarde", "en ese segundo",
    "en este minuto", "en este punto", "en esta etapa", "a esta altura", "a esa altura", "todo el día",
    "durante todo el día", "durante el día", "al empezar el día", "en esa ocasión", "al salir del trabajo", "al llegar a casa", "al despertar",
    "al despertarme", "antes de acostarme", "en la pausa del almuerzo", "durante la cena", "en la cena", "en la comida",
    "durante la comida", "en la sobremesa", "tomando café",
    "al caer la noche", "al caer la tarde", "al caer el sol", "entrada la noche", "bien entrada la noche",
    "entrada la tarde", "con las primeras luces", "a las primeras luces", "a la luz del día", "a plena luz del día",
    "a la vuelta del trabajo", "a la vuelta de la oficina", "durante mi turno", "en el turno de noche",
    "en el aperitivo", "en el entretiempo", "en el medio tiempo",
    "en el turno de la noche", "en el turno de la mañana", "durante el turno de trabajo", "al final del turno", "al final de mi turno",
    "al principio de la jornada", "al día siguiente", "anteanoche", "antenoche",
];

#[rustfmt::skip]
const DUTCH: &[&str] = &[
    "bij zonsondergang", "bij zonsopgang", "bij dageraad", "bij het ochtendgloren", "in de schemering",
    "rond etenstijd", "rond bedtijd", "in de spits", "tijdens het spitsuur", "na het werk", "na sluitingstijd",
    "aan het begin van de dag", "op die seconde", "op deze minuut", "op dit punt", "de hele dag", "die hele dag", "bij die gelegenheid", "tijdens de lunchpauze", "bij thuiskomst", "na het opstaan",
    "tijdens het eten", "onder het eten", "bij de koffie",
    "bij het krieken van de dag", "tijdens de siësta", "tijdens mijn dienst", "na mijn dienst", "in de nachtdienst",
    "tijdens de late dienst", "tijdens de rust", "in de rust",
    "aan het einde van mijn dienst", "eergisteravond", "eergisternacht", "morgenvroeg",
];

#[test]
fn a_time_inside_a_day_keeps_the_day_on_either_side() {
    for (language, times, offsets) in [
        ("en", ENGLISH, [("a year ago", "2025-07-14"), ("three weeks ago", "2026-06-23")]),
        ("es", SPANISH, [("hace un año", "2025-07-14"), ("hace 3 semanas", "2026-06-23")]),
        ("nl", DUTCH, [("een jaar geleden", "2025-07-14"), ("3 weken geleden", "2026-06-23")]),
    ] {
        for time in times {
            for (surface, lands) in offsets {
                for query in
                    [format!("{time} {surface}"), format!("{surface} {time}"), format!("foto {time} {surface}")]
                {
                    // `hace un año después` is a bound of its own.
                    if query.contains("año después") || query.contains("semanas después") {
                        continue;
                    }
                    assert_eq!(offset(language, &query, surface), (day(lands), TimeGrain::Day), "{language} {query}");
                }
            }
        }
    }
}

/// A noun of the search is no time, and a list keeps the two apart.
#[test]
fn a_noun_of_the_search_leaves_the_period() {
    use TimeGrain::Year;
    for (language, query, surface, start, grain) in [
        ("en", "sunset photos a year ago", "a year ago", "2025-01-01", Year),
        ("en", "a sunset a year ago", "a year ago", "2025-01-01", Year),
        ("en", "a full time job a year ago", "a year ago", "2025-01-01", Year),
        ("en", "birthday cards a year ago", "a year ago", "2025-01-01", Year),
        ("en", "photos on my birthday a year ago", "a year ago", "2025-01-01", Year),
        ("en", "a year ago at John's wedding", "a year ago", "2025-01-01", Year),
        ("en", "on her wedding day a year ago", "a year ago", "2025-01-01", Year),
        ("en", "on election day two years ago", "two years ago", "2024-01-01", Year),
        ("es", "fotos en mi cumpleaños hace un año", "hace un año", "2025-01-01", Year),
        ("es", "hace un año en nuestro aniversario", "hace un año", "2025-01-01", Year),
        ("es", "hace un año el día de mi cumpleaños", "hace un año", "2025-01-01", Year),
        ("nl", "foto's op onze trouwdag een jaar geleden", "een jaar geleden", "2025-01-01", Year),
        ("nl", "een jaar geleden op mijn verjaardag", "een jaar geleden", "2025-01-01", Year),
        ("en", "problems at work a year ago", "a year ago", "2025-01-01", Year),
        ("en", "response time a year ago", "a year ago", "2025-01-01", Year),
        ("en", "a year ago at this time of year", "a year ago", "2025-01-01", Year),
        ("en", "at sunset 2 years ago", "2 years ago", "2024-01-01", Year),
        ("en", "this day & 2 years ago", "2 years ago", "2024-01-01", Year),
        ("en", "at this time + 2 years ago", "2 years ago", "2024-01-01", Year),
        ("en", "this day / 2 years ago", "2 years ago", "2024-01-01", Year),
        ("en", "2 years ago & at this time", "2 years ago", "2024-01-01", Year),
        ("es", "fotos de la puesta de sol hace un año", "hace un año", "2025-01-01", Year),
        ("es", "a esta altura del año hace un año", "hace un año", "2025-01-01", Year),
        ("en", "crack repair a year ago", "a year ago", "2025-01-01", Year),
        ("en", "golden hour photos a year ago", "a year ago", "2025-01-01", Year),
        ("en", "tea a year ago", "a year ago", "2025-01-01", Year),
        ("en", "a book on tea a year ago", "a year ago", "2025-01-01", Year),
        ("en", "deals at tea shops a year ago", "a year ago", "2025-01-01", Year),
        ("en", "shift work a year ago", "a year ago", "2025-01-01", Year),
        ("en", "during the shift to remote work a year ago", "a year ago", "2025-01-01", Year),
        ("en", "a year ago during the break with tradition", "a year ago", "2025-01-01", Year),
        ("en", "at the crack of dawn 2 years ago", "2 years ago", "2024-01-01", Year),
        ("en", "a year ago after the shift of power", "a year ago", "2025-01-01", Year),
        ("en", "during the recess of parliament a year ago", "a year ago", "2025-01-01", Year),
        ("en", "since the break of the dam a year ago", "a year ago", "2025-01-01", Year),
        ("en", "at the break of the season a year ago", "a year ago", "2025-01-01", Year),
        ("en", "news on the shift workers strike a year ago", "a year ago", "2025-01-01", Year),
        ("en", "a year ago on the shift key", "a year ago", "2025-01-01", Year),
        ("en", "tips on break dancing a year ago", "a year ago", "2025-01-01", Year),
        ("en", "photos after the break up a year ago", "a year ago", "2025-01-01", Year),
        ("en", "on recess appointments a year ago", "a year ago", "2025-01-01", Year),
        ("en", "during the shift that changed everything a year ago", "a year ago", "2025-01-01", Year),
        ("en", "a year ago after the break that ended it", "a year ago", "2025-01-01", Year),
        ("en", "after the shift on immigration a year ago", "a year ago", "2025-01-01", Year),
        ("en", "before the shift on tariffs a year ago", "a year ago", "2025-01-01", Year),
        ("nl", "in de rust op de veluwe een jaar geleden", "een jaar geleden", "2025-01-01", Year),
        ("nl", "in de rust bij de zee een jaar geleden", "een jaar geleden", "2025-01-01", Year),
        ("nl", "in de rust op het platteland een jaar geleden", "een jaar geleden", "2025-01-01", Year),
        ("es", "12 horas por turno de trabajo hace un año", "hace un año", "2025-01-01", Year),
        ("es", "sobre el turno de trabajo hace un año", "hace un año", "2025-01-01", Year),
        ("es", "a su turno de trabajo hace un año", "hace un año", "2025-01-01", Year),
        ("en", "sales by shift a year ago", "a year ago", "2025-01-01", Year),
        ("nl", "vakantie in de rust van de natuur een jaar geleden", "een jaar geleden", "2025-01-01", Year),
        ("nl", "een jaar geleden in de rust van het bos", "een jaar geleden", "2025-01-01", Year),
        ("es", "empleo a medio tiempo hace un año", "hace un año", "2025-01-01", Year),
        ("es", "en el turno de preguntas hace un año", "hace un año", "2025-01-01", Year),
        ("es", "entrada al museo hace un año", "hace un año", "2025-01-01", Year),
        ("es", "a la vuelta de la esquina hace un año", "hace un año", "2025-01-01", Year),
        ("nl", "in dienst een jaar geleden", "een jaar geleden", "2025-01-01", Year),
        ("nl", "bij de dienst een jaar geleden", "een jaar geleden", "2025-01-01", Year),
        ("nl", "in alle rust een jaar geleden", "een jaar geleden", "2025-01-01", Year),
        ("nl", "bier met krieken een jaar geleden", "een jaar geleden", "2025-01-01", Year),
        ("nl", "problemen op het werk een jaar geleden", "een jaar geleden", "2025-01-01", Year),
    ] {
        assert_eq!(offset(language, query, surface), (day(start), grain), "{language} {query}");
    }
}
