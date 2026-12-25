//! A Spanish hour with its zone after `hora`: `a las 5 hora de Madrid`,
//! `a las 17:00 hora local`. The grammar reads `5 hora de` as a length
//! of time, so an hour like this beside an offset is found in the text
//! of the query.

use super::offset_clock_tail::after_clock;

/// The first word of a place name of two words (`nueva york`), which a
/// query often writes in lowercase.
fn opens_a_name(word: &str) -> bool {
    matches!(
        word,
        "nueva" | "nuevo" | "ciudad" | "buenos" | "san" | "santa" | "santo" | "costa" | "puerto" | "estados" | "reino"
    )
}

/// A word after `hora` that names its zone.
fn adjective(word: &str) -> bool {
    matches!(
        bare(word).to_lowercase().as_str(),
        "local"
            | "peninsular"
            | "canaria"
            | "insular"
            | "española"
            | "mexicana"
            | "argentina"
            | "chilena"
            | "colombiana"
            | "peruana"
            | "europea"
            | "central"
            | "oriental"
            | "occidental"
            | "estándar"
            | "estandar"
            | "oficial"
    )
}

/// The words of `text` with the byte each one ends at.
fn words(text: &str) -> impl Iterator<Item = (&str, usize)> {
    text.split_whitespace().map(|w| (w, w.as_ptr() as usize - text.as_ptr() as usize + w.len()))
}

/// A word without the punctuation around it.
fn bare(word: &str) -> &str {
    word.trim_matches(|c: char| !c.is_alphanumeric())
}

/// The byte length of `hora` and the words that say which hour it is, at
/// the start of `rest`: `hora local`, `hora de Nueva York`, `hora del
/// este`, `hora de la India`, `hora de cierre`. After `horas`, which is
/// also a length (`5 horas de vuelo`), only a name in capitals counts.
pub(super) fn zone_name(rest: &str) -> Option<usize> {
    let mut words = words(rest).take(12).peekable();
    let hora = words.next()?.0.to_lowercase();
    let plural = hora == "horas";
    if !plural && hora != "hora" {
        return None;
    }
    // `hora local`, `hora central europea`, `hora estándar del este`.
    let mut zone = None;
    while let Some((_, end)) = words.next_if(|(w, _)| !plural && adjective(w)) {
        zone = Some(end);
    }
    let capital = |w: &str| w.starts_with(char::is_uppercase);
    let link = |w: &str| matches!(w.to_lowercase().as_str(), "de" | "del");
    let Some((mut word, mut end)) = words.next() else { return zone };
    if link(word) {
        let Some(name) = words.next() else { return zone };
        (word, end) = name;
        if matches!(word.to_lowercase().as_str(), "la" | "el" | "las" | "los") {
            let Some(name) = words.next() else { return zone };
            (word, end) = name;
        }
    } else if zone.is_some() || plural || !capital(word) {
        return zone;
    }
    if !word.starts_with(char::is_alphabetic) || plural && !capital(word) {
        return zone;
    }
    // The rest of a name: `Nueva York`, `Ciudad de México`.
    while word.ends_with(char::is_alphanumeric) {
        let opens = opens_a_name(&word.to_lowercase());
        let linked = words.next_if(|(w, _)| link(w)).is_some();
        match words.next_if(|(w, _)| capital(w) || opens && !link(w)) {
            Some(name) => (word, end) = name,
            None => break,
        }
        if linked && !capital(word) {
            break;
        }
    }
    Some(end)
}

/// The byte length of an hour with its zone at the start of `text`,
/// which begins at the article: `las 5 hora de Madrid`.
fn hour(text: &str) -> Option<usize> {
    let mut words = words(text);
    if !matches!(words.next()?.0.to_lowercase().as_str(), "la" | "las") {
        return None;
    }
    let (count, mut end) = words.next()?;
    // `5`, `17`, `17.00`, `17:00`, `cinco`.
    let (digits, minutes) = count.split_once(['.', ':', ',']).unwrap_or((count, "00"));
    let number = match digits.parse::<u8>() {
        Ok(hour) => hour <= 24 && minutes.len() == 2 && minutes.parse::<u8>().is_ok_and(|m| m < 60),
        Err(_) => {
            let count = count.to_lowercase();
            count == "una" || crate::lang_model::is_es_day_number(&count)
        }
    };
    // `las 5 y media hora de Madrid`, `las 5 menos cuarto`.
    if words.next().is_some_and(|(w, _)| matches!(w.to_lowercase().as_str(), "y" | "menos")) {
        end = words.next()?.1;
    }
    let rest = text[end..].trim_start();
    number.then(|| zone_name(rest)).flatten().map(|len| text.len() - rest.len() + len)
}

/// Whether `text`, the words before an offset, ends in an hour with its
/// zone (`a las 5 hora de Madrid hace un mes`).
pub(super) fn ends_text(text: &str) -> bool {
    words(text).any(|(word, end)| {
        let from = &text[end - word.len()..];
        hour(from).is_some_and(|len| after_clock(&from[len..]).is_empty())
    })
}

/// Whether `text`, the words after an offset, starts with an hour with
/// its zone (`hace un mes a las 5 hora de Madrid`).
pub(super) fn starts_text(text: &str) -> bool {
    let text = text.trim_start_matches(|c: char| c.is_whitespace() || c == ',');
    words(text)
        .next()
        .is_some_and(|(word, end)| word.eq_ignore_ascii_case("a") && hour(text[end..].trim_start()).is_some())
}

#[cfg(test)]
mod tests {
    use super::{ends_text, starts_text, zone_name};

    #[test]
    fn hora_takes_the_words_that_name_it() {
        for name in [
            "hora local",
            "hora de Madrid",
            "hora de madrid",
            "hora del este",
            "hora de la India",
            "hora de Nueva York",
            "hora de nueva york",
            "hora de Ciudad de México",
            "hora de ciudad de méxico",
            "hora de cierre",
            "hora Madrid",
            "hora central europea",
            "hora estándar del este",
            "hora central de México",
            "hora de la costa este",
            "horas de Madrid",
        ] {
            assert_eq!(zone_name(name), Some(name.len()), "{name}");
            assert_eq!(zone_name(&format!("{name} reunión")), Some(name.len()), "{name}");
        }
        for other in ["hora", "hora de", "hora punta", "hora noticias", "horas de vuelo", "horas local", "horario de"] {
            assert_eq!(zone_name(other), None, "{other}");
        }
    }

    #[test]
    fn an_hour_with_its_zone_is_found_on_either_side() {
        for text in [
            "a las 5 hora de Madrid ",
            "reunión a la 1 hora local, ",
            "a las cinco hora del este (CET) ",
            "a las quince hora de Madrid ",
            "a las 17.00 hora de la costa este ",
            "a las 5 y media hora de Madrid ",
        ] {
            assert!(ends_text(text), "{text}");
        }
        for text in [
            "a las 5 hora de Madrid reunión ",
            "a las 25 hora de Madrid ",
            "a las 17.5 hora de Madrid ",
            "5 hora de Madrid ",
            "las 5 horas de vuelo ",
            "",
        ] {
            assert!(!ends_text(text), "{text}");
        }
        assert!(starts_text(" a las 5 hora de Madrid"));
        assert!(starts_text(", a las cinco hora de verano"));
        assert!(!starts_text(" a las 5 horas de vuelo"));
        assert!(!starts_text(" reunión a las 5 hora de Madrid"));
    }
}
