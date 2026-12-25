//! A clock written beside an offset that no filter holds. The grammars
//! read `a las 5 hora de Madrid` and `a las cinco horas` as a length of
//! time and `at 1700` as a year, and leave `at 5 o'clock EST` and the
//! `5` of `a las 5 de hace un mes` as words, so such a clock is found in
//! the text of the query.

/// Whether `word` may be the hour of a clock: `5`, `17:00`, `17.30`,
/// `1700`, `cinco`.
fn hour(word: &str) -> bool {
    let sixty = |m: &str| m.len() == 2 && m.parse::<u8>().is_ok_and(|m| m < 60);
    let day = |h: &str| h.len() <= 2 && h.parse::<u8>().is_ok_and(|h| h <= 24);
    // `17h`, `17:30hs`, `17u`.
    let figures = word.trim_end_matches(['h', 's', 'r', 'u']);
    let word = if figures.ends_with(|c: char| c.is_ascii_digit()) { figures } else { word };
    if let Some((h, m)) = word.split_once([':', '.', ',']) {
        return day(h) && sixty(m);
    }
    day(word)
        || word.len() == 4 && word.is_char_boundary(2) && day(&word[..2]) && sixty(&word[2..])
        || word == "una"
        || crate::lang_model::is_es_day_number(word)
        || super::written_amounts::is_number_word(word)
}

/// Whether `text`, the words on one side of an offset, names a clock: an
/// hour after the word that opens one (`at 5`, `a las 17.00`, `om vijf
/// uur`), or a span of hours (`de 9 a 17`). A length in `horas` is none
/// (`a las 5 horas de vuelo`), and nor is a count (`at 5 stores`).
pub(super) fn names_clock(text: &str) -> bool {
    let raw: Vec<&str> =
        text.split_whitespace().map(|w| w.trim_matches(|c| matches!(c, ',' | '.' | ';' | '(' | ')'))).collect();
    let words: Vec<String> = raw.iter().map(|w| w.to_lowercase()).collect();
    let word = |i: usize| words.get(i).map_or("", String::as_str);
    // `at 5 stores` and `a las 5 empresas` count things; `17:00` does not.
    let things = |i: usize| {
        let next = raw.get(i + 1).copied().unwrap_or_default();
        !word(i).contains([':', '.', ','])
            && next.chars().count() > 3
            && next.ends_with('s')
            && next.starts_with(char::is_lowercase)
            && !matches!(next, "hours" | "horas" | "menos" | "exactas" | "justas" | "pasadas")
            && word(i + 2) != "time"
    };
    let hour_at = |i: usize| hour(word(i)) && !things(i);
    (0..words.len()).any(|i| match word(i) {
        "at" => {
            hour_at(i + 1)
                || matches!((word(i + 1), word(i + 2)), ("half", "past") | ("quarter" | "a", "to" | "past" | "quarter"))
        }
        "om" => hour_at(i + 1) || matches!(word(i + 1), "half" | "kwart"),
        "la" | "las" if hour_at(i + 1) => {
            // `las 5 y media hora`, `las 5 menos cuarto`.
            let next = if matches!(word(i + 2), "y" | "menos") { i + 4 } else { i + 2 };
            let name = raw.get(next + 2).is_some_and(|w| w.starts_with(char::is_uppercase));
            match word(next) {
                "hora" => true,
                "horas" => word(next + 1) != "de" || word(next + 2) == "la" || name,
                _ => i > 0 && matches!(word(i - 1), "a" | "sobre" | "hacia" | "desde" | "hasta" | "para" | "tras"),
            }
        }
        "de" => hour_at(i + 1) && word(i + 2) == "a" && hour_at(i + 3),
        "from" => hour_at(i + 1) && word(i + 2) == "to" && hour_at(i + 3),
        "van" => hour_at(i + 1) && word(i + 2) == "tot" && hour_at(i + 3),
        _ => false,
    })
}

#[cfg(test)]
mod tests {
    use super::names_clock;

    #[test]
    fn an_hour_after_the_word_that_opens_it_is_a_clock() {
        for text in [
            "a las 5 hora de Madrid ",
            "a las 5 hora punta ",
            "reunión a la 1 hora local, ",
            "las 5 hora de Madrid ",
            "a las cinco horas ",
            "a las cinco horas de la tarde ",
            "a las 5 horas de Madrid ",
            "a las 5 y media hora de Madrid ",
            "a las 17.00 hora de la costa este ",
            "a las 5 de ",
            "a las 5 de Madrid ",
            "a las 17h de ",
            "sobre las 5 ",
            "de 9 a 17 peninsular ",
            "at 1700 ",
            "at 1700 hours EST ",
            "at 5 o'clock EST ",
            "at 5 or so ",
            "at 5 paris time ",
            "at 5 Paris time ",
            "at 17:00 sales ",
            "a las 5 exactas ",
            "a las 1700 más o menos ",
            "at quarter to six hours ",
            "at a quarter past five sharp ",
            "om vijf uur vergadering ",
            "om half zes stipt ",
        ] {
            assert!(names_clock(text), "{text}");
        }
        for text in [
            "",
            "5 hora de Madrid ",
            "a las 25 hora de Madrid ",
            "a las 5 horas de vuelo ",
            "las 5 empresas ",
            "at 1790 ",
            "at 5% ",
            "at $5 ",
            "at half price ",
            "at 5 stores ",
            "prices at 2019 levels ",
            "from 5 to 10 employees ",
            "a las 5 empresas ",
            "a las dos empresas ",
            "de 5 a 10 empleados ",
            "meeting at ",
            "from 5 stores ",
            "om ",
        ] {
            assert!(!names_clock(text), "{text}");
        }
    }
}
