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
/// hour after the word that opens one (`at 5`, `a las 17.00`, `el tren de
/// las 5`, `om vijf uur`, `de trein van 5 uur`), an hour before
/// `o'clock`, or a span of hours (`de 9 a 17`). A length in `horas` is none
/// (`a las 5 horas de vuelo`), and nor is a count (`at 5 stores`).
pub(super) fn names_clock(text: &str) -> bool {
    let raw: Vec<&str> =
        text.split_whitespace().map(|w| w.trim_matches(|c| matches!(c, ',' | '.' | ';' | '(' | ')'))).collect();
    let words: Vec<String> = raw.iter().map(|w| w.to_lowercase()).collect();
    let word = |i: usize| words.get(i).map_or("", String::as_str);
    // `at 5 stores` and `a las 5 empresas` count things, and `at 5
    // million` is an amount; `17:00` is neither.
    let things = |i: usize| {
        let next = raw.get(i + 1).copied().unwrap_or_default();
        let plural = next.chars().count() > 3
            && next.ends_with('s')
            && next.starts_with(char::is_lowercase)
            && !matches!(next, "hours" | "horas" | "menos" | "exactas" | "justas" | "pasadas")
            && word(i + 2) != "time";
        !word(i).contains([':', '.', ',']) && (plural || amount(word(i), word(i + 1), word(i + 2)))
    };
    // An article counts a thing and opens no hour: `at a conference`,
    // `om een reden`. `om een uur` is one o'clock.
    let article = |i: usize| matches!(word(i), "a" | "an" | "un") || word(i) == "een" && word(i + 1) != "uur";
    let hour_at = |i: usize| hour(word(i)) && !article(i) && !things(i);
    (0..words.len()).any(|i| match word(i) {
        "at" => {
            // `at a quarter past five`, and not `at a quarter of the price`.
            let from = if word(i + 1) == "a" { i + 2 } else { i + 1 };
            let next = (word(from), word(from + 1));
            hour_at(i + 1)
                || matches!(next, ("half", "past") | ("quarter", "to" | "past"))
                || matches!(next, ("quarter", "of" | "after")) && hour(word(from + 2))
        }
        "om" => hour_at(i + 1) || matches!(word(i + 1), "half" | "kwart"),
        "van" if hour_at(i + 1) => word(i + 2) == "uur" || word(i + 2) == "tot" && hour_at(i + 3),
        "la" | "las" if hour_at(i + 1) && (word(i) == "las" || one(word(i + 1))) => {
            // `las 5 y media hora`, `las 5 menos cuarto`.
            let next = if matches!(word(i + 2), "y" | "menos") { i + 4 } else { i + 2 };
            let name = raw.get(next + 2).is_some_and(|w| w.starts_with(char::is_uppercase));
            match word(next) {
                "hora" => true,
                "horas" => word(next + 1) != "de" || word(next + 2) == "la" || name,
                // `las 5 de hace un mes`.
                "de" if next + 1 == words.len() => true,
                _ => {
                    i > 0 && matches!(word(i - 1), "a" | "de" | "sobre" | "hacia" | "desde" | "hasta" | "para" | "tras")
                }
            }
        }
        "de" => hour_at(i + 1) && word(i + 2) == "a" && hour_at(i + 3),
        "from" => hour_at(i + 1) && word(i + 2) == "to" && hour_at(i + 3),
        // `the ten o'clock news`.
        "o'clock" | "o\u{2019}clock" => i > 0 && hour_at(i - 1),
        "o" => i > 0 && word(i + 1) == "clock" && hour_at(i - 1),
        // `the quarter to six bus`, `half past five train`.
        "to" | "past" => i > 0 && matches!(word(i - 1), "quarter" | "half") && hour(word(i + 1)),
        w => names_its_hour(w),
    })
}

/// Whether `word` is an hour that `la` opens, which is one alone: `la
/// una`, `la 1:30`. `la 2` and `la 3 edad` are no clocks.
fn one(word: &str) -> bool {
    word == "una" || word.split([':', '.', ',', 'h']).next().is_some_and(|h| h.parse() == Ok(1u8))
}

/// Whether `number`, which a grammar read as an hour, is none: it is a
/// number alone that the words around it make an amount (`at 5 million`,
/// `a las 3 mil`, `om 5 miljoen`) or that `la` numbers (`el documental de
/// la 2`). With minutes or a part of the day it is a clock.
pub(super) fn is_no_hour(before: &str, number: &str, after: &str) -> bool {
    let trimmed =
        |w: Option<&str>| w.map(|w| w.trim_matches([',', '.', ';', '(', ')']).to_lowercase()).unwrap_or_default();
    let number = number.to_lowercase();
    if number.contains(|c: char| !c.is_alphanumeric()) || !hour(&number) {
        return false;
    }
    let mut next = after.split_whitespace();
    let (first, second) = (trimmed(next.next()), trimmed(next.next()));
    // `a la 2` opens a clock as `a las 2` does.
    let mut back = before.split_whitespace().rev();
    let numbered = trimmed(back.next()) == "la" && trimmed(back.next()) != "a" && !one(&number);
    // A clock ends before a stop: `at 5, million dollar listing`.
    let parted = after.starts_with([',', '.', ';', ')']);
    numbered || !parted && amount(&number, &first, &second)
}

/// Whether the two words after `number` make it an amount: the number
/// goes on (`5 million`, `2 mil ventas`), it is a price for each (`3 per
/// unit`, `5 per 100`, `10 each`), or it counts what the words tell apart
/// (`las 3 más vendidas`). `at 9 per the schedule`, `twelve hundred
/// hours`, `las 5 más o menos` and `las 5 más unos minutos` are clocks,
/// and so is `at eighteen hundred`, which only figures make an amount
/// (`18 hundred`).
fn amount(number: &str, next: &str, after: &str) -> bool {
    match next {
        "thousand" | "million" | "billion" | "trillion" | "dozen" | "mil" | "millón" | "millon" | "millones"
        | "duizend" | "miljoen" | "miljard" | "apiece" => true,
        "hundred" | "honderd" => number.bytes().all(|b| b.is_ascii_digit()) && !matches!(after, "hours" | "uur"),
        "per" => priced(after) || after.starts_with(|c: char| c.is_ascii_digit()),
        // `at 10 each` ends the price; `at 5 each guest` may go either way.
        "each" => {
            matches!(after, "" | "a" | "an" | "in" | "at" | "for" | "and" | "or")
                || after.bytes().all(|b| b.is_ascii_digit())
                || super::written_amounts::is_number_word(after)
        }
        "más" | "mas" => after.chars().count() > 3 && after.ends_with('s') && !opens_a_phrase(after),
        _ => false,
    }
}

/// Whether `word` after `más` opens a phrase of its own, which is added
/// to a clock (`las 5 más unos minutos`, `las 5 más tres minutos`) where
/// a describing word tells apart what the number counts (`las 3 más
/// vendidas`): a number, a word for some or all, or a pronoun.
#[rustfmt::skip]
fn opens_a_phrase(word: &str) -> bool {
    crate::lang_model::is_es_number_word(word)
        || matches!(
            word,
            "unos" | "unas" | "algunos" | "algunas" | "varios" | "varias" | "muchos" | "muchas" | "pocos" | "pocas"
                | "otros" | "otras" | "todos" | "todas" | "ellos" | "ellas" | "nosotros" | "nosotras" | "ustedes"
        )
}

/// Whether `word` after `per` is what a price or a rate is for (`3 per
/// unit`, `5 per stuk`). Another word may say what a clock goes by (`at
/// 9 per schedule`, `om 9 per afspraak`).
fn priced(word: &str) -> bool {
    matches!(
        word,
        "unit"
            | "share"
            | "piece"
            | "item"
            | "person"
            | "head"
            | "capita"
            | "cápita"
            | "cent"
            | "user"
            | "seat"
            | "ticket"
            | "employee"
            | "customer"
            | "household"
            | "student"
            | "child"
            | "adult"
            | "room"
            | "store"
            | "page"
            | "copy"
            | "bottle"
            | "box"
            | "case"
            | "pack"
            | "serving"
            | "barrel"
            | "bushel"
            | "dozen"
            | "hundred"
            | "thousand"
            | "million"
            | "square"
            | "foot"
            | "meter"
            | "metre"
            | "mile"
            | "km"
            | "kilometer"
            | "kilometre"
            | "kg"
            | "kilo"
            | "kilogram"
            | "gram"
            | "pound"
            | "ounce"
            | "ton"
            | "tonne"
            | "liter"
            | "litre"
            | "gallon"
            | "second"
            | "minute"
            | "hour"
            | "day"
            | "night"
            | "week"
            | "month"
            | "quarter"
            | "year"
            | "stuk"
            | "persoon"
            | "eenheid"
            | "aandeel"
            | "hoofd"
            | "gebruiker"
            | "klant"
            | "kaartje"
            | "vat"
            | "doos"
            | "fles"
            | "pagina"
            | "vierkante"
            | "pond"
            | "ons"
            | "seconde"
            | "minuut"
            | "uur"
            | "dag"
            | "nacht"
            | "maand"
            | "kwartaal"
            | "jaar"
    )
}

/// Whether one word holds the hour with its noun: `5-o'clock`,
/// `achtuurjournaal`, `8-uurjournaal`.
fn names_its_hour(word: &str) -> bool {
    ["-o'clock", "-o\u{2019}clock", "uurjournaal", "uurnieuws"]
        .iter()
        .any(|noun| word.strip_suffix(noun).is_some_and(|h| hour(h.trim_end_matches('-'))))
}

/// Whether `gap`, the text between an offset and the filter beside it,
/// only lists the two: a conjunction alone (`5pm or a week ago`), or
/// with the word that opens the clock (`hace un mes o a las 17:00`).
pub(super) fn lists(gap: &str, dutch: bool) -> bool {
    let mut words = gap.split(|c: char| c.is_whitespace() || c == ',').filter(|w| !w.is_empty()).map(str::to_lowercase);
    words.next().is_some_and(|w| conjunction(&w, dutch))
        && words.all(|w| matches!(w.as_str(), "at" | "a" | "la" | "las" | "om"))
}

/// Whether `word` lists what stands on its two sides.
pub(super) fn conjunction(word: &str, dutch: bool) -> bool {
    match word {
        "and" | "or" | "y" | "o" | "&" | "+" | "/" => true,
        "en" | "of" => dutch,
        _ => false,
    }
}

/// Whether `text`, the words before an offset, ends in an hour and a
/// conjunction (`a las 5 o hace un mes`), which lists the two.
pub(super) fn ends_in_a_listed_hour(text: &str, dutch: bool) -> bool {
    let mut back = text.split_whitespace().rev().map(str::to_lowercase);
    back.next().is_some_and(|w| conjunction(&w, dutch)) && back.next().is_some_and(|w| hour(w.trim_matches(',')))
}

/// Whether `text`, the words before a Spanish clock or day, say that it
/// repeats: `todos los días a las 5`, `todos los lunes a las 5`, `a
/// diario a las 17:00`.
pub(super) fn repeats(text: &str) -> bool {
    let words: Vec<String> = text.split_whitespace().map(str::to_lowercase).collect();
    let every = |w: &[String]| matches!(w, [.., a, b] if matches!((a.as_str(), b.as_str()), ("todos", "los") | ("todas", "las")));
    let mut said = words.as_slice();
    if every(said) {
        return true;
    }
    while let [rest @ .., last] = said
        && matches!(last.as_str(), "a" | "la" | "las")
    {
        said = rest;
    }
    match said {
        [rest @ .., day] if matches!(day.as_str(), "días" | "dias") => every(rest),
        [.., a, daily] => a == "a" && daily == "diario",
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::{ends_in_a_listed_hour, is_no_hour, lists, names_clock, repeats};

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
            "the ten o'clock news ",
            "the 5 o\u{2019}clock train ",
            "the 5-o'clock train ",
            "the 10 o clock news ",
            "the quarter to six bus ",
            "half past five train ",
            "las 5 de ",
            "het achtuurjournaal ",
            "het 8-uurjournaal ",
            "la reunión de las 5 de ",
            "la misa de la una de ",
            "de trein van 5 uur ",
            "het journaal van acht uur ",
            "van 9 tot 17 vergadering ",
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
            "de vergadering om een uur ",
            "el tren de las 5 que sale de Madrid ",
            "la reunión de las 5 por videollamada ",
            "the table at 8 for 2 ",
            "at 5 a meeting was held ",
            "at twelve hundred hours ",
            "la reunión de las 5 más o menos ",
            "la reunión de las 5 por la tarde ",
            "de 9 a 17 ",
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
            "van 5 winkels ",
            "una de las 5 empresas ",
            "a 24-uursdienst ",
            "back to 5 ",
            "blood type o clock ",
            "om ",
            "sold at a discount ",
            "at an event ",
            "at a quarter of the price ",
            "om een reden ",
            "at 5 million ",
            "at 3 per unit ",
            "una de las 3 más vendidas ",
            "de las 2 mil ventas ",
            "para la 3 edad ",
            "el documental de la 2 ",
        ] {
            assert!(!names_clock(text), "{text}");
        }
    }

    #[test]
    fn a_conjunction_lists_and_every_day_repeats() {
        for (gap, dutch) in
            [(" or ", false), (", and ", false), (" o a las ", false), (" of om ", true), (" en ", true)]
        {
            assert!(lists(gap, dutch), "{gap}");
        }
        for (gap, dutch) in [("", false), (" of ", false), (" en ", false), (" or so ", false), (" meeting or ", false)]
        {
            assert!(!lists(gap, dutch), "{gap}");
        }
        assert!(ends_in_a_listed_hour("a las 5 o ", false));
        assert!(!ends_in_a_listed_hour("reunión o ", false));
        for text in ["todos los días a las ", "todos los ", "todas las ", "a diario a las "] {
            assert!(repeats(text), "{text}");
        }
        for text in ["", "a las ", "los días a las ", "el diario a las "] {
            assert!(!repeats(text), "{text}");
        }
    }

    #[test]
    fn a_number_that_goes_on_is_no_hour() {
        for (before, number, after) in [
            ("at ", "5", " million "),
            ("a las ", "3", " mil "),
            ("a las ", "tres", " mil "),
            ("om ", "5", " miljoen "),
            ("at ", "3", " per unit "),
            ("a las ", "3", " más vendidas "),
            ("el documental de la ", "2", " "),
            ("at ", "5", " hundred "),
            ("at ", "5", " per share "),
            ("om ", "5", " per stuk "),
            ("at ", "10", " each a "),
        ] {
            assert!(is_no_hour(before, number, after), "{before}{number}{after}");
        }
        for (before, number, after) in [
            ("at ", "5", " "),
            ("at ", "5", ", million dollar listing "),
            ("at ", "5:30", " million "),
            ("at ", "5pm", " per the notes "),
            ("at ", "twelve", " hundred hours "),
            ("at ", "eighteen", " hundred "),
            ("at ", "9", " per the schedule "),
            ("at ", "9", " per our agreement "),
            ("om ", "9", " per afspraak "),
            ("at ", "5", " each guest "),
            ("a la ", "2", " "),
            ("a la ", "1", " "),
            ("a la ", "una", " "),
            ("a la ", "2 de la tarde", " "),
            ("a las ", "5", " más o menos "),
            ("a las ", "5", " más tarde "),
            ("a las ", "2", " "),
        ] {
            assert!(!is_no_hour(before, number, after), "{before}{number}{after}");
        }
    }
}
