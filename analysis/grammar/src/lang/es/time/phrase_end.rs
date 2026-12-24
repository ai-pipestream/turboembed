//! Figures that are times only where the words around them say so: a
//! dotted hour after a cue (`desde 3.30`), an hour with glued minutes
//! (`15h30`) and a bare day of the month after a move (`9 días después
//! de 15`). Each is as often an amount, a length or a count (`desde 3.30
//! euros`, `película de 1h45`, `3 días después de 15 personas`).

use super::*;
use crate::time::comparison::horizontal_space;

/// What follows lexeme `end - 1`, past the spaces on its line.
fn tail<'a>(c: &Ctx<'a>, end: usize) -> &'a str {
    c.text[c.lexeme(end - 1).end as usize..].trim_start_matches(horizontal_space)
}

/// Whether a phrase ends after lexeme `end - 1`: at the end of the text,
/// at a line break, before clause punctuation or before a bracket (`del
/// 15 (festivo)`). A stop, a comma or a colon before a digit is part of
/// a number or a clock, and a sign of an amount (`%`, `€`, `º`) ends
/// nothing.
pub(super) fn ends_phrase(c: &Ctx<'_>, end: usize) -> bool {
    let mut chars = tail(c, end).chars();
    match chars.next() {
        None | Some(';' | '!' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\u{bb}' | '\u{201d}' | '\u{2026}') => {
            true
        }
        Some('.' | ',' | ':') => !chars.next().is_some_and(|d| d.is_ascii_digit()),
        Some(other) => turbo_unicode::whitespace::is_line_break(other as u32),
    }
}

/// Whether a reading of one of `dims` starts at lexeme `at`.
fn reads_at(c: &Ctx<'_>, at: usize, dims: &[Dim]) -> bool {
    at < c.lexed.len() && dims.iter().any(|&dim| c.nodes_at(at, dim).next().is_some())
}

/// Whether the second bound of a range starts at lexeme `at`: a date or
/// a clock of more than one lexeme (`las 5`, `el viernes`, `16h45`). A
/// lone number after `a` or `hasta` is as often the end of an amount
/// (`dos semanas antes de 2 a 4 partidos`, `3 días después de 15 a 20
/// personas`).
fn second_bound_at(c: &Ctx<'_>, at: usize) -> bool {
    [DPOINT, TPOINT, ADPOINT, ATPOINT].iter().any(|&dim| c.nodes_at(at, dim).any(|n| n.end - n.start > 1))
}

/// A part of the day or a date.
const CALENDAR: [Dim; 10] = [PARTD, OF_PART, AMPM, DATE, MONTHD, HOL, PERIOD, DT, DTP, WD];

/// A part of the day or a day. A month or a year after a figure dates an
/// amount as often as a clock (`precio desde 3.30 este mes`).
const DAYS: [Dim; 8] = [PARTD, OF_PART, AMPM, DATE, HOL, DT, DTP, WD];

/// Whether a dotted figure after a cue is a clock (`desde 3.30`, `hasta
/// 3.30.`): only where it ends its phrase, joins a second bound (`a
/// 16h45`, `a las 5`) or stands before a part of the day or a date (`del
/// lunes`, `hoy`). A unit, a currency or any other word after it on the
/// same line makes it an amount or a version (`desde 3.30 euros`,
/// `después de 3.30 metros`, `desde 3.30 personas`, `desde 3.30 y 5.30
/// euros`).
pub(super) fn dotted_point_stands(c: &Ctx<'_>) -> bool {
    if ends_phrase(c, c.end) {
        return true;
    }
    let Some(next) = c.after() else { return false };
    if matches!(c.word(next), "a" | "hasta") {
        return second_bound_at(c, next + 1);
    }
    // `en punto` and `en adelante` say a clock in so many words.
    if c.word(next) == "en" && next + 1 < c.lexed.len() && matches!(c.word(next + 1), "punto" | "adelante") {
        return true;
    }
    calendar_at(c, next, &CALENDAR)
}

/// Whether a reading of one of `dims` starts at lexeme `next`, with or
/// without its particle and its article (`hoy`, `del lunes`, `el viernes`,
/// `de la tarde`).
fn calendar_at(c: &Ctx<'_>, next: usize, dims: &[Dim]) -> bool {
    let word = |i: usize| if i < c.lexed.len() { c.word(i) } else { "" };
    let at = next + usize::from(matches!(word(next), "de" | "del"));
    reads_at(c, next, dims)
        || reads_at(c, at, dims)
        || matches!(word(at), "el" | "la" | "los" | "las") && reads_at(c, at + 1, dims)
}

/// Whether the word at `i` says the minutes of a spoken clock after `y`
/// or `menos`: `cuarto`, `media`, or a number (`tres menos diez`).
fn spoken_minutes(c: &Ctx<'_>, i: usize) -> bool {
    matches!(c.word(i), "cuarto" | "media" | "medio")
        || c.lexeme(i).kind == Kind::Numeral
        || SPANISH_TIMES.lexicon().lookup(c.word(i)).iter().any(|e| e.dim.0 < NUMBER_DIMS)
}

/// Whether `tail` opens with a meridiem in any spelling: `pm`, `p.m.`,
/// `p. m.`, `a m`.
fn meridiem(tail: &str) -> bool {
    let mut chars = tail.chars().map(|c| c.to_ascii_lowercase());
    if !matches!(chars.next(), Some('a' | 'p')) {
        return false;
    }
    let mut rest = chars.skip_while(|&c| c == '.' || horizontal_space(c));
    rest.next() == Some('m') && !rest.next().is_some_and(char::is_alphanumeric)
}

/// Whether the word or sign after a day with its article (`del 15`, `al
/// 15`) makes the number something else: an amount (`del 15 %`, `del 15
/// por ciento`, `del 15,5`, `del 15 millones`, a currency or a unit), a
/// clock (`15:30`, `3 pm`, `3 p. m.`, `3 y cuarto`, `tres menos diez`, `3
/// en punto`, `3 de la tarde`), a counted length (`3 días`, `15 h`), or
/// the day of a month, which reads whole or not at all (`15 de agosto`,
/// `31 noviembre`).
fn article_day_yields(c: &Ctx<'_>, next: usize) -> bool {
    let lexicon = SPANISH_TIMES.lexicon();
    let w = c.word(next);
    let then = |i: usize| (next + i < c.lexed.len()).then(|| c.word(next + i));
    let part_of_day =
        |w: Option<&str>| matches!(w, Some("manana" | "tarde" | "noche" | "madrugada" | "mediodia" | "medianoche"));
    // A stop or a comma is here before a digit only (`quince,5 %`): a
    // phrase ends at any other.
    let sign = ['%', '\u{2030}', '\u{ba}', ':', ',', '.'];
    let currency = |c| turbo_unicode::category::general_category(c) == turbo_unicode::category::GeneralCategory::Sc;
    tail(c, c.end).starts_with(sign)
        || tail(c, c.end).starts_with(currency)
        || w == "por" && matches!(then(1), Some("ciento" | "cien" | "mil"))
        || crate::lang::es::unit::amount_word_after_number(w, c.raw(next))
        || meridiem(tail(c, c.end))
        || matches!(w, "y" | "menos") && next + 1 < c.lexed.len() && spoken_minutes(c, next + 1)
        || w == "en" && then(1) == Some("punto")
        || w == "h"
        || lexicon.lookup(w).iter().any(|e| matches!(e.dim, UNIT | MONTH) || e.dim == crate::lang::es::SCALE)
        || matches!(w, "de" | "del")
            && (part_of_day(then(1))
                || matches!(then(1), Some("la" | "el")) && part_of_day(then(2))
                || then(1).is_some_and(|m| lexicon.lookup(m).iter().any(|e| e.dim == MONTH)))
}

/// Whether a bare number after a move cue is the day the move counts
/// from (`9 días después de 15`, `9 días después del 15`).
///
/// With its article (`del 15`, `al 15`) the number is the day whatever
/// word follows, since a counted noun cannot follow the singular article
/// (`9 días después del 15 en Madrid`), unless that word or sign makes it
/// an amount, a clock or a length ([`article_day_yields`]).
///
/// Without the article it is the day only where it ends its phrase,
/// where a range goes on to its second bound (`hasta el viernes`, `a las
/// 3`), or before `de` and a year or a period (`de 2020`, `de este
/// mes`), not any four figures (`de 5000`). A month after `de` is no
/// period: the date rules read `15 de mayo` whole. Any other word or
/// sign makes the number a count or an amount (`3 días después de 15
/// personas`, `dos semanas antes de 15 %`), a clock (`15:30`, `3 pm`, `3
/// y media`) or a length (`3 días`).
pub(super) fn bare_day_stands(c: &Ctx<'_>, article: bool) -> bool {
    if ends_phrase(c, c.end) {
        return true;
    }
    let Some(next) = c.after() else { return false };
    if article {
        return !article_day_yields(c, next);
    }
    let after = next + 1;
    match c.word(next) {
        "hasta" | "a" => second_bound_at(c, after),
        "de" | "del" => reads_at(c, after, &[PERIOD]),
        _ => false,
    }
}

/// Whether a node built by the rule `name` lies in the tree of `node`
/// and passes `test`.
fn in_tree(c: &Ctx<'_>, rules: &[Rule], node: &Node, name: &str, test: &dyn Fn(&Node) -> bool) -> bool {
    if rule_name(rules, node) == name && test(node) {
        return true;
    }
    let (first, last) = node.kids;
    c.chart.kids[first as usize..last as usize]
        .iter()
        .any(|&kid| in_tree(c, rules, &c.chart.nodes[kid as usize], name, test))
}

/// The words, folded, that shade the relation word or the hour after them
/// and neither measure nor negate anything: `solo desde`, `justo antes
/// de`, `muy cerca de`.
pub const CUE_ADVERBS: [&str; 15] = [
    "ya",
    "solo",
    "solamente",
    "justo",
    "poco",
    "siempre",
    "incluso",
    "tambien",
    "aun",
    "todavia",
    "casi",
    "mucho",
    "muy",
    "bastante",
    "apenas",
];

/// The last word before the cue at word `at` that is no word of
/// [`CUE_ADVERBS`] and no `no` right before the cue, which the cue takes
/// in (`no antes de`). Any other negation is such a word: `nunca antes de
/// 9.30` and `no siempre antes de 9.30` state no bound, and the cue alone
/// would state the opposite one. `is` compares word `k` with a folded word.
pub fn before_cue_adverbs(at: usize, is: impl Fn(usize, &str) -> bool) -> Option<usize> {
    (0..at).rev().find(|&k| !(k + 1 == at && is(k, "no") || CUE_ADVERBS.iter().any(|w| is(k, w))))
}

fn before_adverbs(c: &Ctx<'_>, at: usize) -> Option<usize> {
    before_cue_adverbs(at, |k, word| c.word(k) == word)
}

/// Whether the words before word `at` negate it: `no a 15h30`, `nunca
/// 15h30`, `no solo a 15h30`.
fn negated(c: &Ctx<'_>, at: usize) -> bool {
    let negation = |k: usize| matches!(c.word(k), "no" | "nunca" | "tampoco") && on_one_line(c, k, at);
    at.checked_sub(1).is_some_and(negation) || before_adverbs(c, at).is_some_and(negation)
}

/// Whether only spaces of one line stand between the lexemes `from..=to`.
fn on_one_line(c: &Ctx<'_>, from: usize, to: usize) -> bool {
    (from..to).all(|i| c.text[c.lexeme(i).end as usize..c.lexeme(i + 1).start as usize].chars().all(horizontal_space))
}

/// Whether the word before the mention is ordinary prose on the same
/// line: no number, no punctuation, no word of the lexicon and no
/// conjunction that starts a new phrase. A `no` or an adverb of the cue
/// (`solo desde 15.30`, `poco antes de 9.30`) hides no prose: the word
/// before it decides, so that the cue under a refused `no antes de` is not
/// read without its negation.
fn after_prose(c: &Ctx<'_>) -> bool {
    before_adverbs(c, c.start).is_some_and(|p| {
        (c.word(p) == "no" || !time_word(c, p))
            && !matches!(c.word(p), "y" | "e" | "o" | "u" | "ni" | "pero" | "que")
            && on_one_line(c, p, c.start)
    })
}

/// The first hour that `15h30` reads as a clock from the word before it
/// alone. Under it the figure is as often a length (`reducir la jornada a
/// 7h30`, `clase 1h30`).
const SCHEDULE_HOUR: u32 = 8;

/// Whether `word` names something that has an hour in a timetable, so
/// that an hour right after it is when it takes place (`tren 15h30`,
/// `cita 9h15`). A trip or a working day is left out, since a figure
/// after it says how long it takes (`vuelo 11h45`, `jornada 8h30`).
fn scheduled(word: &str) -> bool {
    matches!(
        word,
        "tren" | "trenes" | "bus" | "autobus" | "autocar" | "ferry" | "salida" | "salidas" | "llegada" | "llegadas"
    ) || matches!(
        word,
        "reunion" | "reuniones" | "cita" | "citas" | "clase" | "clases" | "conferencia" | "charla" | "examen"
    ) || matches!(
        word,
        "concierto" | "partido" | "funcion" | "misa" | "boda" | "evento" | "apertura" | "cierre" | "cena" | "comida"
    )
}

/// The first hour that no working day or trip lasts, so that it is a clock
/// after `a` whatever comes before (`vuelo a 15h30`).
const LONGEST_HOURS: u32 = 13;

/// Whether `word` names something that lasts, so that `a` and a figure
/// after it say how long (`reducir la jornada a 8h30`).
fn lasting(word: &str) -> bool {
    matches!(
        word,
        "jornada" | "jornadas" | "turno" | "turnos" | "duracion" | "tiempo" | "viaje" | "vuelo" | "trayecto" | "limite"
    )
}

/// Whether the hour with glued minutes at lexeme `at` is a clock from the
/// words before it on the same line: something with an hour in a timetable
/// (`tren 15h30`), or `a` after anything but a thing that lasts (`reunión
/// a 15h30`). An adverb between them changes nothing (`tren solo 15h30`).
fn hour_of_a_schedule(c: &Ctx<'_>, at: usize) -> bool {
    let Some(p) = before_adverbs(c, at).filter(|&p| on_one_line(c, p, at)) else { return false };
    let Some(hour) = crate::lang::en::time::clock::digits(c, at).and_then(|hour| hour.parse::<u32>().ok()) else {
        return false;
    };
    if negated(c, at) || c.word(p) == "a" && negated(c, p) {
        return false;
    }
    let lasts = || before_adverbs(c, p).is_some_and(|noun| lasting(c.word(noun)) && on_one_line(c, noun, p));
    hour >= SCHEDULE_HOUR && (scheduled(c.word(p)) || c.word(p) == "a" && (hour >= LONGEST_HOURS || !lasts()))
}

/// Whether lexeme `i` is a comparison sign or its last part.
fn sign(c: &Ctx<'_>, i: usize) -> bool {
    matches!(c.word(i), "<" | ">" | "=" | "\u{2264}" | "\u{2265}" | "\u{2a7d}" | "\u{2a7e}")
}

/// Whether a mention rests on a figure that is no time where it stands.
///
/// A dotted figure after a cue or a sign follows the thing it measures or
/// versions when a word of prose comes before the cue: `python desde
/// 3.10`, `kernel hasta 6.12`, `precio > 15.30`. A part of the day or a
/// day after the figure makes it a clock there too (`reunión desde 15.30
/// hoy`, `abierto hasta 15.30 el viernes`), and so does a day that opens
/// the mention (`abierto ayer desde 15.30`).
///
/// An hour with glued minutes is a clock after `la` or `las` (`a las
/// 15h30`, `sobre las 15h30`), after `a eso de`, after `a` or an event
/// ([`hour_of_a_schedule`]: `reunión a 15h30`, `tren 15h30`), and inside a longer
/// reading that a word cue, a day or a part of the day makes (`después
/// de 15h30`, `hoy 15h30`, `15h30 de la tarde`, `de 15h30 a 16h45`).
/// Alone or after a sign it is a length: `película de 1h45`, `durante
/// 2h30`, `maratón en 2h30`, `> 2h30`.
pub(super) fn refuses(rules: &[Rule], node: &Node, c: &Ctx<'_>) -> bool {
    // A sign takes no `no` in, and alone it states the opposite bound.
    let unread_no = sign(c, c.start) && c.before().is_some_and(|p| c.word(p) == "no" && on_one_line(c, p, c.start));
    if unread_no && in_tree(c, rules, node, "dpoint_dot", &|_| true) {
        return true;
    }
    if after_prose(c)
        && in_tree(c, rules, node, "dpoint_dot", &|dot| {
            !calendar_at(c, dot.end as usize, &DAYS) && !reads_at(c, c.start, &DAYS)
        })
    {
        return true;
    }
    in_tree(c, rules, node, "clock_glued_hm", &|glued| {
        let at = glued.start as usize;
        let before = |back: usize| at.checked_sub(back).map(|i| c.word(i));
        if matches!(before(1), Some("la" | "las")) {
            return false;
        }
        let alone = glued.start == node.start && glued.end == node.end;
        // A day or a part of the day after it makes a clock under a sign
        // too (`> 15h30 hoy`), as it does under a word cue.
        at > 0 && sign(c, at - 1) && glued.end == node.end
            || alone
                && !(before(1) == Some("de") && before(2) == Some("eso") && before(3) == Some("a"))
                && !hour_of_a_schedule(c, at)
    })
}
