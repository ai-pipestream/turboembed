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
fn article_day_yields(c: &Ctx<'_>, next: usize, day: i64) -> bool {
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
        || crate::lang::es::unit::amount_word_after_day(c, next, day == 1)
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
pub(super) fn bare_day_stands(c: &Ctx<'_>, article: bool, day: i64) -> bool {
    if ends_phrase(c, c.end) {
        return true;
    }
    let Some(next) = c.after() else { return false };
    if article {
        return !article_day_yields(c, next, day);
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
pub const CUE_ADVERBS: [&str; 16] = [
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
    "siquiera",
];

/// The last word before the cue at word `at` that is no word of
/// [`CUE_ADVERBS`] and no `no` right before the cue, which the cue takes
/// in (`no antes de`). Any other negation is such a word: `nunca antes de
/// 9.30` and `no siempre antes de 9.30` state no bound, and the cue alone
/// would state the opposite one. A form of `ser` after a negation is passed
/// over too, so that the negation is found (`no es antes de 9.30`). `is`
/// compares word `k` with a folded word.
pub fn before_cue_adverbs(at: usize, is: impl Fn(usize, &str) -> bool) -> Option<usize> {
    let word = (0..at).rev().find(|&k| !(k + 1 == at && is(k, "no") || CUE_ADVERBS.iter().any(|w| is(k, w))))?;
    let ser = ["es", "son", "era", "eran", "fue", "fueron", "sera", "seran", "sea", "sean"];
    let negated = ser.iter().any(|w| is(word, w)) && negated_word(word, &is);
    Some(if negated { word - 1 } else { word })
}

/// Whether a negation stands right before word `k`: `no sale`, `nunca es`.
pub fn negated_word(k: usize, is: impl Fn(usize, &str) -> bool) -> bool {
    k > 0 && NEGATIONS.iter().any(|w| is(k - 1, w))
}

fn before_adverbs(c: &Ctx<'_>, at: usize) -> Option<usize> {
    before_cue_adverbs(at, |k, word| c.word(k) == word)
}

/// The words, folded, that negate the relation word after them.
pub const NEGATIONS: [&str; 6] = ["no", "nunca", "tampoco", "jamas", "ni", "sin"];

/// Whether the `nunca` or `jamás` at word `k` compares and negates nothing:
/// `más que nunca desde el lunes`, `más fuerte que nunca desde 2020`. `is`
/// compares word `k` with a folded word.
pub fn compares(k: usize, is: impl Fn(usize, &str) -> bool) -> bool {
    let comparative = |i: usize| ["mas", "menos", "mejor", "peor", "mayor", "menor"].iter().any(|w| is(i, w));
    (is(k, "nunca") || is(k, "jamas")) && k >= 2 && is(k - 1, "que") && (k.saturating_sub(3)..k - 1).any(comparative)
}

/// Whether the words before lexeme `at` negate what starts there: `no a
/// 15h30`, `nunca antes de 9.30`, `no solo desde 15.30`, `ni hasta 9.30`.
fn negated(c: &Ctx<'_>, at: usize) -> bool {
    no_before(c, at) || barred(c, at)
}

/// Whether a `no` stands right before lexeme `at` on its line.
fn no_before(c: &Ctx<'_>, at: usize) -> bool {
    at.checked_sub(1).is_some_and(|k| c.word(k) == "no" && on_one_line(c, k, at))
}

/// Whether a negation that no cue takes in stands before lexeme `at`: any
/// but a `no` right before it, which the bounds take in (`no antes de`).
fn barred(c: &Ctx<'_>, at: usize) -> bool {
    before_adverbs(c, at).is_some_and(|k| {
        NEGATIONS.contains(&c.word(k)) && !compares(k, |i, word| c.word(i) == word) && on_one_line(c, k, at)
    })
}

/// Whether the negation at word `k` leaves the bound after it standing: `no
/// solo desde el lunes` is from Monday and more besides, `no mucho después
/// de las 5` is after five. `is` compares word `k` with a folded word.
pub fn affirms(k: usize, is: impl Fn(usize, &str) -> bool) -> bool {
    is(k, "no") && ["solo", "solamente", "mucho", "muy"].iter().any(|w| is(k + 1, w))
}

/// Whether a negation that no cue takes in denies the bound that opens at
/// lexeme `at`: any of [`barred`] but one that affirms it.
fn denied(c: &Ctx<'_>, at: usize) -> bool {
    barred(c, at) && !before_adverbs(c, at).is_some_and(|k| affirms(k, |i, word| c.word(i) == word))
}

/// The first lexeme of the relation words or the sign before the mention
/// (`antes de`, `a partir de`, `<=`), or its own first lexeme.
fn cue_start(c: &Ctx<'_>) -> usize {
    (0..c.start).rev().take_while(|&k| cue_word(c, k)).last().unwrap_or(c.start)
}

/// Whether the word or sign at lexeme `k` can stand between a negation and
/// the time it bars.
fn cue_word(c: &Ctx<'_>, k: usize) -> bool {
    relation_word(c, k)
        || matches!(c.word(k), "de" | "del" | "a" | "al" | "el" | "la" | "los" | "las" | "mas" | "que" | "cerca")
        || c.word(k) == "alrededor"
}

/// Whether the word or sign at lexeme `k` bounds a time.
fn relation_word(c: &Ctx<'_>, k: usize) -> bool {
    sign(c, k)
        || matches!(c.word(k), "antes" | "despues" | "desde" | "hasta" | "partir" | "posterior" | "anterior")
        || c.word(k) == "tarde" && k > 0 && c.word(k - 1) == "mas"
}

/// Whether the mention is a bound, or a time inside one, whose negation no
/// rule took in, so that reading it states the opposite: `nunca antes de
/// 9:30`, `tampoco después de las 15:30`, `nunca desde el lunes`. A range
/// from one time to another is no such bound (`nunca desde el lunes hasta
/// el viernes`). A `no` before a sign bars the bound alone (`no > 9:30`).
fn drops_a_negation(node: &Node, c: &Ctx<'_>) -> bool {
    if sign(c, c.start) && (no_before(c, c.start) || denied(c, c.start)) {
        return true;
    }
    let start = cue_start(c);
    // `a partir de` and `más tarde de` open two words before the time.
    let opens = (start..c.end.min(c.start + 2)).take_while(|&k| cue_word(c, k)).any(|k| relation_word(c, k));
    opens && denied(c, start)
        || rests_in_a_barred_bound(node, c)
        || rests_in_a_barred_range(node, c)
        || ends_a_barred_bound(node, c, start)
}

/// The dimensions of a range from one time to another.
const SPANS: [Dim; 3] = [RANGE, TRANGE, LRANGE];

/// Whether the mention opens inside a range that a negation bars (`el
/// viernes` in `nunca desde el lunes hasta el viernes`). A day after a
/// clock stands on its own, as after a barred bound (`nunca desde las 9
/// del 15 hasta las 11`).
fn rests_in_a_barred_range(node: &Node, c: &Ctx<'_>) -> bool {
    let day = matches!(node.dim, DATE | HOL | WD | DOM);
    let after_clock = |from: usize| {
        (from..c.start)
            .any(|i| [CLOCK, TPOINT, ATPOINT].iter().any(|&dim| c.nodes_at(i, dim).any(|n| n.end as usize <= c.start)))
    };
    (c.start.saturating_sub(BOUND_REACH)..=c.start).any(|k| {
        barred_from(c, k)
            && SPANS.iter().any(|&dim| c.nodes_at(k, dim).any(|range| range.end as usize > c.start))
            && !(day && after_clock(k))
    })
}

/// Whether the mention gives a barred bound its other end, where the two
/// make no range (`hasta las 11:30` in `nunca desde navidad hasta las
/// 11:30`). It opens at `start` with its relation words.
fn ends_a_barred_bound(node: &Node, c: &Ctx<'_>, start: usize) -> bool {
    barred_bound_around(c, |_, bound| {
        let end = bound.end as usize;
        (start..node.end as usize).contains(&end) && c.word(end) == "hasta"
    })
}

/// Whether a negation bars the time that opens at lexeme `k`, before the
/// relation words that lead to it (`nunca desde el`).
fn barred_from(c: &Ctx<'_>, k: usize) -> bool {
    let open = (0..k).rev().take_while(|&i| cue_word(c, i)).last().unwrap_or(k);
    (open..k + 2).take_while(|&i| cue_word(c, i)).any(|i| relation_word(c, i)) && denied(c, open)
}

/// The most lexemes from a relation word to the last time in its bound
/// (`desde el 5 de mayo de 2020 a las 9 de la mañana hasta las 11`).
const BOUND_REACH: usize = 16;

/// Whether the mention is a later part of the time that a barred bound
/// takes (`2020` in `nunca antes de mayo de 2020`). A day after a clock
/// stands on its own (`nunca antes de 9:30 hoy`), without its part of the
/// day.
fn rests_in_a_barred_bound(node: &Node, c: &Ctx<'_>) -> bool {
    barred_bound_around(c, |clock, bound| {
        bound.end >= node.end
            && !(clock
                && (DAYS.contains(&node.dim) || node.dim == DOM)
                && !matches!(node.dim, DTP | PARTD | OF_PART | AMPM))
    })
}

/// Whether the day in figures is the last word of a bound on a clock that a
/// negation bars, as the 15th is in `nunca antes de las 9 del 15`: the hour
/// is refused and its day stands.
fn day_of_a_barred_clock(node: &Node, c: &Ctx<'_>) -> bool {
    barred_bound_around(c, |clock, bound| clock && bound.end == node.end)
}

/// Whether a barred bound that opens before the mention passes `test`,
/// which is told whether a clock ends between its relation word and the
/// mention.
fn barred_bound_around(c: &Ctx<'_>, test: impl Fn(bool, &Node) -> bool) -> bool {
    let ends_at = |from: usize, end: usize| {
        (from..end)
            .any(|i| [CLOCK, TPOINT, ATPOINT].iter().any(|&dim| c.nodes_at(i, dim).any(|n| n.end as usize <= end)))
    };
    (c.start.saturating_sub(BOUND_REACH)..c.start).rev().any(|k| {
        // `a partir de` and `más tarde de` open a word before.
        let open = k.saturating_sub(usize::from(matches!(c.word(k), "partir" | "tarde")));
        relation_word(c, k)
            && denied(c, open)
            && c.nodes_at(open, MODED).any(|bound| test(ends_at(k + 1, c.start), bound))
    })
}

/// Whether only spaces of one line stand between the lexemes `from..=to`.
fn on_one_line(c: &Ctx<'_>, from: usize, to: usize) -> bool {
    (from..to).all(|i| c.text[c.lexeme(i).end as usize..c.lexeme(i + 1).start as usize].chars().all(horizontal_space))
}

/// Whether the prose at word `k` is negated on its line (`no sale antes de
/// 9.30 hoy`): the bound after it would drop the negation.
fn negated_prose(c: &Ctx<'_>, k: usize) -> bool {
    negated_word(k, |i, word| c.word(i) == word) && on_one_line(c, k - 1, k)
}

/// Whether the word before the mention is ordinary prose on the same
/// line: no number, no punctuation, no word of the lexicon and no
/// conjunction that starts a new phrase. A `no` or an adverb of the cue
/// (`solo desde 15.30`, `poco antes de 9.30`) hides no prose: the word
/// before it decides, so that the cue under a refused `no antes de` is not
/// read without its negation.
fn after_prose(c: &Ctx<'_>) -> bool {
    before_adverbs(c, c.start).is_some_and(|p| (c.word(p) == "no" || !time_word(c, p)) && opens_no_phrase(c, p))
}

/// Whether word `p` is on the line of the mention and no conjunction.
fn opens_no_phrase(c: &Ctx<'_>, p: usize) -> bool {
    !matches!(c.word(p), "y" | "e" | "o" | "u" | "ni" | "pero" | "que") && on_one_line(c, p, c.start)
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
/// after them and `a` (`vuelo a 15h30`).
const LONGEST_HOURS: u32 = 13;

/// Whether `a` and `hour` after `word` say how long it lasts (`reducir la
/// jornada a 8h30`): a trip or a working day under [`LONGEST_HOURS`], and
/// a duration at any hour.
fn lasting(word: &str, hour: u32) -> bool {
    matches!(word, "duracion" | "tiempo" | "limite")
        || hour < LONGEST_HOURS
            && matches!(word, "jornada" | "jornadas" | "turno" | "turnos" | "viaje" | "vuelo" | "trayecto")
}

/// Whether the hour with glued minutes at lexeme `at` is a clock from the
/// words before it on the same line: something with an hour in a timetable
/// (`tren 15h30`), or `a` after anything but a thing that lasts (`reunión
/// a 15h30`). An adverb between them changes nothing (`tren solo 15h30`).
fn hour_of_a_schedule(c: &Ctx<'_>, at: usize) -> bool {
    let Some(p) = before_adverbs(c, at).filter(|&p| on_one_line(c, p, at)) else { return false };
    let Some(hour) = glued_hour(c, at) else { return false };
    if negated(c, at) || c.word(p) == "a" && negated(c, p) {
        return false;
    }
    let lasts = || before_adverbs(c, p).is_some_and(|noun| lasting(c.word(noun), hour) && on_one_line(c, noun, p));
    hour >= SCHEDULE_HOUR && (scheduled(c.word(p)) || c.word(p) == "a" && !lasts())
}

/// Whether the sign before the hour with glued minutes `glued` leaves it a
/// length: alone (`> 2h30`), and before a day where it is under
/// [`SCHEDULE_HOUR`] (`< 1h45 hoy`) or measures what lasts (`duración <
/// 15h30 el lunes`). A part of the day makes any hour a clock (`< 7h30 de
/// la mañana`).
fn signed_length(node: &Node, glued: &Node, c: &Ctx<'_>) -> bool {
    let at = glued.start as usize;
    let Some(open) = (0..at).rev().take_while(|&k| sign(c, k)).last() else { return false };
    if glued.end == node.end {
        return true;
    }
    // A second time after it makes it a clock (`> 7h30 a 16h45`).
    if matches!(node.dim, RANGE | TRANGE | LRANGE) {
        return false;
    }
    if (glued.end..node.end)
        .any(|i| [PARTD, OF_PART, AMPM].iter().any(|&dim| c.nodes_at(i as usize, dim).any(|n| n.end <= node.end)))
    {
        return false;
    }
    let Some(hour) = glued_hour(c, at) else { return true };
    hour < SCHEDULE_HOUR
        || before_adverbs(c, open)
            .is_some_and(|k| (lasting(c.word(k), hour) || negated_prose(c, k)) && on_one_line(c, k, open))
}

/// The hour of the figure with glued minutes at lexeme `at`.
fn glued_hour(c: &Ctx<'_>, at: usize) -> Option<u32> {
    crate::lang::en::time::clock::digits(c, at)?.parse().ok()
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
/// 2h30`, `maratón en 2h30`, `> 2h30`, `< 1h45 hoy` ([`signed_length`]).
pub(super) fn refuses(rules: &[Rule], node: &Node, c: &Ctx<'_>) -> bool {
    if node.dim == BARRED_DAY {
        return !day_of_a_barred_clock(node, c);
    }
    // A negation that no rule took in: the mention alone states the
    // opposite, also beside a day (`nunca antes de 9.30 hoy`), and so does
    // its figure without the cue (`15h30 hoy`).
    if drops_a_negation(node, c) {
        return true;
    }
    let start = cue_start(c);
    let cue = |k: usize| relation_word(c, k) || matches!(c.word(k), "cerca" | "alrededor");
    let cued = (start..c.start).any(cue);
    // `no solo desde 15h30` states its bound. A dotted figure is as often no
    // clock, and stays unread there.
    let unread = |negated: &dyn Fn(usize) -> bool| negated(c.start) || cued && negated(start);
    // After a counted length and its move word the negation is before the
    // move, not before the hour (`no 3 días antes de 9h30 hoy`, `no 3
    // horas antes de 9.30`): refusing
    // the move would leave its end standing as a bound of its own. A
    // length before a range end moves nothing (`no antes de 3h hasta
    // 16h45`).
    let moves = |figure: &Node, by: &dyn Fn(usize) -> bool| {
        (c.start..figure.start as usize)
            .any(|k| c.nodes_at(k, SHIFT_LENGTH).any(|n| n.end < figure.start && by(n.end as usize)))
    };
    let sets_apart = |k: usize| matches!(c.word(k), "antes" | "despues");
    let counts_from = |k: usize| c.word(k) == "desde" || c.word(k) == "a" && c.word(k + 1) == "partir";
    let moved = |figure: &Node| moves(figure, &|k| sets_apart(k) || counts_from(k));
    let figure = |name| in_tree(c, rules, node, name, &|figure| !moved(figure));
    if figure("dpoint_dot") && unread(&|at| negated(c, at))
        || figure("clock_glued_hm") && unread(&|at| no_before(c, at) || denied(c, at))
    {
        return true;
    }
    // Right after a word a length and `desde` or `a partir de` say how long
    // and from when (`abierto 24 horas desde 9.30`), and no time a day later.
    let beside_word = c.before().is_some_and(|p| !time_word(c, p) && opens_no_phrase(c, p));
    if beside_word && in_tree(c, rules, node, "dpoint_dot", &|dot| moves(dot, &counts_from)) {
        return true;
    }
    // The day right after a cue is that cue's day (`desde hoy antes de
    // 9.30`, `3 días desde hoy antes de 9.30`): the bound after it stands
    // alone and takes no day from the cue.
    let day_of_a_cue = |dot: &Node| {
        c.before().is_some_and(|p| relation_word(c, p))
            && DAYS.iter().any(|&dim| c.nodes_at(c.start, dim).any(|n| n.end <= dot.start))
    };
    if after_prose(c)
        && in_tree(c, rules, node, "dpoint_dot", &|dot| {
            before_adverbs(c, c.start).is_some_and(|k| negated_prose(c, k))
                || day_of_a_cue(dot)
                || !calendar_at(c, dot.end as usize, &DAYS) && !reads_at(c, c.start, &DAYS)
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
        signed_length(node, glued, c)
            || alone
                && !(before(1) == Some("de") && before(2) == Some("eso") && before(3) == Some("a"))
                && !hour_of_a_schedule(c, at)
    })
}
