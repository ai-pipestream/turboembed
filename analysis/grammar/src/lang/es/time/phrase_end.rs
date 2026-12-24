//! Figures that are times only where the words around them say so: a
//! dotted hour after a cue (`desde 3.30`), an hour with glued minutes
//! (`15h30`) and a bare day of the month after a move (`9 días después
//! de 15`). Each is as often an amount, a length or a count (`desde 3.30
//! euros`, `película de 1h45`, `3 días después de 15 personas`).

use super::*;
use crate::time::comparison::horizontal_space;

/// Whether a phrase ends after lexeme `end - 1`: at the end of the text,
/// at a line break or before clause punctuation. A stop or a comma before
/// a digit is part of a number, and a sign of an amount (`%`, `€`, `º`)
/// ends nothing.
pub(super) fn ends_phrase(c: &Ctx<'_>, end: usize) -> bool {
    let tail = c.text[c.lexeme(end - 1).end as usize..].trim_start_matches(horizontal_space);
    let mut chars = tail.chars();
    match chars.next() {
        None | Some(';' | '!' | '?' | ')' | ']' | '}' | '"' | '\u{bb}' | '\u{201d}' | '\u{2026}') => true,
        Some('.' | ',') => !chars.next().is_some_and(|d| d.is_ascii_digit()),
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
    let mut at = next;
    if matches!(c.word(at), "de" | "del") {
        at += 1;
    }
    reads_at(c, next, &CALENDAR)
        || reads_at(c, at, &CALENDAR)
        || (at < c.lexed.len() && matches!(c.word(at), "el" | "la" | "los" | "las") && reads_at(c, at + 1, &CALENDAR))
}

/// Whether a bare number after a move cue is the day the move counts
/// from (`9 días después de 15`): only where it ends its phrase, where a
/// range goes on to its second bound (`hasta el viernes`, `a las 3`), or
/// before `de` and a year or a period (`de 2020`, `de este mes`), not
/// any four figures (`de 5000`). A month after `de` is no period: the
/// date rules read `15 de mayo` whole. Any other word or sign makes the
/// number a count or an amount (`3 días después de 15 personas`, `dos
/// semanas antes de 15 %`), a clock (`15:30`, `3 pm`, `3 y media`) or a
/// length (`3 días`).
pub(super) fn bare_day_stands(c: &Ctx<'_>) -> bool {
    if ends_phrase(c, c.end) {
        return true;
    }
    let Some(next) = c.after() else { return false };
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

/// Whether the word before the mention is ordinary prose on the same
/// line: no number, no punctuation, no word of the lexicon and no
/// conjunction that starts a new phrase.
fn after_prose(c: &Ctx<'_>) -> bool {
    c.before().is_some_and(|p| {
        !time_word(c, p)
            && !matches!(c.word(p), "y" | "e" | "o" | "u" | "ni" | "pero" | "que")
            && c.text[c.lexeme(p).end as usize..c.lexeme(c.start).start as usize].chars().all(horizontal_space)
    })
}

/// Whether a mention rests on a figure that is no time where it stands.
///
/// A dotted figure after a cue follows the thing it measures or versions
/// when a word of prose comes before the cue: `python desde 3.10`,
/// `kernel hasta 6.12`.
///
/// An hour with glued minutes is a clock after `la` or `las` (`a las
/// 15h30`, `sobre las 15h30`), after `a eso de`, and inside a longer
/// reading that a word cue, a day or a part of the day makes (`después
/// de 15h30`, `hoy 15h30`, `15h30 de la tarde`, `de 15h30 a 16h45`).
/// Alone or after a sign it is a length: `película de 1h45`, `durante
/// 2h30`, `maratón en 2h30`, `> 2h30`.
pub(super) fn refuses(rules: &[Rule], node: &Node, c: &Ctx<'_>) -> bool {
    if after_prose(c) && in_tree(c, rules, node, "dpoint_dot", &|_| true) {
        return true;
    }
    in_tree(c, rules, node, "clock_glued_hm", &|glued| {
        let at = glued.start as usize;
        let before = |back: usize| at.checked_sub(back).map(|i| c.word(i));
        if matches!(before(1), Some("la" | "las")) {
            return false;
        }
        let alone = glued.start == node.start && glued.end == node.end;
        let sign = matches!(before(1), Some("<" | ">" | "=" | "\u{2264}" | "\u{2265}" | "\u{2a7d}" | "\u{2a7e}"));
        sign || alone && !(before(1) == Some("de") && before(2) == Some("eso") && before(3) == Some("a"))
    })
}
