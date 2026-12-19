//! A range with no opener that starts on a date in figures: after a
//! word that names no date it is no range (`ratio 16/9 al 31 de julio`),
//! while a dash still joins (`reunión 15/06-20/07`). At the start of the
//! text there is no word to refuse it.

use crate::engine::{Ctx, Kind};
use crate::lang::en::time::date::b_dom;
use crate::lang::en::time::range::{date_bound, filled_day_bound};
use crate::lang::en::time::{date_of, emit};
use crate::time::TimeValue;
use crate::time::spec::Range;
use crate::value::Value;

use super::b_range;

/// Whether the word before a range start names a date: an opener, an
/// article, a connector, or a day or month name. Anything else leaves a
/// range of figures to its own day.
fn is_date_word(word: &str) -> bool {
    matches!(
        word,
        "de" | "del"
            | "desde"
            | "hasta"
            | "entre"
            | "a"
            | "al"
            | "el"
            | "la"
            | "los"
            | "las"
            | "un"
            | "una"
            | "unos"
            | "unas"
            | "lunes"
            | "martes"
            | "miercoles"
            | "miércoles"
            | "jueves"
            | "viernes"
            | "sabado"
            | "sábado"
            | "domingo"
            | "enero"
            | "febrero"
            | "marzo"
            | "abril"
            | "mayo"
            | "junio"
            | "julio"
            | "agosto"
            | "septiembre"
            | "setiembre"
            | "octubre"
            | "noviembre"
            | "diciembre"
            | "hoy"
            | "ayer"
            | "manana"
            | "mañana"
    )
}

/// Whether lexeme `i` is a run of `1..=most` digits and nothing else.
fn digit_run(c: &Ctx<'_>, i: usize, most: usize) -> bool {
    i < c.end
        && c.lexeme(i).kind == Kind::Numeral
        && !c.raw(i).is_empty()
        && c.raw(i).len() <= most
        && c.raw(i).bytes().all(|b| b.is_ascii_digit())
}

/// The exclusive end of a date in figures at the match start: one
/// lexeme for a dotted date (`15.06`), three for a day and month
/// (`15/06`), five with a year (`15/6/26`). Anything else starts no
/// date in figures.
fn glued_date_end(c: &Ctx<'_>) -> Option<usize> {
    let raw = c.raw(c.start);
    if c.lexeme(c.start).kind == Kind::Numeral
        && raw.bytes().filter(|&b| b == b'.').count() == 1
        && raw.split('.').all(|run| !run.is_empty() && run.len() <= 2 && run.bytes().all(|b| b.is_ascii_digit()))
    {
        return Some(c.start + 1);
    }
    let sep = |i: usize| i < c.end && c.lexeme(i).glued && (c.is_punct(i, '/') || c.is_punct(i, '-'));
    if !digit_run(c, c.start, 2) || !sep(c.start + 1) || !digit_run(c, c.start + 2, 2) {
        return None;
    }
    if !c.lexeme(c.start + 2).glued {
        return None;
    }
    let mut end = c.start + 3;
    if sep(end) && digit_run(c, end + 1, 4) && c.lexeme(end + 1).glued {
        end += 2;
    }
    Some(end)
}

/// Whether a range with no opener that starts on a date in figures
/// reads no range: after a word that names no date (`ratio 16/9 al 31
/// de julio`), while a dash still joins (`reunión 15/06-20/07`). At the
/// start of the text there is no word to refuse it.
fn refuses_figures(c: &Ctx<'_>) -> bool {
    glued_date_end(c).is_some_and(|end| {
        end < c.end
            && matches!(c.word(end), "a" | "al" | "hasta")
            && c.before().is_some_and(|p| c.lexeme(p).kind != Kind::Punct && !is_date_word(c.word(p)))
    })
}

pub(super) fn b_bare_range(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if refuses_figures(c) {
        return None;
    }
    b_range(v, c)
}

/// A range of a bare day beside a full date: `del 5 al 15/06` starts on
/// June 5, `del 15/06 al 31` ends on July 31. The bare day takes its
/// month from the other bound and refuses as it does in `between`, which
/// fills the same way for an ordinal day.
fn mixed_day_range(v: &[Value], c: &Ctx<'_>, mday_first: bool) -> Option<Value> {
    if !mday_first && !matches!(c.word(c.start), "de" | "del" | "desde") && refuses_figures(c) {
        return None;
    }
    // A bare last day needs `al`, or `hasta` after `desde`: a number
    // after `a`, a dash or a lone `hasta` is a distance, a price or a
    // count (`el 15 de junio a 20 km`, `el 15 de junio hasta 30 euros`).
    if !mday_first {
        let connector =
            (c.start..c.end).rev().map(|i| c.word(i)).find(|w| matches!(*w, "a" | "al" | "hasta" | "-" | "~"));
        let reads = match connector {
            Some("al") => true,
            Some("hasta") => c.word(c.start) == "desde",
            _ => false,
        };
        if !reads {
            return None;
        }
    }
    // Only `hasta` reads an article after the connector (`del 1 hasta
    // el 3 de julio`); `a el`, `al el`, `- el` and `~ el` join nothing.
    for i in c.start + 1..c.end {
        if c.word(i) == "el" && matches!(c.word(i - 1), "a" | "al" | "-" | "~") {
            return None;
        }
    }
    let (mv, pv) = if mday_first { (&v[0], &v[2]) } else { (&v[2], &v[0]) };
    let dom = b_dom(std::slice::from_ref(mv), c)?;
    let other = date_of(c, pv)?;
    let (sp, se, ep, ee) = if mday_first {
        let (sp, se) = filled_day_bound(c, &dom, other, true)?;
        let (ep, ee) = date_bound(c, pv)?;
        (sp, se, ep, ee)
    } else {
        let (sp, se) = date_bound(c, pv)?;
        let (ep, ee) = filled_day_bound(c, &dom, other, false)?;
        (sp, se, ep, ee)
    };
    emit(c, TimeValue::range(Range::Between { start: sp, start_edge: se, end: ep, end_edge: ee }))
}

pub(super) fn b_mday_point_range(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    mixed_day_range(v, c, true)
}

pub(super) fn b_point_mday_range(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    mixed_day_range(v, c, false)
}
