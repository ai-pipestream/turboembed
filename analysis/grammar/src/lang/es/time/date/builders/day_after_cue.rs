//! A bare day of the month that a move counts from.

use super::*;

/// A bare day of the month as the object of a move cue (`9 días después
/// de 15`): the next occurrence of the day anchors the move, as `9 days
/// after the 15th` does in English and `9 días después de el día 15`
/// does here. Only a genuine day number in the cue's object position
/// qualifies. A clock follower (`15:30`, `3 pm`, `3 y media`), a counted
/// length (`3 días`) or a month (`15 de agosto`) keeps its own reading,
/// and the day never stands alone as a mention (`después de 15` reads
/// nothing, like `after the 15th`).
pub(in super::super) fn b_dom_after_cue(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if c.start < 2 {
        return None;
    }
    let (particle, cue) = (c.word(c.start - 1), c.word(c.start - 2));
    let positioned = match particle {
        "de" | "del" => {
            matches!(cue, "despues" | "antes" | "posterior" | "anterior")
                || cue == "partir" && c.start >= 3 && c.word(c.start - 3) == "a"
        }
        "a" | "al" => matches!(cue, "posterior" | "anterior"),
        _ => false,
    };
    if !positioned {
        return None;
    }
    let lexicon = SPANISH_TIMES.lexicon();
    // A part of the day names the clocks the `de la` follower makes:
    // `3 de la tarde`, `3 de la mañana`. The lexer folds accents.
    let part_of_day = |w: &str| matches!(w, "manana" | "tarde" | "noche" | "madrugada" | "mediodia" | "medianoche");
    if c.after().is_some_and(|a| {
        let w = c.word(a);
        let next = a + 1 < c.lexed.len();
        // A minute, a meridiem, minutes after `y` or `menos`, or `en
        // punto` makes a clock (`15:30`, `3 pm`, `3 a m`, `3 y cuarto`,
        // `tres menos diez`, `tres y diez`, `3 en punto`),
        // and a unit a counted length (`3 días`): no day anchor either
        // way. A day part or a month after `de` keeps its own reading
        // (`3 de la tarde`, `15 de agosto`).
        c.is_punct(a, ':')
            || matches!(w, "am" | "pm" | "a.m" | "a.m." | "p.m" | "p.m.")
            || next && matches!(w, "a" | "p") && c.word(a + 1) == "m"
            || next && matches!(w, "y" | "menos") && spoken_minutes(c, a + 1)
            || next && w == "en" && c.word(a + 1) == "punto"
            || lexicon.lookup(w).iter().any(|e| e.dim == crate::lang::es::time::UNIT)
            || next
                && matches!(w, "de" | "del")
                && (part_of_day(c.word(a + 1))
                    || matches!(c.word(a + 1), "la" | "el") && a + 2 < c.lexed.len() && part_of_day(c.word(a + 2))
                    || lexicon.lookup(c.word(a + 1)).iter().any(|e| e.dim == crate::lang::es::time::MONTH))
    }) {
        return None;
    }
    en::b_dom(v, c)
}

/// Whether the word at `i` says the minutes of a spoken clock after `y`
/// or `menos`: `cuarto`, `media`, or a number (`tres menos diez`).
fn spoken_minutes(c: &Ctx<'_>, i: usize) -> bool {
    matches!(c.word(i), "cuarto" | "media" | "medio")
        || c.lexeme(i).kind == Kind::Numeral
        || SPANISH_TIMES.lexicon().lookup(c.word(i)).iter().any(|e| e.dim.0 < es::DIMS)
}
