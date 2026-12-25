//! A bare day of the month that a move counts from.

use super::*;

/// A bare day of the month as the object of a move cue (`9 días después
/// de 15`): the next occurrence of the day anchors the move, as `9 days
/// after the 15th` does in English and `9 días después de el día 15`
/// does here. Only a genuine day number in the cue's object position
/// qualifies, and only where
/// [`crate::lang::es::time::phrase_end::bare_day_stands`]: a clock
/// follower (`15:30`, `3 pm`, `3 y media`), a counted length (`3 días`),
/// a month (`15 de agosto`) or an amount (`15 euros`, `15 %`) keeps its
/// own reading, and so does a counted noun where no article stands
/// before the number (`de 15 personas`). The day never stands alone as a
/// mention (`después de 15` reads nothing, like `after the 15th`).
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
    let article = matches!(particle, "del" | "al");
    if !crate::lang::es::time::phrase_end::bare_day_stands(c, article, term(&v[0]).0) {
        return None;
    }
    en::b_dom(v, c)
}
