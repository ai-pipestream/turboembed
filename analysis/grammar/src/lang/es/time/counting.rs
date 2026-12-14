//! Whether the hours a Spanish clock counts (`a las 2 horas de nacer`)
//! lead on to a date, and the number words they are counted with.

use crate::engine::{Ctx, Grammar, Kind};

use super::{COUNTED_HOURS, MONTH, NUMBER_DIMS, SPANISH_TIMES, UNIT, ends_reading, event_follows};

/// Whether the words after the clock `a las 14 horas` count its hours: a
/// word of [`COUNTED_HOURS`], `antes de` or `luego de`, or `antes` at the
/// end of a phrase or before `y` or `o` (`a las 6 horas antes.`, `antes y
/// después`). `A las 10 horas luego iremos` keeps the clock.
pub(super) fn counts_hours(ctx: &Ctx<'_>) -> bool {
    let Some(a) = ctx.after() else { return false };
    let gap = &ctx.text[ctx.lexeme(a - 1).end as usize..ctx.lexeme(a).start as usize];
    if !gap.chars().all(crate::time::comparison::horizontal_space) {
        return false;
    }
    let next = (a + 1 < ctx.lexed.len()).then_some(a + 1);
    let next_is = |words: &[&str]| next.is_some_and(|n| words.contains(&ctx.word(n)));
    match ctx.word(a) {
        "antes" => next.is_none_or(|n| ctx.lexeme(n).kind == Kind::Punct) || next_is(&["de", "del", "y", "o"]),
        "siguiente" | "siguientes" => event_follows(ctx, a),
        "luego" => next_is(&["de", "del"]),
        w => COUNTED_HOURS.contains(&w),
    }
}

/// Whether the clock `a las 14 horas` counts hours and no reading can take
/// it in, so its rule need not build it (`empeoró a las 2 horas de nacer`,
/// `tras la dosis`, `diarias`). `de`, `del` and `anterior` can lead on to
/// a date or a day part (`del viernes`, `de la mañana`, `anterior lunes`),
/// so a number or a word of the lexicon after them, past an article,
/// keeps the clock; so does a reading before `a las` that can end in it
/// (`de las 8 a las 20 horas diarias`). `keep` then drops the clock alone.
pub(super) fn counted_clock(ctx: &Ctx<'_>) -> bool {
    if !counts_hours(ctx) {
        return false;
    }
    if leads_on(ctx) {
        return false;
    }
    // The lexeme before `a las`, or the one before a comma or a stop there.
    let before = ctx.start.checked_sub(3).and_then(|p| match ctx.lexeme(p).kind {
        Kind::Punct => p.checked_sub(1),
        _ => Some(p),
    });
    !before.is_some_and(|p| ends_reading(ctx, p))
}

/// Whether `de`, `del` or `anterior` after the match leads on to a date
/// or a day part: see [`counted_clock`].
fn leads_on(ctx: &Ctx<'_>) -> bool {
    if !matches!(ctx.word(ctx.end), "de" | "del" | "anterior" | "anteriores") {
        return false;
    }
    let mut i = ctx.end + 1;
    if i < ctx.lexed.len() && matches!(ctx.word(i), "el" | "la" | "los" | "las") {
        i += 1;
    }
    i == ctx.lexed.len() || time_word(ctx, i) && !counted_number(ctx, i)
}

/// `y media` on the same line as the hour unit at `unit`: `2h y media`,
/// `2 h y media`. A line break leaves the hour to the rule that already
/// read it.
pub(super) fn same_line_half_past(ctx: &Ctx<'_>, unit: usize) -> bool {
    unit + 2 < ctx.lexed.len()
        && ctx.word(unit + 1) == "y"
        && ctx.word(unit + 2) == "media"
        && crate::time::comparison::horizontal_gaps(&Ctx { end: unit + 3, ..*ctx }, unit)
}

/// Whether the words after the hour unit at lexeme `unit` count its hours
/// and lead on to no date: `las 9 horas de viaje`, not `las 9 horas del
/// lunes`.
pub(super) fn counted_after(ctx: &Ctx<'_>, unit: usize) -> bool {
    let hours = Ctx { end: unit + 1, ..*ctx };
    counts_hours(&hours) && !leads_on(&hours)
}

/// Whether lexeme `i` is a number said in words that starts no date: a
/// day said in words is a date only with its month (`del dos de mayo`),
/// so `de una cirugía` and `del segundo día` count hours. A number word
/// that is also a time word other than a unit leads on (`del próximo
/// lunes`).
pub(super) fn counted_number(ctx: &Ctx<'_>, i: usize) -> bool {
    let lexicon = SPANISH_TIMES.lexicon();
    let entries = lexicon.lookup(ctx.word(i));
    if ctx.lexeme(i).kind != Kind::Word
        || !entries.iter().any(|e| e.dim.0 < NUMBER_DIMS)
        || entries.iter().any(|e| e.dim.0 >= NUMBER_DIMS && e.dim != UNIT)
    {
        return false;
    }
    let month_or_digits = |j: usize| {
        j < ctx.lexed.len()
            && (ctx.lexeme(j).kind == Kind::Numeral || lexicon.lookup(ctx.word(j)).iter().any(|e| e.dim == MONTH))
    };
    !(month_or_digits(i + 1)
        || i + 1 < ctx.lexed.len() && matches!(ctx.word(i + 1), "de" | "del") && month_or_digits(i + 2))
}

/// Whether lexeme `i` is a number, in digits or in words (`5`, `cinco`).
pub(super) fn number_at(ctx: &Ctx<'_>, i: usize) -> bool {
    ctx.lexeme(i).kind == Kind::Numeral
        || SPANISH_TIMES.lexicon().lookup(ctx.word(i)).iter().any(|e| e.dim.0 < NUMBER_DIMS)
}

/// Whether lexeme `i` is a number, a punctuation mark or a word of the
/// lexicon.
pub(super) fn time_word(ctx: &Ctx<'_>, i: usize) -> bool {
    ctx.lexeme(i).kind != Kind::Word || !SPANISH_TIMES.lexicon().lookup(ctx.word(i)).is_empty()
}
