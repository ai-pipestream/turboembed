//! Whether a range would start at the anchor day of a move right
//! before it (#4558).

use crate::engine::Grammar as _;
use crate::lang::en::time::compose::head_words;
use crate::time::comparison_cue;

use super::*;

/// The class of a duration unit word, from the time lexicons.
#[derive(Clone, Copy, PartialEq)]
enum UnitClass {
    Clock,
    DayWeek,
    Calendar,
}

/// The class of the unit the lexicons name `word`, if any. A glued
/// letter (`36h`) is a unit by the letter rules, not by a lexicon.
fn unit_class(word: &str) -> Option<UnitClass> {
    match word {
        "h" => return Some(UnitClass::Clock),
        "d" | "w" => return Some(UnitClass::DayWeek),
        "y" => return Some(UnitClass::Calendar),
        _ => {}
    }
    let entries = |lexicon: &crate::engine::Lexicon, unit: crate::engine::Dim| {
        lexicon.lookup(word).iter().find(|e| e.dim == unit).map(|e| e.value & 0xff)
    };
    let index = entries(crate::lang::en::time::ENGLISH_TIMES.lexicon(), UNIT)
        .or_else(|| entries(crate::lang::es::time::SPANISH_TIMES.lexicon(), crate::lang::es::time::UNIT))
        .or_else(|| entries(crate::lang::nl::time::DUTCH_TIMES.lexicon(), crate::lang::nl::time::UNIT))?;
    // Unit indexes in the time lexicons: day 6, week 2, then the
    // clock units from hour 7 on.
    Some(match index {
        7.. => UnitClass::Clock,
        2 | 6 => UnitClass::DayWeek,
        _ => UnitClass::Calendar,
    })
}

/// Whether `word` is a number word in a language lexicon (ones,
/// teens, tens, hundreds, scales and dozens share dims 0 to 5, and
/// fraction words dim 10, in all three), an article amount, or a
/// vague amount word of the duration rules (`few`, `varios`,
/// `enkele`, a `couple`, `un par`, `een paar`).
fn is_amount_word(c: &Ctx<'_>, i: usize) -> bool {
    if c.lexeme(i).kind == Kind::Numeral {
        return true;
    }
    let word = c.word(i);
    let lexicons = [
        crate::lang::en::time::ENGLISH_TIMES.lexicon(),
        crate::lang::es::time::SPANISH_TIMES.lexicon(),
        crate::lang::nl::time::DUTCH_TIMES.lexicon(),
    ];
    if lexicons.iter().any(|lexicon| lexicon.lookup(word).iter().any(|e| e.dim.0 <= 5 || e.dim.0 == 10)) {
        return true;
    }
    matches!(
        word,
        "a" | "an"
            | "few"
            | "some"
            | "several"
            | "couple"
            | "unos"
            | "unas"
            | "algunos"
            | "algunas"
            | "varios"
            | "varias"
            | "par"
            | "paar"
            | "wat"
            | "enige"
            | "enkele"
            | "meerdere"
            | "aantal"
    )
}

/// Whether `word` states a fraction (`half`, `media`): a fraction
/// word in a language lexicon (dim 10 in all three).
fn is_fraction_word(word: &str) -> bool {
    let lexicons = [
        crate::lang::en::time::ENGLISH_TIMES.lexicon(),
        crate::lang::es::time::SPANISH_TIMES.lexicon(),
        crate::lang::nl::time::DUTCH_TIMES.lexicon(),
    ];
    lexicons.iter().any(|lexicon| lexicon.lookup(word).iter().any(|e| e.dim.0 == 10))
        || matches!(word, "half" | "halve" | "medio" | "media" | "mitad")
}

/// Whether the length whose amount is at lexeme `amount` stands
/// alone under a head that builds no move on the anchor day: a
/// repeat (`every 8 hours`), a window or cap (`within 24 hours`,
/// `up to 8 hours`), a relative span (`next 48 hours`), or a Dutch
/// clock after `om` (`om 9 uur`). Such a length takes no anchor, so
/// the range after it keeps the reading main gives it.
fn length_stands_alone(c: &Ctx<'_>, amount: usize) -> bool {
    let word = |k: usize| amount.checked_sub(k).map(|i| c.word(i));
    let relative = [
        (crate::lang::en::time::ENGLISH_TIMES.lexicon(), crate::lang::en::time::RELW),
        (crate::lang::es::time::SPANISH_TIMES.lexicon(), crate::lang::es::time::RELW),
        (crate::lang::nl::time::DUTCH_TIMES.lexicon(), crate::lang::nl::time::RELW),
    ];
    if word(1)
        .is_some_and(|w| relative.iter().any(|(words, dim)| words.lookup(w).iter().any(|entry| entry.dim == *dim)))
    {
        return true;
    }
    match word(1) {
        Some(
            "every" | "each" | "cada" | "elke" | "iedere" | "within" | "binnen" | "max" | "maximum" | "om" | "next"
            | "last" | "past",
        ) => true,
        Some("to") => word(2) == Some("up"),
        _ => false,
    }
}

/// Whether a move by `relation` from the day `date` gives way to a
/// range that starts at that day. `from`, `a partir de`, `desde` and
/// `vanaf` open a range as well as a move, and from a named day (a
/// weekday, a calendar date) the range is the reading: `open 24 hours
/// from Monday to Friday` is a length and five days, `45 minutes from
/// July 20 to July 25` a length and six. From a day counted from the
/// reference (`today`, `tomorrow`) the move stands, as in `36 hours
/// from today to tomorrow` (#4558).
fn range_keeps_named_day(relation: &str, date: DateSpec) -> bool {
    matches!(relation, "from" | "partir" | "desde" | "vanaf") && !matches!(date, DateSpec::Rel { .. })
}

/// Whether a relation word opens a range of its own as well as a move.
fn opens_a_range(relation: &str) -> bool {
    matches!(relation, "from" | "partir" | "desde" | "vanaf")
}

/// Whether the length whose amount is at lexeme `amount` stands under
/// a word, or closes a range written with a dash (`komende 48 uur`,
/// `van 9 tot 17 uur`, `9-17 uur`). Its earlier parts belong to it
/// (`every 2 hours and 30 minutes`), whatever word heads them, so no
/// list of head words is needed: a length under a word is a cap, a
/// period, a repeat or a clock, not a bare move.
fn stands_under_a_word(c: &Ctx<'_>, amount: usize) -> bool {
    // The minutes of a clock (`9:00`) and the Spanish `a` before a number
    // (`9:00 a 17 horas`) are no parts of the length: they belong to a
    // clock. Nor is a unit word with no amount before it (`min 8 hours`).
    let amount_at = |i: usize| {
        is_amount_word(c, i)
            && !c.text[..c.lexeme(i).start as usize].ends_with(':')
            && !(c.word(i) == "a" && i + 1 < c.lexed.len() && c.lexeme(i + 1).kind == Kind::Numeral)
    };
    let part = |i: usize| amount_at(i) || (unit_class(c.word(i)).is_some() && i > 0 && amount_at(i - 1));
    let link = |i: usize| matches!(c.word(i), "and" | "y" | "en") && i > 0 && part(i - 1);
    let mut head = amount;
    while head > 0 && c.joins_previous(head) && (part(head - 1) || link(head - 1)) {
        head -= 1;
    }
    head > 0
        && c.joins_previous(head)
        && (c.lexeme(head - 1).is_alnum() || matches!(c.punct(head - 1), Some('-' | '\u{2013}' | '\u{2014}')))
}

/// Whether the match, a move whose length starts it, gives way to
/// the range its own relation opens.
fn gives_way_to_range(c: &Ctx<'_>) -> bool {
    (c.start..c.end).any(|i| opens_a_range(c.word(i))) && stands_under_a_word(c, c.start)
}

/// Whether the match starts inside a vague amount under a head, behind
/// its article: `few hours after 5pm` of `up to a few hours after 5pm`,
/// `couple of hours after today` of `within a couple of hours after
/// today to Friday`. The head takes the whole amount and leaves the
/// move unread, so the rest of it is no move either, or the head would
/// be lost.
pub(super) fn leaves_its_article(c: &Ctx<'_>) -> bool {
    matches!(c.word(c.start), "few" | "couple" | "paar" | "par")
        && c.before().filter(|&b| matches!(c.word(b), "a" | "een" | "un")).is_some_and(|article| {
            let lead = head_words(&Ctx { start: article, ..*c });
            matches!(lead.last(), Some(&("than" | "dan" | "de")))
                || comparison_cue(&lead).is_some()
                || length_stands_alone(c, article)
        })
}

/// The first word of the amount that ends at lexeme `amount`: its
/// earlier amount words and their links belong to it (`twenty` of
/// `twenty five`, `dos y` of `dos y media`).
fn amount_start(c: &Ctx<'_>, amount: usize) -> usize {
    let mut head = amount;
    while head > 0 && (is_amount_word(c, head - 1) || matches!(c.word(head - 1), "and" | "y" | "en")) {
        head -= 1;
    }
    head
}

/// Whether a head holds the length whose amount starts at lexeme
/// `head`, so that the length is no move: a comparison head (`más de 3
/// días después del lunes hasta el viernes`), one of the shared table
/// (`a maximum of`, the Dutch caps `maximaal`, `hooguit`, `ten minste`),
/// or a head a length stands alone under.
fn held_by_a_head(c: &Ctx<'_>, head: usize) -> bool {
    const HEAD_WORDS: &[&str] = &[
        "de", "than", "dan", "more", "less", "fewer", "lower", "higher", "greater", "under", "below", "over", "above",
        "least", "most", "mas", "menos", "minimo", "maximo", "meer", "minder", "langer", "korter",
    ];
    head.checked_sub(1).is_some_and(|h| HEAD_WORDS.contains(&c.word(h)))
        || comparison_cue(&head_words(&Ctx { start: head, ..*c })).is_some()
        || length_stands_alone(c, head)
}

/// Whether the match starts inside a longer amount that a head holds,
/// at its last word: `five hours after today` of `max twenty five
/// hours after today to Friday`. The head keeps the whole length and
/// the range after it ([`starts_at_move_anchor`] asks the same head),
/// so the last word of the amount starts no move of its own.
fn starts_inside_a_held_amount(c: &Ctx<'_>) -> bool {
    let head = amount_start(c, c.start);
    head < c.start && held_by_a_head(c, head)
}

/// Whether a move from `point` stands before a range connector as it
/// stands alone. A range that would start at the move's own anchor day
/// forms nothing (`36 hours after today to tomorrow` is no range from
/// today). A move from a clock still leaves the range after it its
/// start (`3 hours after 5pm to 7pm`), and so does `from` a named day
/// (`24 hours from Monday to Friday`). The last word of an amount under
/// a head is no move (`max twenty five hours after today to Friday`).
pub(super) fn stands_before_a_range(c: &Ctx<'_>, point: &Point) -> bool {
    point.time == TimeOfDay::None
        && point.date.is_day()
        && point.shift.is_zero()
        && !length_stands_alone(c, c.start)
        && !starts_inside_a_held_amount(c)
        && !gives_way_to_range(c)
        && !(c.start..c.end).any(|i| range_keeps_named_day(c.word(i), point.date))
}

/// Whether the match's first bound is the anchor of a move right
/// before it: `<amount> <unit> after|before|from <day> to ...`, and
/// the Spanish and Dutch spellings of the same shape (`36 horas
/// después de hoy a mañana`, `36 uur na vandaag tot morgen`). Such a
/// range would start at the day the move starts from, not at the
/// moved point, so it forms nothing and the moved point and the end
/// bound read on their own.
///
/// The first bound is found after any range opener the match itself
/// consumed (`from`, `desde`, `a partir de`): that opener is the
/// move's relation in `36 hours from today to tomorrow`, so looking
/// only before the match would see the unit instead.
pub(super) fn starts_at_move_anchor(c: &Ctx<'_>, a: &Value) -> bool {
    // Only a plain day can be the anchor: a bound that is itself
    // moved (`2 days ago` in `3 hours before 2 days ago to
    // yesterday`) keeps the range reading it has.
    let Some(anchor) = plain(c, a).filter(|p| p.shift.is_zero() && p.time == TimeOfDay::None && p.date.is_day()) else {
        return false;
    };
    // A `desde` range is no anchor: a Spanish `desde` move gives
    // way to the range after its point by design, so the range the
    // match opens with `desde` keeps its reading beside the length.
    if c.word(c.start) == "desde" {
        return false;
    }
    let bound = if c.start + 2 < c.lexed.len()
        && c.word(c.start) == "a"
        && c.word(c.start + 1) == "partir"
        && matches!(c.word(c.start + 2), "de" | "del")
    {
        c.start + 3
    } else if matches!(
        c.word(c.start),
        "from" | "between" | "de" | "del" | "desde" | "entre" | "van" | "vanaf" | "tussen"
    ) {
        c.start + 1
    } else {
        c.start
    };
    let Some(mut relation) = bound.checked_sub(1) else { return false };
    // The Spanish link after the relation (`después de hoy`), and
    // the `a partir de` relation it may close.
    let mut relation_start = relation;
    if matches!(c.word(relation), "de" | "del") {
        let Some(prev) = relation.checked_sub(1) else { return false };
        relation = prev;
        relation_start = prev;
        if c.word(relation) == "partir" {
            let Some(a_word) = relation.checked_sub(1).filter(|&i| c.word(i) == "a") else { return false };
            relation_start = a_word;
        }
    }
    if c.word(relation) != "partir"
        && !matches!(
            c.word(relation),
            "after" | "before" | "from" | "despues" | "antes" | "desde" | "na" | "voor" | "vanaf"
        )
    {
        return false;
    }
    if range_keeps_named_day(c.word(relation), anchor.date) {
        return false;
    }
    let Some(unit) = relation_start.checked_sub(1) else { return false };
    // A glued amount and letter may share one lexeme (`36h`).
    let raw = c.raw(unit);
    let glued = raw.len() > 1
        && raw.bytes().next().is_some_and(|b| b.is_ascii_digit())
        && matches!(raw.bytes().last(), Some(b'h' | b'H' | b'd' | b'D' | b'w' | b'W' | b'y' | b'Y'));
    // A letter is a unit only where its language reads one: English
    // glued to its figure (`36h`), Spanish the hour (`36 h`), Dutch
    // none. No move stands at `36 h after today`, `1,5 d después de
    // hoy` or `36h na vandaag`, so the range after it keeps its reading.
    if matches!(c.word(unit), "h" | "d" | "w" | "y")
        && match c.word(relation) {
            "after" | "before" | "from" => !c.lexeme(unit).glued,
            "na" | "voor" | "vanaf" => true,
            _ => c.word(unit) != "h",
        }
    {
        return false;
    }
    let (class, amount) = if glued {
        let letter = raw[raw.len() - 1..].to_ascii_lowercase();
        let Some(class) = unit_class(&letter) else { return false };
        (class, unit)
    } else {
        let Some(class) = unit_class(c.word(unit)) else { return false };
        let Some(mut amount) = unit.checked_sub(1) else { return false };
        // The link of a couple (`a couple of hours`, `un par de horas`).
        if matches!(c.word(amount), "of" | "de") {
            let Some(prev) = amount.checked_sub(1) else { return false };
            amount = prev;
        }
        (class, amount)
    };
    if !is_amount_word(c, amount) {
        return false;
    }
    // An amount glued after a colon is the minutes of a clock
    // (`om 14:30 uur`), not a length's amount.
    if c.text[..c.lexeme(amount).start as usize].ends_with(':') {
        return false;
    }
    if !(amount + 1..=bound).all(|i| c.joins_previous(i)) {
        return false;
    }
    // A head before the length keeps it as a duration beside the range
    // from the anchor day, as it always has, and so does any word
    // before a length whose relation opens a range of its own.
    if held_by_a_head(c, amount_start(c, amount)) || (opens_a_range(c.word(relation)) && stands_under_a_word(c, amount))
    {
        return false;
    }
    // Only a move the day-range reading cannot take as its start is
    // guarded: a clock length, or a fraction of a day or a week. A
    // whole calendar length (`3 months after tomorrow until next
    // friday`) keeps the arbitration it has.
    let decimal_amount =
        c.lexeme(amount).kind == Kind::Numeral && c.raw(amount).bytes().any(|b| b == b'.' || b == b',');
    let fractional = class == UnitClass::DayWeek
        && (decimal_amount
            || is_fraction_word(c.word(amount))
            || amount.checked_sub(1).is_some_and(|w| is_fraction_word(c.word(w))));
    class == UnitClass::Clock || fractional
}
