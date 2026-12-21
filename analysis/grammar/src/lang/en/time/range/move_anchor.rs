//! Whether a range would start at the anchor day of a move right
//! before it (#4558).

use super::*;

/// Whether the match's first bound is the anchor of a move right
/// before it: `<amount> <unit> after|before|from <day> to ...`, and
/// the Spanish and Dutch spellings of the same shape (`36 horas
/// después de hoy a mañana`, `36 uur na vandaag tot morgen`). Such a
/// range would start at the day the move starts from, not at the
/// moved point, so it forms nothing and the moved point and the end
/// bound read on their own.
pub(super) fn starts_at_move_anchor(c: &Ctx<'_>, a: &Value) -> bool {
    // Only a plain day can be the anchor: a bound that is itself
    // moved (`2 days ago` in `3 hours before 2 days ago to
    // yesterday`) keeps the range reading it has.
    if !plain(c, a).is_some_and(|p| p.shift.is_zero() && p.time == TimeOfDay::None && p.date.is_day()) {
        return false;
    }
    const UNITS: &[&str] = &[
        "second", "seconds", "minute", "minutes", "hour", "hours", "day", "days", "week", "weeks", "month", "months",
        "year", "years", "segundo", "segundos", "minuto", "minutos", "hora", "horas", "dia", "dias", "semana",
        "semanas", "mes", "meses", "ano", "anos", "seconde", "seconden", "minuut", "minuten", "uur", "uren", "dag",
        "dagen", "weken", "maand", "maanden", "jaar", "jaren",
    ];
    const AMOUNTS: &[&str] = &[
        "a",
        "an",
        "half",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
        "twenty",
        "thirty",
        "forty",
        "fifty",
        "sixty",
        "seventy",
        "eighty",
        "ninety",
        "hundred",
        "thousand",
        "dozen",
        "un",
        "una",
        "uno",
        "dos",
        "tres",
        "cuatro",
        "cinco",
        "seis",
        "siete",
        "ocho",
        "nueve",
        "diez",
        "medio",
        "media",
        "mitad",
        "een",
        "twee",
        "drie",
        "vier",
        "vijf",
        "zes",
        "zeven",
        "acht",
        "negen",
        "tien",
        "halve",
    ];
    if !c.joins_previous(c.start) {
        return false;
    }
    let Some(mut relation) = c.before() else { return false };
    // The Spanish link after the relation (`después de hoy`).
    if matches!(c.word(relation), "de" | "del") {
        let Some(prev) = relation.checked_sub(1) else { return false };
        relation = prev;
    }
    if !matches!(
        c.word(relation),
        "after" | "before" | "from" | "despues" | "antes" | "desde" | "na" | "voor" | "vanaf"
    ) {
        return false;
    }
    let Some(unit) = relation.checked_sub(1) else { return false };
    let Some(amount) = unit.checked_sub(1) else { return false };
    // A comparison head before the length (`más de 3 días después
    // del lunes hasta el viernes`) keeps the length as a duration
    // beside the range from the anchor day, as it always has.
    const HEAD_WORDS: &[&str] = &[
        "de", "than", "dan", "more", "less", "fewer", "lower", "higher", "greater", "under", "below", "over", "above",
        "least", "most", "mas", "menos", "minimo", "maximo", "meer", "minder", "langer", "korter",
    ];
    if amount.checked_sub(1).is_some_and(|head| HEAD_WORDS.contains(&c.word(head))) {
        return false;
    }
    // Only a move the day-range reading cannot take as its start is
    // guarded: a clock length, or a fraction of a day or a week. A
    // whole calendar length (`3 months after tomorrow until next
    // friday`) keeps the arbitration it has.
    const CLOCK_UNITS: &[&str] = &[
        "second", "seconds", "minute", "minutes", "hour", "hours", "segundo", "segundos", "minuto", "minutos", "hora",
        "horas", "seconde", "seconden", "minuut", "minuten", "uur", "uren",
    ];
    const FRACTION_WORDS: &[&str] = &["half", "halve", "medio", "media", "mitad"];
    let decimal_amount =
        c.lexeme(amount).kind == Kind::Numeral && c.raw(amount).bytes().any(|b| b == b'.' || b == b',');
    const DAY_WEEKS: &[&str] =
        &["day", "days", "week", "weeks", "dia", "dias", "semana", "semanas", "dag", "dagen", "weken"];
    let fractional = DAY_WEEKS.contains(&c.word(unit))
        && (decimal_amount
            || FRACTION_WORDS.contains(&c.word(amount))
            || amount.checked_sub(1).is_some_and(|w| FRACTION_WORDS.contains(&c.word(w))));
    (CLOCK_UNITS.contains(&c.word(unit)) || fractional)
        && UNITS.contains(&c.word(unit))
        && (c.lexeme(amount).kind == Kind::Numeral || AMOUNTS.contains(&c.word(amount)))
}
