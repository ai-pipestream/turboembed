use super::*;

/// Whether the word after a day and month in figures reads them as a
/// fraction of a length (`1/2 days`, `1/2 meses`), not a day: the units
/// a length is written in, in English, Spanish or Dutch, as the query
/// reads them.
fn is_frac_unit(word: &str) -> bool {
    is_frac_clock_unit(word) || is_frac_day_unit(word) || matches!(word, "business" | "working")
}

fn is_frac_clock_unit(word: &str) -> bool {
    matches!(
        word,
        "second"
            | "seconds"
            | "sec"
            | "secs"
            | "minute"
            | "minutes"
            | "min"
            | "mins"
            | "hour"
            | "hours"
            | "hr"
            | "hrs"
            | "segundo"
            | "segundos"
            | "minuto"
            | "minutos"
            | "hora"
            | "horas"
            | "seconde"
            | "seconden"
            | "minuut"
            | "minuten"
            | "uur"
            | "uren"
    )
}

fn is_frac_day_unit(word: &str) -> bool {
    matches!(
        word,
        "day"
            | "days"
            | "week"
            | "weeks"
            | "wk"
            | "wks"
            | "fortnight"
            | "fortnights"
            | "weekend"
            | "weekends"
            | "weekday"
            | "weekdays"
            | "month"
            | "months"
            | "year"
            | "years"
            | "yr"
            | "yrs"
            | "día"
            | "días"
            | "dia"
            | "dias"
            | "semana"
            | "semanas"
            | "quincena"
            | "quincenas"
            | "finde"
            | "findes"
            | "mes"
            | "meses"
            | "año"
            | "años"
            | "ano"
            | "anos"
            | "hábil"
            | "hábiles"
            | "habil"
            | "habiles"
            | "dag"
            | "dagen"
            | "werkdag"
            | "werkdagen"
            | "weken"
            | "maand"
            | "maanden"
            | "jaar"
            | "jaren"
    )
}

/// A day first and a month second in digits, `27/11`; the other way
/// round only when the second cannot be a month, `11/27`. A fraction of
/// a length (`1/2 days`) is no day.
pub(super) fn b_dm(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if term(&v[0]).0 == 0 || term(&v[1]).0 == 0 {
        return None;
    }
    if c.after().is_some_and(|a| is_frac_unit(c.word(a))) {
        return None;
    }
    en::b_md_slash(&[v[1], v[0]], c)
}

/// The two runs of a dotted day and month, `15.06`, which the lexer
/// reads as one numeral.
fn dot_parts(raw: &str) -> Option<(i64, i64)> {
    let (d, m) = raw.split_once('.')?;
    if d.is_empty()
        || d.len() > 2
        || m.is_empty()
        || m.len() > 2
        || !d.bytes().chain(m.bytes()).all(|b| b.is_ascii_digit())
    {
        return None;
    }
    Some((d.parse().ok()?, m.parse().ok()?))
}

/// Whether a dotted day and month is a percent instead (`6.05 por
/// ciento`, `6.05%`), which stays a quantity.
fn is_dot_percent(c: &Ctx<'_>) -> bool {
    c.after().is_some_and(|a| {
        if c.word(a) == "%" {
            return true;
        }
        if c.word(a) != "por" {
            return false;
        }
        let mut k = a + 1;
        while k < c.lexed.len() && c.lexeme(k).kind == Kind::Punct {
            k += 1;
        }
        k < c.lexed.len() && matches!(c.word(k), "ciento" | "cien")
    })
}

/// A day and a month written with a dot, `15.06`: day first, the other
/// way round only when the second cannot be a month, as with a slash.
/// The dots stand after a word that opens a date, or before a connector
/// or year particle that reads them (`del 15.06 al 31 de julio`, `15.06
/// de 2026`); anywhere else they are a decimal or a version, not a day.
pub(super) fn b_dot(_: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if is_dot_percent(c) {
        return None;
    }
    // An article stays out: after `las` the dots are a clock (`las
    // 15.06`) or nothing (`las 9.3`), never a day.
    let opens = c
        .before()
        .map(|p| c.word(p))
        .is_some_and(|b| matches!(b, "de" | "del" | "desde" | "hasta" | "entre" | "a" | "al"));
    let reads = c.after().is_some_and(|a| matches!(c.word(a), "a" | "al" | "hasta" | "-" | "~" | "de" | "del"));
    if !opens && !reads {
        return None;
    }
    let (d, m) = dot_parts(c.raw(c.start))?;
    if d == 0 || m == 0 {
        return None;
    }
    let (m, d) = if m > 12 { (d, m) } else { (m, d) };
    en::md(c, m, d)
}

/// A day of the month in digits, unless it is the second figure of a
/// slash date (`9` in `16/9 al 31 de julio`): a range starts on a day,
/// not inside a date. A dash keeps its days (`1-3 de julio`).
pub(super) fn b_mday_digits(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if c.start >= 2
        && c.lexeme(c.start).glued
        && c.lexeme(c.start - 1).glued
        && c.is_punct(c.start - 1, '/')
        && c.lexeme(c.start - 2).kind == Kind::Numeral
    {
        return None;
    }
    en::b_mday_digits(v, c)
}

/// With an explicit `de`, keep the whole date even when the calendar
/// cannot resolve it. Otherwise `31 de abril de 2026` becomes April 2026.
/// MDAY already bounds the day to 1..=31. Keep the spelled-day restriction
/// for ambiguous abbreviations such as `mar`.
pub(super) fn b_day_de_month(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (month, flags) = term(&v[2]);
    if flags & crate::lang::es::time::AMBIG != 0 && term(&v[0]).1 & crate::lang::en::time::SPELLED != 0 {
        return None;
    }
    let month = u8::try_from(month).ok()?;
    let day = u8::try_from(term(&v[0]).0).ok()?;
    emit_date(c, DateSpec::Cal { year: YearRef::Any, month, day, weekday: 0 })
}

/// `9 de 8 de 1971`, `17 del 11`: a month in digits after `de`.
pub(super) fn b_day_of_month_digits(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let m = en::small(v.last()?)?;
    ((1..=12).contains(&m)).then(|| en::md(c, m, term(&v[0]).0))?
}

/// `4-jul-95`: a day, a month name and a year of two or four digits.
pub(super) fn b_d_mon_y(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit_date(c, en::cal(en::numeric_year(&v[4])?, term(&v[2]).0, en::small(&v[0])?, 0)?)
}

/// `6-jul`, `30-sept`.
pub(super) fn b_d_mon(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::md(c, term(&v[2]).0, en::small(&v[0])?)
}
