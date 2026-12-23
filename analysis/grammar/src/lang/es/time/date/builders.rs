use super::*;
use crate::lang::es::{
    self,
    time::{PART, SPANISH_TIMES},
};

use crate::engine::Grammar;

mod decades;
pub(super) use decades::*;

/// A relative word made up by a phrase: `que viene` is `next`.
pub(super) const NEXT: Value = Value::Term { value: 1, flags: rel::NEXT };
/// `este pasado`: the most recent.
pub(super) const PAST: Value = Value::Term { value: -1, flags: rel::PAST };
/// `este próximo`: the coming one.
pub(super) const UPCOMING: Value = Value::Term { value: 1, flags: rel::UPCOMING };

pub(super) fn b_next_business_day(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if term(v.last()?) != (words::unit(words::BUSINESS_DAY, 1), 0) {
        return None;
    }
    // A shifted today resolves alone and then fails every rule that asks
    // for a date (`a las 3 de la tarde`, `por la mañana`). This is that date.
    emit_date(c, DateSpec::NextBusinessDay)
}

/// Only a day word, a part of the day or a number keeps the reference
/// day after `de` or `del`. A holiday or calendar name has its own date.
fn day_continuation(c: &Ctx<'_>, mut i: usize) -> bool {
    if !c.joins_previous(i) {
        return false;
    }
    if matches!(c.word(i), "el" | "la" | "los" | "las" | "un" | "una" | "unos" | "unas") {
        i += 1;
        if !c.joins_previous(i) {
            return false;
        }
    }
    c.lexeme(i).kind == Kind::Numeral
        || SPANISH_TIMES.lexicon().lookup(c.word(i)).iter().any(|e| {
            matches!(e.dim, DAYWORD | PART | es::DOZEN | es::FRAC_WORD | es::VULGAR)
                || matches!(e.dim, es::UNIT | es::TEEN | es::TENS | es::HUNDREDS | es::SCALE)
                || matches!(e.dim, es::ORD_WORD | es::ORD_TENS | es::ORD_HUND | es::ORD_SCALE)
        })
}

/// `el día` and `del día`: today. Before a number (`el día 15`, `el día
/// quince`) the words name a day of the month, which `dom_el_dia` reads,
/// never today. Before `de` or `del` and a holiday or calendar name they
/// are that name's day, not today.
pub(super) fn b_the_day(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if term(v.last()?) != (words::unit(words::DAY, 1), 0) || c.after().is_some_and(|i| number_at(c, i)) {
        return None;
    }
    if let Some(a) = c.after()
        && matches!(c.word(a), "de" | "del")
        && c.joins_previous(a)
        && !day_continuation(c, a + 1)
    {
        return None;
    }
    en::day_rel(c, 0)
}

/// Whether lexeme `i` can start a day of the month: one or two digits
/// from 1 to 31, bare or with an ordinal ending (`1º`, `2do`), or a
/// spelled number from `uno` to `treinta` or `primero` to `trigésimo`,
/// as `MDAY` reads them. A clock (`el día 15:00`), a
/// glued unit (`15km`), `015`, `0`, `32`, `cero`, `cuarenta`, and words
/// that only look like numbers (`a`, `o`, `no`, `actual`, `menos`) name
/// no day, so `el día` before them is still today.
fn number_at(c: &Ctx<'_>, i: usize) -> bool {
    const DAY_WORDS: [crate::engine::Dim; 5] = [es::UNIT, es::TEEN, es::TENS, es::ORD_WORD, es::ORD_TENS];
    let lexicon = SPANISH_TIMES.lexicon();
    match c.lexeme(i).kind {
        Kind::Numeral => {
            let raw = c.raw(i);
            let day = raw.len() <= 2 && raw.parse::<u8>().is_ok_and(|d| (1..=31).contains(&d));
            let next = Some(i + 1).filter(|&j| j < c.lexed.len() && c.lexeme(j).glued);
            day && next.is_none_or(|j| match c.lexeme(j).kind {
                Kind::Punct => !c.is_punct(j, ':'),
                _ => lexicon.lookup(c.word(j)).iter().any(|e| e.dim == es::ORD_SUFFIX),
            })
        }
        Kind::Word => {
            lexicon.lookup(c.word(i)).iter().any(|e| DAY_WORDS.contains(&e.dim) && (1..=31).contains(&e.value))
        }
        Kind::Punct => false,
    }
}

/// An abbreviation with its period: `sept.`, `sáb.`.
pub(super) fn b_abbr_dot(v: &[Value], _: &Ctx<'_>) -> Option<Value> {
    (term(&v[0]).1 & ABBR != 0).then_some(v[0])
}

/// `abril de 2017`, `abril 2017`; two digits only after a word, as in
/// `abril del 87`.
pub(super) fn month_year(c: &Ctx<'_>, month: &Value, year: &Value, said: bool) -> Option<Value> {
    if term(year).1 & SHORT != 0 && !said {
        return None;
    }
    emit_date(c, en::cal(year_ref(year), term(month).0, 0, 0)?)
}

/// `2 de julio de 2010`, `2 de julio 2010`, `28 de febrero en 2032`:
/// the day-month-year path takes a bare short year no more than
/// `month_year` does, so `2 de julio 10 kg` leaves `10` to its own
/// quantity. A short year said with a word still reads, as in
/// `2 de julio de 10`.
pub(super) fn md_year(c: &Ctx<'_>, v: &[Value], said: bool) -> Option<Value> {
    if term(v.last()?).1 & SHORT != 0 && !said {
        return None;
    }
    en::b_md_year(v, c)
}

/// `28 de febrero-2032`: a glued year after a day and month, a full
/// year only, as `b_month_sep_year` takes after the month alone.
pub(super) fn md_sep_year(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::full_year(v.last()?)?;
    en::b_md_year(v, c)
}

/// `el lunes pasado`: the relative word after the weekday.
pub(super) fn b_wd_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::b_wd_rel(&[v[1], v[0]], c)
}

pub(super) fn b_wd_next(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::b_wd_rel(&[NEXT, v[0]], c)
}

pub(super) fn b_wd_past(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::b_wd_this_rel(&[PAST, *v.last()?], c)
}

pub(super) fn b_wd_upcoming(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::b_wd_this_rel(&[UPCOMING, *v.last()?], c)
}

/// `este pasado miércoles`, `este próximo viernes`: the most recent or
/// the coming one.
pub(super) fn b_wd_this_rel(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    match term(&v[0]).1 {
        rel::LAST => b_wd_past(&v[1..], c),
        rel::NEXT => b_wd_upcoming(&v[1..], c),
        _ => None,
    }
}

/// `lunes de la próxima semana`, `lunes de la semana siguiente`: the
/// weekday first and the relative word last among the children.
pub(super) fn b_wd_of_week(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let rel = v.last()?;
    if !matches!(term(rel).1, rel::THIS | rel::NEXT | rel::LAST) {
        return None;
    }
    en::b_wd_of_week(&[v[0], *rel], c)
}

pub(super) fn b_wd_of_week_next(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::b_wd_of_week(&[v[0], NEXT], c)
}

/// `la semana anterior - lunes`.
pub(super) fn b_week_wd(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::b_week_wd(&[v[0], *v.last()?], c)
}

/// `la semana pasada`, `el mes que viene`, `el trimestre actual`.
pub(super) fn b_period_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::b_period_rel(&[v[1], v[0]], c)
}

pub(super) fn b_period_next(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::b_period_rel(&[NEXT, v[0]], c)
}

fn reference_period(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if !matches!(en::unit_grain(v.first()?)?, TimeGrain::Year | TimeGrain::Month | TimeGrain::Week) {
        return None;
    }
    en::b_period_the(v, c)
}

/// Whether the numeral at `a` numbers the unit first in `v`, as the
/// English `numbers_the_unit` asks: a week number a year has (`semana
/// 31`, read by `b_week_n` within two figures) or a year as `año` takes
/// one (`año 2008`, a full year of four figures). No rule numbers a
/// month, so no numeral names `mes`.
fn numbers_the_unit(v: &[Value], c: &Ctx<'_>, a: usize) -> bool {
    if c.lexeme(a).kind != Kind::Numeral {
        return false;
    }
    let word = c.word(a);
    if c.word(c.start) == "quincena" {
        return false;
    }
    match v.first().and_then(en::unit_grain) {
        Some(TimeGrain::Week) => word.len() <= 2 && word.parse::<u8>().is_ok_and(|n| (1..=53).contains(&n)),
        Some(TimeGrain::Year) => word.len() == 4 && word.parse::<i64>().is_ok_and(|n| (1000..3000).contains(&n)),
        _ => false,
    }
}

/// In `la semana de mañana`, tomorrow may fall in another week.
/// Leave the date or name after `de` or `del` to its own rule. `después`
/// and a number that numbers the unit go on naming it too, unless the
/// number opens a moved date beside the current period.
pub(super) fn b_period_the(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if c.after().is_some_and(|a| {
        // The lexer folds accents, so `después` reads as `despues`.
        (matches!(c.word(a), "de" | "del" | "despues")
            || numbers_the_unit(v, c, a) && !en::opens_moved_date(c, a, &crate::lang::es::time::SPANISH_TIMES, DT, DUR))
            && c.joins_previous(a)
    }) {
        return None;
    }
    reference_period(v, c)
}

/// `la semana de hoy`, `el mes de hoy`, `el año de hoy` name the current
/// period. In `de hoy al viernes`, the range begins today.
pub(super) fn b_period_the_of_today(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if !matches!(c.word(c.before()?), "el" | "la" | "del")
        || !c.joins_previous(c.start)
        || c.after().is_some_and(|a| matches!(c.word(a), "a" | "al" | "hasta" | "-" | "~") && c.joins_previous(a))
    {
        return None;
    }
    reference_period(v, c)
}

/// `el día 15`, `del día 15`: a day of an open month. After `desde` or
/// `hasta` it is no bound, as `desde el 15` is not: the month is missing.
pub(super) fn b_dom_the_day(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if c.before().is_some_and(|i| matches!(c.word(i), "desde" | "hasta")) {
        return None;
    }
    en::b_dom(v, c)
}

/// `el día anterior`, `el día siguiente`.
pub(super) fn b_day_rel(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (n, kind) = term(v.last()?);
    if term(&v[0]).0 != words::unit(words::DAY, 1) || !matches!(kind, rel::NEXT | rel::LAST) {
        return None;
    }
    en::day_rel(c, n as i16)
}

/// `semana 3`: that week of the year, unless the number opens a moved
/// date (`la semana 3 días después de hoy`).
pub(super) fn b_week_number(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::week_number(v, c, &crate::lang::es::time::SPANISH_TIMES, DT, DUR)
}

/// `semana 27 del año pasado`.
pub(super) fn b_week_n_of(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::b_week_n(&[v[0], *v.last()?], c)
}

/// `la primera semana de 2015`.
pub(super) fn b_nth_week(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::b_nth_week(&[v[0], *v.last()?], c)
}

/// `el primer trimestre de 2017`, `el segundo semestre de 2019`.
pub(super) fn b_nth_part_of(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    nth_part(c, &v[0], &v[1], en::year_of(c, v.last()?)?, false)
}

/// `1º trimestre 2020`, `1º trimestre-2019`.
pub(super) fn b_nth_part_year(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    nth_part(c, &v[0], &v[1], en::full_year(v.last()?)?, false)
}

/// `el primer trimestre del año`, `2º semestre`: of no year said.
pub(super) fn b_nth_part_the_year(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let year = if term(&v[1]).0 == words::unit(words::MONTH_U, 6) { YearRef::Rel(0) } else { YearRef::Any };
    nth_part(c, &v[0], &v[1], year, false)
}

/// `segundo semestre` and `primer trimestre` of no year said, with or
/// without the article. Before `de` or `del` a quarter is part of what
/// follows, which longer rules read. A bare half names the next one, as
/// a bare quarter does.
pub(super) fn b_nth_part_alone(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let quarter = term(&v[1]).0 == words::unit(words::MONTH_U, 3);
    let continues = c.after().is_some_and(|a| matches!(c.word(a), "de" | "del"));
    if quarter && continues {
        return None;
    }
    nth_part(c, &v[0], &v[1], YearRef::Any, true)
}

/// Whether a Spanish ordinal heads a period: `el 1º trimestre`.
pub(super) fn heads_es_period(c: &Ctx<'_>) -> bool {
    en::heads_period(c, crate::lang::es::SPANISH_TIMES.lexicon(), UNIT, &["siglo", "siglos"])
}

/// A quarter or a half of a year, by its ordinal. A bare half names
/// the nearest one that has not ended.
pub(super) fn nth_part(c: &Ctx<'_>, ord: &Value, unit: &Value, year: YearRef, nearest: bool) -> Option<Value> {
    let n = i64::from(en::nth(ord)?);
    match term(unit) {
        (u, 0) if u == words::unit(words::MONTH_U, 3) && (1..=4).contains(&n) => en::quarter(c, year, n),
        (u, 0) if u == words::unit(words::MONTH_U, 6) && (1..=2).contains(&n) => {
            emit_date(c, DateSpec::Half { year, half: n as u8, nearest })
        }
        _ => None,
    }
}

/// The `n`th century, as `siglo` counts them from the first.
fn century(c: &Ctx<'_>, n: i64) -> Option<Value> {
    (1..=30).contains(&n).then(|| emit_date(c, DateSpec::Century { n: n as u8 }))?
}

/// `siglo XXI`, `siglo xxi`: a Roman numeral in one case. `Xxi` is no
/// numeral.
pub(super) fn b_century_roman(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let raw = c.raw(c.end - 1);
    let one_case = raw.bytes().all(|b| b.is_ascii_uppercase()) || raw.bytes().all(|b| b.is_ascii_lowercase());
    one_case.then(|| century(c, term(v.last()?).0))?
}

/// `el próximo siglo`, `este mes`. Before a number the number reads with
/// `siglo` instead: `el próximo siglo XXI`, `el próximo siglo veintiuno`
/// and `el próximo siglo vigésimo primero` are the 21st century, and
/// `el próximo siglo 31`, `XXXI` or `xxxi` reads nothing. `un` and `una`
/// there are articles, and `Xxi`, `CIVIL` and `XIIII` are no numerals, as
/// in `b_century_roman`: `el próximo siglo una nueva era` is the next
/// century.
pub(super) fn b_period_rel(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    use crate::lang::es::{ORD_HUND, ORD_SCALE, ORD_TENS, ORD_WORD, counts};
    let numbered = |a: usize| {
        let (w, raw) = (c.word(a), c.raw(a));
        // `mi` and `di` are words before they are numerals.
        let roman = roman_numeral(raw) && !matches!(w, "mi" | "di");
        let ordinal = [ORD_WORD, ORD_TENS, ORD_HUND, ORD_SCALE].iter().any(|&d| number_word(c, a, d));
        roman || ordinal || (counts(c, a) && !matches!(w, "un" | "una"))
    };
    if term(v.last()?).0 == words::unit(words::YEAR, 100) && c.after().is_some_and(numbered) {
        return None;
    }
    en::b_period_rel(v, c)
}

/// `el fin de semana de la semana que viene`: the weekend of the week
/// the period names, one mention. Only a relative week qualifies: a dated
/// week, Holy Week or a holiday's week names no weekend here, and the
/// bare-weekend guard refuses the fallback. Neither does a bare `la
/// semana`, which the next word may name (`la semana grande`), nor a week
/// that what follows places: `la semana anterior a la boda`, `la última
/// semana de julio`. A relative word that heads the weekend keeps it.
pub(super) fn b_weekend_of_week(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let DateSpec::Rel { grain: TimeGrain::Week, n } = crate::lang::en::time::date_of(c, v.last()?)? else {
        return None;
    };
    let week = [c.word(c.end - 2), c.word(c.end - 1)];
    let next = c.after().filter(|&a| c.joins_previous(a)).map(|a| c.word(a));
    let has = |w: &str| week.contains(&w);
    let placed = match next {
        Some("de" | "del") => has("anterior") || has("siguiente") || has("ultima"),
        Some("a" | "al") => has("anterior") || has("siguiente"),
        _ => false,
    };
    if week == ["la", "semana"] || placed || relative_heads(c) {
        return None;
    }
    emit_date(c, DateSpec::Rel { grain: TimeGrain::Weekend, n })
}

/// Whether `raw` is written as a Roman numeral, all in one case and as
/// the subtractive rule spells its value: `XXXI` and `cd` are, `CIVIL`,
/// `XIIII`, `IL` and `Xxi` are not.
fn roman_numeral(raw: &str) -> bool {
    const PLACES: [[&str; 9]; 3] = [
        ["DCCC", "DCC", "CCC", "DC", "CC", "CD", "CM", "C", "D"],
        ["LXXX", "LXX", "XXX", "LX", "XX", "XL", "XC", "X", "L"],
        ["VIII", "VII", "III", "VI", "II", "IV", "IX", "I", "V"],
    ];
    let one_case = raw.bytes().all(|b| b.is_ascii_uppercase()) || raw.bytes().all(|b| b.is_ascii_lowercase());
    let upper = raw.to_ascii_uppercase();
    let mut rest = upper.as_str();
    for _ in 0..3 {
        rest = rest.strip_prefix('M').unwrap_or(rest);
    }
    // Each place is written once, as the longest of its nine forms.
    for place in PLACES {
        rest = place.iter().find_map(|form| rest.strip_prefix(form)).unwrap_or(rest);
    }
    one_case && !raw.is_empty() && rest.is_empty()
}

/// `siglo 21`, without a leading zero.
pub(super) fn b_century_digits(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let n = v.last()?;
    (dig_len(n) <= 2 && !dig_zero(n)).then(|| century(c, term(n).0))?
}

/// Whether lexeme `i` is a Spanish number word of the number grammar's
/// `dim`, as `uno` is a unit and `primero` an ordinal word.
fn number_word(c: &Ctx<'_>, i: usize, dim: crate::engine::Dim) -> bool {
    crate::lang::es::SPANISH.lexicon().lookup(c.word(i)).iter().any(|e| e.dim == dim)
}

/// `siglo veintiuno`.
pub(super) fn b_century_spelled(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    // `siglo treinta y uno`: `treinta` alone is only the head of the
    // number, which the longer match reads whole. A `y` before anything
    // but a unit joins another mention: `siglo veinte y el siglo XXI`.
    // `dos` before `mil` is the same head: `siglo dos mil` is no
    // century. `un` or `una` before a noun is the article, not the
    // first century: `siglo un cambio`, `siglo una gran guerra`.
    let after = c.after();
    let joins_unit = after
        .is_some_and(|i| c.word(i) == "y" && i + 1 < c.lexed.len() && number_word(c, i + 1, crate::lang::es::UNIT));
    let scale_head = after.is_some_and(|i| c.word(i) == "mil");
    let article = c.end - c.start == 2
        && matches!(c.word(c.end - 1), "un" | "una")
        && after.is_some_and(|i| c.lexeme(i).kind == Kind::Word);
    (!joins_unit && !scale_head && !article).then(|| century(c, en::spelled(v.last()?)?))?
}

/// `siglo vigésimo primero`, read whole: `siglo trigésimo` before
/// `primero` is only the head of the 31st, so it reads as nothing.
pub(super) fn b_century_ord(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let head = c.after().is_some_and(|i| number_word(c, i, crate::lang::es::ORD_WORD));
    (!head).then(|| en::b_century(v, c))?
}

/// `el 21º siglo`: an ordinal in digits before `siglo`. A spelled one
/// before it may be the tail of a longer ordinal (`vigésimo primer siglo`).
pub(super) fn b_ord_century(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (c.lexeme(c.start).kind == Kind::Numeral).then(|| en::b_century(v, c))?
}

/// The kind of year a word names: `fiscal`, `escolar`; `calendario` is
/// the plain year.
pub(super) fn year_kind(c: &Ctx<'_>) -> Option<Option<YearKind>> {
    (c.start..c.end).find_map(|i| match c.word(i) {
        "fiscal" => Some(Some(YearKind::Fiscal)),
        "escolar" => Some(Some(YearKind::School)),
        "calendario" => Some(None),
        _ => None,
    })
}

pub(super) fn other_year(c: &Ctx<'_>, year: YearRef) -> Option<Value> {
    match year_kind(c)? {
        Some(kind) => emit_date(c, DateSpec::OtherYear { kind, year }),
        None => emit_date(c, en::cal(year, 0, 0, 0)?),
    }
}

pub(super) fn b_other_year(_: &[Value], c: &Ctx<'_>) -> Option<Value> {
    other_year(c, YearRef::Any).filter(|_| year_kind(c) != Some(None))
}

/// `año fiscal 2008`, `año calendario 18`.
pub(super) fn b_other_year_n(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    other_year(c, year_ref(v.last()?))
}

/// `este año escolar`, `el último año fiscal`.
pub(super) fn b_rel_other_year(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (n, kind) = term(v.iter().find(|x| matches!(x, Value::Term { flags: 1..=6, .. }))?);
    if !matches!(kind, rel::THIS | rel::NEXT | rel::LAST) {
        return None;
    }
    match year_kind(c)? {
        Some(k) => emit_date(c, DateSpec::OtherYear { kind: k, year: YearRef::Rel(n as i16) }),
        None => emit_date(c, DateSpec::Rel { grain: TimeGrain::Year, n: n as i16 }),
    }
}

pub(super) fn b_holiday_of(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::b_holiday_of_year(&[v[0], *v.last()?], c)
}

/// `el día 21 de este mes`.
pub(super) fn b_day_this_month(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::b_rel_month_day(&[v[0], *v.last()?], c)
}

pub(super) fn b_season_the(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::b_season(&[*v.last()?], c)
}

pub(super) fn b_season_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::b_rel_season(&[v[1], v[0]], c)
}

/// `el 4.º`: an ordinal day in digits; `el primero` is more often the
/// first of something else.
pub(super) fn b_dom_ordinal(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (c.lexeme(c.start).kind == Kind::Numeral).then(|| en::b_dom_ordinal(v, c))?
}

/// A bare day of the month as the object of a move cue (`9 días después
/// de 15`): the next occurrence of the day anchors the move, as `9 days
/// after the 15th` does in English and `9 días después de el día 15`
/// does here. Only a genuine day number in the cue's object position
/// qualifies. A clock follower (`15:30`, `3 pm`, `3 y media`), a counted
/// length (`3 días`) or a month (`15 de agosto`) keeps its own reading,
/// and the day never stands alone as a mention (`después de 15` reads
/// nothing, like `after the 15th`).
pub(super) fn b_dom_after_cue(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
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
        // A minute, a meridiem, `y cuarto`/`y media` or `en punto` makes a
        // clock (`15:30`, `3 pm`, `3 a m`, `3 y cuarto`, `3 en punto`),
        // and a unit a counted length (`3 días`): no day anchor either
        // way. A day part or a month after `de` keeps its own reading
        // (`3 de la tarde`, `15 de agosto`).
        c.is_punct(a, ':')
            || matches!(w, "am" | "pm" | "a.m" | "a.m." | "p.m" | "p.m.")
            || next && matches!(w, "a" | "p") && c.word(a + 1) == "m"
            || next && w == "y" && matches!(c.word(a + 1), "cuarto" | "media" | "medio")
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

/// A day of the month said with an ordinal: `primero`, `1º`. An ordinal
/// that heads a period unit is never the day (`el 1º trimestre`), and a
/// feminine ordinal is an ellipsis (`la primera [semana] de julio`), never
/// the day either. Every Spanish ordinal carries its gender on its last
/// word, folded: feminine ends in `a` (`primera`, `1ª`), masculine in `o`,
/// `os` or `er` (`primero`, `primer`, `1º`).
pub(super) fn b_mday_ordinal(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (!heads_es_period(c) && !c.word(c.end - 1).ends_with('a') && !un_segundo(v, c)).then(|| en::b_mday_ordinal(v, c))?
}

/// Whether the match is `un segundo` or `un 2º`, the unit word after the
/// indefinite article: a length, never the 2nd, as `a second` is in
/// English. The article may stand directly before the word, be glued to
/// it by a dash (`un-segundo`, `un-2º`), or stand across one adjective
/// that sizes a length, spaced (`un solo segundo`) or dash-glued
/// (`un-solo-segundo`). The word `dia` after it in the same paragraph
/// names the day, and so does any other ordinal after `un` (`un primero
/// de agosto`).
fn un_segundo(v: &[Value], c: &Ctx<'_>) -> bool {
    let day_after = c.after().is_some_and(|n| c.word(n) == "dia" && c.joins_previous(n));
    if day_after || en::opens_day_range(c) || !v.first().is_some_and(|f| en::nth(f) == Some(2)) {
        return false;
    }
    let glued = |i: usize| c.lexeme(i).end == c.lexeme(i + 1).start;
    let article = |i: usize| c.word(i) == "un";
    let Some(p) = c.before().filter(|_| c.joins_previous(c.start)) else { return false };
    if article(p) {
        return true;
    }
    // A dash may glue the article to the word, also across one sizing
    // adjective, as `indefinite_before` reads `a-2nd` and `an-second`.
    if c.is_punct(p, '-') && glued(p) {
        let before_dash = p.checked_sub(1).filter(|&a| glued(a));
        return before_dash.is_some_and(|a| {
            article(a)
                || crate::lang::sizes_a_second(c.word(a))
                    && a.checked_sub(1).is_some_and(|b| {
                        c.is_punct(b, '-') && glued(b) && b.checked_sub(1).is_some_and(|d| article(d) && glued(d))
                    })
        });
    }
    crate::lang::sizes_a_second(c.word(p)) && p.checked_sub(1).is_some_and(|a| c.word(a) == "un" && c.joins_previous(p))
}

pub(super) fn hol(c: &Ctx<'_>, i: i64) -> Option<Value> {
    en::hol(c, i)
}

/// `semana santa`, `semana santa de 2027`: Holy Week, the eight days from
/// Palm Sunday through Easter Sunday. After `fin de` or `fines de` the
/// `semana` is the weekend's, and after a count or `cada` a week's.
pub(super) fn holy_week(c: &Ctx<'_>, year: YearRef) -> Option<Value> {
    if super::held_semana(c, c.start) {
        return None;
    }
    let holiday = crate::time::spec::Holiday::Easter { days: -7 };
    emit_date(c, DateSpec::HolidayDays { holiday, days: 8, year })
}

/// A day of the Easter cycle, `days` from Easter Sunday: `jueves santo`
/// is -3.
pub(super) fn easter(c: &Ctx<'_>, days: i8) -> Option<Value> {
    let holiday = crate::time::spec::Holiday::Easter { days };
    emit_date(c, DateSpec::Holiday { holiday, year: YearRef::Any })
}
