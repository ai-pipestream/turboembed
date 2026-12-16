use super::*;
use crate::lang::es::{
    self,
    time::{PART, SPANISH_TIMES},
};

use crate::engine::Grammar;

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

/// A day first and a month second in digits, `27/11`; the other way
/// round only when the second cannot be a month, `11/27`.
pub(super) fn b_dm(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if term(&v[0]).0 == 0 || term(&v[1]).0 == 0 {
        return None;
    }
    en::b_md_slash(&[v[1], v[0]], c)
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

/// `abril de 2017`, `abril 2017`; two digits only after a word, as in
/// `abril del 87`.
pub(super) fn month_year(c: &Ctx<'_>, month: &Value, year: &Value, said: bool) -> Option<Value> {
    if term(year).1 & SHORT != 0 && !said {
        return None;
    }
    emit_date(c, en::cal(year_ref(year), term(month).0, 0, 0)?)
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

/// In `la semana de mañana`, tomorrow may fall in another week.
/// Leave the date or name after `de` or `del` to its own rule.
pub(super) fn b_period_the(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if c.after().is_some_and(|a| matches!(c.word(a), "de" | "del") && c.joins_previous(a)) {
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
    nth_part(c, &v[0], &v[1], en::year_of(c, v.last()?)?)
}

/// `1º trimestre 2020`, `1º trimestre-2019`.
pub(super) fn b_nth_part_year(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    nth_part(c, &v[0], &v[1], en::full_year(v.last()?)?)
}

/// `el primer trimestre del año`, `2º semestre`: of no year said.
pub(super) fn b_nth_part_the_year(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let year = if term(&v[1]).0 == words::unit(words::MONTH_U, 6) { YearRef::Rel(0) } else { YearRef::Any };
    nth_part(c, &v[0], &v[1], year)
}

/// `segundo semestre` and `primer trimestre` of no year said, with or
/// without the article. Before `de` or `del` a quarter is part of what
/// follows, which longer rules read.
pub(super) fn b_nth_part_alone(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let quarter = term(&v[1]).0 == words::unit(words::MONTH_U, 3);
    let continues = c.after().is_some_and(|a| matches!(c.word(a), "de" | "del"));
    if quarter && continues {
        return None;
    }
    b_nth_part_the_year(v, c)
}

/// Whether a Spanish ordinal heads a period: `el 1º trimestre`.
pub(super) fn heads_es_period(c: &Ctx<'_>) -> bool {
    en::heads_period(c, crate::lang::es::SPANISH_TIMES.lexicon(), UNIT, &["siglo", "siglos"])
}

/// A quarter or a half of a year, by its ordinal.
pub(super) fn nth_part(c: &Ctx<'_>, ord: &Value, unit: &Value, year: YearRef) -> Option<Value> {
    let n = i64::from(en::nth(ord)?);
    match term(unit) {
        (u, 0) if u == words::unit(words::MONTH_U, 3) && (1..=4).contains(&n) => en::quarter(c, year, n),
        (u, 0) if u == words::unit(words::MONTH_U, 6) && (1..=2).contains(&n) => {
            emit_date(c, DateSpec::Half { year, half: n as u8 })
        }
        _ => None,
    }
}

/// `década de 1990`, `década del 90`: four digits, or two after `del`.
/// Two after `de` stay apart, as in `una década de 10 años`.
pub(super) fn b_decade_of(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let year = v.last()?;
    match dig_len(year) {
        4 => en::b_decade(&[*year], c),
        2 if c.word(c.end - 2) == "del" => en::b_decade(&[*year], c),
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

/// `los años noventa`, `los años 90`, `los años 00`: a ten in words, or
/// two written digits read as `the 90s` and `the 00s` are. The teens that
/// are round tens are words too, `los años veinte`, `los años diez`; any
/// other teen names no decade.
pub(super) fn b_years_tens(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let tens = v.last()?;
    let n = term(tens).0;
    match dig_len(tens) {
        0 => (n % 10 == 0 && (10..100).contains(&n))
            .then(|| emit_date(c, DateSpec::Decade { year: YearRef::Short(n as u8) }))?,
        2 => en::b_decade(&[*tens], c),
        _ => None,
    }
}

/// `los noventa`, `los 90`, `los veinte`: a round ten from twenty with
/// only its article reads as the decade where the text ends or
/// punctuation follows it. Anything else after it may be what it counts
/// (`los noventa días`, `los 90 minutos`, `los noventa libros`) or the
/// rest of a larger number (`los noventa y dos`, `los noventa mil`), and
/// `los diez` is far more often a count than the 2010s. The start of a
/// range whose end is such a decade reads the same: `desde los ochenta
/// hasta los noventa`, `entre los 80 y los 90`.
pub(super) fn b_bare_tens(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let ends = phrase_ends(c, c.end) || bare_range_start(c);
    let digits = c.lexeme(c.end - 1).kind != Kind::Numeral || dig_len(v.last()?) == 2;
    (ends && digits && term(v.last()?).0 >= 20).then(|| b_years_tens(v, c))?
}

/// Whether the text ends at lexeme `i` or punctuation that closes a
/// phrase stands there.
fn phrase_ends(c: &Ctx<'_>, i: usize) -> bool {
    i >= c.lexed.len()
        || c.lexeme(i).kind == Kind::Punct && matches!(c.raw(i), "." | "," | ";" | ":" | "?" | "!" | ")" | "]")
}

/// Whether the match opens a range to a decade: `desde` or `de` before
/// it and `hasta` or `a` after it, or `entre` and `y`, then `los años`
/// and a round ten, or `los` and a round ten from twenty that ends the
/// phrase.
fn bare_range_start(c: &Ctx<'_>) -> bool {
    let (Some(b), Some(a)) = (c.before(), c.after()) else { return false };
    let joined = matches!((c.word(b), c.word(a)), ("desde" | "de", "hasta" | "a") | ("entre", "y"));
    let ten = |i: usize| i < c.lexed.len() && round_ten(c, i);
    let decade = |i: usize| ten(i) && phrase_ends(c, i + 1) || matches!(c.word(i), "anos" | "años") && ten(i + 1);
    joined && a + 2 < c.lexed.len() && c.word(a + 1) == "los" && decade(a + 2)
}

/// Whether lexeme `i` is a round ten from twenty, in words or two digits.
fn round_ten(c: &Ctx<'_>, i: usize) -> bool {
    match c.lexeme(i).kind {
        Kind::Numeral => matches!(c.raw(i).as_bytes(), [b'2'..=b'9', b'0']),
        _ => matches!(
            c.word(i),
            "veinte" | "treinta" | "cuarenta" | "cincuenta" | "sesenta" | "setenta" | "ochenta" | "noventa"
        ),
    }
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

/// `la próxima navidad`, `el pasado viernes santo`: the holiday's next
/// or last date. A year said after the holiday names it (`la próxima
/// navidad de 2027` is Christmas 2027): there the relative word joins
/// the mention and moves nothing.
pub(super) fn b_holiday_near(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    match crate::lang::en::time::date_of(c, &v[1])? {
        DateSpec::Holiday { year: YearRef::Any, .. } => en::b_holiday_near(v, c),
        dated @ DateSpec::Holiday { .. } if matches!(term(&v[0]).1, rel::NEXT | rel::LAST) => emit_date(c, dated),
        _ => None,
    }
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

/// A day of the month said with an ordinal: `primero`, `1º`. An ordinal
/// that heads a period unit is never the day (`el 1º trimestre`), and a
/// feminine ordinal is an ellipsis (`la primera [semana] de julio`), never
/// the day either. Every Spanish ordinal carries its gender on its last
/// word, folded: feminine ends in `a` (`primera`, `1ª`), masculine in `o`,
/// `os` or `er` (`primero`, `primer`, `1º`).
pub(super) fn b_mday_ordinal(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (!heads_es_period(c) && !c.word(c.end - 1).ends_with('a')).then(|| en::b_mday_ordinal(v, c))?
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
