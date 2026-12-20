use super::*;

/// `década de 1990`, `década del 90`: four digits, or two after `del`.
/// Two after `de` stay apart, as in `una década de 10 años`.
pub(in crate::lang) fn b_decade_of(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let year = v.last()?;
    match dig_len(year) {
        4 => en::b_decade(&[*year], c),
        2 if c.word(c.end - 2) == "del" => en::b_decade(&[*year], c),
        _ => None,
    }
}

/// `los años noventa`, `los años 90`, `los años 00`: a ten in words, or
/// two written digits read as `the 90s` and `the 00s` are. The teens that
/// are round tens are words too, `los años veinte`, `los años diez`; any
/// other teen names no decade.
pub(in crate::lang) fn b_years_tens(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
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
pub(in crate::lang) fn b_bare_tens(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let last = v.last()?;
    if dig_len(last) == 4 && c.start >= 4 && decade_pair(c, c.start - 4) {
        return en::b_decade(&[*last], c);
    }
    let ends = phrase_ends(c, c.end) || bare_range_start(c);
    let digits = c.lexeme(c.end - 1).kind != Kind::Numeral || dig_len(last) == 2;
    (ends && digits && term(last).0 >= 20).then(|| b_years_tens(v, c))?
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

/// `los años 90`, `los años 2000`: two written digits read as `the 90s`
/// do, and a round four-digit year names its own decade, as `de jaren
/// 2000` does. Any other run of digits names no decade.
pub(in crate::lang) fn b_years_digits(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let tens = v.last()?;
    match dig_len(tens) {
        2 => en::b_decade(&[*tens], c),
        4 if !lists_years(c) => en::b_decade(&[*tens], c),
        _ => None,
    }
}

/// In `los años 1990 y los 2000` the second `los` repeats `los años`.
/// Check the same phrase from either builder so both numbers are decades
/// or both are years, including when `entre` opens a range.
fn decade_pair(c: &Ctx<'_>, start: usize) -> bool {
    let round = |i| matches!(c.raw(i).as_bytes(), [b'1'..=b'9', b'0'..=b'9', b'0'..=b'9', b'0']);
    start + 5 < c.lexed.len()
        && c.word(start) == "los"
        && matches!(c.word(start + 1), "años" | "anos")
        && round(start + 2)
        && matches!(c.word(start + 3), "y" | "e" | "o" | "ni")
        && c.word(start + 4) == "los"
        && round(start + 5)
        && phrase_ends(c, start + 6)
        && (start + 1..=start + 5).all(|i| c.joins_previous(i))
}

/// A following year makes `los años 2000 y los 2001` a list of years.
/// Conjunctions include `y o`, `y/o` and `o bien`. The next year may
/// repeat an article or the singular noun. A new `los años` instead
/// starts another decade. Only a direct `entre ... y YEAR` joins a range.
fn lists_years(c: &Ctx<'_>) -> bool {
    let Some(first) = c.after() else { return false };
    let year = |a: usize| c.raw(a).len() == 4 && c.raw(a).bytes().all(|b| b.is_ascii_digit());
    let entre_range = c.before().is_some_and(|b| c.word(b) == "entre")
        && c.word(first) == "y"
        && first + 1 < c.lexed.len()
        && year(first + 1);
    if entre_range || decade_pair(c, c.start) {
        return false;
    }
    let mut a = first;
    if c.is_punct(a, ',') || c.is_punct(a, ';') || c.is_punct(a, '\u{2013}') || c.is_punct(a, '\u{2014}') {
        a += 1;
    }
    while a < c.lexed.len() && matches!(c.word(a), "y" | "e" | "o" | "ni") {
        let link = c.word(a);
        a += 1;
        let slash = link == "y" && a + 1 < c.lexed.len() && c.is_punct(a, '/') && c.word(a + 1) == "o";
        if slash || (link == "o" && a < c.lexed.len() && c.word(a) == "bien") {
            a += 1;
        }
    }
    while a < c.lexed.len() && matches!(c.word(a), "el" | "la" | "los" | "las" | "año" | "ano") {
        a += 1;
    }
    a < c.lexed.len() && (first..=a).all(|i| c.joins_previous(i)) && year(a)
}
