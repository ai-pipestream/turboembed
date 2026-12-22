//! Exact rational evaluation of fractional time lengths for
//! [`super::heads_of_refused_lengths`] and [`super::drop_refused_moves`].

use turbo_grammar::engine::{NumeralStyle, Reading};
use turbo_grammar::time::{Duration, Unit, duration::MILLI};

use crate::lang_model::{is_es_number_word, with_lowercase};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum UnitKind {
    Fixed(i128),
    Variable,
}

#[derive(Clone, Copy, Default)]
pub(super) struct LangMask(u8);

impl LangMask {
    pub(super) const EN: u8 = 1;
    pub(super) const ES: u8 = 2;
    pub(super) const NL: u8 = 4;

    pub(super) fn add(&mut self, bits: u8) {
        self.0 |= bits;
    }

    pub(super) fn allows(self, bit: u8) -> bool {
        self.0 & bit != 0
    }
}

pub(super) fn is_vulgar_fraction(c: char) -> bool {
    matches!(c, '\u{00BC}'..='\u{00BE}' | '\u{2150}'..='\u{215E}')
}

fn vulgar_rat(c: char) -> Option<Rat> {
    let (n, d) = match c {
        '\u{00BC}' => (1, 4),
        '\u{00BD}' => (1, 2),
        '\u{00BE}' => (3, 4),
        '\u{2150}' => (1, 7),
        '\u{2151}' => (1, 9),
        '\u{2152}' => (1, 10),
        '\u{2153}' => (1, 3),
        '\u{2154}' => (2, 3),
        '\u{2155}' => (1, 5),
        '\u{2156}' => (2, 5),
        '\u{2157}' => (3, 5),
        '\u{2158}' => (4, 5),
        '\u{2159}' => (1, 6),
        '\u{215A}' => (5, 6),
        '\u{215B}' => (1, 8),
        '\u{215C}' => (3, 8),
        '\u{215D}' => (5, 8),
        '\u{215E}' => (7, 8),
        _ => return None,
    };
    Rat::new(n, d)
}

#[derive(Clone, Copy)]
struct Rat {
    num: i128,
    den: i128,
}

impl Rat {
    const ZERO: Self = Self { num: 0, den: 1 };
    const ONE: Self = Self { num: 1, den: 1 };

    fn new(num: i128, den: i128) -> Option<Self> {
        if den <= 0 {
            return None;
        }
        let g = gcd(num.unsigned_abs(), den.unsigned_abs()) as i128;
        Some(Self { num: num / g, den: den / g })
    }

    fn add(self, other: Self) -> Option<Self> {
        let num = self.num.checked_mul(other.den)?.checked_add(other.num.checked_mul(self.den)?)?;
        let den = self.den.checked_mul(other.den)?;
        Self::new(num, den)
    }

    fn mul_int(self, k: i128) -> Option<Self> {
        Self::new(self.num.checked_mul(k)?, self.den)
    }

    fn is_whole(self) -> bool {
        self.num % self.den == 0
    }
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

/// The unit kind and language bits for a unit word of EN, ES or NL.
#[rustfmt::skip]
pub(super) fn unit_info(lower: &str) -> Option<(UnitKind, u8)> {
    use UnitKind::{Fixed, Variable};
    const EN: u8 = LangMask::EN;
    const ES: u8 = LangMask::ES;
    const NL: u8 = LangMask::NL;
    Some(match lower {
        "second" | "seconds" | "sec" | "secs" => (Fixed(1), EN),
        "minute" | "minutes" | "min" | "mins" => (Fixed(60), EN),
        "hour" | "hours" | "hr" | "hrs" => (Fixed(3600), EN),
        "day" | "days" | "night" | "nights" => (Fixed(86_400), EN),
        "week" => (Fixed(604_800), EN | NL),
        "weeks" | "wk" | "wks" => (Fixed(604_800), EN),
        "fortnight" | "fortnights" => (Fixed(1_209_600), EN),
        "weekend" => (Variable, EN | NL),
        "weekends" | "weekday" | "weekdays" | "month" | "months" | "quarter" | "quarters"
            | "year" | "years" | "yr" | "yrs" | "decade" | "decades" => (Variable, EN),
        "segundo" | "segundos" | "seg" | "segs" => (Fixed(1), ES),
        "minuto" | "minutos" => (Fixed(60), ES),
        "hora" | "horas" | "hra" | "hras" | "hs" => (Fixed(3600), ES),
        "día" | "días" | "dia" | "dias" | "noche" | "noches" => (Fixed(86_400), ES),
        "semana" | "semanas" => (Fixed(604_800), ES),
        "quincena" | "quincenas" => (Fixed(1_209_600), ES),
        "finde" | "findes" | "mes" | "meses" | "trimestre" | "trimestres" | "semestre" | "semestres"
            | "año" | "años" | "anos" | "década" | "décadas" | "decada" | "decadas"
            | "decenio" | "decenios" => (Variable, ES),
        "seconde" | "seconden" => (Fixed(1), NL),
        "minuut" | "minuten" => (Fixed(60), NL),
        "kwartier" | "kwartieren" => (Fixed(900), NL),
        "uur" | "uren" => (Fixed(3600), NL),
        "dag" | "dagen" | "etmaal" | "nacht" | "nachten" => (Fixed(86_400), NL),
        "weken" => (Fixed(604_800), NL),
        "werkdag" | "werkdagen" | "weekdag" | "weekdagen" | "weekenden" | "maand" | "maanden"
            | "mnd" | "kwartaal" | "kwartalen" | "jaar" | "jaren" | "jr"
            | "decennium" | "decennia" => (Variable, NL),
        _ => return None,
    })
}

pub(super) fn is_es_day_qualifier(lower: &str) -> bool {
    matches!(lower, "hábil" | "hábiles" | "habil" | "habiles" | "laborable" | "laborables" | "laboral" | "laborales")
}

/// The last word of a length of time, in English, Spanish or Dutch: a
/// unit of the time grammars' lexicons, or the qualifier after a Spanish
/// working day (`días hábiles`, `días laborables`).
pub(super) fn is_unit(lower: &str) -> bool {
    unit_info(lower).is_some() || is_es_day_qualifier(lower)
}

/// A word a length of time can hold before its unit: a written number,
/// a number word, an amount word or a qualifier of the unit (`1.5`, `three
/// and a half`, `un par de`, `een paar`, `business`). A length with any
/// other word (`5 reports on weekends`) is no length of time.
#[rustfmt::skip]
pub(crate) fn is_length_word(lower: &str) -> bool {
    !lower.chars().any(char::is_alphabetic)
        || is_unit(&crate::lang_model::compose_es_accents(lower))
        || is_es_number_word(lower)
        || matches!(
            lower,
            "a" | "an" | "and" | "half" | "few" | "some" | "several" | "couple" | "of" | "business" | "working"
                | "zero" | "one" | "two" | "three" | "four" | "five" | "six" | "seven" | "eight" | "nine" | "ten"
                | "eleven" | "twelve" | "thirteen" | "fourteen" | "fifteen" | "sixteen" | "seventeen" | "eighteen"
                | "nineteen" | "twenty" | "thirty" | "forty" | "fifty" | "sixty" | "seventy" | "eighty" | "ninety"
                | "hundred"
                | "un" | "una" | "y" | "media" | "medio" | "cuarto" | "unos" | "unas" | "algunos" | "algunas"
                | "varios" | "varias" | "par" | "de"
                | "een" | "en" | "halve" | "anderhalf" | "anderhalve" | "kwart" | "paar" | "wat" | "enige"
                | "enkele" | "meerdere" | "aantal"
                | "twee" | "drie" | "vier" | "vijf" | "zes" | "zeven" | "acht" | "negen" | "tien" | "elf" | "twaalf"
                | "dertien" | "veertien" | "vijftien" | "zestien" | "zeventien" | "achttien" | "negentien"
                | "twintig" | "dertig" | "veertig" | "vijftig" | "zestig" | "zeventig" | "tachtig" | "negentig"
                | "honderd"
        )
}

/// Fast precheck for whether `text` may hold a fractional length.
pub(crate) fn has_fraction(text: &str) -> bool {
    let decimal = |w: &[u8]| w[0].is_ascii_digit() && matches!(w[1], b'.' | b',' | b'/') && w[2].is_ascii_digit();
    let fraction_word = |w: &str| {
        with_lowercase(w, |w| {
            matches!(
                w,
                "half" | "halve" | "anderhalf" | "anderhalve" | "quarter" | "kwart" | "media" | "medio" | "cuarto"
            )
        })
    };
    text.chars().any(is_vulgar_fraction)
        || text.as_bytes().windows(3).any(decimal)
        || text.split(|c: char| !c.is_alphabetic()).any(fraction_word)
}

enum Atom {
    Num(Rat),
    Vulgar(Rat),
    Word(String),
}

fn tokenize_length(text: &str) -> Vec<Atom> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < text.len() {
        let ch = text[i..].chars().next().unwrap();
        if let Some(r) = vulgar_rat(ch) {
            out.push(Atom::Vulgar(r));
            i += ch.len_utf8();
        } else if ch.is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i + 1 < bytes.len() && matches!(bytes[i], b'.' | b',' | b'/') && bytes[i + 1].is_ascii_digit() {
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if let Some(r) = parse_num_rat(&text[start..i]) {
                out.push(Atom::Num(r));
            }
        } else if ch.is_alphabetic() {
            let start = i;
            while i < text.len() {
                let c = text[i..].chars().next().unwrap();
                if !c.is_alphabetic() {
                    break;
                }
                i += c.len_utf8();
            }
            out.push(Atom::Word(text[start..i].to_lowercase()));
        } else {
            i += ch.len_utf8();
        }
    }
    out
}

fn parse_num_rat(s: &str) -> Option<Rat> {
    if let Some((a, b)) = s.split_once('/') {
        return Rat::new(a.parse::<i128>().ok()?, b.parse::<i128>().ok()?);
    }
    if let Some((a, b)) = s.split_once('.').or_else(|| s.split_once(',')) {
        let whole = a.parse::<i128>().ok()?;
        let frac = b.parse::<i128>().ok()?;
        let den = 10i128.checked_pow(u32::try_from(b.len()).ok()?)?;
        return Rat::new(whole.checked_mul(den)?.checked_add(frac)?, den);
    }
    Rat::new(s.parse::<i128>().ok()?, 1)
}

/// A shared unit can stand for several base units. Check the fractional
/// part in thousandths of the written unit before applying its multiplier.
pub(crate) fn inexact_fraction(text: &str, unit: Unit, times: i32, style: NumeralStyle) -> bool {
    let text = text.trim_end();
    let tail = text.split_whitespace().next_back().unwrap_or_default();
    let fraction = if tail.contains('/') {
        parse_num_rat(tail)
    } else if let Some(r) = tail.chars().next_back().and_then(vulgar_rat) {
        Some(r)
    } else if tail.starts_with(|c: char| c.is_ascii_digit()) {
        // The grammar reads `1,200` as 1200 in English and 1.2 in
        // Spanish and Dutch. Use its own group and decimal separators.
        let Reading::One { end, value } = style.read(tail, 0, &mut Vec::new()) else { return true };
        let Some(milli) = value.shift(3).and_then(|n| n.to_i64()) else { return true };
        if end != tail.len() {
            return true;
        }
        Rat::new(i128::from(milli % i64::from(MILLI)), i128::from(MILLI))
    } else if let Some((_, digits)) = tail.rsplit_once(['.', ',']) {
        let digits = digits.trim_end_matches('0');
        if digits.is_empty() {
            return false;
        }
        digits.parse().ok().and_then(|n| Rat::new(n, 10i128.checked_pow(digits.len().try_into().ok()?)?))
    } else {
        with_lowercase(tail, |w| match w {
            "quarter" | "kwart" | "cuarto" => Rat::new(1, 4),
            _ => Rat::new(1, 2),
        })
    };
    // b_amount_num must first express the count in thousandths
    // of its unit. Even though a third of an hour has 1200 seconds,
    // the grammar cannot build its amount. Rat is already reduced.
    let Some(r) = fraction else { return true };
    if i128::from(MILLI) % r.den != 0 {
        return true;
    }
    let milli = (r.num % r.den) * (i128::from(MILLI) / r.den);
    Duration::of(unit, milli as i32 * times).exact().is_none()
}

fn has_following_unit(atoms: &[Atom], from: usize) -> bool {
    for atom in &atoms[from..] {
        let Atom::Word(w) = atom else { return false };
        if matches!(w.as_str(), "and" | "y" | "en") {
            return false;
        }
        if unit_info(w).is_some() {
            return true;
        }
    }
    false
}

fn apply_trailing_fraction(r: Rat, unit: UnitKind, total: &mut Rat, refused_var: &mut bool) -> bool {
    match unit {
        UnitKind::Fixed(secs) => {
            let Some(added) = r.mul_int(secs).and_then(|s| total.add(s)) else { return false };
            *total = added;
        }
        UnitKind::Variable => *refused_var = true,
    }
    true
}

/// Whether `text` evaluates to a length that the grammar refuses to move
/// by or to open a window of: either a fraction of a variable calendar
/// unit (`1.5 months`, `1.5 business days`), which moves nothing, or
/// fixed-length parts whose total comes to no whole number of seconds
/// (`1.5 seconds`, `1.01 minutes and 1.5 seconds`, `1 day and 1.5
/// seconds`, `a quarter second`), which opens no window and moves a point
/// only to the second it lands in.
pub(super) fn is_refused_length(text: &str) -> bool {
    if !has_fraction(text) {
        return false;
    }
    let atoms = tokenize_length(&crate::lang_model::compose_es_accents(text));
    let mut cur_amount: Option<Rat> = None;
    let mut business_qual = false;
    let mut after_conj = false;
    let mut last_unit: Option<(UnitKind, Rat)> = None;
    let mut total_fixed_secs = Rat::ZERO;
    let mut refused_variable = false;

    for (idx, atom) in atoms.iter().enumerate() {
        match atom {
            Atom::Num(r) => {
                cur_amount = cur_amount.map_or(Some(*r), |prev| prev.add(*r));
            }
            Atom::Vulgar(r) => {
                if after_conj
                    && cur_amount.is_none()
                    && !has_following_unit(&atoms, idx + 1)
                    && let Some((u, _)) = last_unit
                {
                    if !apply_trailing_fraction(*r, u, &mut total_fixed_secs, &mut refused_variable) {
                        return true;
                    }
                    after_conj = false;
                } else {
                    cur_amount = cur_amount.map_or(Some(*r), |prev| prev.add(*r));
                }
            }
            Atom::Word(w) => {
                let frac = match w.as_str() {
                    "half" | "halve" | "media" | "medio" => Rat::new(1, 2),
                    "anderhalf" | "anderhalve" => Rat::new(3, 2),
                    "kwart" | "cuarto" => Rat::new(1, 4),
                    "quarter" if has_following_unit(&atoms, idx + 1) || (after_conj && last_unit.is_some()) => {
                        Rat::new(1, 4)
                    }
                    _ => None,
                };
                if let Some(r) = frac {
                    if after_conj
                        && cur_amount.is_none()
                        && !has_following_unit(&atoms, idx + 1)
                        && let Some((u, _)) = last_unit
                    {
                        if !apply_trailing_fraction(r, u, &mut total_fixed_secs, &mut refused_variable) {
                            return true;
                        }
                        after_conj = false;
                    } else {
                        cur_amount = cur_amount.map_or(Some(r), |prev| prev.add(r));
                    }
                    continue;
                }
                if matches!(w.as_str(), "business" | "working") {
                    business_qual = true;
                    continue;
                }
                if is_es_day_qualifier(w) {
                    if let Some((UnitKind::Fixed(86_400), amt)) = last_unit
                        && !amt.is_whole()
                    {
                        refused_variable = true;
                    }
                    continue;
                }
                if matches!(w.as_str(), "and" | "y" | "en") {
                    after_conj = true;
                    continue;
                }
                if let Some((kind, _)) = unit_info(w) {
                    let kind =
                        if business_qual && matches!(w.as_str(), "day" | "days") { UnitKind::Variable } else { kind };
                    let amt = cur_amount.take().unwrap_or(Rat::ONE);
                    business_qual = false;
                    after_conj = false;
                    last_unit = Some((kind, amt));
                    match kind {
                        UnitKind::Fixed(secs) => {
                            let Some(added) = amt.mul_int(secs).and_then(|s| total_fixed_secs.add(s)) else {
                                return true;
                            };
                            total_fixed_secs = added;
                        }
                        UnitKind::Variable => {
                            if !amt.is_whole() {
                                refused_variable = true;
                            }
                        }
                    }
                }
            }
        }
    }
    refused_variable || !total_fixed_secs.is_whole()
}
