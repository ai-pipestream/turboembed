//! Model-free script evidence and query lexical helpers.

use turbo_analysis::{Annotator, Bound, Error, ModelRef, Refs, View};
use turbo_analysis_layers::{Language, LanguageSpans, Money, Numbers, Ordinals, Quantities, Sentences, Tokens};
use turbo_grammar::{GRAMMAR, GrammarAnnotator};
use turbo_langspan::{NgramDetector, ScriptDetector};

/// Script-only evidence until the trained language head in #1525 is available.
pub fn default_span_detector() -> ScriptDetector {
    ScriptDetector
}

/// Query wrapper for script or trained n-gram language detection.
pub enum QuerySpanDetector {
    Script(ScriptDetector),
    Ngram(NgramDetector),
}

impl QuerySpanDetector {
    /// Wraps model-free script evidence for query processing.
    pub fn new(inner: ScriptDetector) -> Self {
        Self::Script(inner)
    }

    /// Wraps the trained n-gram language detector.
    pub fn with_ngram(inner: NgramDetector) -> Self {
        Self::Ngram(inner)
    }
}

impl Annotator for QuerySpanDetector {
    const ID: &'static str = ScriptDetector::ID;
    const VERSION: &'static str = ScriptDetector::VERSION;
    type Reads = (View, Option<Sentences>, Option<Tokens>);
    type Writes = (LanguageSpans, Language);

    fn model(&self) -> Option<ModelRef> {
        match self {
            Self::Script(inner) => inner.model(),
            Self::Ngram(inner) => inner.model(),
        }
    }

    fn config_hash(&self) -> u64 {
        match self {
            Self::Script(inner) => inner.config_hash(),
            Self::Ngram(inner) => inner.config_hash(),
        }
    }

    fn annotate(&self, input: Refs<'_, Self>) -> Result<Self::Writes, Error> {
        match self {
            Self::Script(inner) => inner.annotate(input),
            Self::Ngram(inner) => inner.annotate(input),
        }
    }
}

pub(crate) fn with_lowercase<R>(tok: &str, f: impl FnOnce(&str) -> R) -> R {
    if tok.is_ascii() && tok.len() <= 64 {
        let mut buf = [0u8; 64];
        for (dst, src) in buf[..tok.len()].iter_mut().zip(tok.bytes()) {
            *dst = src.to_ascii_lowercase();
        }
        f(std::str::from_utf8(&buf[..tok.len()]).expect("ASCII is valid UTF-8"))
    } else {
        f(&tok.to_lowercase())
    }
}

pub(crate) use crate::SequentialBuilder;

#[rustfmt::skip]
pub(crate) fn is_non_place_word(lower: &str) -> bool {
    matches!(
        lower,
        "a" | "about" | "after" | "ago" | "all" | "also" | "am" | "an" | "and" | "any" | "april" | "are" | "as" | "at" | "august"
            | "ayer" | "baratos" | "be" | "before" | "between" | "billig" | "billige" | "both" | "but" | "by" | "can" | "cent" | "cents"
            | "cheap" | "coming" | "con" | "day" | "days" | "de" | "december" | "del" | "demain" | "der" | "des" | "dollar" | "dollars"
            | "each" | "el" | "en" | "euro" | "euros" | "every" | "february" | "flight" | "flights" | "for" | "friday" | "from" | "het"
            | "hotel" | "hotels" | "hour" | "hours" | "hoy" | "in" | "into" | "is" | "it" | "january" | "july" | "june" | "kg" | "km" | "la"
            | "las" | "last" | "le" | "les" | "los" | "low" | "lunes" | "mañana" | "march" | "martes" | "may" | "mes" | "meses" | "mi"
            | "minute" | "minutes" | "monday" | "month" | "months" | "morgen" | "morning" | "nach" | "naar" | "near" | "next" | "night"
            | "no" | "not" | "november" | "now" | "october" | "of" | "on" | "one" | "only" | "or" | "over" | "para" | "past" | "percent"
            | "pm" | "por" | "pound" | "pounds" | "price" | "quarter" | "saturday" | "second" | "seconds" | "semana" | "september" | "so"
            | "some" | "sunday" | "tarde" | "than" | "that" | "the" | "their" | "them" | "then" | "there" | "these" | "they" | "this"
            | "three" | "through" | "thursday" | "tickets" | "time" | "to" | "today" | "tomorrow" | "tonight" | "too" | "tuesday" | "two"
            | "un" | "una" | "under" | "until" | "up" | "usd" | "van" | "very" | "vols" | "vuelos" | "was" | "we" | "wednesday" | "week"
            | "weeks" | "what" | "when" | "where" | "which" | "while" | "who" | "with" | "year" | "years" | "yesterday"
    )
}

#[rustfmt::skip]
pub(crate) fn is_grammar_trigger(lower: &str) -> bool {
    matches!(
        lower,
        "a" | "an" | "billion" | "cent" | "centavo" | "centavos" | "cents" | "couple" | "céntimo"
            | "céntimos" | "dolar" | "dolares" | "dozen" | "dólar" | "dólares" | "eight" | "eighteen"
            | "eighth" | "eighty" | "eleven" | "fifteen" | "fifth" | "fifty" | "first" | "five"
            | "forty" | "four" | "fourteen" | "fourth" | "gulden" | "guldens" | "half" | "hundred"
            | "million" | "minus" | "nine" | "nineteen" | "ninety" | "once" | "one" | "pair" | "per"
            | "por" | "quarter" | "second" | "seven" | "seventeen" | "seventy" | "six" | "sixteen"
            | "sixty" | "ten" | "tenth" | "third" | "thirteen" | "thirty" | "thousand" | "three"
            | "trillion" | "twelve" | "twentieth" | "twenty" | "twice" | "two" | "uren" | "uur"
            | "zero"
    )
}

#[rustfmt::skip]
pub(crate) fn is_temporal_cursor_token(tok: &str) -> bool {
    if !tok.is_ascii() {
        return false;
    }
    if tok.bytes().any(|b| b.is_ascii_digit()) {
        return (tok.len() == 4 && tok.bytes().all(|b| b.is_ascii_digit()))
            || (tok.len() >= 2 && (tok.bytes().any(|b| b == b'-') || matches!(tok.as_bytes()[0], b'Q' | b'q')));
    }
    (3..=8).contains(&tok.len()) && with_lowercase(tok, |l| {
        matches!(l, "ago" | "day" | "days" | "month" | "months" | "quarter" | "quarters" | "week" | "weeks" | "year" | "years")
    })
}

#[rustfmt::skip]
pub(crate) fn is_en_time_trigger(tok: &str) -> bool {
    !tok.bytes().any(|b| b.is_ascii_digit()) && (2..=13).contains(&tok.len()) && with_lowercase(tok, |l| {
        matches!(
            l,
            "afternoon" | "afternoons" | "am" | "annual" | "annually" | "apr" | "april" | "aug" | "august" | "autumn" | "biannual"
                | "bimonthly" | "biweekly" | "breakfast" | "christmas" | "coming" | "current" | "daily" | "dawn" | "day" | "days" | "daytime"
                | "dec" | "decade" | "decades" | "december" | "dinner" | "dinnertime" | "dusk" | "easter" | "eight" | "eighteen" | "eighties"
                | "eighty" | "eleven" | "eve" | "evening" | "evenings" | "every" | "everyday" | "fall" | "feb" | "february" | "fifteen"
                | "fifties" | "fifty" | "five" | "following" | "forties" | "fortnight" | "fortnightly" | "fortnights" | "forty" | "four"
                | "fourteen" | "fri" | "friday" | "fridays" | "half" | "halloween" | "hour" | "hourly" | "hours" | "hr" | "hrs" | "hundred"
                | "jan" | "january" | "jul" | "july" | "jun" | "june" | "juneteenth" | "last" | "lunch" | "lunchtime" | "mar" | "march" | "may"
                | "mid" | "midnight" | "min" | "mins" | "minute" | "minutes" | "mon" | "monday" | "mondays" | "month" | "monthly" | "months"
                | "morning" | "mornings" | "next" | "night" | "nightly" | "nights" | "nighttime" | "nine" | "nineteen" | "nineties" | "ninety"
                | "noon" | "nov" | "november" | "now" | "oct" | "october" | "one" | "otd" | "past" | "pm" | "previous" | "prior" | "quarter"
                | "quarterly" | "quarters" | "sat" | "saturday" | "saturdays" | "sec" | "second" | "seconds" | "secs" | "semiannual"
                | "semiannually" | "sep" | "sept" | "september" | "seven" | "seventeen" | "seventies" | "seventy" | "six" | "sixteen"
                | "sixties" | "sixty" | "spring" | "summer" | "sun" | "sunday" | "sundays" | "ten" | "thanksgiving" | "thirteen" | "thirties"
                | "thirty" | "this" | "three" | "thu" | "thur" | "thurs" | "thursday" | "thursdays" | "tmr" | "tmrw" | "today" | "tomorrow"
                | "tonight" | "tonite" | "tue" | "tues" | "tuesday" | "tuesdays" | "twelve" | "twenties" | "twenty" | "two" | "upcoming"
                | "wed" | "wednesday" | "wednesdays" | "week" | "weekday" | "weekdays" | "weekend" | "weekends" | "weekly" | "weeks"
                | "winter" | "wk" | "wks" | "xmas" | "year" | "yearly" | "years" | "yesterday" | "yr" | "yrs"
        )
    })
}

/// Whether a token starts a Spanish time window. The relation words
/// (`antes`, `después`, `desde`, `hasta`, `partir`, `posterior`) start one
/// too: a year or clock after them is no Spanish trigger (`desde 2016`,
/// `posterior a 2016`), and a long clock phrase puts its trigger too far
/// from them (`antes de las 3 de la tarde`).
#[rustfmt::skip]
pub(crate) fn is_es_time_trigger(tok: &str, sole_english: bool) -> bool {
    !tok.bytes().any(|b| b.is_ascii_digit()) && (2..=16).contains(&tok.len()) && with_lowercase(tok, |l| {
        matches!(
            l,
            "abr" | "abril" | "actual" | "agosto" | "anoche" | "anos" | "anteayer" | "anterior" | "anteriores" | "antes" | "antier"
                | "anual" | "anuales" | "anualmente" | "ayer" | "año" | "años" | "bimensual" | "bimensuales" | "bimensualmente" | "calendario"
                | "cada" | "decada" | "decadas" | "decenio" | "decenios" | "desde" | "despues" | "después" | "dia" | "diariamente" | "dias"
                | "dic" | "diciembre" | "dom" | "domingo" | "domingos" | "día" | "días" | "ene" | "enero" | "escolar" | "esta" | "estas"
                | "este" | "estos"
                | "febrero" | "finde" | "findes" | "fiscal" | "habil" | "hasta" | "hora" | "horas" | "hoy" | "hra" | "hras" | "invierno"
                | "jue" | "jueves" | "julio" | "junio" | "lun" | "lunes" | "martes" | "marzo" | "mayo"
                | "mañana" | "mañanas" | "mediodia" | "mediodía" | "mensual" | "mensuales" | "mensualmente" | "mes" | "meses" | "mie" | "mier"
                | "miercoles" | "minuto" | "minutos" | "miércoles" | "navidad" | "noche" | "nochebuena" | "noches"
                | "nochevieja" | "noviembre" | "octubre" | "otoño" | "partir" | "pasada" | "pasadas" | "pasado" | "pasados" | "pascua" | "posterior"
                | "primavera" | "proxima" | "proximas" | "proximo" | "proximos" | "próxima" | "próximas" | "próximo" | "próximos"
                | "quincena" | "quincenal" | "quincenales" | "quincenalmente" | "quincenas" | "sab" | "sabado" | "sabados" | "seg"
                | "segundo" | "segundos" | "segs" | "semana" | "semanal" | "semanales" | "semanalmente" | "semanas" | "semestral"
                | "semestrales" | "semestralmente" | "semestre" | "semestres" | "septiembre" | "set" | "setiembre"
                | "siguiente" | "siguientes" | "sábado" | "sábados" | "tarde" | "tardes" | "trimestral" | "trimestrales" | "trimestralmente"
                | "trimestre" | "trimestres" | "ultima" | "ultimas" | "ultimo" | "ultimos" | "verano" | "vie" | "viernes" | "última"
                | "últimas" | "último" | "últimos"
        ) || (!sole_english && matches!(l, "ago" | "feb" | "hr" | "hrs" | "jul" | "jun" | "mar" | "may" | "min" | "mins" | "nov" | "oct" | "sep" | "sept"))
    })
}

#[rustfmt::skip]
pub(crate) const COMMON_EN_TIME_PHRASES: &[&str] = &[
    "last friday", "last monday", "last month", "last night", "last quarter", "last saturday", "last sunday",
    "last thursday", "last tuesday", "last wednesday", "last week", "last weekend", "last year", "next friday",
    "next monday", "next month", "next quarter", "next saturday", "next sunday", "next thursday", "next tuesday",
    "next wednesday", "next week", "next weekend", "next year", "now", "this afternoon", "this evening", "this friday",
    "this monday", "this month", "this morning", "this night", "this quarter", "this saturday", "this sunday",
    "this thursday", "this tuesday", "this wednesday", "this week", "this weekend", "this year", "today", "tomorrow",
    "tomorrow afternoon", "tomorrow evening", "tomorrow morning", "tomorrow night", "tonight", "yesterday",
];

#[rustfmt::skip]
pub(crate) const COMMON_ES_TIME_PHRASES: &[&str] = &[
    "anoche", "ayer", "el mes pasado", "esta mañana", "esta noche", "esta semana", "esta tarde", "este año",
    "este mes", "hoy", "la semana pasada", "mañana",
];

#[rustfmt::skip]
pub(crate) fn is_place_connector(lower: &str) -> bool {
    matches!(
        lower,
        "am" | "an" | "and" | "da" | "das" | "de" | "del" | "des" | "do" | "dos" | "du"
            | "el" | "la" | "las" | "le" | "les" | "los" | "of" | "on" | "st" | "upon"
    )
}

pub(crate) fn is_loc_preposition(lower: &str) -> bool {
    matches!(lower, "a" | "at" | "en" | "from" | "in" | "naar" | "nach" | "near" | "to")
}

pub(crate) fn is_numeric_time_token(text: &str, s: usize, e: usize) -> bool {
    let tok = &text[s..e];
    if !tok.bytes().any(|b| b.is_ascii_digit()) {
        return false;
    }
    if (tok.len() == 4 && tok.bytes().all(|b| b.is_ascii_digit()))
        || tok.bytes().any(|b| matches!(b, b':' | b'/' | b'-' | b'.') || b.is_ascii_alphabetic())
    {
        return true;
    }
    let prev = text.as_bytes().get(s.wrapping_sub(1)).copied().unwrap_or(b' ');
    let next = text.as_bytes().get(e).copied().unwrap_or(b' ');
    matches!(prev, b':' | b'/' | b'-' | b'.') || matches!(next, b':' | b'/' | b'-' | b'.')
}

/// Whether a lowercased token modifies a time expression's
/// relation or position within its period, so dropping it would
/// change the meaning (`before tomorrow` is not `tomorrow`).
#[rustfmt::skip]
pub(crate) fn is_time_modifier(lower: &str) -> bool {
    matches!(
        lower,
        "after" | "ago" | "antes" | "before" | "beginning" | "between" | "by" | "comienzos" | "dentro" | "desde"
            | "después" | "despues" | "during" | "earlier" | "early" | "end" | "entre" | "eod" | "fin" | "final"
            | "finales" | "fines" | "from" | "hace" | "hasta" | "hence" | "inicio" | "inicios" | "late" | "later"
            | "mediados" | "mid" | "middle"
            | "past" | "principios" | "prior" | "que" | "since" | "start" | "starting" | "through" | "till" | "to" | "until" | "viene"
            | "within"
    )
}

/// Whether a lowercased Spanish token is an article, a demonstrative or
/// `mismo`, which can change what the time word after it means: `mañana`
/// alone is tomorrow, `la mañana`, `esa mañana` and `esa misma mañana` are
/// a morning, and `cada mañana` every morning (#3534).
#[rustfmt::skip]
pub(crate) fn is_es_determiner(lower: &str) -> bool {
    matches!(
        lower,
        "cada" | "el" | "esa" | "esas" | "ese" | "esos" | "esta" | "estas" | "este" | "estos" | "la" | "las" | "los"
            | "misma" | "mismo" | "toda" | "todas" | "todo" | "todos" | "un" | "una" | "unas" | "unos"
    )
}

/// Whether a token may sit in a time window around a trigger. `no` and
/// `not` never do: the grammar reads `no later than 3pm` as `before`, so
/// it gets `later than 3pm` and the filter flips the negated bound itself.
#[rustfmt::skip]
pub(crate) fn is_time_ctx(text: &str, s: usize, e: usize, trig: bool) -> bool {
    if trig {
        return true;
    }
    let Some(tok) = text.get(s..e) else { return false };
    let has_digit = tok.bytes().any(|b| b.is_ascii_digit());
    let is_currency_num = has_digit && text.as_bytes().get(s.wrapping_sub(1)) == Some(&b'$');
    if (has_digit && !is_currency_num)
        || tok.bytes().all(|b| matches!(b, b':' | b'/' | b'-' | b'.' | b',' | b'<' | b'>' | b'='))
    {
        return true;
    }
    with_lowercase(tok, |lower| {
        matches!(
            lower,
            "a" | "after" | "ago" | "al" | "an" | "and" | "as" | "at" | "before" | "beginning" | "between" | "business" | "by" | "con" | "cuarto" | "de" | "del"
                | "dentro" | "desde" | "during" | "earlier" | "early" | "el" | "en" | "end" | "entre" | "esta" | "este" | "for" | "from"
                | "hace" | "half" | "hasta" | "hence" | "in" | "la" | "las" | "late" | "later" | "los" | "media" | "menos" | "mid" | "middle"
                | "o" | "oclock" | "of" | "on" | "or" | "para" | "past" | "por" | "prior" | "que" | "since" | "start" | "starting" | "than" | "the" | "through" | "till" | "to"
                | "un" | "una" | "unas" | "unos"
                // The part of a period: `eod tomorrow`, `al final de mañana`, `a principios de julio`.
                | "comienzos" | "eod" | "fin" | "final" | "finales" | "fines" | "inicio" | "inicios" | "mediados" | "principios"
                | "until" | "viene" | "within" | "working" | "y"
        ) || is_grammar_trigger(lower)
            || (matches!(lower, "fin" | "fines") && de_semana_follows(text, e))
    })
}

fn token_at<'a>(text: &'a str, starts: &[u32], ends: &[u32], k: usize) -> &'a str {
    text.get(starts[k] as usize..ends[k] as usize).unwrap_or_default()
}

fn token_is(text: &str, starts: &[u32], ends: &[u32], k: usize, word: &str) -> bool {
    token_at(text, starts, ends, k).eq_ignore_ascii_case(word)
}

fn token_has_digit(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    token_at(text, starts, ends, k).bytes().any(|b| b.is_ascii_digit())
}

/// Whether a digit token sits in the five tokens before `k`, close enough
/// to be the hour a qualifier at `k` belongs to (`3 y media p. m.`).
fn hour_before(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    (k.saturating_sub(5)..k).any(|j| token_has_digit(text, starts, ends, j))
}

/// Whether token `k` is a clock qualifier that only counts as time context
/// next to an hour: a meridiem (`p.m.`, `pm`, and the spaced `p. m.` /
/// `a. m.`, whose pieces tokenize apart) or, in Spanish, the `punto` of
/// `en punto`. On their own `p`, `m` and `punto` are ordinary words, so
/// they stay out of a window with no hour before them.
pub(crate) fn is_clock_qualifier_ctx(text: &str, starts: &[u32], ends: &[u32], k: usize, spanish: bool) -> bool {
    with_lowercase(token_at(text, starts, ends, k), |lower| match lower {
        "a.m" | "a.m." | "am" | "p.m" | "p.m." | "pm" => hour_before(text, starts, ends, k),
        "p" => k + 1 < starts.len() && token_is(text, starts, ends, k + 1, "m") && hour_before(text, starts, ends, k),
        "m" => {
            k > 0
                && (token_is(text, starts, ends, k - 1, "p") || token_is(text, starts, ends, k - 1, "a"))
                && hour_before(text, starts, ends, k - 1)
        }
        "punto" => {
            spanish && k > 0 && token_is(text, starts, ends, k - 1, "en") && hour_before(text, starts, ends, k - 1)
        }
        _ => false,
    })
}

/// Extends a window that stopped at its right reach through the tail of a
/// clock whose hour is inside it, but only when the tail carries a
/// meridiem or `en punto`: the grammar then sees the qualifier that sets
/// the hour instead of the bare hour before it. A tail without one
/// (`y media` alone past the reach) keeps the window as it was.
pub(crate) fn extend_clock_tail(
    text: &str,
    starts: &[u32],
    ends: &[u32],
    lo: usize,
    hi: usize,
    spanish: bool,
) -> usize {
    if !(lo..hi).any(|j| token_has_digit(text, starts, ends, j)) {
        return hi;
    }
    let mut new_hi = hi;
    for _ in 0..6 {
        if new_hi >= starts.len() {
            break;
        }
        let tail = with_lowercase(token_at(text, starts, ends, new_hi), |l| {
            matches!(l, "cuarto" | "en" | "media" | "menos" | "y")
        }) || is_clock_qualifier_ctx(text, starts, ends, new_hi, spanish)
            || (token_is(text, starts, ends, new_hi, "a")
                && new_hi + 1 < starts.len()
                && token_is(text, starts, ends, new_hi + 1, "m")
                && hour_before(text, starts, ends, new_hi));
        if !tail {
            break;
        }
        new_hi += 1;
    }
    if (hi..new_hi).any(|j| is_clock_qualifier_ctx(text, starts, ends, j, spanish)) { new_hi } else { hi }
}

/// Extends a Spanish window that stopped at its left reach in the middle
/// of a clock (`en punto de la tarde` without its hour) back through the
/// clock's own words to its hour and article, and through a second clock
/// joined by `y` to `entre` (`entre las 3 en punto y las 5 ...`).
pub(crate) fn extend_clock_head(text: &str, starts: &[u32], ends: &[u32], lo: usize) -> usize {
    let head_ok = token_has_digit(text, starts, ends, lo)
        || token_is(text, starts, ends, lo, "en")
        || token_is(text, starts, ends, lo, "punto");
    if lo == 0 || !head_ok {
        return lo;
    }
    let mut new_lo = lo;
    for _ in 0..8 {
        if new_lo == 0 {
            break;
        }
        let k = new_lo - 1;
        let chain = token_has_digit(text, starts, ends, k)
            || with_lowercase(token_at(text, starts, ends, k), |l| {
                matches!(l, "a" | "cuarto" | "en" | "la" | "las" | "media" | "menos" | "punto" | "y")
            })
            || is_clock_qualifier_ctx(text, starts, ends, k, true);
        if !chain {
            break;
        }
        new_lo -= 1;
    }
    if new_lo > 0
        && token_is(text, starts, ends, new_lo - 1, "entre")
        && (token_has_digit(text, starts, ends, new_lo)
            || token_is(text, starts, ends, new_lo, "la")
            || token_is(text, starts, ends, new_lo, "las"))
    {
        new_lo -= 1;
    }
    let mut span = new_lo..(lo + 2).min(starts.len());
    let anchored = span.clone().any(|j| token_has_digit(text, starts, ends, j))
        && span.any(|j| token_is(text, starts, ends, j, "punto"));
    if new_lo < lo && anchored { new_lo } else { lo }
}

/// Whether `de semana` follows byte `e`. `fin de semana` is the weekend, so
/// a window that takes `semana` takes its `fin` too, and the grammar reads
/// `el fin de semana que viene`, not `semana que viene`.
fn de_semana_follows(text: &str, e: usize) -> bool {
    let mut words = text.get(e..).unwrap_or_default().split_whitespace();
    words.next().is_some_and(|w| w.eq_ignore_ascii_case("de"))
        && words
            .next()
            .is_some_and(|w| w.trim_end_matches(|c: char| !c.is_alphanumeric()).eq_ignore_ascii_case("semana"))
}

/// Whether the span `lo..hi` takes the `semana` of `fin de semana` or
/// `fines de semana`. Unless the row reads a weekend, it is next week
/// (`semana que viene`) or the end of this week, and the query named
/// neither.
pub(crate) fn splits_weekend(text: &str, starts: &[u32], ends: &[u32], lo: u32, hi: u32) -> bool {
    let tok = |k: usize| &text[starts[k] as usize..ends[k] as usize];
    (starts.partition_point(|&s| s < lo)..ends.partition_point(|&e| e <= hi)).any(|k| {
        k >= 2
            && tok(k).eq_ignore_ascii_case("semana")
            && tok(k - 1).eq_ignore_ascii_case("de")
            && (tok(k - 2).eq_ignore_ascii_case("fin") || tok(k - 2).eq_ignore_ascii_case("fines"))
    })
}

/// Include a comparison sign just before the time window. The word
/// tokenizer omits these signs, but the grammar uses them to set the bound.
/// A sign that ends another operator (`->`, `=>`, `<>`, `!>`, `|>`, `>>=`)
/// stays out: the grammar does not read it as a comparison.
pub(crate) fn signed_window_start(text: &str, start: usize) -> usize {
    text.get(..start).and_then(turbo_grammar::time::comparison_prefix).map_or(start, |(at, _)| at)
}

/// Query wrapper around [`GrammarAnnotator`] with pre-warmed parser state and
/// forwarded configuration hash.
pub struct QueryGrammarAnnotator {
    inner: GrammarAnnotator,
    config_hash: u64,
}

impl QueryGrammarAnnotator {
    pub fn english() -> Self {
        Self::from_inner(GrammarAnnotator::english())
    }

    pub fn spanish() -> Self {
        Self::from_inner(GrammarAnnotator::spanish())
    }

    pub fn dutch() -> Self {
        Self::from_inner(GrammarAnnotator::dutch())
    }

    pub fn italian() -> Self {
        Self::from_inner(GrammarAnnotator::italian())
    }

    pub fn portuguese() -> Self {
        Self::from_inner(GrammarAnnotator::portuguese())
    }

    pub fn for_language(lang: &str) -> Self {
        match lang {
            "spa" | "es" => Self::spanish(),
            "nld" | "nl" => Self::dutch(),
            "ita" | "it" => Self::italian(),
            "por" | "pt" => Self::portuguese(),
            _ => Self::english(),
        }
    }

    fn from_inner(inner: GrammarAnnotator) -> Self {
        let _ = inner.find("", turbo_analysis::ViewId::SOURCE);
        let config_hash = inner.config_hash();
        Self { inner, config_hash }
    }

    pub fn bound(self) -> Bound<Self> {
        Bound::new(self).write(0, GRAMMAR).write(1, GRAMMAR).write(3, GRAMMAR)
    }
}

impl Annotator for QueryGrammarAnnotator {
    const ID: &'static str = "turbo-query:grammar";
    const VERSION: &'static str = GrammarAnnotator::VERSION;
    type Reads = (View, Tokens);
    type Writes = (Numbers, Quantities, Ordinals, Money);

    fn annotate(&self, (view, tokens): Refs<'_, Self>) -> Result<Self::Writes, Error> {
        if !crate::model::has_grammar_trigger(view.text(), tokens) {
            return Ok((
                Numbers::new(view.id()),
                Quantities::new(view.id()),
                Ordinals::new(view.id()),
                Money::new(view.id()),
            ));
        }
        self.inner.annotate((view,))
    }

    fn config_hash(&self) -> u64 {
        self.config_hash
    }
}
