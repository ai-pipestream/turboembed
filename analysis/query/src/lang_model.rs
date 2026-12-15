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
        matches!(l,
            "afternoon" | "afternoons" | "am" | "annual" | "annually" | "apr" | "april" | "aug" | "august" | "autumn" | "biannual"
                | "bimonthly" | "biweekly" | "breakfast" | "centuries" | "century" | "christmas" | "coming" | "current" | "daily" | "dawn"
                | "day" | "days" | "daytime" | "dec" | "decade" | "decades" | "december" | "dinner" | "dinnertime" | "dusk" | "easter"
                | "eight" | "eighteen" | "eighteenth" | "eighth" | "eighties" | "eighty" | "eleven" | "eleventh" | "eve" | "evening"
                | "evenings" | "every" | "everyday" | "fall" | "feb" | "february" | "fifteen" | "fifteenth" | "fifth" | "fifties" | "fifty"
                | "first" | "five" | "following" | "forties" | "fortnight" | "fortnightly" | "fortnights" | "forty" | "four" | "fourteen"
                | "fourteenth" | "fourth" | "fri" | "friday" | "fridays" | "half" | "halloween" | "hour" | "hourly" | "hours" | "hr" | "hrs"
                | "hundred" | "jan" | "january" | "jul" | "july" | "jun" | "june" | "juneteenth" | "last" | "lunch" | "lunchtime" | "mar"
                | "march" | "may" | "mid" | "midnight" | "min" | "mins" | "minute" | "minutes" | "mon" | "monday" | "mondays" | "month"
                | "monthly" | "months" | "morning" | "mornings" | "next" | "night" | "nightly" | "nights" | "nighttime" | "nine" | "nineteen"
                | "nineteenth" | "nineties" | "ninety" | "ninth" | "noon" | "nov" | "november" | "now" | "oct" | "october" | "one" | "otd"
                | "past" | "pm" | "previous" | "prior" | "quarter" | "quarterly" | "quarters" | "sat" | "saturday" | "saturdays" | "sec"
                | "second" | "seconds" | "secs" | "semiannual" | "semiannually" | "sep" | "sept" | "september" | "seven" | "seventeen"
                | "seventeenth" | "seventh" | "seventies" | "seventy" | "six" | "sixteen" | "sixteenth" | "sixth" | "sixties" | "sixty"
                | "spring" | "summer" | "sun" | "sunday" | "sundays" | "ten" | "tenth" | "thanksgiving" | "third" | "thirteen" | "thirteenth"
                | "thirties" | "thirtieth" | "thirty" | "this" | "three" | "thu" | "thur" | "thurs" | "thursday" | "thursdays" | "tmr" | "tmrw"
                | "today" | "tomorrow" | "tonight" | "tonite" | "tue" | "tues" | "tuesday" | "tuesdays" | "twelfth" | "twelve" | "twenties"
                | "twentieth" | "twenty" | "two" | "upcoming" | "wed" | "wednesday" | "wednesdays" | "week" | "weekday" | "weekdays"
                | "weekend" | "weekends" | "weekly" | "weeks" | "winter" | "wk" | "wks" | "xmas" | "year" | "yearly" | "years" | "yesterday"
                | "yr" | "yrs"
        )
    })
}

const DESPUES_NFD: &str = "despue\u{0301}s";

/// Accepted spellings on lowercased tokens. Keep the original bytes for spans.
pub(crate) fn is_despues(lower: &str) -> bool {
    matches!(lower, "después" | "despues" | DESPUES_NFD)
}

/// Whether a token starts a Spanish time window. The relation words
/// (`antes`, `después`, `desde`, `hasta`, `partir`, `posterior`) start one
/// too: a year or clock after them is no Spanish trigger (`desde 2016`,
/// `posterior a 2016`), and a long clock phrase puts its trigger too far
/// from them (`antes de las 3 de la tarde`).
#[rustfmt::skip]
pub(crate) fn is_es_time_trigger(tok: &str, sole_english: bool) -> bool {
    !tok.bytes().any(|b| b.is_ascii_digit()) && (2..=16).contains(&tok.len()) && with_lowercase(tok, |l| {
        l == DESPUES_NFD || matches!(
            l,
            "actual" | "ahora" | "anoche" | "anos" | "anteayer" | "anterior" | "anteriores" | "antes" | "antier"
                | "anual" | "anuales" | "anualmente" | "ayer" | "año" | "años" | "bimensual" | "bimensuales" | "bimensualmente" | "calendario"
                | "cada" | "decada" | "decadas" | "década" | "décadas" | "de\u{0301}cada" | "de\u{0301}cadas" | "decenio" | "decenios"
                | "desde" | "despues" | "después" | "dia" | "diariamente" | "dias" | "dom" | "domingo" | "domingos" | "día" | "días" | "escolar"
                | "esta" | "estas" | "este" | "estos"
                | "finde" | "findes" | "fiscal" | "habil" | "hábil" | "ha\u{0301}bil" | "hasta" | "hora" | "horas" | "hoy" | "hra" | "hras" | "invierno"
                | "jue" | "jueves" | "lun" | "lunes" | "madrugada" | "madrugadas" | "martes"
                | "mañana" | "mañanas" | "medianoche" | "mediodia" | "mediodía" | "mensual" | "mensuales" | "mensualmente" | "mes" | "meses" | "mie" | "mier"
                | "miercoles" | "minuto" | "minutos" | "miércoles" | "navidad" | "noche" | "nochebuena" | "noches"
                | "nochevieja" | "otoño" | "partir" | "pasada" | "pasadas" | "pasado" | "pasados" | "pascua" | "posterior"
                | "primavera" | "proxima" | "proximas" | "proximo" | "proximos" | "próxima" | "próximas" | "próximo" | "próximos"
                | "quincena" | "quincenal" | "quincenales" | "quincenalmente" | "quincenas" | "sab" | "sabado" | "sabados" | "seg"
                | "segundo" | "segundos" | "segs" | "semana" | "semanal" | "semanales" | "semanalmente" | "semanas" | "semestral"
                | "semestrales" | "semestralmente" | "semestre" | "semestres"
                | "siguiente" | "siguientes" | "sábado" | "sábados" | "tarde" | "tardes" | "trimestral" | "trimestrales" | "trimestralmente"
                | "trimestre" | "trimestres" | "ultima" | "ultimas" | "ultimo" | "ultimos" | "verano" | "vie" | "viernes" | "última"
                | "últimas" | "último" | "últimos"
        ) || is_es_month(l, sole_english) || (!sole_english && matches!(l, "hr" | "hrs" | "hs" | "min" | "mins"))
    })
}

/// A lowercase Spanish month name or abbreviation. When the text's only
/// language is English, abbreviations spelled like English words or months
/// (`mar`, `may`, `sep`) do not count.
#[rustfmt::skip]
pub(crate) fn is_es_month(lower: &str, sole_english: bool) -> bool {
    matches!(lower,
        "abr" | "abril" | "agosto" | "dic" | "diciembre" | "ene" | "enero" | "febrero" | "julio" | "junio"
            | "marzo" | "mayo" | "noviembre" | "octubre" | "septiembre" | "set" | "setiembre"
    ) || (!sole_english && matches!(lower, "ago" | "feb" | "jul" | "jun" | "mar" | "may" | "nov" | "oct" | "sep" | "sept"))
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
    is_despues(lower) || crate::move_head::is_mas(lower) || matches!(
        lower,
        "after" | "ago" | "antes" | "around" | "before" | "beginning" | "between" | "by" | "circa" | "comenzando"
            | "comienzos" | "como" | "dentro" | "desde" | "during" | "earlier" | "early"
            | "empezando" | "end" | "entre" | "eod" | "fin" | "final" | "finales" | "fines" | "from" | "greater"
            | "hace" | "hasta" | "hence" | "inicio" | "inicios" | "late" | "later" | "mediados"
            | "mid" | "middle" | "past" | "principios" | "prior" | "pronto" | "que" | "since" | "start" | "starting"
            | "tan" | "temprano" | "through" | "thru" | "till" | "to" | "until" | "viene" | "within"
    )
}

/// Byte offset of the relation when UAX #29 retains a negation and
/// its relation in one token across WORD JOINER or BOM characters.
pub(crate) fn joined_negation(token: &str) -> Option<usize> {
    if !token.contains(crate::one_pass_filters::CUE_SEPARATORS) {
        return None;
    }
    match crate::one_pass_filters::cue_parts(token).as_slice() {
        [(0, cue), (at, relation)] if cue.eq_ignore_ascii_case("no") || cue.eq_ignore_ascii_case("not") => {
            is_negatable_relation(relation).then_some(*at)
        }
        _ => None,
    }
}

pub(crate) fn is_negatable_relation(word: &str) -> bool {
    with_lowercase(word, |word| {
        if is_despues(word) || crate::move_head::is_mas(word) {
            return true;
        }
        matches!(
            word,
            "after"
                | "before"
                | "by"
                | "earlier"
                | "fewer"
                | "from"
                | "greater"
                | "later"
                | "less"
                | "longer"
                | "more"
                | "over"
                | "prior"
                | "shorter"
                | "since"
                | "till"
                | "under"
                | "until"
                | "antes"
                | "anterior"
                | "desde"
                | "hasta"
                | "menos"
                | "posterior"
        )
    })
}

/// Whether a lowercased Spanish token is an article, a demonstrative,
/// `buena` or `mismo`, which can change what the time word after it means:
/// `mañana` alone is tomorrow, `la mañana`, `esa mañana`, `buena mañana`
/// and `esa misma mañana` are a morning, and `cada mañana` every morning
/// (#3534, #3536).
#[rustfmt::skip]
pub(crate) fn is_es_determiner(lower: &str) -> bool {
    matches!(
        lower,
        "buena" | "cada" | "el" | "esa" | "esas" | "ese" | "esos" | "esta" | "estas" | "este" | "estos" | "la" | "las"
            | "los" | "misma" | "mismo" | "toda" | "todas" | "todo" | "todos" | "un" | "una" | "unas" | "unos"
    )
}

/// Whether `qualifier` is the business-day adjective of `day`.
///
/// Singular stays with singular (`día hábil`, `día laborable`, `día
/// laboral`) and plural with plural. A written count may be glued to the
/// day (`2días hábiles`). Combining accents are the same words as the
/// precomposed and plain spellings.
pub(crate) fn is_es_business_day_qualifier(day: &str, qualifier: &str) -> bool {
    match (es_day_token(day), es_business_qualifier(qualifier)) {
        (Some(day_plural), Some(qualifier_plural)) => day_plural == qualifier_plural,
        _ => false,
    }
}

/// `Some(plural)` when `token` is `día` or `días`, or that word with a
/// leading digit run glued on (`2días`).
fn es_day_token(token: &str) -> Option<bool> {
    let rest = token.trim_start_matches(|c: char| c.is_ascii_digit());
    if rest.is_empty() {
        return None;
    }
    with_lowercase(rest, |rest| match rest {
        "dia" | "día" | "di\u{0301}a" => Some(false),
        "dias" | "días" | "di\u{0301}as" => Some(true),
        _ => None,
    })
}

/// `Some(plural)` when `token` is a Spanish business-day adjective.
fn es_business_qualifier(token: &str) -> Option<bool> {
    with_lowercase(token, |token| match token {
        "habil" | "hábil" | "ha\u{0301}bil" | "laborable" | "laboral" => Some(false),
        "habiles" | "hábiles" | "ha\u{0301}biles" | "laborables" | "laborales" => Some(true),
        _ => None,
    })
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
        || tok.chars().all(|c| {
            matches!(c, ':' | '/' | '-' | '.' | ',' | '<' | '>' | '=' | '\u{2264}' | '\u{2265}' | '\u{2a7d}' | '\u{2a7e}')
        })
        // `lás` and `la` plus a combining acute are the same articles the
        // time grammar folds before it reads a signed clock.
        || crate::spanish_clock::is_signed_article(tok)
    {
        return true;
    }
    // A token joined by an invisible separator enters the window only
    // when its words are a comparator cue, or a negated head over one
    // completed by the word just before or after it, by the same test
    // that keeps such a token whole for the grammar: a joined
    // comparator head reaches the grammar whole, and joined words
    // that are no cue do not pull their neighbours into the window.
    if tok.contains(crate::one_pass_filters::CUE_SEPARATORS) && crate::one_pass_filters::cue_parts(tok).len() > 1 {
        let before = text.get(..s).unwrap_or_default().split_whitespace().next_back();
        let after = text
            .get(e..)
            .unwrap_or_default()
            .split_whitespace()
            .next()
            .map(|w| w.trim_end_matches(|c: char| !c.is_alphanumeric()));
        return crate::one_pass_filters::joined_window_comparison(tok, before, after);
    }
    with_lowercase(tok, |lower| {
        matches!(
            lower,
            "a" | "after" | "ago" | "al" | "an" | "and" | "around" | "as" | "at" | "before" | "beginning" | "between"
                | "business" | "by" | "circa" | "comenzando" | "como" | "con" | "cuarto" | "de" | "del" | "dentro"
                | "desde" | "during" | "each" | "earlier" | "early" | "el" | "empezando" | "en" | "end" | "entre" | "esta"
                | "este" | "for" | "from" | "greater" | "hace" | "half" | "hasta" | "hence" | "in" | "la" | "las"
                | "late" | "later" | "less" | "los" | "media" | "menos" | "mid" | "middle" | "more"
                | "o" | "oclock" | "of" | "on" | "or" | "para" | "past" | "por" | "prior" | "pronto" | "que" | "since"
                | "start" | "starting" | "tan" | "temprano" | "than" | "the" | "through" | "thru" | "till" | "to" | "un" | "una"
                | "unas" | "unos"
                // The words of a comparator head on a value, so the grammar
                // sees the head the filter step would widen: `over`, `at
                // least`, `up to`, `por lo menos`, `como minimo`.
                | "above" | "below" | "exceeding" | "fewer" | "higher" | "least" | "lo" | "longer" | "lower"
                | "max" | "maximo" | "maximum" | "máximo" | "minimum" | "minimo" | "mínimo" | "most" | "over"
                | "ma\u{0301}ximo" | "mi\u{0301}nimo" | "shorter" | "under" | "up"
                // The part of a period: `eod tomorrow`, `al final de mañana`, `a principios de julio`.
                | "comienzos" | "eod" | "fin" | "final" | "finales" | "fines" | "inicio" | "inicios" | "mediados" | "principios"
                | "until" | "viene" | "within" | "working" | "y"
                | "primer" | "primera" | "primero" | "tercer" | "tercera" | "tercero"
        ) || crate::move_head::is_mas(lower) || is_grammar_trigger(lower)
            || glued_bound_suffix(lower)
            || (matches!(lower, "fin" | "fines") && de_semana_follows(text, e))
            || (is_es_number_word(lower) && !spelled_clock_hour(text, s, e))
            || is_es_ordinal_ctx(lower)
    })
}

/// `later's` and `earlier's` are one UAX #29 token. The grammar still
/// reads the suffix and treats the apostrophe as clause punctuation.
pub(crate) fn glued_bound_suffix(lower: &str) -> bool {
    let Some(at) = lower.find(['\'', '\u{2019}']) else { return false };
    matches!(&lower[..at], "later" | "earlier") && matches!(&lower[at..], "'" | "'s" | "\u{2019}" | "\u{2019}s")
}

/// Whether a lowercased token continues a Spanish ordinal day inside a
/// time window: the masculine ordinal words from fifth to thirtieth that
/// head or continue a day of the month (`el quinto de julio`, `el
/// trigésimo primero de julio`), and the `º` and `ª` indicators of a
/// dotted abbreviation (`1.º`, `1.ª`, whose dot the tokenizer drops).
/// Without them the window stops before the ordinal and the grammar
/// reads the month alone, or the last word of a compound ordinal alone.
#[rustfmt::skip]
pub(crate) fn is_es_ordinal_ctx(lower: &str) -> bool {
    matches!(
        lower,
        "quinto" | "sexto" | "séptimo" | "septimo" | "sétimo" | "setimo" | "octavo" | "noveno" | "nono"
            | "décimo" | "decimo" | "undécimo" | "undecimo" | "duodécimo" | "duodecimo" | "decimoctavo"
            | "vigésimo" | "vigesimo" | "trigésimo" | "trigesimo" | "º" | "ª"
    )
}

/// Spanish cardinal number words, for durations (`dos horas`, `tres días`).
pub(crate) fn is_es_number_word(lower: &str) -> bool {
    is_es_day_number(lower)
        || matches!(
            lower,
            "cero" | "cuarenta" | "cincuenta" | "sesenta" | "setenta" | "ochenta" | "noventa" | "cien" | "ciento"
        )
}

/// A Spanish cardinal from one through thirty. The clock window also
/// recognizes the multiword day `treinta y uno`.
#[rustfmt::skip]
pub(crate) fn is_es_day_number(lower: &str) -> bool {
    matches!(lower,
        "uno" | "dos" | "tres" | "cuatro" | "cinco" | "seis" | "siete" | "ocho" | "nueve" | "diez"
            | "once" | "doce" | "trece" | "catorce" | "quince" | "dieciseis" | "dieciséis"
            | "diecisiete" | "dieciocho" | "diecinueve" | "veinte" | "veintiun" | "veintiún"
            | "veintiuno" | "veintiuna" | "veintidos" | "veintidós" | "veintitres" | "veintitrés"
            | "veinticuatro" | "veinticinco" | "veintiseis" | "veintiséis" | "veintisiete"
            | "veintiocho" | "veintinueve" | "treinta"
    )
}

/// Whether the number word at `s..e` is the hour of a clock said with
/// `horas` or its abbreviations: `a las quince horas`, `hasta las trece horas`. The grammar has
/// no spelled clock in `horas`, so the word stays out of the window rather
/// than give a duration of that many hours.
fn spelled_clock_hour(text: &str, s: usize, e: usize) -> bool {
    fn bare(word: &str) -> &str {
        word.trim_matches(|c: char| !c.is_alphanumeric())
    }
    let next = bare(text[e..].split_whitespace().next().unwrap_or_default());
    if !with_lowercase(next, |n| matches!(n, "hora" | "horas" | "h" | "hr" | "hrs" | "hs")) {
        return false;
    }
    let mut before = text[..s].split_whitespace().rev();
    let Some(article) = before.next().map(bare) else { return false };
    if !(article.eq_ignore_ascii_case("la") || article.eq_ignore_ascii_case("las")) {
        return false;
    }
    // `las quince horas` opening the query, or after a clock cue; `durante
    // las trece horas` stays a duration.
    before.next().map(bare).is_none_or(|cue| {
        with_lowercase(cue, |cue| {
            matches!(cue, "" | "a" | "de" | "hasta" | "desde" | "sobre" | "hacia" | "para" | "son")
        })
    })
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
/// neither. A date range that holds the whole phrase ends on the weekend.
pub(crate) fn splits_weekend(text: &str, starts: &[u32], ends: &[u32], lo: u32, hi: u32, date_range: bool) -> bool {
    let tok = |k: usize| &text[starts[k] as usize..ends[k] as usize];
    (starts.partition_point(|&s| s < lo)..ends.partition_point(|&e| e <= hi)).any(|k| {
        k >= 2
            && !(date_range && starts[k - 2] >= lo)
            && tok(k).eq_ignore_ascii_case("semana")
            && tok(k - 1).eq_ignore_ascii_case("de")
            && (tok(k - 2).eq_ignore_ascii_case("fin") || tok(k - 2).eq_ignore_ascii_case("fines"))
    })
}

/// Include a comparison sign just before the time window. The word
/// tokenizer omits these signs, but the grammar uses them to set the bound.
/// A sign that ends another operator (`->`, `=>`, `<>`, `!>`, `|>`, `>>=`,
/// `!>=`, `<<=`) stays out: the grammar does not read it as a comparison.
pub(crate) fn signed_window_start(text: &str, start: usize) -> usize {
    text.get(..start).and_then(turbo_grammar::time::comparison_prefix).map_or(start, |(at, _)| at)
}

/// Canonicalizes a language code by trimming whitespace, ASCII-lowercasing,
/// and mapping ISO 639-2/B bibliographic codes used by the supported stemmers,
/// stopword lists, and grammars to their ISO 639-3 counterparts.
pub(crate) fn normalize_language_code(lang: &str) -> String {
    let lower = lang.trim().to_ascii_lowercase();
    match lower.as_str() {
        "dut" => "nld".to_owned(),
        "fre" => "fra".to_owned(),
        "ger" => "deu".to_owned(),
        "gre" => "ell".to_owned(),
        "rum" => "ron".to_owned(),
        _ => lower,
    }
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
        match normalize_language_code(lang).as_str() {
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
