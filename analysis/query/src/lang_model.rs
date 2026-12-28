//! Model-free script evidence and query lexical helpers.

use turbo_analysis::{Annotator, Error, ModelRef, Refs, View};
use turbo_analysis_layers::{Language, LanguageSpans, Sentences, Tokens};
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
            | "menos" | "million" | "minus" | "negatief" | "negative" | "nine" | "nineteen" | "ninety"
            | "once" | "one" | "pair" | "per"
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

/// Compose decomposed Spanish accents for vocabulary checks only. The
/// grammar and the common phrase cache use byte offsets in the original
/// spelling. Composing keeps ñ distinct from n and rejects misplaced accents.
pub(crate) fn compose_es_accents(token: &str) -> std::borrow::Cow<'_, str> {
    use turbo_unicode::normalize::{Form, normalize};
    if !token.is_ascii() && token.contains(['\u{301}', '\u{303}', '\u{308}']) {
        let mut composed = String::new();
        normalize(Form::Nfc, token, &mut composed);
        composed.into()
    } else {
        token.into()
    }
}

/// Accepted spellings on lowercased tokens. Keep the original bytes for spans.
pub(crate) fn is_despues(lower: &str) -> bool {
    matches!(lower, "después" | "despues" | "despue\u{0301}s")
}

/// Whether a token starts a Spanish time window. The relation words
/// (`antes`, `después`, `desde`, `hasta`, `partir`, `posterior`) start one
/// too: a year or clock after them is no Spanish trigger (`desde 2016`,
/// `posterior a 2016`), and a long clock phrase puts its trigger too far
/// from them (`antes de las 3 de la tarde`).
#[rustfmt::skip]
pub(crate) fn is_es_time_trigger(tok: &str, sole_english: bool) -> bool {
    !tok.bytes().any(|b| b.is_ascii_digit()) && (2..=16).contains(&tok.len()) && with_lowercase(tok, |l| {
        let word = compose_es_accents(l);
        let l = word.as_ref();
        matches!(
            l,
            "actual" | "ahora" | "anoche" | "anos" | "anteayer" | "anterior" | "anteriores" | "antes" | "antier"
                | "anual" | "anuales" | "anualmente" | "ayer" | "año" | "años" | "bimensual" | "bimensuales" | "bimensualmente" | "calendario"
                | "cada" | "decada" | "decadas" | "década" | "décadas" | "decenio" | "decenios"
                | "desde" | "despues" | "después" | "dia" | "diariamente" | "dias" | "dom" | "domingo" | "domingos" | "día" | "días" | "escolar"
                | "esta" | "estas" | "este" | "estos"
                | "finde" | "findes" | "fiscal" | "habil" | "hábil" | "halloween" | "hasta" | "hora" | "horas" | "hoy" | "hra" | "hras" | "invierno"
                | "jue" | "jueves" | "lun" | "lunes" | "madrugada" | "madrugadas" | "martes"
                | "mañana" | "mañanas" | "medianoche" | "mediodia" | "mediodía" | "mensual" | "mensuales" | "mensualmente" | "mes" | "meses" | "mie" | "mier"
                | "miercoles" | "minuto" | "minutos" | "miércoles" | "navidad" | "noche" | "nochebuena" | "noches"
                | "nochevieja" | "otoño" | "partir" | "pasada" | "pasadas" | "pasado" | "pasados" | "pascua" | "posterior"
                | "primavera" | "proxima" | "proximas" | "proximo" | "proximos" | "próxima" | "próximas" | "próximo" | "próximos"
                | "quincena" | "quincenal" | "quincenales" | "quincenalmente" | "quincenas" | "sab" | "sabado" | "sabados" | "seg"
                | "segundo" | "segundos" | "segs" | "semana" | "semanal" | "semanales" | "semanalmente" | "semanas" | "semestral"
                | "semestrales" | "semestralmente" | "semestre" | "semestres" | "siglo" | "siglos"
                | "siguiente" | "siguientes" | "sábado" | "sábados" | "tarde" | "tardes" | "trimestral" | "trimestrales" | "trimestralmente"
                | "trimestre" | "trimestres" | "ultima" | "ultimas" | "ultimo" | "ultimos" | "verano" | "vie" | "viene" | "viernes" | "última"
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
    "at present", "at the minute", "at the moment", "at the present time", "at this time", "last friday",
    "last monday", "last month", "last night", "last quarter", "last saturday", "last sunday",
    "last thursday", "last tuesday", "last wednesday", "last week", "last weekend", "last year", "next friday",
    "next monday", "next month", "next quarter", "next saturday", "next sunday", "next thursday", "next tuesday",
    "next wednesday", "next week", "next weekend", "next year", "now", "right now", "this afternoon", "this evening", "this friday",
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
    matches!(prev, b':' | b'/' | b'-' | b'.') || matches!(next, b':' | b'/' | b'-' | b'.') || half_follows(&text[e..])
}

/// Whether `and a half` or `and half` follows, so the number before it
/// is a length's amount as `1.5` or `one` is: `less than 1 and a half
/// days after today`. The grammar reads the half across a line break as
/// it does after `one`, so the words may be on two lines.
fn half_follows(after: &str) -> bool {
    let mut words = after.split_whitespace();
    let mut next = || words.next().unwrap_or_default();
    if !with_lowercase(next(), |w| w == "and") {
        return false;
    }
    let word = next();
    with_lowercase(word, |w| w == "half")
        || with_lowercase(word, |w| w == "a") && with_lowercase(next(), |w| w == "half")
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
            | "tan" | "temprano" | "through" | "thru" | "til" | "till" | "to" | "until" | "viene" | "within"
    )
}

/// Byte offset of the relation when UAX #29 retains a negation and
/// its relation in one token across a separator or dash.
pub(crate) fn joined_negation(token: &str) -> Option<usize> {
    if !token.contains(crate::one_pass_filters::CUE_SEPARATORS) {
        return crate::move_head::joined_no_mas(token);
    }
    match crate::one_pass_filters::cue_parts(token).as_slice() {
        [(0, cue), (at, relation)] if cue.eq_ignore_ascii_case("no") || cue.eq_ignore_ascii_case("not") => {
            is_negatable_relation(relation).then_some(*at).or_else(|| crate::move_head::joined_no_mas(token))
        }
        _ => crate::move_head::joined_no_mas(token),
    }
}

/// Whether a word reads as a temporal negation cue: English `no` and
/// `not`, and Dutch `niet`. The negation attachment only consumes the cue
/// when it forms a negated comparison head; a stray cue that no filter
/// read stays in the residual terms and the free text instead of dropping
/// as a stopword (`#4238`).
pub(crate) fn is_negation_word(word: &str) -> bool {
    word.eq_ignore_ascii_case("no") || word.eq_ignore_ascii_case("not") || word.eq_ignore_ascii_case("niet")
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
                | "til"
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

mod business_day;
mod second_article;
mod vague_length;
pub(crate) use business_day::is_es_business_day_qualifier;
pub(crate) use second_article::second_article_start;
use vague_length::clock_unit_follows;

/// Whether a token may sit in a time window around a trigger. `no` and
/// `not` never do: the grammar reads `no later than 3pm` as `before`, so
/// it gets `later than 3pm` and the filter flips the negated bound itself.
#[rustfmt::skip]
pub(crate) fn is_time_ctx(text: &str, s: usize, e: usize, trig: bool) -> bool {
    let Some(tok) = text.get(s..e) else { return false };
    if turbo_grammar::lang::half_starts_count(tok, &text[e..]) { return false; }
    if trig {
        return true;
    }
    let has_digit = tok.bytes().any(|b| b.is_ascii_digit());
    if (has_digit
        && !crate::extract::is_currency_adjacent(text, s, e)
        && !crate::extract::follows_bare_priced_fraction(text, s))
        || tok.chars().all(|c| {
            matches!(c, ':' | '/' | '-' | '.' | ',' | '<' | '>' | '=' | '\u{2264}' | '\u{2265}' | '\u{2a7d}' | '\u{2a7e}')
        })
        // `lás` and `la` plus a combining acute are the same articles the
        // time grammar folds before it reads a signed clock.
        || crate::spanish_clock::is_signed_article(tok)
    {
        return true;
    }
    // Keep words joined by an invisible separator in the window only
    // when they form a comparison, alone or with a neighbouring word,
    // or end in the than link the grammar guard reads on its own.
    if tok.contains(crate::one_pass_filters::CUE_SEPARATORS) && crate::one_pass_filters::cue_parts(tok).len() > 1 {
        let before = text.get(..s).unwrap_or_default().split_whitespace().next_back();
        let after = text.get(e..).unwrap_or_default().split_whitespace().next();
        // A leading hyphen belongs to the join: `menos-de` reads `de`.
        let after = after.map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()));
        return crate::one_pass_filters::joined_window_comparison(tok, before, after);
    }
    with_lowercase(tok, |lower| {
        matches!(
            lower,
            "a" | "about" | "after" | "ago" | "al" | "an" | "and" | "around" | "as" | "at" | "before" | "beginning" | "between"
                | "business" | "by" | "circa" | "comenzando" | "como" | "con" | "cuarto" | "de" | "del" | "dentro"
                | "desde" | "during" | "each" | "earlier" | "early" | "el" | "empezando" | "en" | "end" | "entre" | "esta"
                | "este" | "for" | "from" | "greater" | "hace" | "half" | "hasta" | "hence" | "in" | "la" | "las"
                | "late" | "later" | "less" | "los" | "media" | "medio" | "menos" | "mid" | "middle" | "more"
                | "o" | "oclock" | "of" | "on" | "or" | "para" | "past" | "por" | "prior" | "pronto" | "que" | "since"
                | "start" | "starting" | "tan" | "temprano" | "than" | "the" | "through" | "thru" | "til" | "till" | "to" | "un" | "una"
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
                // The tail of a length, carried into the window so the
                // grammar reads what follows its last part: `10 years
                // old`, `5 years, respectively`, Dutch `3 dagen daarna`.
                | "old" | "respectively" | "daarna"
        ) || crate::move_head::is_mas(lower) || is_grammar_trigger(lower)
            // `date` only as the end of `to date`: `current date format`
            // and `due date` stay search words.
            || (lower == "date"
                && text
                    .get(..s)
                    .unwrap_or_default()
                    .split_whitespace()
                    .next_back()
                    .is_some_and(|w| w.eq_ignore_ascii_case("to")))
            || glued_bound_suffix(lower)
            // A vague amount heads a clock length in the window, so the move_anchor guard sees the amount
            // (`few hours after today to tomorrow`, #4768). Before a day unit it stays outside: anchored
            // day windows take whole counts, so a vague-headed day length must not swallow an independent date
            // (`between 1.5 and a few business days from today` keeps
            // `from today`) or finish an ambiguous mixed range (`from
            // 5.12 until a few days ago` stays declined).
            || (matches!(lower, "few" | "several") && clock_unit_follows(text, e))
            || (matches!(lower, "fin" | "fines") && de_semana_follows(text, e))
            || (is_es_number_word(lower) && !spelled_clock_hour(text, s, e))
            || is_es_ordinal_ctx(lower) || turbo_grammar::lang::es::describes_day_period(&text[..s], lower, &text[e..])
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
/// trigésimo primero de julio`), the glued compound the grammar splits
/// into those words (`vigesimoprimero`), and the `º` and `ª` indicators
/// of a dotted abbreviation (`1.º`, `1.ª`, whose dot the tokenizer
/// drops). Without them the window stops before the ordinal and the
/// grammar reads the month alone, or the last word of a compound
/// ordinal alone.
#[rustfmt::skip]
pub(crate) fn is_es_ordinal_ctx(lower: &str) -> bool {
    let word = compose_es_accents(lower);
    let lower = word.as_ref();
    matches!(
        lower,
        "quinto" | "sexto" | "séptimo" | "septimo" | "sétimo" | "setimo" | "octavo" | "noveno" | "nono"
            | "décimo" | "decimo" | "undécimo" | "undecimo" | "duodécimo" | "duodecimo" | "decimoctavo"
            | "vigésimo" | "vigesimo" | "trigésimo" | "trigesimo" | "º" | "ª"
    ) || (lower.len() > 9 && !lower.ends_with(['a', 's']) && turbo_grammar::lang::es::is_ordinal_word(lower))
}

/// Spanish cardinal number words, for durations (`dos horas`, `tres días`).
pub(crate) fn is_es_number_word(lower: &str) -> bool {
    is_es_day_number(lower)
        || matches!(
            lower,
            "cero" | "cuarenta" | "cincuenta" | "sesenta" | "setenta" | "ochenta" | "noventa" | "cien" | "ciento"
        )
}

/// A lowercased token that can be part of a spelled cardinal: the lexicon
/// lookup for ASCII words, the accent-folded number-word check otherwise.
pub(crate) fn is_es_cardinal_word(w: &str) -> bool {
    if w.is_ascii() {
        turbo_grammar::lang::es::is_cardinal_word(w)
    } else {
        turbo_grammar::lang::es::is_number_word(&compose_es_accents(w))
    }
}

/// Whether token `i` is a spelled cardinal word outside an address.
pub(crate) fn is_es_cardinal_token(text: &str, starts: &[u32], ends: &[u32], i: usize) -> bool {
    with_lowercase(&text[starts[i] as usize..ends[i] as usize], is_es_cardinal_word)
        && !turbo_grammar::engine::lexer::in_address(text, starts[i] as usize, ends[i] as usize)
}

/// Whether nothing but whitespace separates token `i` from token `i + 1`.
pub(crate) fn es_whitespace_join(text: &str, starts: &[u32], ends: &[u32], i: usize) -> bool {
    let gap = &text[ends[i] as usize..starts[i + 1] as usize];
    gap.trim().is_empty() && !turbo_grammar::engine::paragraph_break_in(gap)
}

/// A Spanish cardinal from one through thirty. The clock window also
/// recognizes the multiword day `treinta y uno`.
#[rustfmt::skip]
pub(crate) fn is_es_day_number(lower: &str) -> bool {
    matches!(compose_es_accents(lower).as_ref(),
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
