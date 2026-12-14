//! A comparison of a length of time that the grammar refuses to move a
//! time by: `more than 1.5 seconds ago`, `hace menos de 1,5 segundos`,
//! `meer dan 1,5 seconde geleden`. Bounds are whole seconds, so the
//! grammar refuses a length that comes to no whole second, and a fraction
//! of a unit with no fixed length (`1.5 months`), and reads no bound from
//! the phrase. Its parts can still read alone: the comparison and the
//! start of the length as a duration (`no más de 1,5 segundos` after
//! `hace`, `more than 1.01 minutes` before `and 1.5 seconds ago`). The
//! phrase is refused as a whole instead: those readings are dropped, and
//! [`crate::stranded_head`] keeps the comparison head in the free text
//! with the length, though its words are stopwords.

use turbo_analysis::{Document, Span};

use crate::lang_model::{is_es_number_word, with_lowercase};
use crate::model::QueryFilter;
use crate::one_pass_filters::source_word_spans;
use crate::stranded_head::head_len;

/// How many words a length can take between the comparison and the
/// relation: `1.5 business days`, `a month and a half`.
const MAX_LENGTH_WORDS: usize = 6;

/// The last word of a length of time, in English, Spanish or Dutch: a
/// unit of the time grammars' lexicons, or the qualifier after a Spanish
/// working day (`días hábiles`, `días laborables`).
#[rustfmt::skip]
fn is_unit(lower: &str) -> bool {
    matches!(
        lower,
        "second" | "seconds" | "sec" | "secs" | "minute" | "minutes" | "min" | "mins" | "hour" | "hours" | "hr" | "hrs"
            | "day" | "days" | "night" | "nights" | "week" | "weeks" | "wk" | "wks" | "fortnight" | "fortnights"
            | "weekend" | "weekends" | "weekday" | "weekdays" | "month" | "months" | "quarter" | "quarters"
            | "year" | "years" | "yr" | "yrs" | "decade" | "decades"
            | "segundo" | "segundos" | "seg" | "segs" | "minuto" | "minutos" | "hora" | "horas" | "hra" | "hras" | "hs"
            | "día" | "días" | "dia" | "dias" | "noche" | "noches" | "semana" | "semanas" | "quincena" | "quincenas"
            | "finde" | "findes" | "mes" | "meses" | "trimestre" | "trimestres" | "semestre" | "semestres"
            | "año" | "años" | "anos" | "década" | "décadas" | "decada" | "decadas" | "decenio" | "decenios"
            | "hábil" | "hábiles" | "habil" | "habiles" | "laborable" | "laborables" | "laboral" | "laborales"
            | "seconde" | "seconden" | "minuut" | "minuten" | "kwartier" | "kwartieren" | "uur" | "uren"
            | "dag" | "dagen" | "etmaal" | "nacht" | "nachten" | "werkdag" | "werkdagen" | "weekdag" | "weekdagen"
            | "weken" | "weekenden" | "maand" | "maanden" | "mnd" | "kwartaal" | "kwartalen" | "jaar" | "jaren" | "jr"
            | "decennium" | "decennia"
    )
}

/// A word a length of time can hold before its unit: a written number,
/// a number word, an amount word or a qualifier of the unit (`1.5`, `three
/// and a half`, `un par de`, `een paar`, `business`). A length with any
/// other word (`5 reports on weekends`) is no length of time.
#[rustfmt::skip]
fn is_length_word(lower: &str) -> bool {
    !lower.chars().any(char::is_alphabetic)
        || is_unit(lower)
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
                | "een" | "en" | "halve" | "anderhalf" | "paar" | "wat" | "enige" | "enkele" | "meerdere" | "aantal"
                | "twee" | "drie" | "vier" | "vijf" | "zes" | "zeven" | "acht" | "negen" | "tien" | "elf" | "twaalf"
                | "dertien" | "veertien" | "vijftien" | "zestien" | "zeventien" | "achttien" | "negentien"
                | "twintig" | "dertig" | "veertig" | "vijftig" | "zestig" | "zeventig" | "tachtig" | "negentig"
                | "honderd"
        )
}

/// Whether a length holds a fraction (`1.5`, `1,5`, `1/2`, `½`, `half`,
/// `anderhalf`, `media`). The grammar moves a day by any whole count of
/// a unit, so only a fraction can be the length it refuses. A whole
/// length that does not join the day (`more than 3 days after the end of
/// the day`) keeps its own filters.
fn has_fraction(text: &str) -> bool {
    let vulgar = |c: char| matches!(c, '\u{00BC}'..='\u{00BE}' | '\u{2150}'..='\u{215E}');
    let decimal = |w: &[u8]| w[0].is_ascii_digit() && matches!(w[1], b'.' | b',' | b'/') && w[2].is_ascii_digit();
    let fraction_word = |w: &str| {
        with_lowercase(w, |w| matches!(w, "half" | "halve" | "anderhalf" | "kwart" | "media" | "medio" | "cuarto"))
    };
    text.chars().any(vulgar)
        || text.as_bytes().windows(3).any(decimal)
        || text.split(|c: char| !c.is_alphabetic()).any(fraction_word)
}

/// A comparison head and the fractional length of time right after it,
/// on one line, as token indices into the query's words.
struct LengthComparison {
    head: usize,
    length: usize,
    end: usize,
}

/// Whether adjacent tokens in `lo..=hi` sit on one line with no
/// sentence-ending punctuation between them.
fn inline_range(src: &str, toks: &[Span], lo: usize, hi: usize) -> bool {
    (lo..hi).all(|k| {
        let gap = &src[toks[k].end as usize..toks[k + 1].start as usize];
        gap == "-" || gap.chars().all(crate::one_pass_filters::same_line_gap_char)
    })
}

/// Each comparison head (`more than`, `no más de`, `minder dan`, `at
/// most`) that stands right before a fractional length of time. `lower`
/// holds the words of `toks` in lowercase.
fn length_comparisons(src: &str, toks: &[Span], lower: &[String]) -> Vec<LengthComparison> {
    let mut out = Vec::new();
    for length in 1..toks.len() {
        let Some(end) = length_end(lower, length) else { continue };
        let words: Vec<&str> = lower[length.saturating_sub(3)..length].iter().map(String::as_str).collect();
        let Some(head) = head_len(&words).map(|n| length - n) else { continue };
        if inline_range(src, toks, head, length)
            && has_fraction(&src[toks[length].start as usize..toks[end].end as usize])
        {
            out.push(LengthComparison { head, length, end });
        }
    }
    out
}

fn lowercase(src: &str, toks: &[Span]) -> Vec<String> {
    toks.iter().map(|t| src[t.range()].to_lowercase()).collect()
}

/// The last word of the longest length of time that starts at word
/// `at`: only length words, the last of them a unit.
fn length_end(lower: &[String], at: usize) -> Option<usize> {
    let words = lower[at..].iter().take(MAX_LENGTH_WORDS).take_while(|w| is_length_word(w));
    words.enumerate().filter(|(_, w)| is_unit(w)).last().map(|(k, _)| at + k)
}

/// The source spans of comparison heads before a fractional length of
/// time that no filter overlaps: the grammar refused the comparison, so
/// the head bounds nothing and the stopword step would drop it.
pub(crate) fn heads_of_refused_lengths(src: &str, toks: &[Span], filters: &[Span]) -> Vec<Span> {
    if !has_fraction(src) {
        return Vec::new();
    }
    length_comparisons(src, toks, &lowercase(src, toks))
        .into_iter()
        .filter(|c| !filters.iter().any(|f| f.overlaps(Span::new(toks[c.head].start, toks[c.end].end))))
        .map(|c| Span::new(toks[c.head].start, toks[c.length].start))
        .collect()
}

/// The span of a comparison of a fractional length together with the
/// move cue that shifts a time (`ago`, `later`, `from now`, `geleden`,
/// `vanaf nu`, `después`, `a partir de ahora` after the length, or
/// `hace`, `in`, `en`, `over` before the comparison).
fn move_span(src: &str, toks: &[Span], lower: &[String], c: &LengthComparison) -> Option<Span> {
    let phrase = Span::new(toks[c.head].start, toks[c.end].end);
    let after: Vec<&str> = lower[c.end + 1..].iter().take(4).map(String::as_str).collect();
    let suffix_words = match after.as_slice() {
        ["a", "partir", "de", "ahora"] => 4,
        ["from", "now", ..] | ["vanaf", "nu", ..] => 2,
        ["ago" | "geleden" | "later" | "después" | "despues" | "despue\u{0301}s", ..] => 1,
        _ => 0,
    };
    if suffix_words > 0 && inline_range(src, toks, c.end, c.end + suffix_words) {
        return Some(Span::new(phrase.start, toks[c.end + suffix_words].end));
    }
    if c.head > 0
        && matches!(lower[c.head - 1].as_str(), "hace" | "in" | "en" | "over")
        && inline_range(src, toks, c.head - 1, c.head)
    {
        return Some(Span::new(toks[c.head - 1].start, phrase.end));
    }
    None
}

/// Drops the filters inside a comparison of a fractional length that
/// moves a time (backward or forward) when no filter reads the whole
/// move: what is left are readings of its parts.
pub(crate) fn drop_refused_moves(doc: &Document, filters: &mut Vec<QueryFilter>) {
    let src = doc.source();
    if filters.is_empty() || !has_fraction(src) {
        return;
    }
    let toks = source_word_spans(doc);
    let lower = lowercase(src, &toks);
    let refused: Vec<Span> = length_comparisons(src, &toks, &lower)
        .into_iter()
        .filter_map(|c| {
            let span = move_span(src, &toks, &lower, &c)?;
            (!filters.iter().any(|f| f.span.contains(span))).then_some(span)
        })
        .collect();
    filters.retain(|f| !refused.iter().any(|span| span.contains(f.span)));
}
