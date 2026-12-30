//! A comparison or move of a length of time that the grammar refuses to
//! shift by: `less than 1.5 seconds ago`, `hace menos de 1,5 segundos`,
//! `minder dan 1,5 seconde geleden`, `in 1 day and 1.5 months`. Bounds
//! are whole seconds, so the grammar moves a point by a length that comes
//! to no whole second only to the second it lands in, and refuses a
//! window of such a length, which has no end inside a second, and a
//! fraction of a unit with no fixed length (`1.5 months`); it reads no
//! bound from the phrase. Its parts can still read alone: the comparison
//! and the start of the length as a duration (`menos de 1,5 segundos`
//! after `hace`, `less than 1.01 minutes` before `and 1.5 seconds ago`),
//! or the calendar prefix of a mixed move (`in 1 day` before `and 1.5
//! months`). The phrase is refused as a whole instead:
//! those partial readings are dropped, and [`crate::stranded_head`]
//! keeps the comparison head in the free text with the length, though
//! its words are stopwords.

mod length;

use turbo_analysis::{Document, Span};

use self::length::{LangMask, is_es_day_qualifier, is_refused_length, is_unit, is_vulgar_fraction, unit_info};
pub(crate) use self::length::{has_fraction, inexact_fraction, is_length_word};
use crate::model::{FilterKind, QueryFilter};
use crate::one_pass_filters::{same_line_gap_char, source_word_spans};
use crate::stranded_head::head_len;

/// How many words a length can take between the comparison and the
/// relation: `1.5 business days`, `1.01 minutes and 1.5 seconds`.
const MAX_LENGTH_WORDS: usize = 8;

/// A refused length of time, optionally preceded by a comparison head,
/// on one line, as token indices into the query's words.
struct RefusedLength {
    head: usize,
    length: usize,
    end: usize,
    langs: LangMask,
}

/// Whether adjacent tokens in `lo..=hi` sit on one line with no
/// sentence-ending punctuation between them (allowing a vulgar fraction
/// character that was skipped by the word tokenizer).
fn inline_range(src: &str, toks: &[Span], lo: usize, hi: usize) -> bool {
    (lo..hi).all(|k| {
        let gap = &src[toks[k].end as usize..toks[k + 1].start as usize];
        gap == "-" || gap.chars().all(|c| same_line_gap_char(c) || is_vulgar_fraction(c))
    })
}

fn head_lang(words: &[&str]) -> u8 {
    match words.last().copied() {
        Some("than" | "least" | "most" | "over" | "under" | "above" | "below" | "to") => LangMask::EN,
        Some("de" | "menos" | "máximo" | "maximo" | "mínimo" | "minimo" | "sumo" | "más" | "mas") => LangMask::ES,
        Some(
            "dan" | "minstens" | "minste" | "hoogstens" | "hoogste" | "hooguit" | "maximaal" | "minimaal" | "boven"
            | "onder",
        ) => LangMask::NL,
        _ => 0,
    }
}

fn phrase_langs(lower: &[String], head: usize, length: usize, end: usize) -> LangMask {
    let mut mask = LangMask::default();
    if head < length {
        let words: Vec<&str> = lower[head..length].iter().map(String::as_str).collect();
        let h = head_lang(&words);
        if h != 0 {
            mask.add(h);
            return mask;
        }
    }
    for w in &lower[length..=end] {
        if let Some((_, bits)) = unit_info(w) {
            mask.add(bits);
        } else if is_es_day_qualifier(w) {
            mask.add(LangMask::ES);
        }
    }
    mask
}

/// Byte offset where the length text begins, backing up into a preceding
/// vulgar fraction character if the word tokenizer skipped it.
fn length_start_byte(src: &str, toks: &[Span], length: usize) -> u32 {
    if length > 0 {
        let prev_end = toks[length - 1].end as usize;
        let cur_start = toks[length].start as usize;
        let gap = &src[prev_end..cur_start];
        if let Some(off) = gap.find(is_vulgar_fraction) {
            return (prev_end + off) as u32;
        }
    }
    toks[length].start
}

/// Each comparison head (`more than`, `no más de`, `minder dan`, `at
/// most`) that stands right before a refused length of time.
fn length_comparisons(src: &str, toks: &[Span], lower: &[String]) -> Vec<RefusedLength> {
    let mut out = Vec::new();
    for length in 1..toks.len() {
        let Some(end) = length_end(lower, length) else { continue };
        let words: Vec<&str> = lower[length.saturating_sub(3)..length].iter().map(String::as_str).collect();
        let Some(head) = head_len(&words).map(|n| length - n) else { continue };
        let start_byte = length_start_byte(src, toks, length);
        if inline_range(src, toks, head, end) && is_refused_length(&src[start_byte as usize..toks[end].end as usize]) {
            let langs = phrase_langs(lower, head, length, end);
            out.push(RefusedLength { head, length, end, langs });
        }
    }
    out
}

/// Each refused length of time (with an optional comparison head) in the
/// query, for dropping partial filters inside a refused move.
fn refused_lengths(src: &str, toks: &[Span], lower: &[String]) -> Vec<RefusedLength> {
    let mut out = Vec::new();
    for length in 0..toks.len() {
        let Some(end) = length_end(lower, length) else { continue };
        // A comma in "$1,234 ½ hour ago" belongs to the price.
        // Do not use that amount as the integer part of the shift.
        let token = toks[length];
        let tail = &src[token.end as usize..];
        if tail.starts_with(char::is_whitespace)
            && tail.trim_start().starts_with(is_vulgar_fraction)
            && crate::extract::is_currency_adjacent(src, token.start as usize, token.end as usize)
        {
            continue;
        }
        let head = if length > 0 {
            let words: Vec<&str> = lower[length.saturating_sub(3)..length].iter().map(String::as_str).collect();
            head_len(&words).map_or(length, |n| length - n)
        } else {
            length
        };
        let start_byte = length_start_byte(src, toks, length);
        if inline_range(src, toks, head, end) && is_refused_length(&src[start_byte as usize..toks[end].end as usize]) {
            let langs = phrase_langs(lower, head, length, end);
            out.push(RefusedLength { head, length, end, langs });
        }
    }
    out
}

fn lowercase(src: &str, toks: &[Span]) -> Vec<String> {
    toks.iter().map(|t| crate::lang_model::compose_es_accents(&src[t.range()]).to_lowercase()).collect()
}

/// The last word of the longest length of time that starts at word
/// `at`: only length words, the last of them a unit.
fn length_end(lower: &[String], at: usize) -> Option<usize> {
    let words = lower[at..].iter().take(MAX_LENGTH_WORDS).take_while(|w| is_length_word(w));
    words.enumerate().filter(|(_, w)| is_unit(w)).last().map(|(k, _)| at + k)
}

/// The source spans of comparison heads before a refused length of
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

/// The span of a refused length (with optional comparison head) together
/// with a language-matched move cue (`ago`, `later`, `from now` in EN;
/// `geleden`, `vanaf nu`, `later` in NL; `después` with no `de` after
/// it, `a partir de ahora` in ES after the length; or `in` in EN,
/// `hace`/`en` in ES, `over` in NL before the phrase).
fn move_span(src: &str, toks: &[Span], lower: &[String], c: &RefusedLength) -> Option<Span> {
    let phrase = Span::new(toks[c.head].start, toks[c.end].end);
    let after: Vec<&str> = lower[c.end + 1..].iter().take(4).map(String::as_str).collect();
    let suffix_words = match after.as_slice() {
        ["a", "partir", "de", "ahora"] if c.langs.allows(LangMask::ES) => 4,
        ["from", "now", ..] if c.langs.allows(LangMask::EN) => 2,
        ["vanaf", "nu", ..] if c.langs.allows(LangMask::NL) => 2,
        ["ago", ..] if c.langs.allows(LangMask::EN) => 1,
        ["geleden", ..] if c.langs.allows(LangMask::NL) => 1,
        ["later", ..] if c.langs.allows(LangMask::EN) || c.langs.allows(LangMask::NL) => 1,
        // `después de` ties the length to what follows, as `after` does
        // (`1,5 meses después de la reunión`): it moves nothing here.
        ["después" | "despues" | "despue\u{0301}s", "de" | "del", ..] => 0,
        ["después" | "despues" | "despue\u{0301}s", ..] if c.langs.allows(LangMask::ES) => 1,
        _ => 0,
    };
    if suffix_words > 0 && inline_range(src, toks, c.end, c.end + suffix_words) {
        return Some(Span::new(phrase.start, toks[c.end + suffix_words].end));
    }
    if c.head > 0 && inline_range(src, toks, c.head - 1, c.head) {
        let prefix_matches = match lower[c.head - 1].as_str() {
            "in" => c.langs.allows(LangMask::EN),
            "hace" | "en" => c.langs.allows(LangMask::ES),
            "over" => c.langs.allows(LangMask::NL),
            _ => false,
        };
        if prefix_matches {
            return Some(Span::new(toks[c.head - 1].start, phrase.end));
        }
    }
    None
}

/// Drops the filters inside a refused length move (backward or forward,
/// with or without a comparison head) when no filter reads the whole
/// move: what is left are readings of its parts.
pub(crate) fn drop_refused_moves(doc: &Document, filters: &mut Vec<QueryFilter>) {
    let src = doc.source();
    if filters.is_empty() || !has_fraction(src) {
        return;
    }
    let toks = source_word_spans(doc);
    let lower = lowercase(src, &toks);
    let refused: Vec<Span> = refused_lengths(src, &toks, &lower)
        .into_iter()
        .filter_map(|c| {
            let span = move_span(src, &toks, &lower, &c)?;
            (!filters.iter().any(|f| f.span.contains(span))).then_some(span)
        })
        .collect();
    // A numeral in a full date cannot supply the integer part of
    // `½ months ago`. Both the hyphens in `2026-07-01` and the dots in
    // `01.07.2026` can occur inside the length scan.
    let date_before_fraction = |f: &QueryFilter| {
        matches!(&f.kind, FilterKind::Temporal(t) if t.grain == turbo_analysis_layers::TimeGrain::Day)
            && f.surface.matches(['-', '.', '/']).count() == 2
            && src[f.span.end as usize..].trim_start().starts_with(is_vulgar_fraction)
    };
    filters.retain(|f| !refused.iter().any(|span| span.contains(f.span)) || date_before_fraction(f));
}
