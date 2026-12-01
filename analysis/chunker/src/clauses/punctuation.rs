//! Punctuation on a token or in a gap left by a word tokenizer.
use turbo_analysis::Span;
use turbo_unicode::category::{GeneralCategory, general_category};

use crate::marks;

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Mark {
    Comma,
    Hard,
}

#[inline]
pub(super) fn mark(s: &str) -> Option<Mark> {
    if !marks::may_be_mark(s) {
        return None;
    }
    if marks::is_comma(s) {
        Some(Mark::Comma)
    } else if marks::is_semicolon(s) || marks::is_colon(s) || marks::is_clause_dash(s) {
        Some(Mark::Hard)
    } else {
        None
    }
}

fn sign(c: char) -> bool {
    matches!(c, '+' | '-' | '±' | '−' | '＋' | '－')
}

fn currency(c: char) -> bool {
    general_category(c) == GeneralCategory::Sc
}

fn decimal(c: char) -> bool {
    matches!(c, '.' | ',' | '٫' | '．' | '，' | '﹒' | '﹐')
}

/// An unsigned integer or a fraction whose integer part is omitted.
fn starts_number(text: &str) -> bool {
    text.strip_prefix(decimal).unwrap_or(text).starts_with(char::is_numeric)
}

/// A quote or bracket opening the right clause, or a prefix of its first number.
pub(super) fn opening(s: &str, after: &str) -> bool {
    let mut chars = s.chars();
    let (Some(c), None) = (chars.next(), chars.next()) else { return false };
    match c {
        '"' | '\'' => {
            after.chars().next().is_some_and(|n| !n.is_whitespace() && (!is_closing_mark(n) || starts_number(after)))
        }
        c if sign(c) => {
            let space = |c: char| c == ' ' || c == '\t' || general_category(c) == GeneralCategory::Zs;
            let rest = after.trim_start_matches(space);
            starts_number(rest.strip_prefix(currency).unwrap_or(rest).trim_start_matches(space))
        }
        c if decimal(c) => after.starts_with(char::is_numeric),
        _ => matches!(general_category(c), GeneralCategory::Ps | GeneralCategory::Pi | GeneralCategory::Sc),
    }
}

/// Closing quotes, brackets and sentence ends belong on the left of a cut.
pub(super) fn closing(s: &str) -> bool {
    let mut chars = s.chars();
    let (Some(c), None) = (chars.next(), chars.next()) else { return false };
    matches!(c, '-' | '"' | '\'') || is_closing_mark(c)
}

fn is_closing_mark(c: char) -> bool {
    matches!(
        c,
        '.' | '!'
            | '?'
            | '\u{061F}'
            | '\u{06D4}'
            | '\u{0964}'
            | '\u{0965}'
            | '\u{104A}'
            | '\u{104B}'
            | '\u{2026}'
            | '\u{3002}'
            | '\u{FF01}'
            | '\u{FF1F}'
            | '\u{FF0E}'
    ) || matches!(general_category(c), GeneralCategory::Pe | GeneralCategory::Pf)
}

/// Separators used within decimal numbers, times, numeric ranges and URI schemes.
fn internal_separator(before: &str, s: &str, after: &str) -> bool {
    if s == ":" && after.starts_with("//") {
        return true;
    }
    if matches!(s, "\u{2013}" | "\u{FE32}") {
        let suffix = |c: char| c.is_whitespace() || matches!(c, '%' | '٪' | '‰' | '‱' | '％') || currency(c);
        let prefix = |c: char| c.is_whitespace() || sign(c) || currency(c);
        return before.trim_end_matches(suffix).ends_with(char::is_numeric)
            && starts_number(after.trim_start_matches(prefix));
    }
    if !(marks::is_comma(s) || marks::is_colon(s)) || !after.starts_with(char::is_numeric) {
        return false;
    }
    if before.ends_with(char::is_numeric) {
        return true;
    }
    // A decimal comma can begin a fraction after whitespace, a sign, a
    // currency symbol or an opening delimiter, as in "-€,5".
    s.starts_with(decimal)
        && before.chars().next_back().is_none_or(|c| {
            c.is_whitespace()
                || sign(c)
                || currency(c)
                || matches!(c, ';' | ':' | '"' | '\'')
                || matches!(general_category(c), GeneralCategory::Ps | GeneralCategory::Pi)
        })
}

/// The source sentence, with offsets in its own view.
pub(super) struct Surface<'a> {
    pub(super) text: &'a str,
    pub(super) start: u32,
}

impl Surface<'_> {
    #[inline]
    pub(super) fn token_mark(&self, span: Span, pos: Option<&str>) -> Option<Mark> {
        let by_pos = match pos {
            Some(":") => Some(Mark::Hard),
            Some(",") => Some(Mark::Comma),
            _ => None,
        };
        let raw = self.text.get((span.start - self.start) as usize..(span.end - self.start) as usize).unwrap_or("");
        // A word of ASCII letters or digits is turned away on its first byte.
        if by_pos.is_none() && raw.as_bytes().first().is_some_and(u8::is_ascii_alphanumeric) {
            return None;
        }
        // Token layers rarely keep white space: skip the trim when both ends
        // are visible ASCII. Not `!is_ascii_whitespace`, which passes U+000B.
        let bare = |b: Option<&u8>| b.is_some_and(u8::is_ascii_graphic);
        let s = if bare(raw.as_bytes().first()) && bare(raw.as_bytes().last()) { raw } else { raw.trim() };
        let kind = mark(s).max(by_pos)?;
        // POS may describe a token even when the caller supplied no text.
        if s.is_empty() {
            return Some(kind);
        }
        let at = (span.start - self.start) as usize + raw.len() - raw.trim_start().len();
        (!internal_separator(&self.text[..at], s, &self.text[at + s.len()..])).then_some(kind)
    }

    /// Only whitespace between the returned chunks may be omitted. An
    /// ordinary token-window cut must also retain un-tokenized source text.
    #[inline]
    pub(super) fn gap(&self, left: Span, right: Span) -> Option<(Option<Mark>, Span, Option<Span>)> {
        if right.start <= left.end {
            return None;
        }
        let from = (left.end - self.start) as usize;
        let gap = self.text.get(from..(right.start - self.start) as usize)?;
        // Common word-token boundaries need no Unicode scan or saved offsets.
        if gap.bytes().all(|b| b.is_ascii_whitespace()) {
            return None;
        }
        let (kind, right_at) = match self.marked_gap(gap, from) {
            Some((kind, right_at)) => (Some(kind), right_at),
            // Only a gap with no mark can be all white space, so a gap with
            // a mark never pays for this scan.
            None if gap.trim_start().is_empty() => return None,
            None => (None, self.fallback_split(gap, from)),
        };
        let left_at = gap[..right_at].trim_end().len();
        let preferred = Span::new(left.end + left_at as u32, left.end + right_at as u32);
        let alternate = (kind.is_none() && right_at == gap.len()).then(|| operator_alternate(gap, left.end)).flatten();
        Some((kind, preferred, alternate))
    }

    /// Split at the last whitespace so an isolated operator stays on the
    /// left and an attached prefix stays on the right. Without whitespace,
    /// use the first opening quote, bracket or numeric prefix, if present.
    fn fallback_split(&self, gap: &str, from: usize) -> usize {
        if let Some((at, c)) = gap.char_indices().rfind(|(_, c)| c.is_whitespace()) {
            return at + c.len_utf8();
        }
        for (at, c) in gap.char_indices() {
            let end = at + c.len_utf8();
            if opening(&gap[at..end], &self.text[from + end..]) {
                return at;
            }
        }
        gap.len()
    }

    fn marked_gap(&self, gap: &str, from: usize) -> Option<(Mark, usize)> {
        let mut strongest = None;
        let mut last = 0;
        let mut chars = gap.char_indices().peekable();
        while let Some((offset, c)) = chars.next() {
            if c.is_whitespace() {
                continue;
            }
            if !c.is_ascii_punctuation() {
                let category = general_category(c);
                if !category.is_punctuation()
                    && !category.is_symbol()
                    && !category.is_mark()
                    && category != GeneralCategory::Cf
                {
                    return None;
                }
            }
            let mut end = offset + c.len_utf8();
            if c == '-' && chars.next_if(|&(_, n)| n == '-').is_some() {
                end += 1;
            }
            let s = &gap[offset..end];
            if let Some(kind) = mark(s)
                && !internal_separator(&self.text[..from + offset], s, &self.text[from + end..])
            {
                strongest = strongest.max(Some(kind));
                last = end;
            }
        }
        let strongest = strongest?;
        // Leave closing punctuation on the left and start the next span at
        // its first prefix, including currency, signed numbers and quotes.
        let right_at = gap[last..]
            .char_indices()
            .find_map(|(i, c)| {
                let i = last + i;
                let end = i + c.len_utf8();
                let s = &gap[i..end];
                (!c.is_whitespace() && (!closing(s) || opening(s, &self.text[from + end..]))).then_some(i)
            })
            .unwrap_or(gap.len());
        Some((strongest, right_at))
    }
}

/// An isolated operator can attach to either side without moving a word.
fn operator_alternate(gap: &str, start: u32) -> Option<Span> {
    let operator = gap.trim();
    let mut chars = operator.chars();
    let (Some(c), None) = (chars.next(), chars.next()) else { return None };
    let before = gap.len() - gap.trim_start().len();
    if before == 0 || before + operator.len() == gap.len() {
        return None;
    }
    (sign(c) || matches!(c, '/' | '*' | '%' | '^') || general_category(c) == GeneralCategory::Sm)
        .then(|| Span::new(start, start + before as u32))
}
