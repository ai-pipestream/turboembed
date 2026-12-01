//! Punctuation on a token or in a gap left by a word tokenizer.
use turbo_analysis::Span;
use turbo_unicode::category::{GeneralCategory, general_category};

use crate::marks;

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Mark {
    Comma,
    Hard,
}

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

/// Separators used within decimal numbers, times, numeric ranges and URI schemes.
fn internal_separator(before: &str, s: &str, after: &str) -> bool {
    if s == ":" && after.starts_with("//") {
        return true;
    }
    let (left, right) = match s {
        "\u{2013}" | "\u{FE32}" => {
            let suffix = |c: char| {
                c.is_whitespace()
                    || matches!(c, '%' | '٪' | '‰' | '‱' | '％')
                    || general_category(c) == GeneralCategory::Sc
            };
            let prefix = |c: char| {
                c.is_whitespace() || matches!(c, '+' | '-' | '−') || general_category(c) == GeneralCategory::Sc
            };
            (before.trim_end_matches(suffix), after.trim_start_matches(prefix))
        }
        s if marks::is_comma(s) || marks::is_colon(s) => (before, after),
        _ => return false,
    };
    left.ends_with(char::is_numeric) && right.starts_with(char::is_numeric)
}

/// The source sentence, with offsets in its own view.
pub(super) struct Surface<'a> {
    pub(super) text: &'a str,
    pub(super) start: u32,
}

impl Surface<'_> {
    pub(super) fn token_mark(&self, span: Span, pos: Option<&str>) -> Option<Mark> {
        let raw = self.text.get((span.start - self.start) as usize..(span.end - self.start) as usize).unwrap_or("");
        let s = raw.trim();
        let kind = mark(s).max(match pos {
            Some(":") => Some(Mark::Hard),
            Some(",") => Some(Mark::Comma),
            _ => None,
        })?;
        // POS may describe a token even when the caller supplied no text.
        if s.is_empty() {
            return Some(kind);
        }
        let at = (span.start - self.start) as usize + raw.len() - raw.trim_start().len();
        (!internal_separator(&self.text[..at], s, &self.text[at + s.len()..])).then_some(kind)
    }

    /// A mark absent from the token layer. Keep the surrounding punctuation
    /// in the chunk spans: only the whitespace between them may be omitted.
    pub(super) fn gap_mark(&self, left: Span, right: Span) -> Option<(Mark, Span)> {
        let from = (left.end - self.start) as usize;
        let gap = self.text.get(from..(right.start - self.start) as usize)?;
        let mut strongest = None;
        let mut last = 0;
        let mut chars = gap.char_indices().peekable();
        while let Some((offset, c)) = chars.next() {
            if c.is_whitespace() {
                continue;
            }
            if !c.is_ascii_punctuation() {
                let category = general_category(c);
                if !category.is_punctuation() && category != GeneralCategory::Sc && c != '−' {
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
        // Opening quotes/brackets after a separator belong to the next chunk.
        let right_at = gap[last..]
            .find(|c| matches!(general_category(c), GeneralCategory::Ps | GeneralCategory::Pi))
            .map_or(gap.len(), |i| last + i);
        let left_at = gap[..right_at].trim_end().len();
        Some((strongest, Span::new(left.end + left_at as u32, left.end + right_at as u32)))
    }
}
