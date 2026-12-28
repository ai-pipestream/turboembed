//! Marks: the syntactic words outside every token.
//!
//! A search tokenizer writes no token for a punctuation mark or a symbol,
//! and a Universal Dependencies treebank counts each as a word: its
//! sentences end in a full stop that is the `punct` dependent of the root.
//! A mark is such a word. It points at the empty token range `t..t`, the
//! gap before token `t`, and its subspan is its own bytes in that gap.
//!
//! [`for_each_mark`] reads a gap's marks, and [`Words::of_token_runs`]
//! says which of the marks between two sentences are whose.

use turbo_analysis::{Ix, IxRange, Span};
use turbo_unicode::category::general_category;
use turbo_unicode::grapheme_boundaries;

use super::Words;
use crate::Tokens;

/// Calls `out` with the span of each mark of `text[gap]`, in text order.
///
/// A mark is a grapheme cluster that begins with a punctuation or symbol
/// character (general category `P*` or `S*`), and a run of one repeated
/// cluster is one mark: `...`, `--` and `!!` are a word each, as a
/// treebank writes them, and `."` is two. White space and every other
/// character (a control, a format character, a combining mark on its own)
/// part marks and belong to none. A gap off the text's character
/// boundaries has no marks.
pub(super) fn for_each_mark(text: &str, gap: Span, mut out: impl FnMut(Span)) {
    let Some(piece) = text.get(gap.range()) else { return };
    let at = |i: usize| gap.start + i as u32;
    // The open mark's bytes and the length of the cluster it repeats.
    let mut open: Option<(usize, usize, usize)> = None;
    let mut bounds = grapheme_boundaries(piece);
    let mut start = bounds.next().unwrap_or(0);
    for end in bounds {
        let cluster = &piece[start..end];
        let is_mark = cluster.chars().next().is_some_and(|c| {
            let category = general_category(c);
            category.is_punctuation() || category.is_symbol()
        });
        match open {
            Some((s, e, unit)) if is_mark && e == start && piece[s..s + unit] == *cluster => {
                open = Some((s, end, unit));
            }
            _ => {
                if let Some((s, e, _)) = open.take() {
                    out(Span::new(at(s), at(e)));
                }
                if is_mark {
                    open = Some((start, end, end - start));
                }
            }
        }
        start = end;
    }
    if let Some((s, e, _)) = open {
        out(Span::new(at(s), at(e)));
    }
}

/// The gap before token `t` of `tokens` over `text`: from the end of the
/// token before it, or the text's start, to its start, or the text's end
/// after the last token. `None` where two tokens overlap and where `t` is
/// past the token count.
pub(super) fn gap_before(text: &str, tokens: &Tokens, t: usize) -> Option<Span> {
    let n = tokens.spans.len();
    if t > n {
        return None;
    }
    let from = if t == 0 { 0 } else { tokens.spans.get(Ix::new(t as u32 - 1)).end };
    let to = if t == n { text.len() as u32 } else { tokens.spans.get(Ix::new(t as u32)).start };
    (from <= to).then(|| Span::new(from, to))
}

/// What [`Words::check_against`] asks of mark `i`, which names the gap
/// before token `t`: its bytes `sub` inside that gap, on character
/// boundaries of `text`.
fn mark_in_gap(text: &str, tokens: &Tokens, i: usize, t: usize, sub: Span) -> Result<(), String> {
    if !gap_before(text, tokens, t).is_some_and(|gap| gap.contains(sub)) {
        return Err(format!("word {i} mark {}..{} is not in the gap before token {t}", sub.start, sub.end));
    }
    if !text.is_char_boundary(sub.start as usize) || !text.is_char_boundary(sub.end as usize) {
        return Err(format!("word {i} subspan {}..{} is not on character boundaries", sub.start, sub.end));
    }
    Ok(())
}

/// Whether `text[from..to]` holds a line break.
fn breaks_line(text: &str, from: u32, to: u32) -> bool {
    text.get(from as usize..to as usize).is_some_and(|between| {
        between.contains(['\n', '\r', '\u{000B}', '\u{000C}', '\u{0085}', '\u{2028}', '\u{2029}'])
    })
}

impl Words {
    /// Holds word `w`, a mark, to the gap it names: its bytes inside the
    /// gap before the token of its empty range, on character boundaries of
    /// `text`. Every boundary that takes words from a caller asks this of
    /// each mark, since a mark is placed among the words by its range and
    /// read by its bytes. A word in no token with no bytes of its own is
    /// refused too.
    pub fn check_mark(&self, text: &str, tokens: &Tokens, w: Ix<Words>) -> Result<(), String> {
        let (i, r) = (w.get(), self.tokens[w.get()]);
        match self.subspan_of(w) {
            Some(sub) if r.is_empty() => mark_in_gap(text, tokens, i, r.start.get(), sub),
            _ => Err(format!("word {i} is no mark: it has no empty token range with a span of its own")),
        }
    }

    /// Appends a mark: a word outside every token, its bytes `span` in the
    /// gap before token `before` (after the last token when `before` is the
    /// token count).
    pub fn push_mark(&mut self, before: Ix<Tokens>, span: Span) -> Ix<Words> {
        let t = before.get() as u32;
        self.push_word(IxRange::new(t, t), None, Some(span))
    }

    /// The words of each of `runs`, token runs in text order that share no
    /// token (the tokens of a sentence each): the words of the run's tokens
    /// with the marks between them, and of the marks around the run those
    /// that are its own.
    ///
    /// The marks between two runs that meet are the earlier run's, with two
    /// exceptions that open the later one: a mark after a line break, and
    /// the marks that touch the later run's first token when something
    /// parts them from the earlier run (the quotation mark of
    /// `left. "Why`). The marks before a run that no run meets, and after
    /// one, are that run's. So where the runs hold every token, they hold
    /// every word.
    ///
    /// Reads `self` as checked against `text` and `tokens`
    /// ([`Words::check_against`]). An empty run, and runs out of order or
    /// sharing a token, are refused.
    pub fn of_token_runs(
        &self,
        text: &str,
        tokens: &Tokens,
        runs: &[IxRange<Tokens>],
    ) -> Result<Vec<IxRange<Words>>, String> {
        let ranges = &self.tokens;
        let mut out: Vec<IxRange<Words>> = Vec::with_capacity(runs.len());
        // Where the gap two runs share was cut, for the later of the two.
        let mut cut_at: Option<usize> = None;
        for (k, run) in runs.iter().enumerate() {
            let (a, b) = (run.start, run.end);
            if a >= b || b.get() > tokens.spans.len() {
                return Err(format!("token run {}..{} is empty or outside the tokens", a.get(), b.get()));
            }
            if k > 0 && runs[k - 1].end > a {
                return Err(format!("token run {}..{} starts before the run ahead of it ends", a.get(), b.get()));
            }
            let first = ranges.partition_point(|r| r.end <= a);
            let last = first + ranges[first..].partition_point(|r| r.start < b);
            // The marks of the gap before the run, and of the gap after it.
            let lead = first - ranges[..first].iter().rev().take_while(|r| r.is_empty() && r.start == a).count();
            let trail = last + ranges[last..].iter().take_while(|r| r.is_empty() && r.start == b).count();
            let from = cut_at.take().unwrap_or(lead);
            // A run that starts past the last token is refused on its own
            // turn; there is no gap to part ahead of it.
            let meets = b.get() < tokens.spans.len() && runs.get(k + 1).is_some_and(|next| next.start == b);
            let to = if meets {
                let cut = self.cut(text, tokens, b.get(), last, trail);
                cut_at = Some(cut);
                cut
            } else {
                trail
            };
            out.push(IxRange::new(from as u32, to as u32));
        }
        Ok(out)
    }

    /// Where the marks `from..to` of the gap before token `t` part between
    /// the run that ends there and the run that starts there: the first
    /// mark of the later run.
    fn cut(&self, text: &str, tokens: &Tokens, t: usize, from: usize, to: usize) -> usize {
        let span = |w: usize| self.subspan_of(Ix::new(w as u32)).unwrap_or_default();
        let ahead = tokens.spans.get(Ix::new(t as u32 - 1)).end;
        let mut before = ahead;
        for w in from..to {
            if breaks_line(text, before, span(w).start) {
                return w;
            }
            before = span(w).end;
        }
        // The marks that reach the later run's first token with nothing
        // between them.
        let (mut touching, mut edge) = (to, tokens.spans.get(Ix::new(t as u32)).start);
        while touching > from && span(touching - 1).end == edge {
            touching -= 1;
            edge = span(touching).start;
        }
        let parted = touching > from || edge > ahead;
        if touching < to && parted { touching } else { to }
    }
}
