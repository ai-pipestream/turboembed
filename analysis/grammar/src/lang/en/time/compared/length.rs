//! A comparator head before a length that nothing moves: `no more than 3
//! days`, `at most 3 days`, `niet meer dan 3 dagen`, `no más de 3 días`.
//! The mention takes the whole head in and states the inequality the
//! cue table gives it, so a negated head never reads as the head inside
//! it (`more than 3 days`). An inclusive bound on a length is `Until`
//! (at most) or `Since` (at least), as a query reads `<= 3 days` and
//! `>= 3 days`.
//!
//! A one-word English head (`over`, `under`, `max`) is left out: in
//! running text it is as often a preposition or a name (`spread over 3
//! days`). So is `no more` with no `than` (`no more 3 day weekends`).
//! `longer than` and its like with no negation leave a plain length, as
//! they did, and only a query compares it.

use turbo_analysis_layers::Relation;

use crate::engine::lexer::{comparison_dash, fold};
use crate::engine::{Ctx, Dim, Node, Rule};
use crate::lang::en::time::compose::head_words;
use crate::lang::en::time::duration::{duration_of, modified};
use crate::lang::en::time::range::past_cue_hyphen;
use crate::time::ComparisonCue;
use crate::time::comparison::horizontal_gaps;
use crate::value::Value;

use super::super::{DUR, MODED};
use super::head_cue;

/// Whether a negation stands right before the match, spaced or joined by a
/// dash glued to both words (`niet-hooguit 3 uur`), or before its article
/// (`not a maximum of 3 days`).
fn negation_before(c: &Ctx<'_>) -> bool {
    let dashed = c.start >= 2
        && c.lexeme(c.start).glued
        && c.lexeme(c.start - 1).glued
        && c.punct(c.start - 1).is_some_and(comparison_dash)
        && matches!(c.word(c.start - 2), "no" | "not" | "niet");
    dashed || matches!(head_words(c)[..], [.., "no" | "not" | "niet"] | [.., "no" | "not", "a" | "un"])
}

/// A head of `N` words and the length it compares. The words of a negated
/// head can be joined by a glued hyphen or an invisible separator
/// (`no-more-than 3 days`), and the match stays on one line. A head right
/// after a negation no rule here takes in (`not at most 3 days`) states
/// the other side of the length, so it is not read without it.
pub(crate) fn headed_length<const N: usize>(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (mut words, mut at) = ([""; N], c.start);
    for word in &mut words {
        *word = c.word(at);
        at = past_cue_hyphen(c, at)?;
    }
    if negation_before(c) {
        return None;
    }
    let relation = match head_cue(&words)? {
        ComparisonCue::Gt => Relation::More,
        ComparisonCue::Gte => Relation::Since,
        ComparisonCue::Lt => Relation::Less,
        ComparisonCue::Lte => Relation::Until,
    };
    modified(c, v.last()?, relation)
}

/// The categories of a time grammar [`stands`] looks at. Each language
/// numbers its own.
pub(crate) struct Dims {
    /// A length.
    pub length: Dim,
    /// A day or an instant, moved or not.
    pub moved: Dim,
    /// A time under a relation (`after friday`).
    pub bound: Dim,
    /// A range of days or instants.
    pub range: Dim,
}

/// Whether a match of the rule `name` stands: any match of another rule,
/// and a match of the rules here whose length no longer reading takes.
/// That is a span the length opens (`2 hours starting 5pm`), a point moved
/// under the head inside this one (`fewer than 3 days ago` after a joined
/// `no`), and any moved point under a head no move takes: `longer than`,
/// `shorter than`, and one joined where a move reads its words spaced.
///
/// A length that moves a day by no exact amount (`niet meer dan 1,5 maand
/// na vandaag`) reads nothing, and no part of it reads alone, so neither
/// the head nor the comparison after its negation stands there. Where a
/// range takes that day (`niet meer dan 1,5 maand vanaf 1 juli tot 15
/// augustus`), or it goes on with its time of day (`na vrijdag om 10 uur`),
/// nothing moves, and the head stands. A reading across a paragraph break or
/// a skipped address is none, and neither is one that ends inside a word
/// (`3 uur vanaf morgen` in `3 uur vanaf morgenochtend`).
///
/// A head reads on one line, so where the length goes on below it (`no more
/// than 2 days`, then `and 3 hours`) the head would cut the length, and the
/// whole length stands without it.
pub(crate) fn stands(name: &str, c: &Ctx<'_>, dims: &Dims) -> bool {
    let inner = matches!(name, "dur_more" | "dur_less" | "dur_longer" | "dur_shorter");
    // The words of a head are those of its name: `headed_at_most_length`.
    let head = match name.strip_prefix("headed_").and_then(|n| n.strip_suffix("_length")) {
        Some(words) => words.split('_').count(),
        None if inner && negation_before(c) => 2,
        None => return true,
    };
    let reads = |at: usize, n: &Node| {
        let end = n.end as usize;
        let span = Ctx { start: at, end, ..*c };
        let cut = c.lexeme(end - 1).is_alnum() && c.lexed.lexemes.get(end).is_some_and(|l| l.glued && l.is_alnum());
        !cut && !span.has_paragraph_break() && !span.has_skipped_address()
    };
    let past = |at: usize, dim: Dim, end: usize| c.nodes_at(at, dim).any(|n| n.end as usize > end && reads(at, n));
    // A range or a bound that starts after the length and runs past a
    // moved point takes its anchor (`1,5 maand vanaf maandag tot vrijdag`,
    // `1,5 maand na vrijdag om 10 uur`), so nothing moves there and the
    // length keeps its head.
    let anchored = |end: usize| [dims.range, dims.bound, dims.moved].iter().any(|&dim| past(c.end, dim, end));
    // A match from `at` that takes the length with it. A range that ends
    // where one after the length does leaves the length to its head
    // (`al menos 3 días a partir del lunes hasta el viernes`).
    let takes = |at: usize, dim: Dim| {
        c.nodes_at(at, dim).any(|n| {
            let end = n.end as usize;
            end > c.end && reads(at, n) && !anchored(end) && !past(c.end, dims.range, end - 1)
        })
    };
    let of = |at: usize| c.nodes_at(at, dims.length).find(|n| n.end as usize == c.end);
    let Some((length, node)) = (c.start + head..c.end).find_map(|at| Some((at, of(at)?))) else { return true };
    let goes_on = |n: &Node| n.end as usize > c.end && reads(length, n);
    let below = |n: &Node| !horizontal_gaps(&Ctx { end: n.end as usize, ..*c }, length);
    // The query step puts a head back on the whole length from the words
    // before it. It knows no Dutch `niet` head, so that one keeps the part
    // of the length on its own line.
    let dutch_negated = c.word(c.start) == "niet" || (inner && head_words(c).last() == Some(&"niet"));
    if !dutch_negated && c.nodes_at(length, dims.length).any(|n| goes_on(n) && below(n)) {
        return false;
    }
    let moved_end = c.nodes_at(length, dims.moved).filter(|n| goes_on(n)).map(|n| n.end as usize).max();
    let moved = moved_end.is_some();
    let refused = moved_end.is_some_and(|end| !anchored(end))
        && duration_of(c, &node.value).is_some_and(|d| d.exact_move().is_none());
    if inner || refused {
        return !refused;
    }
    let unmoved = length > c.start + head || name.contains("longer") || name.contains("shorter");
    !takes(length, dims.range)
        && !(unmoved && moved)
        && !(c.start + 1..length).any(|at| [dims.moved, dims.bound, dims.range].iter().any(|&dim| takes(at, dim)))
}

/// The head that opens `phrase`, a length mention these rules read: the
/// byte its length starts at and the inequality the head states. `more
/// than` and `less than` belong to the length rules and are no head here.
pub fn length_head(phrase: &str) -> Option<(usize, ComparisonCue)> {
    let mark = |c: char| turbo_unicode::category::general_category(c).is_mark();
    let (mut words, mut ends) = (Vec::with_capacity(3), Vec::with_capacity(3));
    let mut at = 0;
    while words.len() < 3
        && let Some(gap) = phrase[at..].find(char::is_alphabetic)
    {
        at += gap;
        let end = phrase[at..].find(|c: char| !c.is_alphabetic() && !mark(c)).map_or(phrase.len(), |n| at + n);
        let word: String = phrase[at..end].to_lowercase().chars().filter(|&c| !mark(c)).map(fold).collect();
        words.push(word);
        ends.push(end);
        at = end;
    }
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    let (taken, cue) = (1..=words.len()).rev().find_map(|n| Some((n, head_cue(&words[..n])?)))?;
    if matches!(words[..taken], ["more" | "less", "than"]) {
        return None;
    }
    let length = ends[taken - 1] + phrase[ends[taken - 1]..].find(char::is_alphanumeric)?;
    Some((length, cue))
}

/// The rules for a list of heads before a length, the negated ones first.
/// The builder checks the words against the cue table, so a list only
/// says which word sequences may start such a match.
macro_rules! lengths {
    (
        negated: $([$no:literal $(, $next:literal)+]),+;
        plain: $([$($w:literal),+]),+ $(,)?
    ) => {
        &[
            $($crate::lang::en::time::r(
                concat!("headed_", $no $(, "_", $next)+, "_length"),
                MODED,
                0,
                &[
                    $crate::engine::word($no),
                    $(
                        $crate::engine::rule::opt_separator(),
                        $crate::engine::opt_glued_word("-"),
                        $crate::engine::word($next),
                    )+
                    $crate::engine::node(DUR),
                ],
                $crate::lang::en::time::compared::length::headed_length::<{ [$no $(, $next)+].len() }>,
            ),)+
            $($crate::lang::en::time::r(
                concat!("headed" $(, "_", $w)+, "_length"),
                MODED,
                0,
                &[$($crate::engine::word($w),)+ $crate::engine::node(DUR)],
                $crate::lang::en::time::compared::length::headed_length::<{ [$($w),+].len() }>,
            ),)+
        ]
    };
}
pub(crate) use lengths;

pub(in crate::lang::en::time) static RULES: &[Rule] = lengths!(
    negated: ["no", "more", "than"],
        ["not", "more", "than"],
        ["no", "longer", "than"],
        ["not", "longer", "than"],
        ["no", "greater", "than"],
        ["not", "greater", "than"],
        ["no", "higher", "than"],
        ["not", "higher", "than"],
        ["no", "less", "than"],
        ["not", "less", "than"],
        ["no", "fewer", "than"],
        ["not", "fewer", "than"],
        ["no", "shorter", "than"],
        ["not", "shorter", "than"],
        ["no", "lower", "than"],
        ["not", "lower", "than"],
        ["not", "over"],
        ["not", "above"],
        ["not", "exceeding"],
        ["not", "under"],
        ["not", "below"];
    plain: ["at", "least"],
        ["at", "most"],
        ["up", "to"],
        ["fewer", "than"],
        ["max", "of"],
        ["maximum", "of"],
        ["minimum", "of"],
        ["a", "max", "of"],
        ["a", "maximum", "of"],
        ["a", "minimum", "of"],
);
