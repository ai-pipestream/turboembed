//! Comparison and duration heads whose words are joined by invisible
//! separators inside one token (`no<U+2060>more<U+2060>than`), shared by
//! the window admission, the annotator exception and the filter widening.

use turbo_analysis::Span;

use crate::lang_model::with_lowercase;
use crate::model::TemporalFilter;
use crate::one_pass_types::QueryComparisonOp;

/// Invisible separators that can join the words of a cue inside one
/// token or between two. The window admission and the filter widening
/// split on these same characters, so the two cannot drift apart.
pub(crate) const CUE_SEPARATORS: [char; 3] = ['\u{200b}', '\u{2060}', '\u{feff}'];

/// The words inside a token joined by [`CUE_SEPARATORS`], each with its
/// byte offset in the token. Empty parts at a doubled separator drop out.
pub(crate) fn cue_parts(token: &str) -> Vec<(usize, &str)> {
    let mut parts = Vec::new();
    let mut offset = 0;
    for part in token.split(CUE_SEPARATORS) {
        // U+058A can keep both words of a negated head in one part.
        if let Some((cue, head)) = part.split_once(turbo_grammar::engine::lexer::comparison_dash)
            && turbo_grammar::time::negated_less(cue, head)
        {
            parts.push((offset, cue));
            parts.push((offset + part.len() - head.len(), head));
        } else if !part.is_empty() {
            parts.push((offset, part));
        }
        offset += part.len() + token[offset + part.len()..].chars().next().map_or(0, char::len_utf8);
    }
    parts
}

/// Whether `words`, lowercased and oldest first, are exactly one
/// comparator head: one comparison cue in the shared cue table, with
/// no word to spare, or a negated head over the `than` or Spanish `de`
/// link the duration rules also accept. The window admission and the
/// annotator exception both read a joined token through this one test,
/// so the two cannot drift apart.
pub(crate) fn words_form_cue(words: &[&str]) -> bool {
    matches!(turbo_grammar::time::comparison_cue(words), Some((taken, _)) if taken == words.len())
        || matches!(words, ["no" | "not", rel, "than"] if crate::lang_model::is_negatable_relation(rel))
        || matches!(words, ["no" | "not", rel, "de"] if crate::lang_model::is_negatable_relation(rel))
}

/// The lowercased words of one joined token, by the same split the
/// filter widening reads.
fn joined_words(token: &str) -> Vec<String> {
    cue_parts(token).into_iter().map(|(_, p)| p.to_lowercase()).collect()
}

/// Whether the words of one joined token form a comparison cue on
/// their own. Such a token reaches the grammar whole instead of
/// having its negation stripped like a joined time relation.
pub(crate) fn joined_comparison(token: &str) -> bool {
    let lower = joined_words(token);
    let strs: Vec<&str> = lower.iter().map(String::as_str).collect();
    words_form_cue(&strs) || matches!(strs.as_slice(), ["not", "less"])
}

/// Whether the words end in a comparative head the duration rules
/// accept, the joined form a token's parts can spell.
fn words_form_duration_head(words: &[&str]) -> bool {
    let (Some(w2), Some(w1)) = (words.get(words.len().wrapping_sub(2)), words.last()) else { return false };
    crate::one_pass_temporal::duration_head_relation(w2, w1).is_some()
}

/// Applies the duration head the cue_parts of a joined token spell
/// before `val_span` to `t`: parts ending at the value, newest first,
/// absolute offsets, when the last two form a duration head and the
/// shared cue table does not claim the token whole (so
/// `no<U+2060>less<U+2060>than` keeps its cue reading). The caller
/// owns the gap discipline (whitespace only, no line breaks, no
/// addresses), as in `prev_tokens`.
pub(crate) fn joined_duration_head(
    parts: &[(u32, &str)],
    val_span: Span,
    t: &mut TemporalFilter,
    neg_before: Option<&str>,
) -> Option<(Span, QueryComparisonOp)> {
    // A negation before the joined head (`no longer<U+2060>than 3 days`)
    // owns it: the duration rules read no head there, and the pinned
    // rows keep the plain duration beside the day end.
    if neg_before.is_some_and(|word| with_lowercase(word, |word| matches!(word, "no" | "not"))) {
        return None;
    }
    let [(_, connector), (start, cue), rest @ ..] = parts else { return None };
    let (relation, op) = with_lowercase(cue, |cue| {
        with_lowercase(connector, |link| {
            // The shared table owns complete cues, including uppercase
            // joined negations. Keep offsets in the original source.
            let complete = match rest {
                [] => words_form_cue(&[cue, link]),
                [(_, first)] => with_lowercase(first, |first| words_form_cue(&[first, cue, link])),
                _ => false,
            };
            if complete { None } else { crate::one_pass_temporal::duration_head_relation(cue, link) }
        })
    })?;
    t.modifier.relation = relation;
    t.start_inclusive = op != QueryComparisonOp::Gt;
    Some((Span::new(*start, val_span.end), op))
}

/// [`joined_duration_head`] for a head joined with its value into the
/// token the value starts (`longer<U+2060>than<U+2060>3 days`), which
/// `prev_tokens` cannot reach; the token's parts ending at the value
/// read with the same gap discipline as the walk-back in
/// `widen_numeric_cue`.
pub(crate) fn joined_duration_head_at_value(
    src: &str,
    toks: &[Span],
    val_span: Span,
    t: &mut TemporalFilter,
    neg_before: Option<&str>,
) -> Option<(Span, QueryComparisonOp)> {
    let idx = toks.partition_point(|s| s.end <= val_span.start);
    let sp = *toks.get(idx).filter(|s| s.start < val_span.start)?;
    let parts: Vec<(u32, &str)> = cue_parts(&src[sp.range()])
        .into_iter()
        .filter(|(at, part)| sp.start as usize + at + part.len() <= val_span.start as usize)
        .rev()
        .map(|(at, part)| (sp.start + at as u32, part))
        .collect();
    joined_duration_head(&parts, val_span, t, neg_before)
}

/// The spans of the token at `span` that no covered span overlaps, one
/// per cue part: a word glued before or after a complete joined cue
/// (`know<U+2060>less<U+2060>than 3 hours`) stays free text like the
/// spaced form (#4292), with the separators at the cuts dropped out.
/// Empty when the token is wholly covered, not covered at all, or holds
/// no separator.
pub(crate) fn uncovered_joined_parts(src: &str, span: Span, covered: &[Span]) -> Vec<Span> {
    let text = &src[span.range()];
    if !text.contains(CUE_SEPARATORS) || covered.iter().all(|c| !c.overlaps(span)) {
        return Vec::new();
    }
    cue_parts(text)
        .into_iter()
        .map(|(at, part)| Span::new(span.start + at as u32, span.start + (at + part.len()) as u32))
        .filter(|p| covered.iter().all(|c| !c.overlaps(*p)))
        .collect()
}

/// Whether a joined token may enter a time window: its own words are
/// a comparator head, or they become one with the negation just
/// before the token or the link word just after it (`than` in
/// `no<U+2060>less`, Spanish `de` in `no<U+2060>menos de`). The same
/// [`words_form_cue`] test decides every form.
pub(crate) fn joined_window_comparison(token: &str, before: Option<&str>, after: Option<&str>) -> bool {
    let base = joined_words(token);
    let neg = before.filter(|w| w.eq_ignore_ascii_case("no") || w.eq_ignore_ascii_case("not")).map(str::to_lowercase);
    let link = after.map(str::to_lowercase);
    let mut forms = vec![base.clone()];
    if let Some(neg) = &neg {
        forms.push(std::iter::once(neg.clone()).chain(base.iter().cloned()).collect());
    }
    if let Some(link) = &link {
        forms.push(base.iter().cloned().chain(std::iter::once(link.clone())).collect());
        if let Some(neg) = &neg {
            forms.push(
                std::iter::once(neg.clone()).chain(base.iter().cloned()).chain(std::iter::once(link.clone())).collect(),
            );
        }
    }
    forms.iter().any(|form| words_form_cue(&form.iter().map(String::as_str).collect::<Vec<_>>()))
        || words_form_duration_head(&base.iter().map(String::as_str).collect::<Vec<_>>())
}

/// Whether a joined `no`/`not` token, not a cue on its own, spells with
/// the link word after it a head the grammar reads with its negation
/// (`no less than`, Spanish `no menos de`), so the annotator passes the
/// token through whole: the stripped relation alone reads as a different
/// value.
pub(crate) fn joined_negated_head(token: &str, after: Option<&str>) -> bool {
    let link_is = |l: &str| after.is_some_and(|a| a.eq_ignore_ascii_case(l));
    let words = joined_words(token);
    matches!(words.as_slice(), [cue, rel] if matches!(cue.as_str(), "no" | "not")
        && ((rel == "less" && link_is("than")) || (rel == "menos" && link_is("de"))))
}

/// One comma may set off a complete comparison from a duration. Keep
/// this out of numeric widening: a price or quantity in a list is its
/// own value. Single-word prepositions and abbreviated units such as
/// `min` in `3 min, 3 days` do not start this reading.
pub(crate) fn comma_duration_cue(src: &str, toks: &[Span], value: Span) -> Option<(Span, QueryComparisonOp)> {
    let before = src[..value.start as usize].trim_end_matches(super::same_line_gap_char).strip_suffix(',')?;
    let (start, cue) = duration_head(src, toks, before.len() as u32)?;
    let span = Span::new(start, value.end);
    if src[span.range()].chars().any(|c| turbo_unicode::whitespace::is_line_break(c as u32)) {
        return None;
    }
    starts_duration_phrase(src, toks, start).then_some((span, super::cue_op(cue)))
}

/// Cross a comma only when the head starts a phrase. After an ordinary
/// noun it can qualify that noun (`an adult maximum, 3 days notice`).
/// A preposition or request can introduce a duration regardless of
/// earlier counts (`book 2 rooms for at least, 3 days`).
fn starts_duration_phrase(src: &str, toks: &[Span], start: u32) -> bool {
    let before = src[..start as usize].trim_end_matches(super::same_line_gap_char);
    if before.is_empty()
        || before.ends_with(|c| {
            matches!(c, ',' | '.' | ';' | ':' | '!' | '?' | '(' | '[')
                || turbo_unicode::whitespace::is_line_break(c as u32)
        })
    {
        return true;
    }
    let Some((span, word)) = super::prev_tokens(src, toks, start).0 else { return false };
    span.end < start
        && with_lowercase(word, |w| {
            matches!(w, "or" | "and" | "but" | "o" | "y" | "pero")
                || matches!(w, "for" | "por" | "durante" | "para" | "not")
                || matches!(w, "need" | "needs" | "require" | "requires")
                || matches!(w, "necesito" | "necesita" | "necesitamos" | "necesitan" | "requiere" | "requieren")
        })
}

fn duration_head(src: &str, toks: &[Span], end: u32) -> Option<(u32, turbo_grammar::time::ComparisonCue)> {
    use turbo_grammar::time::{ComparisonCue, comparison_cue};
    // Negated heads accept the same glued hyphens and invisible
    // separators as widen_negated_cue. Require the whole head and link
    // word to leave prose like `wait no more,` alone.
    let joined = super::prev_cue_words(src, toks, end);
    let parts: Vec<_> = joined.iter().map(|(_, word)| word.as_str()).collect();
    if matches!(parts.as_slice(), ["no" | "not", _, "than"] | ["no", "menos", "de"])
        && let Some((3, cue)) = comparison_cue(&parts)
        && super::negation_gap_joins(src, (joined[0].0, parts[0]), joined[1].0)
    {
        return Some((joined[0].0, cue));
    }
    // Spanish `no más de` is read as three separate words.
    if let (Some((_, link)), Some((_, head)), Some((sp, neg))) = super::prev_tokens(src, toks, end)
        && link.eq_ignore_ascii_case("de")
        && neg.eq_ignore_ascii_case("no")
        && with_lowercase(head, crate::move_head::is_mas)
    {
        return Some((sp.start, ComparisonCue::Lte));
    }
    // Use the spaced comparison's token boundaries. A hyphen in
    // `at-least` does not join these words.
    let words = super::numeric_cue_words(src, toks, end);
    let lower: Vec<_> = words.iter().map(|(_, w)| w.as_str()).collect();
    let (n, cue) = comparison_cue(&lower)?;
    let start = words.len() - n;
    matches!(
        &lower[start..],
        ["minimum" | "maximum"]
            | ["at", "least" | "most"]
            | ["al", "menos"]
            | ["como", _]
            | ["por", "lo", "menos"]
            | ["less" | "more" | "fewer", "than"]
    )
    .then_some((words[start].0.start, cue))
}
