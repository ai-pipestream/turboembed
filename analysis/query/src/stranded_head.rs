//! Comparison heads that no filter takes in (`more than`, `más de`,
//! `meer dan` before a value the grammar bounded without them, or before
//! a length of time it refused to move by).
//!
//! The stopword step drops `more`, `than`, `más`, `de`, `meer` and `dan`,
//! so a head that sits outside every filter would leave the plan without
//! trace and the caller would read a plain value where the user asked for
//! a bound. [`crate::OnePassQueryAnalyzer`] keeps the words of such a head
//! in the residual terms and the free text, as it keeps any other input no
//! filter read, whatever the stopword list says. The terms still carry
//! `is_stopword`, so a caller can tell them apart.

use turbo_analysis::Span;

use turbo_grammar::time::comparison_cue;

use crate::one_pass_filters::prev_cue_words;
use crate::one_pass_types::{StructuredFilterPayload, StructuredFilterPlan};
use crate::refused_comparison::heads_of_refused_lengths;

/// `más` with its accent decomposed.
const MAS_NFD: &str = "ma\u{0301}s";

/// The source spans of comparison heads that stand right before a
/// temporal, money or quantity filter, or that begin there and run into
/// it, without that filter taking them in, and of heads before a
/// fractional length of time that no filter reads (`more than 1.5
/// seconds ago`). A span runs from the head's first word to the filter's
/// or the length's start.
pub(crate) fn stranded_heads(src: &str, toks: &[Span], filters: &[StructuredFilterPlan]) -> Vec<Span> {
    let mut heads = Vec::new();
    for filter in filters.iter().filter(|f| bounds_a_value(&f.payload)) {
        let before = prev_cue_words(src, toks, filter.span.start);
        if before.is_empty() {
            continue;
        }
        let first_inside = toks.partition_point(|t| t.start < filter.span.start);
        let inside = toks[first_inside..].iter().take_while(|t| t.end <= filter.span.end).take(2);
        let words: Vec<String> =
            before.iter().map(|(_, w)| w.to_lowercase()).chain(inside.map(|t| src[t.range()].to_lowercase())).collect();
        let words: Vec<&str> = words.iter().map(String::as_str).collect();
        // A head ends on the last word before the filter, or inside the
        // filter when the filter took only its tail (`no | less than 3
        // days after christmas`).
        let first = (before.len()..=words.len())
            .filter_map(|end| end.checked_sub(head_len(&words[..end])?))
            .filter(|&start| start < before.len())
            .min();
        if let Some(first) = first {
            heads.push(Span::new(before[first].0, filter.span.start));
        }
    }
    let spans: Vec<Span> = filters.iter().map(|f| f.span).collect();
    heads.extend(heads_of_refused_lengths(src, toks, &spans));
    heads
}

/// A head bounds a value the filter can compare: a time, an amount of
/// money or a quantity. Before a place or a name, `over` and `under` are
/// prepositions, not comparisons.
fn bounds_a_value(payload: &StructuredFilterPayload) -> bool {
    matches!(
        payload,
        StructuredFilterPayload::Temporal(_)
            | StructuredFilterPayload::Money { .. }
            | StructuredFilterPayload::Quantity { .. }
    )
}

/// How many words the longest comparison head at the end of `words`
/// takes: one from the shared cue table, or a comparative and its link
/// that the grammar reads on a duration.
pub(crate) fn head_len(words: &[&str]) -> Option<usize> {
    let cue = comparison_cue(words).map(|(taken, _)| taken);
    let comparative = comparative_head(words);
    cue.max(comparative)
}

/// A comparative and its link (`more than`, `más de`, `meer dan`), which
/// the grammar takes into a duration rather than the cue table, with the
/// negation each language puts before it (`no more than`, `no más de`,
/// `niet meer dan`).
fn comparative_head(words: &[&str]) -> Option<usize> {
    let [.., comparative, link] = words else { return None };
    let negations: &[&str] = match (*comparative, *link) {
        ("more" | "less" | "fewer" | "greater" | "higher" | "lower" | "longer" | "shorter", "than") => &["no", "not"],
        ("más" | "mas" | MAS_NFD | "menos", "de") => &["no"],
        ("meer" | "minder" | "langer" | "korter", "dan") => &["niet"],
        _ => return None,
    };
    let negated = words.len() > 2 && negations.contains(&words[words.len() - 3]);
    Some(2 + usize::from(negated))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_head_is_the_longest_reading_at_the_end_of_the_words() {
        for (words, want) in [
            (&["more", "than"][..], Some(2)),
            (&["no", "more", "than"], Some(3)),
            (&["not", "longer", "than"], Some(3)),
            (&["no", "más", "de"], Some(3)),
            (&["no", MAS_NFD, "de"], Some(3)),
            (&["niet", "meer", "dan"], Some(3)),
            (&["niet", "more", "than"], Some(2)),
            (&["not", "más", "de"], Some(2)),
            (&["at", "most"], Some(2)),
            (&["por", "lo", "menos"], Some(3)),
            (&["not", "over"], Some(2)),
            (&["over"], Some(1)),
            (&["than"], None),
            (&["de"], None),
            (&["informe", "de"], None),
            (&["more"], None),
        ] {
            assert_eq!(head_len(words), want, "{words:?}");
        }
    }
}
