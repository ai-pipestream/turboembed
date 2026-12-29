//! Where a modified duration mention's value starts, past the cue that
//! modified it.

use turbo_analysis::Span;
use turbo_analysis_layers::Relation;

use crate::lang_model::with_lowercase;

/// The token index where the value starts: past a sign and its article
/// (`> the 3 hours`), or past the grammar's two-word comparison cue
/// (`more than 3 days`).
pub(super) fn duration_value_start(src: &str, toks: &[Span], span: Span, relation: Relation) -> Option<usize> {
    let first = toks.partition_point(|token| token.end <= span.start);
    if src[span.start as usize..].trim_start().starts_with(['<', '>']) {
        (first..toks.len()).find(|&i| toks[i].start < span.end && !is_article_word(src, toks[i]))
    } else {
        (relation == Relation::More || relation == Relation::Less)
            .then(|| first + 2)
            .filter(|&i| i < toks.len() && toks[i].start < span.end)
    }
}

/// Whether a token is one of the articles a sign or relation word takes
/// before its time (`the`, `el`, `la`, `los`, `las`).
pub(crate) fn is_article_word(src: &str, token: Span) -> bool {
    with_lowercase(&src[token.range()], |w| matches!(w, "the" | "el" | "la" | "los" | "las"))
}
