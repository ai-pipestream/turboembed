//! Which intended divergences (#2479, `turbo_goldens::expect::upstream`)
//! a documented keep-new-lines difference of the simple tokenizer falls
//! under, from the spans that differ: a line break beyond CR and LF
//! without a token is the line-break set, and a CR or LF without a token
//! or a one-unit span the port does not give is the simple tokenizer's
//! own. The note of each documented difference carries the tags, so a
//! differential report names what it waits on.

use std::collections::HashSet;

use turbo_goldens::expect::upstream::{KEEP_EVERY_LINE_BREAK, SIMPLE_KEEP_NEW_LINES};

/// The tags of the entries a documented difference falls under: `missing`
/// are the line breaks the fixture has no token for, `one_unit` the
/// one-unit spans only the fixture gives, both in UTF-16 units, and
/// `cr_lf` the unit each CR and LF of the text starts at.
pub(crate) fn simple_tags(missing: &[&(u32, u32)], one_unit: &[&(u32, u32)], cr_lf: &HashSet<u32>) -> String {
    let kept = missing.iter().filter(|s| cr_lf.contains(&s.0)).count();
    let mut tags = Vec::new();
    if kept < missing.len() {
        tags.push(KEEP_EVERY_LINE_BREAK.tag());
    }
    if kept > 0 || !one_unit.is_empty() {
        tags.push(SIMPLE_KEEP_NEW_LINES.tag());
    }
    tags.join(" and ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tags(missing: &[(u32, u32)], one_unit: &[(u32, u32)], cr_lf: &[u32]) -> String {
        let (missing, one_unit): (Vec<_>, Vec<_>) = (missing.iter().collect(), one_unit.iter().collect());
        simple_tags(&missing, &one_unit, &cr_lf.iter().copied().collect())
    }

    #[test]
    fn a_break_beyond_cr_and_lf_without_a_token_is_the_line_break_set() {
        // "a" LS "b": the fixture has no token for the LS at unit 1.
        assert_eq!(tags(&[(1, 2)], &[], &[]), KEEP_EVERY_LINE_BREAK.tag());
        // The same with an LF elsewhere that has its token.
        assert_eq!(tags(&[(1, 2)], &[], &[5]), KEEP_EVERY_LINE_BREAK.tag());
    }

    #[test]
    fn a_cr_or_lf_without_a_token_or_a_one_unit_span_is_the_simple_tokenizers() {
        // "a", a space, LF, "b": a one-unit span on the space, none on the LF.
        assert_eq!(tags(&[(2, 3)], &[(1, 2)], &[2]), SIMPLE_KEEP_NEW_LINES.tag());
        assert_eq!(tags(&[(2, 3)], &[], &[2]), SIMPLE_KEEP_NEW_LINES.tag());
        assert_eq!(tags(&[], &[(1, 2)], &[2]), SIMPLE_KEEP_NEW_LINES.tag());
    }

    #[test]
    fn both_kinds_give_both_tags_and_neither_gives_none() {
        // "a", a space, LF, LS, "b": the LF and the LS have no token.
        let both = tags(&[(2, 3), (3, 4)], &[(1, 2)], &[2]);
        assert_eq!(both, format!("{} and {}", KEEP_EVERY_LINE_BREAK.tag(), SIMPLE_KEEP_NEW_LINES.tag()));
        assert!(both.contains("#2466") && both.contains("#289") && both.matches("#2479").count() == 2, "{both}");
        assert_eq!(tags(&[], &[], &[2]), "");
    }
}
