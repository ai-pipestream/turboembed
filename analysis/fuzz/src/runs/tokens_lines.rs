//! The keep-new-lines rules of the whitespace and simple tokenizer runs.
//! The port keeps every line break (LF, VT, FF, CR, NEL, LS, PS) as its
//! own token; the checked in JVM goldens keep only CR and LF. A difference
//! is documented only when the text holds one of the other breaks, the
//! golden was made from this text, and the JVM's spans are exactly the
//! port's without the spans of those breaks. Anything else stays a
//! divergence.

use turbo_goldens::expect::{JvmSpan, whole_character_spans};
use turbo_goldens::{Golden, check_input};

use super::Outcome;

/// A line break the port keeps and the JVM goldens do not: VT, FF, NEL, LS, PS.
pub(crate) fn is_extra_line_break(c: char) -> bool {
    matches!(c, '\u{B}' | '\u{C}' | '\u{85}' | '\u{2028}' | '\u{2029}')
}

/// Whether `text` holds a line break beyond CR and LF.
pub(crate) fn has_line_break_beyond_cr_lf(text: &str) -> bool {
    text.chars().any(is_extra_line_break)
}

/// `spans` without the spans that hold exactly one such break: what keeping
/// only CR and LF gives.
pub(crate) fn without_extra_line_breaks(text: &str, spans: &[(u32, u32)]) -> Vec<(u32, u32)> {
    spans
        .iter()
        .copied()
        .filter(|&(a, b)| {
            let mut cs = text[a as usize..b as usize].chars();
            !matches!((cs.next(), cs.next()), (Some(c), None) if is_extra_line_break(c))
        })
        .collect()
}

/// A divergence when the port's keep-new-lines spans `got` are not its plain
/// spans plus a span per line break (`corrected`).
pub(crate) fn port_divergence(got: &[(u32, u32)], corrected: &[(u32, u32)]) -> Option<Outcome> {
    (got != corrected).then(|| {
        Outcome::Divergence(format!(
            "the port's spans with keepNewLines {got:?} are not its plain spans plus the line breaks {corrected:?}"
        ))
    })
}

/// The words the simple tokenizer's documented note adds when the text
/// holds a break beyond CR and LF.
pub(crate) fn simple_break_set(text: &str) -> &'static str {
    if has_line_break_beyond_cr_lf(text) { "keeps only CR and LF as line breaks and " } else { "" }
}

/// Whether the JVM's UTF-8 spans `jvm` are exactly the port's `corrected`
/// spans without the extra breaks, for a text that holds one, from a golden
/// made from this text (`input_ok`).
pub(crate) fn documents_extra_breaks(
    text: &str,
    input_ok: bool,
    jvm: Option<&[(u32, u32)]>,
    corrected: &[(u32, u32)],
) -> bool {
    input_ok
        && has_line_break_beyond_cr_lf(text)
        && jvm.is_some_and(|j| j == without_extra_line_breaks(text, corrected))
}

/// The whitespace tokenizer's keep-new-lines outcome, given what the exact
/// comparison gave: a divergence is documented only as
/// [`documents_extra_breaks`] allows and otherwise kept, also when the
/// golden's tokens do not read.
pub(crate) fn whitespace_outcome(
    text: &str,
    golden: &Golden,
    corrected: &[(u32, u32)],
    compared: Outcome,
    jvm: impl FnOnce() -> Option<Vec<JvmSpan>>,
) -> Outcome {
    let Outcome::Divergence(what) = compared else {
        return compared;
    };
    let input_ok = check_input(golden, text).is_ok();
    let jvm = if input_ok && has_line_break_beyond_cr_lf(text) {
        jvm().and_then(|j| whole_character_spans(text, &j).ok()).map(|w| w.iter().map(|s| s.utf8).collect::<Vec<_>>())
    } else {
        None
    };
    if documents_extra_breaks(text, input_ok, jvm.as_deref(), corrected) {
        Outcome::Documented(format!(
            "WhitespaceTokenizer with keepNewLines keeps only CR and LF as line breaks; the port keeps every line break (LF, VT, FF, CR, NEL, LS, PS), giving the plain spans plus a span per line break (analysis/tokenize/tests/golden.rs, whitespace_newlines; {what})"
        ))
    } else {
        Outcome::Divergence(what)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// "a" + break + "b": plain spans plus the break's span.
    fn corrected(brk: char) -> (String, Vec<(u32, u32)>) {
        let text = format!("a{brk}b");
        let n = brk.len_utf8() as u32;
        (text, vec![(0, 1), (1, 1 + n), (1 + n, 2 + n)])
    }

    #[test]
    fn each_extra_break_alone_is_documented() {
        for brk in ['\u{B}', '\u{C}', '\u{85}', '\u{2028}', '\u{2029}'] {
            let (text, spans) = corrected(brk);
            let jvm = [spans[0], spans[2]];
            assert!(documents_extra_breaks(&text, true, Some(&jvm), &spans), "{:?}", brk as u32);
        }
    }

    #[test]
    fn a_text_with_only_cr_and_lf_is_never_documented() {
        for brk in ['\n', '\r'] {
            let (text, spans) = corrected(brk);
            assert!(!has_line_break_beyond_cr_lf(&text));
            assert!(!documents_extra_breaks(&text, true, Some(&spans), &spans), "{:?}", brk as u32);
            assert!(!documents_extra_breaks(&text, true, Some(&[spans[0], spans[2]]), &spans));
        }
    }

    #[test]
    fn a_jvm_that_drops_a_word_or_a_cr_lf_break_is_not_documented() {
        // "a" LS "b" LF "c": the JVM keeps the LF and drops the LS.
        let text = "a\u{2028}b\nc";
        let spans = [(0, 1), (1, 4), (4, 5), (5, 6), (6, 7)];
        assert!(documents_extra_breaks(text, true, Some(&[(0, 1), (4, 5), (5, 6), (6, 7)]), &spans));
        assert!(!documents_extra_breaks(text, true, Some(&[(0, 1), (4, 5), (6, 7)]), &spans), "LF dropped");
        assert!(!documents_extra_breaks(text, true, Some(&[(0, 1), (5, 6), (6, 7)]), &spans), "word dropped");
        assert!(!documents_extra_breaks(text, true, Some(&[(0, 1), (4, 6), (6, 7)]), &spans), "word shifted");
    }

    #[test]
    fn a_jvm_that_drops_only_some_extra_breaks_is_not_documented() {
        // "a" VT "b" PS "c": the JVM keeps the PS.
        let text = "a\u{B}b\u{2029}c";
        let spans = [(0, 1), (1, 2), (2, 3), (3, 6), (6, 7)];
        assert!(!documents_extra_breaks(text, true, Some(&[(0, 1), (2, 3), (3, 6), (6, 7)]), &spans));
        assert!(documents_extra_breaks(text, true, Some(&[(0, 1), (2, 3), (6, 7)]), &spans));
    }

    #[test]
    fn a_golden_of_another_text_or_without_tokens_is_not_documented() {
        let (text, spans) = corrected('\u{85}');
        let jvm = [spans[0], spans[2]];
        assert!(!documents_extra_breaks(&text, false, Some(&jvm), &spans));
        assert!(!documents_extra_breaks(&text, true, None, &spans));
    }

    #[test]
    fn a_port_span_off_the_plain_spans_is_a_divergence() {
        let spans = [(0, 1), (1, 2), (2, 3)];
        assert_eq!(port_divergence(&spans, &spans), None);
        let wrong = [(0, 1), (1, 3)];
        assert!(matches!(port_divergence(&wrong, &spans), Some(Outcome::Divergence(_))));
    }

    #[test]
    fn the_simple_note_names_the_break_set_only_when_the_text_has_one() {
        assert_eq!(simple_break_set("a\r\nb"), "");
        assert_eq!(simple_break_set(" \n"), "");
        for brk in ['\u{B}', '\u{C}', '\u{85}', '\u{2028}', '\u{2029}'] {
            assert_eq!(simple_break_set(&format!("a{brk}")), "keeps only CR and LF as line breaks and ");
        }
    }
}
