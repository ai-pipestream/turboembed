//! The keep-new-lines rules of the whitespace and simple tokenizer runs.
//! The port keeps every line break (LF, VT, FF, CR, NEL, LS, PS) as its
//! own token; the checked in JVM goldens keep only CR and LF. A difference
//! is documented only when the text holds one of the other breaks, the
//! golden was made from this text, and the JVM's spans are exactly the
//! port's without the spans of those breaks. Anything else stays a
//! divergence.

use turbo_goldens::expect::{JvmSpan, Utf16Offsets};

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

/// What the simple tokenizer's modelled spans `model` (UTF-16 units) do
/// differently from the port's `corrected` spans (UTF-8 bytes) on `text`,
/// for its documented note: the line breaks beyond CR and LF that get no
/// token, the stale spans a line break after whitespace gets, and any
/// other span only one side gives.
pub(crate) fn simple_difference(text: &str, model: &[(u32, u32)], corrected: &[(u32, u32)]) -> String {
    let Some(port) = utf16_spans(text, corrected) else {
        return format!("gives {model:?} where the port gives {corrected:?} in UTF-8 bytes");
    };
    let kept = utf16_spans(text, &without_extra_line_breaks(text, corrected)).unwrap_or_default();
    let in_kept: std::collections::HashSet<&(u32, u32)> = kept.iter().collect();
    let in_model: std::collections::HashSet<&(u32, u32)> = model.iter().collect();
    let in_port: std::collections::HashSet<&(u32, u32)> = port.iter().collect();
    let breaks: Vec<_> = port.iter().filter(|s| !in_kept.contains(s) && !in_model.contains(s)).collect();
    let in_breaks: std::collections::HashSet<&&(u32, u32)> = breaks.iter().collect();
    let offsets = Utf16Offsets::new(text);
    // The stale span of a line break after whitespace is one unit over the
    // whitespace before it, where the last token or line break ended.
    let stale_shaped = |&&(a, b): &&(u32, u32)| {
        let at = offsets.byte(a).and_then(|i| text[i as usize..].chars().next());
        b == a + 1 && at.is_some_and(|c| c.is_whitespace() && !matches!(c, '\r' | '\n'))
    };
    let jvm_only: Vec<_> = model.iter().filter(|s| !in_port.contains(s)).collect();
    let (stale, jvm_other): (Vec<&(u32, u32)>, Vec<_>) = jvm_only.into_iter().partition(stale_shaped);
    let port_other: Vec<_> = port.iter().filter(|s| !in_model.contains(s) && !in_breaks.contains(s)).collect();
    let mut parts = Vec::new();
    if !breaks.is_empty() {
        parts.push(format!("keeps only CR and LF as line breaks, so the line breaks at {breaks:?} get no token"));
    }
    if !stale.is_empty() {
        parts.push(format!(
            "gives a line break after whitespace the span starting where the last token or line break ended: {stale:?}"
        ));
    }
    if !jvm_other.is_empty() {
        parts.push(format!("gives {jvm_other:?}, which the port does not"));
    }
    if !port_other.is_empty() {
        parts.push(format!("does not give the port's {port_other:?}"));
    }
    if parts.is_empty() {
        return "gives the same spans as the port".into();
    }
    parts.join("; ")
}

/// `spans` in UTF-8 bytes of `text` as UTF-16 units, the unit of the JVM's spans.
fn utf16_spans(text: &str, spans: &[(u32, u32)]) -> Option<Vec<(u32, u32)>> {
    let offsets = Utf16Offsets::new(text);
    spans.iter().map(|&(a, b)| Some((offsets.unit(a)?, offsets.unit(b)?))).collect()
}

/// Whether the JVM's spans `jvm`, already [`sound_tokens`], are the port's
/// `corrected` spans without the extra breaks, for a text that holds one.
/// The JVM's exact UTF-16 spans are compared, so a JVM token boundary inside
/// a character is never waived; as the spans are sound, their UTF-8 spans
/// then agree too.
///
/// [`sound_tokens`]: super::tokens_sound::sound_tokens
pub(crate) fn documents_extra_breaks(text: &str, jvm: &[JvmSpan], corrected: &[(u32, u32)]) -> bool {
    let model = without_extra_line_breaks(text, corrected);
    has_line_break_beyond_cr_lf(text) && utf16_spans(text, &model).is_some_and(|m| jvm.iter().map(|s| s.utf16).eq(m))
}

/// The whitespace tokenizer's keep-new-lines outcome for a golden whose
/// spans `jvm` are sound, given what the exact comparison gave: a
/// divergence is documented only as [`documents_extra_breaks`] allows.
pub(crate) fn whitespace_outcome(text: &str, jvm: &[JvmSpan], corrected: &[(u32, u32)], compared: Outcome) -> Outcome {
    let Outcome::Divergence(what) = compared else {
        return compared;
    };
    if documents_extra_breaks(text, jvm, corrected) {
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
    use crate::runs::tokens_sound::{inconsistent_span, utf8_of};

    /// The JVM spans of exact UTF-16 spans `utf16`, with the UTF-8 spans and
    /// cut flags they stand for.
    fn jvm(text: &str, utf16: &[(u32, u32)]) -> Vec<JvmSpan> {
        utf16
            .iter()
            .map(|&u| {
                let (utf8, cut) = utf8_of(&Utf16Offsets::new(text), u).unwrap();
                JvmSpan { utf8, utf16: u, cut, prob: None, kind: None }
            })
            .collect()
    }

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
            assert!(documents_extra_breaks(&text, &jvm(&text, &[(0, 1), (2, 3)]), &spans), "{:?}", brk as u32);
        }
    }

    #[test]
    fn a_text_with_only_cr_and_lf_is_never_documented() {
        for brk in ['\n', '\r'] {
            let (text, spans) = corrected(brk);
            assert!(!has_line_break_beyond_cr_lf(&text));
            assert!(!documents_extra_breaks(&text, &jvm(&text, &spans), &spans), "{:?}", brk as u32);
            assert!(!documents_extra_breaks(&text, &jvm(&text, &[(0, 1), (2, 3)]), &spans));
        }
    }

    #[test]
    fn a_jvm_that_drops_a_word_or_a_cr_lf_break_is_not_documented() {
        // "a" LS "b" LF "c": the JVM keeps the LF and drops the LS.
        let text = "a\u{2028}b\nc";
        let spans = [(0, 1), (1, 4), (4, 5), (5, 6), (6, 7)];
        assert!(documents_extra_breaks(text, &jvm(text, &[(0, 1), (2, 3), (3, 4), (4, 5)]), &spans));
        assert!(!documents_extra_breaks(text, &jvm(text, &[(0, 1), (2, 3), (4, 5)]), &spans), "LF dropped");
        assert!(!documents_extra_breaks(text, &jvm(text, &[(0, 1), (3, 4), (4, 5)]), &spans), "word dropped");
        assert!(!documents_extra_breaks(text, &jvm(text, &[(0, 1), (2, 4), (4, 5)]), &spans), "word shifted");
    }

    #[test]
    fn a_jvm_that_drops_only_some_extra_breaks_is_not_documented() {
        // "a" VT "b" PS "c": the JVM keeps the PS.
        let text = "a\u{B}b\u{2029}c";
        let spans = [(0, 1), (1, 2), (2, 3), (3, 6), (6, 7)];
        assert!(!documents_extra_breaks(text, &jvm(text, &[(0, 1), (2, 3), (3, 4), (4, 5)]), &spans));
        assert!(documents_extra_breaks(text, &jvm(text, &[(0, 1), (2, 3), (4, 5)]), &spans));
    }

    #[test]
    fn a_jvm_token_boundary_inside_a_character_is_not_documented() {
        // "a" LS U+1F600: the JVM drops the LS; splitting the pair is another difference.
        let text = "a\u{2028}\u{1F600}";
        let spans = [(0, 1), (1, 4), (4, 8)];
        assert!(documents_extra_breaks(text, &jvm(text, &[(0, 1), (2, 4)]), &spans));
        assert!(!documents_extra_breaks(text, &jvm(text, &[(0, 1), (2, 3), (3, 4)]), &spans));
    }

    #[test]
    fn a_golden_whose_utf8_spans_disagree_with_its_utf16_spans_is_not_sound() {
        // "a" VT U+1F600 " b" LF: the JVM drops the VT and its UTF-16 spans
        // are the model's; a UTF-8 span shifted inside the emoji or moved
        // is caught as unsound before any waiver.
        let text = "a\u{B}\u{1F600} b\n";
        let spans = [(0, 1), (1, 2), (2, 6), (7, 8), (8, 9)];
        let good = jvm(text, &[(0, 1), (2, 4), (5, 6), (6, 7)]);
        assert_eq!(inconsistent_span(text, &good), None);
        assert!(documents_extra_breaks(text, &good, &spans));
        let mut shifted = good.clone();
        shifted[1].utf8 = (2, 5);
        assert_eq!(inconsistent_span(text, &shifted), Some(1));
        let mut moved = good.clone();
        moved[2].utf8 = (6, 8);
        assert_eq!(inconsistent_span(text, &moved), Some(2));
    }

    #[test]
    fn a_jvm_utf16_span_off_the_model_is_not_documented() {
        let text = "a\u{B}\u{1F600} b\n";
        let spans = [(0, 1), (1, 2), (2, 6), (7, 8), (8, 9)];
        let mut off = jvm(text, &[(0, 1), (2, 4), (5, 6), (6, 7)]);
        off[2].utf16 = (4, 6);
        assert!(!documents_extra_breaks(text, &off, &spans));
    }

    #[test]
    fn only_a_span_of_one_extra_break_is_dropped() {
        let text = "\u{85}a\u{85}";
        assert_eq!(without_extra_line_breaks(text, &[(0, 3), (3, 5)]), [(0, 3)]);
    }

    #[test]
    fn a_port_span_off_the_plain_spans_is_a_divergence() {
        let spans = [(0, 1), (1, 2), (2, 3)];
        assert_eq!(port_divergence(&spans, &spans), None);
        let wrong = [(0, 1), (1, 3)];
        assert!(matches!(port_divergence(&wrong, &spans), Some(Outcome::Divergence(_))));
    }

    #[test]
    fn the_simple_note_says_what_differs() {
        // A separator alone: only the missing break, nothing stale (Codex on #2709).
        let what = simple_difference("a\u{2028}b", &[(0, 1), (2, 3)], &[(0, 1), (1, 4), (4, 5)]);
        assert_eq!(what, "keeps only CR and LF as line breaks, so the line breaks at [(1, 2)] get no token");
        for brk in ['\u{B}', '\u{C}', '\u{85}', '\u{2029}'] {
            let text = format!("a{brk}b");
            let n = brk.len_utf8() as u32;
            let what = simple_difference(&text, &[(0, 1), (2, 3)], &[(0, 1), (1, 1 + n), (1 + n, 2 + n)]);
            assert!(what.contains("only CR and LF") && !what.contains("stale") && !what.contains("ended"), "{what}");
        }
        // A line feed after whitespace: only the stale span, no break set.
        let what = simple_difference("a \nb", &[(0, 1), (1, 2), (3, 4)], &[(0, 1), (2, 3), (3, 4)]);
        assert_eq!(
            what,
            "gives a line break after whitespace the span starting where the last token or line break ended: [(1, 2)]; does not give the port's [(2, 3)]"
        );
        assert_eq!(
            simple_difference("a\r\nb", &[(0, 1), (1, 2), (2, 3), (3, 4)], &[(0, 1), (1, 2), (2, 3), (3, 4)]),
            "gives the same spans as the port"
        );
    }
}
