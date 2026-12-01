//! The keep-new-lines rules of the whitespace and simple tokenizer runs.
//! The port keeps every line break (LF, VT, FF, CR, NEL, LS, PS) as its
//! own token; the checked in JVM goldens keep only CR and LF. The port is
//! held to its native contract, the plain spans plus a span per line
//! break. A fixture that differs from it is described as observed, never
//! modelled: the whitespace run documents a fixture that is exactly the
//! port's spans without the breaks beyond CR and LF, the simple run one
//! whose plain tokens all agree with the port's. Anything else stays a
//! divergence.

use std::collections::HashSet;

use turbo_goldens::expect::{JvmSpan, Utf16Offsets, whole_character_spans};
use turbo_unicode::whitespace::is_line_break;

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

/// Whether a simple keep-new-lines fixture's recorded throw is the one the
/// checked in fixture `edge/whitespace-only` records, on a text of that
/// shape: that exact class and message, on a text that holds a CR or LF
/// (the breaks those fixtures keep) with none of the port's plain tokens,
/// `corrected` without its line breaks, before the first of them. Any other
/// class, message or text stays a divergence.
pub(crate) fn is_recorded_simple_throw(text: &str, corrected: &[(u32, u32)], class: &str, message: &str) -> bool {
    let Some(first) = text.find(['\r', '\n']) else {
        return false;
    };
    let is_break = |&(a, b): &(u32, u32)| text[a as usize..b as usize].chars().all(|c| is_line_break(c as u32));
    class == "java.lang.IllegalArgumentException"
        && message == "start index must be zero or greater: -1"
        && corrected.iter().all(|s| s.0 as usize >= first || is_break(s))
}

/// The simple tokenizer's keep-new-lines outcome for a fixture whose spans
/// `fixture` are sound, given the port's native `corrected` spans (UTF-8
/// bytes) and what the exact comparison gave. The halves of a character
/// the fixture cut are joined first, as on the plain run. The difference
/// is documented only when the text holds a line break, every span only
/// the port gives is a line break, and every span only the fixture gives
/// is one UTF-16 unit long and pairs with a distinct later CR or LF
/// without a token in its run of blank space, and the fixture's spans are
/// in text order and disjoint, so the plain tokens of both agree. The note
/// names what was observed, in UTF-16 units.
pub(crate) fn simple_outcome(text: &str, fixture: &[JvmSpan], corrected: &[(u32, u32)], compared: Outcome) -> Outcome {
    let Outcome::Divergence(what) = compared else {
        return compared;
    };
    let joined = match whole_character_spans(text, fixture) {
        Ok(j) => j,
        Err(e) => return Outcome::Divergence(format!("the fixture's cut spans do not pair up: {e} ({what})")),
    };
    let Some(port) = utf16_spans(text, corrected) else {
        return Outcome::Divergence(what);
    };
    let fixture: Vec<(u32, u32)> = joined.iter().map(|s| s.utf16).collect();
    let (mut breaks, mut cr_lf) = (HashSet::new(), HashSet::new());
    let mut unit = 0u32;
    for c in text.chars() {
        if is_line_break(c as u32) {
            breaks.insert((unit, unit + c.len_utf16() as u32));
        }
        if c == '\r' || c == '\n' {
            cr_lf.insert(unit);
        }
        unit += c.len_utf16() as u32;
    }
    let (in_fixture, in_port): (HashSet<_>, HashSet<_>) = (fixture.iter().collect(), port.iter().collect());
    let (missing, port_other): (Vec<&(u32, u32)>, Vec<_>) =
        port.iter().filter(|s| !in_fixture.contains(s)).partition(|s| breaks.contains(*s));
    let (one_unit, fixture_other): (Vec<&(u32, u32)>, Vec<_>) =
        fixture.iter().filter(|s| !in_port.contains(s)).partition(|&&(a, b)| b == a + 1);
    let mut parts = Vec::new();
    if !missing.is_empty() {
        parts.push(format!("has no token for the line breaks at {missing:?}"));
    }
    if !one_unit.is_empty() {
        parts.push(format!("has the one-unit spans {one_unit:?}, which the port does not give"));
    }
    if !fixture_other.is_empty() {
        parts.push(format!("has {fixture_other:?}, which the port does not give"));
    }
    if !port_other.is_empty() {
        parts.push(format!("does not have the port's {port_other:?}"));
    }
    // The fixture's spans must be in text order and disjoint,
    // which also rules out a repeated or reordered span. One-unit spans
    // the port does not give can stand only for line breaks the fixture
    // gives no token, each a distinct CR or LF after it in the same run of
    // blank space, between the same two plain tokens of the port. Any other
    // break without a token (VT, FF, NEL, LS, PS) is documented on its own
    // and stands for no span.
    let in_text_order = fixture.windows(2).all(|w| w[0].1 <= w[1].0);
    let plain_ends: Vec<u32> = port.iter().filter(|s| !breaks.contains(*s)).map(|s| s.1).collect();
    let missing_cr_lf: Vec<_> = missing.iter().copied().filter(|s| cr_lf.contains(&s.0)).collect();
    let unpaired = unpaired_one_unit_spans(&one_unit, &missing_cr_lf, &plain_ends);
    let few_enough = unpaired.is_empty();
    if !in_text_order {
        parts.insert(0, "gives spans that overlap or are out of text order".into());
    }
    if !few_enough {
        parts.push(format!(
            "has the one-unit spans {unpaired:?}, more than the line breaks without a token in their run of blank space"
        ));
    }
    // A note that names nothing documents nothing.
    if parts.is_empty() {
        return Outcome::Divergence(what);
    }
    let parts = parts.join("; ");
    // Without a line break nothing is missing, so no one-unit span passes
    // and the note names only a divergence.
    if !fixture_other.is_empty() || !port_other.is_empty() || !in_text_order || !few_enough {
        return Outcome::Divergence(format!(
            "the fixture's spans with keepNewLines differ from the port's beyond line breaks: it {parts}, in UTF-16 units ({what})"
        ));
    }
    Outcome::Documented(format!(
        "SimpleTokenizer with keepNewLines, as the fixture records it, {parts}, in UTF-16 units; the port keeps every line break (LF, VT, FF, CR, NEL, LS, PS) as a token of its own, in source order among the plain tokens ({what})"
    ))
}

/// The one-unit spans that no line break `missing` pairs with: each pairs
/// with the first such break after it in the same run of blank space
/// (between the same two plain token ends `plain_ends`) not already taken.
/// The events are sorted once and each looks up its run by binary search,
/// so it takes n log n time.
fn unpaired_one_unit_spans<'s>(
    one_unit: &[&'s (u32, u32)],
    missing: &[&(u32, u32)],
    plain_ends: &[u32],
) -> Vec<&'s (u32, u32)> {
    let run_of = |s: &(u32, u32)| plain_ends.partition_point(|&end| end <= s.0);
    let mut events: Vec<(u32, bool, usize)> = one_unit.iter().enumerate().map(|(i, s)| (s.0, true, i)).collect();
    events.extend(missing.iter().map(|m| (m.0, false, 0)));
    events.sort_unstable();
    let (mut unpaired, mut waiting, mut run) = (Vec::new(), Vec::new(), usize::MAX);
    for (start, is_span, i) in events {
        let here = run_of(&(start, start));
        if here != run {
            unpaired.append(&mut waiting);
            run = here;
        }
        if is_span {
            waiting.push(one_unit[i]);
        } else {
            waiting.pop();
        }
    }
    unpaired.append(&mut waiting);
    unpaired.sort_unstable();
    unpaired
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

    /// The simple outcome for hand-written fixture spans `utf16` of `text`
    /// against the port's native `corrected` spans, after a differing
    /// exact comparison.
    fn simple(text: &str, utf16: &[(u32, u32)], corrected: &[(u32, u32)]) -> Outcome {
        simple_outcome(text, &jvm(text, utf16), corrected, Outcome::Divergence("compared".into()))
    }

    fn documented(out: Outcome) -> String {
        match out {
            Outcome::Documented(what) => what,
            other => panic!("{other}"),
        }
    }

    #[test]
    fn the_simple_note_names_each_line_break_the_fixture_has_no_token_for() {
        for brk in ['\u{B}', '\u{C}', '\u{85}', '\u{2028}', '\u{2029}'] {
            let (text, spans) = corrected(brk);
            let what = documented(simple(&text, &[(0, 1), (2, 3)], &spans));
            assert!(what.contains("has no token for the line breaks at [(1, 2)], in UTF-16 units;"), "{what}");
            assert!(!what.contains("one-unit"), "{what}");
        }
    }

    #[test]
    fn the_simple_note_names_one_unit_spans_the_port_does_not_give() {
        // "a", a space, LF, "b": the fixture gives the LF no span of its own
        // but a one-unit span on the space.
        let what = documented(simple("a \nb", &[(0, 1), (1, 2), (3, 4)], &[(0, 1), (2, 3), (3, 4)]));
        assert!(what.contains("has no token for the line breaks at [(2, 3)]"), "{what}");
        assert!(what.contains("has the one-unit spans [(1, 2)], which the port does not give"), "{what}");
        // Two line feeds after a space: two one-unit spans, two breaks.
        let what = documented(simple("a \n\nb", &[(0, 1), (1, 2), (2, 3), (4, 5)], &[(0, 1), (2, 3), (3, 4), (4, 5)]));
        assert!(what.contains("[(3, 4)]") && what.contains("[(1, 2)]"), "{what}");
    }

    #[test]
    fn overlapping_spans_leave_one_observed_difference() {
        // "a" LS LF "b". The fixture's one-unit span (1, 2) is the port's
        // span for LS, so comparing span sets sees it as shared: what the
        // fixture lacks is a span at (2, 3), not one at (1, 2). Whatever
        // the cause, only that one observed difference is named, so the
        // note cannot claim more than the spans show.
        let what = documented(simple("a\u{2028}\nb", &[(0, 1), (1, 2), (3, 4)], &[(0, 1), (1, 4), (4, 5), (5, 6)]));
        assert!(what.contains("has no token for the line breaks at [(2, 3)], in UTF-16 units;"), "{what}");
        assert!(!what.contains("one-unit") && !what.contains("does not have"), "{what}");
    }

    #[test]
    fn the_simple_note_puts_line_breaks_in_source_order() {
        let what = documented(simple("a\u{2028}b", &[(0, 1), (2, 3)], &[(0, 1), (1, 4), (4, 5)]));
        assert!(what.contains("in source order among the plain tokens"), "{what}");
        assert!(!what.contains("after the plain spans"), "{what}");
    }

    #[test]
    fn a_fixture_whose_plain_tokens_differ_is_a_divergence() {
        // Only the separator dropped is documented; a word dropped, a word
        // cut short or widened, or a two-unit span on whitespace is not.
        let text = "a\u{2028}bc d";
        let spans = [(0, 1), (1, 4), (4, 6), (7, 8)];
        assert!(documented_or(simple(text, &[(0, 1), (2, 4), (5, 6)], &spans)).is_ok());
        assert!(matches!(simple(text, &[(0, 1), (5, 6)], &spans), Outcome::Divergence(_)));
        let out = simple(text, &[(0, 1), (2, 3), (5, 6)], &spans);
        assert!(matches!(&out, Outcome::Divergence(w) if w.contains("does not have the port's [(2, 4)]")), "{out}");
        assert!(matches!(simple(text, &[(0, 1), (2, 5), (5, 6)], &spans), Outcome::Divergence(_)));
        assert!(matches!(
            simple("a  \nb", &[(0, 1), (1, 3), (4, 5)], &[(0, 1), (3, 4), (4, 5)]),
            Outcome::Divergence(_)
        ));
    }

    fn documented_or(out: Outcome) -> Result<String, Outcome> {
        match out {
            Outcome::Documented(what) => Ok(what),
            other => Err(other),
        }
    }

    #[test]
    fn a_fixture_in_another_order_is_a_divergence() {
        // The port's own spans reordered, and reordered with a line break
        // missing: the same sets, never waived.
        let text = "a\u{2028}b";
        let spans = [(0, 1), (1, 4), (4, 5)];
        let out = simple(text, &[(1, 2), (0, 1), (2, 3)], &spans);
        assert!(matches!(&out, Outcome::Divergence(w) if w.contains("out of text order")), "{out}");
        let out = simple(text, &[(2, 3), (0, 1)], &spans);
        assert!(matches!(&out, Outcome::Divergence(w) if w.contains("out of text order")), "{out}");
        // A diverging comparison whose spans show no difference names nothing,
        // so it documents nothing.
        let out = simple("a\nb", &[(0, 1), (1, 2), (2, 3)], &[(0, 1), (1, 2), (2, 3)]);
        assert!(matches!(out, Outcome::Divergence(_)), "{out}");
    }

    #[test]
    fn overlapping_or_misplaced_fixture_spans_are_a_divergence() {
        // A word overlapped by a spurious span, with the separator missing.
        let out = simple("ab\u{2028}c", &[(0, 1), (0, 2), (3, 4)], &[(0, 2), (2, 5), (5, 6)]);
        assert!(matches!(&out, Outcome::Divergence(w) if w.contains("overlap")), "{out}");
        let spans = [(0, 2), (2, 3), (3, 4)];
        let out = simple("ab\nc", &[(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)], &spans);
        assert!(matches!(out, Outcome::Divergence(_)), "{out}");
        // A one-unit span placed after a later token.
        let out = simple("a \nb", &[(0, 1), (3, 4), (1, 2)], &[(0, 1), (2, 3), (3, 4)]);
        assert!(matches!(&out, Outcome::Divergence(w) if w.contains("out of text order")), "{out}");
    }

    #[test]
    fn more_one_unit_spans_than_missing_line_breaks_are_a_divergence() {
        // Every line break has its token, yet a space has one too.
        let out = simple("a b\nc", &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)], &[(0, 1), (2, 3), (3, 4), (4, 5)]);
        assert!(matches!(&out, Outcome::Divergence(w) if w.contains("[(1, 2)], more than the line breaks")), "{out}");
        // One line break without a token, two spaces with one each.
        let out = simple("a   \nb", &[(0, 1), (1, 2), (2, 3), (5, 6)], &[(0, 1), (4, 5), (5, 6)]);
        assert!(
            matches!(&out, Outcome::Divergence(w) if w.contains("the one-unit spans [(1, 2)], more than the line breaks")),
            "{out}"
        );
        // A line feed without a token and a one-unit span on a space with
        // a word between them: as many of each overall, but not in one run.
        let out = simple("a\nb c", &[(0, 1), (2, 3), (3, 4), (4, 5)], &[(0, 1), (1, 2), (2, 3), (4, 5)]);
        assert!(matches!(&out, Outcome::Divergence(w) if w.contains("[(3, 4)], more than the line breaks")), "{out}");
        let out =
            simple("a \nb\nc", &[(0, 1), (1, 2), (3, 4), (4, 5), (5, 6)], &[(0, 1), (2, 3), (3, 4), (4, 5), (5, 6)]);
        assert!(matches!(out, Outcome::Documented(_)), "{out}");
        let out =
            simple("a\nb \nc", &[(0, 1), (2, 3), (3, 4), (4, 5), (5, 6)], &[(0, 1), (1, 2), (2, 3), (4, 5), (5, 6)]);
        assert!(matches!(&out, Outcome::Divergence(w) if w.contains("[(3, 4)], more than")), "{out}");
        // A one-unit span after the line feed in its run cannot stand for it.
        let out = simple("a\n b", &[(0, 1), (2, 3), (3, 4)], &[(0, 1), (1, 2), (3, 4)]);
        assert!(matches!(&out, Outcome::Divergence(w) if w.contains("[(2, 3)], more than")), "{out}");
        // As many as there are line breaks without a token is documented.
        assert!(
            documented_or(simple("a  \n\nb", &[(0, 1), (1, 2), (2, 3), (5, 6)], &[(0, 1), (3, 4), (4, 5), (5, 6)]))
                .is_ok()
        );
    }

    #[test]
    fn a_diverging_comparison_with_no_span_difference_keeps_its_own_words() {
        let out = simple("a\nb", &[(0, 1), (1, 2), (2, 3)], &[(0, 1), (1, 2), (2, 3)]);
        assert_eq!(out, Outcome::Divergence("compared".into()));
    }

    #[test]
    fn a_text_without_a_line_break_or_a_repeated_span_is_a_divergence() {
        // No line break: an extra one-unit span on a space is not waived.
        let out = simple("a b", &[(0, 1), (1, 2), (2, 3)], &[(0, 1), (2, 3)]);
        assert!(matches!(out, Outcome::Divergence(_)), "{out}");
        // A one-unit span given twice is not waived as one.
        let out = simple("a \nb", &[(0, 1), (1, 2), (1, 2), (3, 4)], &[(0, 1), (2, 3), (3, 4)]);
        assert!(matches!(out, Outcome::Divergence(_)), "{out}");
    }

    #[test]
    fn a_character_the_fixture_cut_is_joined_before_the_comparison() {
        // U+1F600 then LF: the fixture cuts the character in two units and
        // gives the LF its own span.
        let what = documented_or(simple("\u{1F600} \u{2028}", &[(0, 1), (1, 2)], &[(0, 4), (5, 8)]));
        assert!(what.as_ref().is_ok_and(|w| w.contains("[(3, 4)]")), "{what:?}");
        // A match stays a match.
        assert_eq!(simple_outcome("ab", &jvm("ab", &[(0, 2)]), &[(0, 2)], Outcome::Match), Outcome::Match);
        // A port span off its characters is no documented note.
        assert!(matches!(simple("\u{e9}\n", &[(0, 1), (1, 2)], &[(0, 1), (2, 3)]), Outcome::Divergence(_)));
    }
}
