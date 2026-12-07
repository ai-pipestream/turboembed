//! Whether a keep-new-lines golden's tokens can stand behind a documented
//! difference. The golden reader checks each layer within itself (bounds,
//! order) but never that a row's UTF-8 span and its `turbo:utf16<turbo:tokens>`
//! span say the same, that the cut flag is 0 or 1, or that a cut row really
//! cuts a pair; [`sound_tokens`] checks all of it before any waiver, so a
//! corrupt golden stays a divergence rather than a documented difference,
//! a match or a skip.

use turbo_analysis::{OffsetTable, Utf16Offset};
use turbo_analysis_layers::{Tokens, Utf16Spans};
use turbo_goldens::expect::{JvmSpan, jvm_token_spans, whole_character_spans};
use turbo_goldens::{Golden, check_input, check_shape, shape_of};
use turbo_unicode::utf16::utf16_len;

/// Why `golden` was not made from `text`: its input's UTF-8 length,
/// SHA-256 or UTF-16 length is not the text's. `check_input` checks the
/// first two; the differential reads the source itself, so the third is
/// checked here.
pub(crate) fn input_matches(golden: &Golden, text: &str) -> Result<(), String> {
    let not = || "the golden was not made from this text".to_string();
    check_input(golden, text).map_err(|_| not())?;
    if golden.header.input.utf16_len as usize != utf16_len(text) {
        return Err(format!(
            "{}: its UTF-16 length is {}, the text's {}",
            not(),
            golden.header.input.utf16_len,
            utf16_len(text)
        ));
    }
    Ok(())
}

/// Why `golden` has no `turbo:tokens` layer of the `Tokens` shape, or a
/// `turbo:utf16<turbo:tokens>` sidecar not of its shape or cut domain (the
/// span reader checks its length).
pub(crate) fn tokens_shape(golden: &Golden) -> Result<(), String> {
    let tokens = golden.layer("turbo:tokens").ok_or("no turbo:tokens layer")?;
    check_shape("turbo:tokens", &shape_of::<Tokens>(), tokens).map_err(|m| m.to_string())?;
    let shape = shape_of::<Utf16Spans<Tokens>>();
    let Some(units) = golden.layer(&shape.id) else {
        return Ok(());
    };
    check_shape(&shape.id, &shape, units).map_err(|m| m.to_string())?;
    match units.u32s("cut") {
        Some(cut) if cut.iter().all(|&c| c <= 1) => Ok(()),
        _ => Err(format!("{}: a cut flag that is not 0 or 1", shape.id)),
    }
}

/// The UTF-8 span and cut flag that the exact UTF-16 span `(a16, b16)`
/// stands for in `text`, whose offset table is `table`: an end between the
/// two halves of a pair widens to the whole character and sets the flag.
/// `None` for a span out of order or past the end.
pub(crate) fn utf8_of(text: &str, table: &OffsetTable, (a16, b16): (u32, u32)) -> Option<((u32, u32), bool)> {
    if a16 > b16 || b16 > table.utf16_len().0 {
        return None;
    }
    let at = |u: u32| table.from_utf16(text, Utf16Offset(u)).ok();
    let (a, cut_a) = match at(a16) {
        Some(a) => (a, false),
        None => (at(a16 - 1)?, true),
    };
    let (b, cut_b) = match at(b16) {
        Some(b) => (b, false),
        None => (at(b16 + 1)?, true),
    };
    Some(((a, b), cut_a || cut_b))
}

/// The first span whose UTF-8 span and cut flag are not what its UTF-16
/// span stands for ([`utf8_of`]), in one pass over the text and the spans.
pub(crate) fn inconsistent_span(text: &str, jvm: &[JvmSpan]) -> Option<usize> {
    let table = OffsetTable::build(text);
    jvm.iter().position(|s| utf8_of(text, &table, s.utf16) != Some((s.utf8, s.cut)))
}

/// The JVM's token spans of `golden`, once the golden was made from `text`,
/// its token layers have their shape, every span says the same in both
/// units and the cut rows pair up into whole characters; or why not.
pub(crate) fn sound_tokens(golden: &Golden, text: &str) -> Result<Vec<JvmSpan>, String> {
    input_matches(golden, text)?;
    tokens_shape(golden)?;
    let jvm = jvm_token_spans(golden, text).map_err(|e| format!("the golden's tokens do not read: {e}"))?;
    if let Some(i) = inconsistent_span(text, &jvm) {
        let s = &jvm[i];
        return Err(format!(
            "the golden's token {i} has UTF-8 span {:?} and UTF-16 span {:?} (cut {}), which disagree",
            s.utf8, s.utf16, s.cut
        ));
    }
    whole_character_spans(text, &jvm).map_err(|e| format!("the JVM's cut spans do not pair up: {e}"))?;
    Ok(jvm)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// "a", U+1F600 (bytes 1..5, units 1..3), "b".
    const TEXT: &str = "a\u{1F600}b";

    fn span(utf8: (u32, u32), utf16: (u32, u32), cut: bool) -> JvmSpan {
        JvmSpan { utf8, utf16, cut, prob: None, kind: None }
    }

    #[test]
    fn a_span_stands_for_its_bytes_and_widens_only_inside_a_pair() {
        let o = OffsetTable::build(TEXT);
        assert_eq!(utf8_of(TEXT, &o, (0, 1)), Some(((0, 1), false)));
        assert_eq!(utf8_of(TEXT, &o, (1, 3)), Some(((1, 5), false)));
        assert_eq!(utf8_of(TEXT, &o, (1, 2)), Some(((1, 5), true)));
        assert_eq!(utf8_of(TEXT, &o, (2, 4)), Some(((1, 6), true)));
        assert_eq!(utf8_of(TEXT, &o, (1, 1)), Some(((1, 1), false)), "empty");
        assert_eq!(utf8_of(TEXT, &o, (3, 2)), None, "out of order");
        assert_eq!(utf8_of(TEXT, &o, (0, 5)), None, "past the end");
        assert_eq!(utf8_of(TEXT, &o, (0, u32::MAX)), None, "far past the end, where one more unit overflows");
    }

    #[test]
    fn a_span_is_consistent_only_with_its_own_bytes_and_flag() {
        let good = [span((0, 1), (0, 1), false), span((1, 5), (1, 2), true), span((1, 5), (2, 3), true)];
        assert_eq!(inconsistent_span(TEXT, &good), None);
        let tamper = |i: usize, f: &dyn Fn(&mut JvmSpan)| {
            let mut t = good.to_vec();
            f(&mut t[i]);
            inconsistent_span(TEXT, &t)
        };
        assert_eq!(tamper(0, &|s| s.utf8 = (0, 5)), Some(0), "UTF-8 alone moved");
        assert_eq!(tamper(0, &|s| s.utf16 = (0, 3)), Some(0), "UTF-16 alone moved");
        assert_eq!(tamper(0, &|s| s.cut = true), Some(0), "a cut flag on a whole span");
        assert_eq!(tamper(1, &|s| s.cut = false), Some(1), "a cut span without its flag");
        // Widening across a BMP boundary: "a" plus the emoji, flagged as cut.
        assert_eq!(tamper(0, &|s| (s.utf8, s.cut) = ((0, 5), true)), Some(0));
        assert_eq!(tamper(2, &|s| s.utf8 = (0, 5)), Some(2), "widened two units");
    }
}
