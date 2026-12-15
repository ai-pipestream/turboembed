//! `el primero de julio`: the first of a month said with the masculine
//! ordinal, which reads as `el 1 de julio` does.

/// Whether `lower` is `primero` before `de` or `del`, opening the first
/// of a month. The ordinal joins the time window only there, so a
/// trailing `primero` (`el día de primero`) stays free text.
pub(crate) fn primero_before_de(text: &str, e: usize, lower: &str) -> bool {
    lower == "primero"
        && text.get(e..).unwrap_or_default().split_whitespace().next().is_some_and(|w| {
            let w = w.trim_end_matches(|c: char| !c.is_alphanumeric());
            w.eq_ignore_ascii_case("de") || w.eq_ignore_ascii_case("del")
        })
}
