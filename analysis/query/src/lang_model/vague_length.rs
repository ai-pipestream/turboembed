use super::with_lowercase;

/// Whether a sub-day unit of the English time lexicon follows byte `e`:
/// `few hours`, `several minutes`. Day and longer units do not qualify,
/// so a vague amount before one stays outside the time window.
pub(super) fn clock_unit_follows(text: &str, e: usize) -> bool {
    let next = text.get(e..).unwrap_or_default().split_whitespace().next().unwrap_or_default();
    let next = next.trim_matches(|c: char| !c.is_alphanumeric());
    // `few` and `several` take a plural, so a singular unit after
    // them is the adjective (`several second homes`), not a length.
    with_lowercase(next, |n| matches!(n, "hours" | "hrs" | "minutes" | "mins" | "seconds" | "secs"))
}
