//! Spanish business-day words: `día hábil`, `días laborables`.

use super::with_lowercase;

/// Whether `qualifier` is the business-day adjective of `day`.
///
/// Singular stays with singular (`día hábil`, `día laborable`, `día
/// laboral`) and plural with plural. A written count may be glued to the
/// day (`2días hábiles`). Combining accents are the same words as the
/// precomposed and plain spellings.
pub(crate) fn is_es_business_day_qualifier(day: &str, qualifier: &str) -> bool {
    match (es_day_token(day), es_business_qualifier(qualifier)) {
        (Some(day_plural), Some(qualifier_plural)) => day_plural == qualifier_plural,
        _ => false,
    }
}

/// `Some(plural)` when `token` is `día` or `días`, or that word with a
/// leading digit run glued on (`2días`).
fn es_day_token(token: &str) -> Option<bool> {
    let rest = token.trim_start_matches(|c: char| c.is_ascii_digit());
    if rest.is_empty() {
        return None;
    }
    with_lowercase(rest, |rest| match rest {
        "dia" | "día" | "di\u{0301}a" => Some(false),
        "dias" | "días" | "di\u{0301}as" => Some(true),
        _ => None,
    })
}

/// `Some(plural)` when `token` is a Spanish business-day adjective.
fn es_business_qualifier(token: &str) -> Option<bool> {
    with_lowercase(token, |token| match token {
        "habil" | "hábil" | "ha\u{0301}bil" | "laborable" | "laboral" => Some(false),
        "habiles" | "hábiles" | "ha\u{0301}biles" | "laborables" | "laborales" => Some(true),
        _ => None,
    })
}
