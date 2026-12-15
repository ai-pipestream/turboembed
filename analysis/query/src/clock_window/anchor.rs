//! The words after a Spanish move cue that the cue cut reads past to find
//! the day the move starts from: the article of a holiday (`de la
//! navidad`), the word that picks which weekday is meant (`del próximo
//! lunes`), and a date in figures (`de 2026-07-20`).

/// A holiday of one word, which may follow `la`: `después de la navidad`.
pub(super) fn is_es_holiday(lower: &str) -> bool {
    matches!(lower, "navidad" | "nochebuena" | "nochevieja" | "pascua" | "halloween")
}

/// A word before a weekday that picks which one is meant: `el próximo
/// lunes`, `este viernes`, `el pasado lunes`.
pub(super) fn is_es_day_picker(lower: &str) -> bool {
    matches!(lower, "este" | "pasado" | "proximo" | "próximo" | "siguiente")
}

/// Whether a date in figures starts at token `o` and ends before `hi`:
/// `2026-07-20` or `2026/07/20`, which the tokenizer cuts at its hyphens
/// or slashes. Figures that name no day of the calendar (`2026-13-45`,
/// `2026-02-30`) anchor nothing.
pub(super) fn iso_date_at(text: &str, starts: &[u32], ends: &[u32], o: usize, hi: usize) -> bool {
    let number = |k: usize, most: usize| {
        let w = &text[starts[k] as usize..ends[k] as usize];
        if w.len() <= most && w.bytes().all(|b| b.is_ascii_digit()) { w.parse::<u16>().ok() } else { None }
    };
    let gap = |k: usize| &text[ends[k] as usize..starts[k + 1] as usize];
    o + 2 < hi
        && ends[o] - starts[o] == 4
        && matches!(gap(o), "-" | "/")
        && matches!(gap(o + 1), "-" | "/")
        && matches!(
            (number(o, 4), number(o + 1, 2), number(o + 2, 2)),
            (Some(y), Some(m), Some(d)) if turbo_analysis_layers::Date::new(i32::from(y), m as u8, d as u8).is_some()
        )
}
