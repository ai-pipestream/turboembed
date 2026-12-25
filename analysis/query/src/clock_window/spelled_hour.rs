//! Spanish hours above twelve said in words (`quince`, `veintiuna`). The
//! query window treats them as it treats `dos` and `15`: it opens on the
//! hour, takes its minutes, and shows the grammar the word after it.

/// Whether `word`, in lowercase, is a Spanish hour from thirteen to
/// twenty-four said in words, with or without its accent.
pub(crate) fn above_twelve(word: &str) -> bool {
    matches!(
        word,
        "trece"
            | "catorce"
            | "quince"
            | "dieciséis"
            | "dieciseis"
            | "diecisiete"
            | "dieciocho"
            | "diecinueve"
            | "veinte"
            | "veintiuna"
            | "veintiuno"
            | "veintiún"
            | "veintiun"
            | "veintidós"
            | "veintidos"
            | "veintitrés"
            | "veintitres"
            | "veinticuatro"
    )
}
