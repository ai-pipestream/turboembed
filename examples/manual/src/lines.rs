//! A text given as the lines of a block's settings, for the examples
//! that send one text, and what the lines of a printout are made of.

use crate::Settings;

/// The text that the block's `text` lines stand for: each line with its
/// escapes read, the lines joined by line breaks.
pub fn text_of(settings: &Settings) -> Result<String, String> {
    let lines = settings.all("text");
    if lines.is_empty() {
        return Err("the block has no text: give one or more --text 'line'".into());
    }
    Ok(lines.iter().map(|line| unescaped(line)).collect::<Vec<_>>().join("\n"))
}

/// A line as the text it stands for: `\u{AD}`, one to six hex digits in
/// braces, is the character U+00AD. A number that is no character (a
/// surrogate, or past U+10FFFF) is left as written, and so is anything
/// else.
pub fn unescaped(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    while let Some(at) = rest.find("\\u{") {
        out.push_str(&rest[..at]);
        let after = &rest[at + 3..];
        let hex = after.find('}').map(|close| &after[..close]);
        let point = hex
            .filter(|h| (1..=6).contains(&h.len()) && h.bytes().all(|b| b.is_ascii_hexdigit()))
            .and_then(|h| u32::from_str_radix(h, 16).ok())
            .and_then(char::from_u32);
        match (hex, point) {
            (Some(hex), Some(c)) => {
                out.push(c);
                rest = &after[hex.len() + 1..];
            }
            _ => {
                out.push_str("\\u{");
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// `1 word`, `2 words`: a count and its noun, plural when it is not 1.
pub fn count(n: usize, noun: &str) -> String {
    if n == 1 { format!("1 {noun}") } else { format!("{n} {noun}s") }
}

/// Keep a mention that crosses a line or tab in one table cell. The
/// byte range still refers to the text sent to the server.
pub fn cell(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        if c.is_control() || matches!(c, '\u{2028}' | '\u{2029}' | '\\') {
            out.push_str(&format!("\\u{{{:X}}}", c as u32));
        } else {
            out.push(c);
        }
    }
    out
}

/// Rows of cells as lines: every column as wide as its widest cell and
/// two spaces from the next, no line ending in a space.
pub fn columns(rows: &[Vec<String>]) -> String {
    let wide = |c: usize| rows.iter().filter_map(|row| row.get(c)).map(|cell| cell.chars().count()).max();
    let widths: Vec<usize> = (0..).map_while(wide).collect();
    let mut out = String::new();
    for row in rows {
        let cells: Vec<String> = row.iter().zip(&widths).map(|(cell, w)| format!("{cell:<w$}")).collect();
        out.push_str(cells.join("  ").trim_end());
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_noun_is_plural_unless_there_is_one() {
        assert_eq!([0, 1, 2].map(|n| count(n, "word")), ["0 words", "1 word", "2 words"]);
    }

    #[test]
    fn columns_are_as_wide_as_their_widest_cell() {
        let rows = [["stem", "words"], ["l'eleph", "éléphant ×2"], ["day", ""]];
        let rows: Vec<Vec<String>> = rows.iter().map(|row| row.map(str::to_owned).to_vec()).collect();
        assert_eq!(columns(&rows), "stem     words\nl'eleph  éléphant ×2\nday\n");
        assert_eq!(columns(&[]), "");
    }
}
