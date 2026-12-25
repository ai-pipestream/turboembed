//! The word after an English window that the grammar is shown as
//! context only.

/// Show the grammar the word or sign after an English window that ends
/// in `the` and an amount (`after the 1500 meters`, `by the 1/2 inch`,
/// `before the 2000€ limit`, `before the 1500 % rise`): a unit there
/// makes the amount a quantity, as the document reads it, and the
/// relation word bounds no date. The window's tokens leave signs out, so
/// a sign is seen between the amount and the next token, glued or after
/// a space, or at the end of the text; a word must follow a space. What
/// follows is context only, as in the other peeks; a line break or a web
/// address keeps it out.
pub(super) fn after_article_amount(text: &str, starts: &[u32], ends: &[u32], lo: usize, hi: usize) -> bool {
    let token = |i: usize| &text[starts[i] as usize..ends[i] as usize];
    let Some(article) = (lo..hi).rev().find(|&i| token(i).chars().any(char::is_alphabetic)) else { return false };
    if article + 1 >= hi
        || !token(article).eq_ignore_ascii_case("the")
        || !token(article + 1).starts_with(|c: char| c.is_ascii_digit())
    {
        return false;
    }
    let gap = &text[ends[hi - 1] as usize..starts.get(hi).map_or(text.len(), |&s| s as usize)];
    let sign = gap.trim_start().starts_with(['%', '\u{b0}', '\u{ba}', '$', '\u{20ac}', '\u{a3}', '\u{a5}']);
    let word = hi < starts.len()
        && !gap.is_empty()
        && gap.chars().all(char::is_whitespace)
        && token(hi).starts_with(char::is_alphabetic)
        && !turbo_grammar::engine::lexer::in_address(text, starts[hi] as usize, ends[hi] as usize);
    (sign || word) && !gap.chars().any(|c| turbo_unicode::whitespace::is_line_break(c as u32))
}

/// Show the grammar whether a duration after a dotted date is followed
/// by prose ("by 2.5 - three business days required"). The next word
/// is context only. Keep punctuation and new paragraphs outside.
pub(super) fn after_workdays(text: &str, starts: &[u32], ends: &[u32], lo: usize, hi: usize) -> bool {
    if hi >= starts.len() || hi < lo + 3 {
        return false;
    }
    let token = |i: usize| &text[starts[i] as usize..ends[i] as usize];
    let day = token(hi - 1);
    let modifier = token(hi - 2);
    if !(day.eq_ignore_ascii_case("days") || day.eq_ignore_ascii_case("day"))
        || !(modifier.eq_ignore_ascii_case("business") || modifier.eq_ignore_ascii_case("working"))
    {
        return false;
    }
    let window = &text[starts[lo] as usize..ends[hi - 1] as usize];
    window.contains('.')
        && window.contains(['-', '–'])
        && crate::spanish_clock::horizontal_gaps(text, starts, ends, hi - 1..hi)
        && token(hi).starts_with(char::is_alphabetic)
        && !turbo_grammar::engine::lexer::in_address(text, starts[hi] as usize, ends[hi] as usize)
}
