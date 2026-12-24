//! The word after an English window that the grammar is shown as
//! context only.

/// Show the grammar the word after an English window that ends in `the`
/// and an amount (`after the 1500 meters`, `by the 1/2 inch`): a unit
/// word there makes the amount a quantity, as the document reads it, and
/// the relation word bounds no date. The word is context only, as in the
/// other peeks; a line break or a web address keeps it out.
pub(super) fn after_article_amount(text: &str, starts: &[u32], ends: &[u32], lo: usize, hi: usize) -> bool {
    if hi >= starts.len() {
        return false;
    }
    let token = |i: usize| &text[starts[i] as usize..ends[i] as usize];
    let Some(article) = (lo..hi).rev().find(|&i| token(i).chars().any(char::is_alphabetic)) else { return false };
    article + 1 < hi
        && token(article).eq_ignore_ascii_case("the")
        && token(article + 1).starts_with(|c: char| c.is_ascii_digit())
        && crate::spanish_clock::horizontal_gaps(text, starts, ends, hi - 1..hi)
        && token(hi).starts_with(char::is_alphabetic)
        && !turbo_grammar::engine::lexer::in_address(text, starts[hi] as usize, ends[hi] as usize)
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
