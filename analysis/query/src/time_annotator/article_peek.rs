//! The word after an English window that ends in an article and an
//! amount.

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
