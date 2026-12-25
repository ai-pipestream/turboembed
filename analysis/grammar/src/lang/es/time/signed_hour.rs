//! A bare hour after a comparison sign.

use super::*;

/// After a comparison sign, an unqualified hour needs a clock article and
/// a clause boundary. Otherwise the number can belong to a following noun.
/// A sign that ends another operator (`->`, `=>`) or closes a markup tag
/// (`<td>`) compares nothing, as in
/// [`crate::lang::en::time::sign_in_operator`].
pub(super) fn symbolic_bare_allowed(ctx: &Ctx<'_>, article: usize) -> bool {
    let Some(sign) = article.checked_sub(1) else { return true };
    let first = match ctx.word(sign) {
        "<" | ">" | "\u{2264}" | "\u{2265}" | "\u{2a7d}" | "\u{2a7e}" => sign,
        "=" if sign > 0 && matches!(ctx.word(sign - 1), "<" | ">") => sign - 1,
        _ => return true,
    };
    if first > 0 && ctx.lexeme(first).glued && ctx.punct(first - 1).is_some_and(crate::time::iso::operator_char) {
        return true;
    }
    // The `>` that closes a markup tag is no sign: `<td>las 3</td>`.
    if crate::lang::en::time::closes_tag(ctx, first) {
        return true;
    }
    if !matches!(ctx.word(article), "la" | "las") {
        return false;
    }
    // Keep the existing bound in "las 3 horas" and at the end of the
    // first comparison in "lunes > las 3 y < las 5".
    let mut end = ctx.end;
    if end < ctx.lexed.len() && matches!(ctx.word(end), "hora" | "horas" | "hrs" | "hs") {
        end += 1;
    }
    if end + 1 < ctx.lexed.len()
        && matches!(ctx.word(end), "y" | "o")
        && matches!(ctx.word(end + 1), "<" | ">" | "\u{2264}" | "\u{2265}" | "\u{2a7d}" | "\u{2a7e}")
    {
        return true;
    }
    // An exact `por favor` tail ends the clause as punctuation does.
    if por_favor(ctx, end) {
        end += 2;
    }
    let tail = ctx.text[ctx.lexeme(end - 1).end as usize..].trim_start();
    let mut chars = tail.chars();
    match chars.next() {
        None | Some(';' | '!' | '?' | ')' | ']') => true,
        Some('.' | ',') => !chars.next().is_some_and(|c| c.is_ascii_digit()),
        _ => false,
    }
}
