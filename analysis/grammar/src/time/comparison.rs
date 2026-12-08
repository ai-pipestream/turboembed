//! Punctuation surrounding a symbolic time comparison.
use std::sync::LazyLock;

use turbo_analysis::ViewId;
use turbo_analysis_layers::Relation;

use crate::TimeAnnotator;

fn line_break(c: char) -> bool {
    turbo_unicode::whitespace::is_line_break(c as u32)
}

/// The lexer skips gaps when matching temporal rules: whitespace, line
/// breaks included, and addresses such as `http://x.example/y`. A sign
/// binds the next lexeme only across spaces and tabs.
fn space_gap(text: &str, end: u32, next: u32) -> bool {
    text[end as usize..next as usize].chars().all(horizontal_space)
}

pub(crate) fn horizontal_space(c: char) -> bool {
    c.is_whitespace() && !line_break(c)
}

// A single leading sign at the beginning of the input is also a valid query.
// An otherwise empty continuation-line prefix (or nested quote) marks quoted text.
pub(crate) fn quote_prefix(before: &str) -> bool {
    let rest = before.trim_end_matches(|c| c == '>' || horizontal_space(c));
    rest.ends_with(line_break) || (rest.is_empty() && before.contains('>'))
}

fn bracket_char(c: char) -> bool {
    !c.is_whitespace() && !matches!(c, '<' | '>')
}

// A query window may start at a closing bracket, even when another
// language supplied the time inside it. For a multiword field, require a
// whole signed operand in a supported symbolic grammar. Mere intervening
// prose (`limit <2016 and count> 2017`) does not pair the two operators.
fn closes_bracket(before: &str) -> bool {
    if !before.ends_with(bracket_char) {
        return false;
    }
    let Some(i) = before.rfind(|c| matches!(c, '<' | '>') || line_break(c)) else { return false };
    let field = &before[i..];
    let Some(body) = field.strip_prefix('<') else { return false };
    if !body.starts_with(bracket_char) {
        return false;
    }
    if !body.contains(char::is_whitespace) {
        return true;
    }
    // Only the rare multiword ambiguity needs the chart. The slice ends
    // before the closing sign and contains no other angles or line breaks.
    static READERS: LazyLock<[TimeAnnotator; 2]> =
        LazyLock::new(|| [TimeAnnotator::english(), TimeAnnotator::spanish()]);
    READERS.iter().any(|reader| {
        let times = reader.find(field, ViewId::SOURCE, None);
        times.spans.iter().any(|(i, span)| {
            span.start == 0 && span.end as usize == field.len() && times.get(i).modifier.relation == Relation::Before
        })
    })
}

/// Returns the number of bytes through a glued closing angle bracket after a
/// temporal operand, or zero when there is none. The suffix can include a
/// slash and a compact field, as in `<tomorrow/release>`.
pub fn comparison_suffix_len(after: &str) -> usize {
    if let Some(tail) = after.strip_prefix('/') {
        let rest = tail.trim_start_matches(bracket_char);
        if rest.starts_with('>') {
            return after.len() - rest.len() + 1;
        }
    }
    // A `>` that opens a two-character operator, glued or spaced on the
    // same line, compares what follows instead of closing a bracket.
    let operator =
        after.strip_prefix('>').is_some_and(|rest| rest.trim_start_matches(horizontal_space).starts_with('='));
    usize::from(after.starts_with('>') && !operator)
}

pub(crate) fn is_closing_or_quote(before: &str) -> bool {
    quote_prefix(before) || closes_bracket(before)
}

/// The chart omits whitespace between lexemes. Check the original bytes
/// before admitting a signed reading so the unsigned operand can still win.
pub(crate) fn is_time_comparison(ctx: &crate::engine::Ctx<'_>) -> bool {
    if crate::lang::en::time::sign_in_operator(ctx) {
        return false;
    }
    let sign = ctx.lexeme(ctx.start);
    let equals = ctx.is_punct(ctx.start + 1, '=');
    let operand = ctx.start + 1 + usize::from(equals);
    if !(ctx.start..operand).all(|i| space_gap(ctx.text, ctx.lexeme(i).end, ctx.lexeme(i + 1).start)) {
        return false;
    }
    if equals {
        // The gap check above covers the `=`, spaced or not. A
        // glued two-character operator is never a quote marker or a
        // closing bracket: `<2016>=2017` keeps both of its bounds, and a
        // line-initial `>=2016` stays an operator. Only a spaced `>`
        // still starts a quote: `> =tomorrow` on its own line is quoted
        // text, as a bare line-initial `>` is.
        if ctx.is_punct(ctx.start, '>') && sign.end != ctx.lexeme(ctx.start + 1).start {
            let before = &ctx.text[..sign.start as usize];
            return !quote_prefix(before);
        }
        return true;
    }
    if ctx.is_punct(ctx.start, '>') {
        let before = &ctx.text[..sign.start as usize];
        return !is_closing_or_quote(before);
    }
    comparison_suffix_len(&ctx.text[ctx.lexeme(ctx.end - 1).end as usize..]) == 0
}
