//! Forms that GitHub renders and the subset does not have.
//!
//! GitHub turns a bare address or e-mail address into a link,
//! `~~text~~` into strikethrough, `:name:` into an emoji and `$x$` into
//! math. Passed
//! through as text, each would read one way in the manual and another
//! way on GitHub, so each is refused with what to write instead. A
//! backslash before the character, or backticks around the code, keeps
//! the text literal in both places.

use crate::inline::Refused;

/// A run of `~` or `$` in text, with whether it could open or close a
/// pair on GitHub.
pub(crate) struct Mark {
    ch: u8,
    len: usize,
    at: usize,
    open: bool,
    close: bool,
}

/// The run of `len` characters at `at` of `text`. A run opens before a
/// character that is not white space and closes after one; a `$` does
/// not close before a digit, so `$5 and $6` is two prices.
pub(crate) fn mark(text: &str, at: usize, len: usize) -> Mark {
    let before = text[..at].chars().next_back();
    let after = text[at + len..].chars().next();
    let ch = text.as_bytes()[at];
    let open = after.is_some_and(|c| !c.is_whitespace());
    let close =
        before.is_some_and(|c| !c.is_whitespace()) && !(ch == b'$' && after.is_some_and(|c| c.is_ascii_digit()));
    Mark { ch, len, at, open, close }
}

/// Refuses the first run that a later run of the same character and
/// length closes. Three or more `~` are never strikethrough.
pub(crate) fn pairs(marks: &[Mark]) -> Result<(), Refused> {
    for (n, first) in marks.iter().enumerate() {
        if !first.open || (first.ch == b'~' && first.len > 2) {
            continue;
        }
        if marks[n + 1..].iter().any(|later| later.close && later.ch == first.ch && later.len == first.len) {
            let message = match first.ch {
                b'~' => "text between `~` is strikethrough on GitHub: write `\\~` for a literal tilde",
                _ => {
                    "text between `$` is math on GitHub: write `\\$` for a literal dollar sign, or put code in backticks"
                }
            };
            return Err(Refused::new(first.at, message));
        }
    }
    Ok(())
}

/// The refusal of a bare address that starts at `at`, where GitHub
/// would make a link: `http://`, `https://` or `www.` after the start of
/// the text, white space or one of `*_~(`.
pub(crate) fn bare_link(text: &str, at: usize) -> Option<Refused> {
    let rest = &text[at..];
    let www = rest.starts_with("www.");
    if !www && !rest.starts_with("http://") && !rest.starts_with("https://") {
        return None;
    }
    let boundary = text[..at].chars().next_back().is_none_or(|c| c.is_whitespace() || "*_~(".contains(c));
    let end = rest.find(|c: char| c.is_whitespace() || c == '<').unwrap_or(rest.len());
    // GitHub leaves closing punctuation out of the link.
    let address = rest[..end].trim_end_matches(['.', ',', ':', ';', '!', '?', '"', '\'', '*', '_', '~', ')']);
    let host = if www { address.get(4..) } else { address.split_once("://").map(|(_, host)| host) };
    let host = host.unwrap_or("");
    if !boundary || !host.starts_with(|c: char| c.is_alphanumeric()) {
        return None;
    }
    let write = if www { format!("[{address}](https://{address})") } else { format!("<{address}>") };
    Some(Refused::new(
        at,
        format!("GitHub turns a bare address into a link: write `{write}`, or put the address in backticks"),
    ))
}

/// The refusal of `:name:` at `at`, which GitHub draws as an emoji when
/// it knows the name. Names are lower case letters, digits, `_`, `+`
/// and `-`; one made of digits alone is a time of day, except `:100:`
/// and `:1234:`.
pub(crate) fn shortcode(text: &str, at: usize) -> Option<Refused> {
    let body = &text[at + 1..];
    let name = &body[..body.find(':')?];
    let known = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'+' | b'-');
    let worded = name.bytes().any(|b| b.is_ascii_lowercase()) || matches!(name, "+1" | "-1" | "100" | "1234");
    if name.is_empty() || !worded || !name.bytes().all(known) {
        return None;
    }
    Some(Refused::new(
        at,
        format!(
            "`:{name}:` is an emoji on GitHub when it knows the name: put code in backticks, or write `\\:` for a literal colon"
        ),
    ))
}

/// The e-mail address around the `@` at `at`, as GitHub finds one in
/// text: letters, digits and `._+-` before it, and after it a domain of
/// at least two parts that ends in a letter or a digit.
pub(crate) fn email(text: &str, at: usize) -> Option<&str> {
    let local = |c: char| c.is_ascii_alphanumeric() || "._+-".contains(c);
    let from = text[..at].char_indices().rev().take_while(|&(_, c)| local(c)).last().map(|(i, _)| i)?;
    let after = &text[at + 1..];
    let end = after.find(|c: char| !(c.is_ascii_alphanumeric() || "._-".contains(c))).unwrap_or(after.len());
    let domain = after[..end].trim_end_matches(['.', '-', '_']);
    let dotted = domain.split('.').count() >= 2 && domain.split('.').all(|part| !part.is_empty());
    dotted.then(|| &text[from..at + 1 + domain.len()])
}

/// `text` as GitHub's e-mail pass reads it, and where `at` falls in it.
/// That pass runs after the escapes are gone, over whole runs of text,
/// so `user\@example.com` and `user@example\.com` are addresses to it.
fn unescaped(text: &str, at: usize) -> (String, usize) {
    let bytes = text.as_bytes();
    let (mut plain, mut here, mut from, mut i) = (String::with_capacity(text.len()), at, 0, 0);
    while i < bytes.len() {
        if bytes[i] == b'\\' && bytes.get(i + 1).is_some_and(u8::is_ascii_punctuation) {
            plain.push_str(&text[from..i]);
            from = i + 1;
            here -= usize::from(i < at);
            i += 1;
        }
        i += 1;
    }
    plain.push_str(&text[from..]);
    (plain, here)
}

/// The refusal of the bare e-mail address around the `@` at `at`, or
/// around the `@` that the backslash at `at` escapes.
pub(crate) fn bare_email(text: &str, at: usize) -> Option<Refused> {
    let (plain, here) = unescaped(text, at);
    let address = email(&plain, here)?;
    let escaped = if plain.len() == text.len() { "" } else { ", escaped or not" };
    Some(Refused::new(
        at,
        format!(
            "GitHub turns a bare e-mail address into a link{escaped}: write `[{address}](mailto:{address})`, or put it in backticks"
        ),
    ))
}
