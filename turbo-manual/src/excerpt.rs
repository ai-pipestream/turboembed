//! Holds a code excerpt to the source it quotes.
//!
//! A lesson that discusses real code quotes it:
//!
//! ````text
//! ```rust source=analysis/chunker/src/optimizer.rs item=segment_with_trace
//! pub fn segment_with_trace(
//! ```
//! ````
//!
//! The quote sits in the lesson, so GitHub shows it. The check finds the
//! item in the file and requires the quote to be the item's text, or its
//! first lines, so a lesson may quote only a signature. When the code
//! moves on, the check fails and prints the item as it reads now.
//!
//! `item` names a Rust `fn`, `struct`, `enum`, `union`, `trait`, `const`,
//! `static` or `type`, or a proto `message`, `enum`, `service` or `rpc`.
//! A name inside another item is written with its owner, as
//! `Chunker::new` or `AnalysisService.Capabilities`. `impl:Chunker` and
//! `mod:name` name an `impl` block and a module. A method of a trait's
//! `impl` is owned by the type, so `impl Default for Costs` holds
//! `Costs::default`. The quote may start at the item's doc comment or at
//! its declaration.

use crate::scan::{Lang, Token, tokens};

/// An item found in a source file: its text from its declaration, and
/// its text from the doc comment and attributes above it. Both have the
/// item's own indentation removed.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Item {
    pub bare: String,
    pub documented: String,
}

const RUST_ITEMS: [&str; 10] = ["fn", "struct", "enum", "union", "trait", "const", "static", "type", "mod", "impl"];
const PROTO_ITEMS: [&str; 4] = ["message", "enum", "service", "rpc"];
/// The most lines of an item a drift message prints.
const SHOWN: usize = 60;
/// Words that may stand before an item's keyword on its line.
const MODIFIERS: [&str; 6] = ["pub", "async", "unsafe", "const", "extern", "default"];

/// Every item of `text` that `wanted` names.
pub(crate) fn find(text: &str, lang: Lang, wanted: &str) -> Vec<Item> {
    let (kind, path) = match wanted.split_once(':') {
        Some((kind, path)) if !path.starts_with(':') => (Some(kind), path),
        _ => (None, wanted),
    };
    let path: Vec<&str> = path.split("::").flat_map(|part| part.split('.')).collect();
    let tokens = tokens(text, lang);
    let keywords: &[&str] = if lang == Lang::Rust { &RUST_ITEMS } else { &PROTO_ITEMS };
    // The items that enclose the current token: each one's name and the
    // token that closes its body.
    let mut scopes: Vec<(&str, usize)> = Vec::new();
    let mut found = Vec::new();
    for (t, token) in tokens.iter().enumerate() {
        while scopes.last().is_some_and(|&(_, close)| close < t) {
            scopes.pop();
        }
        if !token.word || !keywords.contains(&token.text) || !starts_item(text, &tokens, t) {
            continue;
        }
        let Some(name) = name(&tokens, t, lang) else { continue };
        let (end, body) = extent(&tokens, t);
        let named = match kind {
            Some(kind) => kind == token.text,
            None => !matches!(token.text, "impl" | "mod"),
        };
        let full: Vec<&str> = scopes.iter().map(|&(scope, _)| scope).chain([name]).collect();
        if named && full.ends_with(&path) {
            found.push(item(text, token.at, tokens[end].at + tokens[end].text.len(), lang));
        }
        if body && matches!(token.text, "impl" | "trait" | "mod" | "message" | "service") {
            scopes.push((name, end));
        }
    }
    found
}

/// Whether the keyword at `t` opens an item: nothing stands before it on
/// its line but attributes such as `#[repr(C)]`, modifiers such as
/// `async` and a visibility, which may be `pub(crate)` or
/// `pub(in some::path)`. That leaves out `fn` and `impl` inside a type,
/// and `const` inside generics.
fn starts_item(text: &str, tokens: &[Token<'_>], t: usize) -> bool {
    let line = text[..tokens[t].at].rfind('\n').map_or(0, |at| at + 1);
    let mut first = tokens[..t].iter().rposition(|before| before.at < line).map_or(0, |at| at + 1);
    // Attributes open the line: `#[` up to its matching `]`.
    while tokens.get(first).is_some_and(|b| b.is('#')) && tokens.get(first + 1).is_some_and(|b| b.is('[')) {
        let mut depth = 0usize;
        let close = tokens[first + 1..t].iter().position(|b| {
            depth = if b.is('[') {
                depth + 1
            } else if b.is(']') {
                depth - 1
            } else {
                depth
            };
            depth == 0
        });
        let Some(close) = close else { return false };
        first += close + 2;
    }
    // Inside the parentheses of a `pub(...)`.
    let mut scope = false;
    let mut after_pub = false;
    for before in &tokens[first..t] {
        if scope {
            scope = !before.is(')');
            if scope && !before.word && !before.is(':') {
                return false;
            }
        } else if after_pub && before.is('(') {
            scope = true;
        } else if !MODIFIERS.contains(&before.text) {
            return false;
        }
        after_pub = before.text == "pub" && before.word;
    }
    !scope
}

/// The name of the item whose keyword is at `t`. An `impl` block is
/// named for its type: `impl<T> Display for Wrapper<T>` is `Wrapper`.
fn name<'a>(tokens: &[Token<'a>], t: usize, lang: Lang) -> Option<&'a str> {
    let keyword = tokens[t].text;
    if keyword != "impl" || lang == Lang::Proto {
        let next = tokens.get(t + 1).filter(|next| next.word)?;
        return match (keyword, next.text) {
            _ if lang == Lang::Proto => Some(next.text),
            // `const fn` and `const unsafe fn` are named at their `fn`.
            ("const", "fn" | "unsafe" | "async" | "extern") => None,
            ("static", "mut") => tokens.get(t + 2).filter(|name| name.word).map(|name| name.text),
            // Any other word is the name, `default` and `union` included.
            _ => Some(next.text),
        };
    }
    let mut angle = 0usize;
    let mut name = None;
    for (n, token) in tokens[t + 1..].iter().enumerate() {
        let after_arrow = n > 0 && tokens[t + n].is('-');
        if token.is('<') {
            angle += 1;
        } else if token.is('>') && !after_arrow {
            angle = angle.saturating_sub(1);
        } else if angle > 0 {
            continue;
        } else if token.is('{') || token.is(';') || token.text == "where" {
            break;
        } else if token.text == "for" {
            name = None;
        } else if token.word && !matches!(token.text, "dyn" | "mut" | "const" | "unsafe") {
            // The last word of a path such as `crate::chunk::Chunker`.
            name = Some(token.text);
        }
    }
    name
}

/// Where the item whose keyword is at `t` ends: the index of its last
/// token, and whether it has a body in braces.
fn extent(tokens: &[Token<'_>], t: usize) -> (usize, bool) {
    // A value may hold braces, so `const`, `static` and `type` run to
    // their semicolon. Everything else ends at a semicolon or at the
    // brace that closes its body.
    let to_semicolon = matches!(tokens[t].text, "const" | "static" | "type");
    let mut depth = 0usize;
    for (n, token) in tokens.iter().enumerate().skip(t + 1) {
        if token.is('(') || token.is('[') || (to_semicolon && token.is('{')) {
            depth += 1;
        } else if token.is(')') || token.is(']') || (to_semicolon && token.is('}')) {
            depth = depth.saturating_sub(1);
        } else if depth == 0 && token.is(';') {
            return (n, false);
        } else if depth == 0 && token.is('{') {
            return (closing(tokens, n), true);
        }
    }
    (tokens.len() - 1, false)
}

/// The index of the brace that closes the one at `open`.
fn closing(tokens: &[Token<'_>], open: usize) -> usize {
    let mut depth = 0usize;
    for (n, token) in tokens.iter().enumerate().skip(open) {
        if token.is('{') {
            depth += 1;
        } else if token.is('}') {
            depth -= 1;
            if depth == 0 {
                return n;
            }
        }
    }
    tokens.len() - 1
}

/// The whole lines that hold `text[keyword..end]`, and the same with the
/// comment and attribute lines directly above.
fn item(text: &str, keyword: usize, end: usize, lang: Lang) -> Item {
    let first = text[..keyword].rfind('\n').map_or(0, |at| at + 1);
    let last = text[end..].find('\n').map_or(text.len(), |at| end + at);
    let indent = text[first..keyword].len() - text[first..keyword].trim_start().len();
    let mut top = first;
    while top > 0 {
        let above = text[..top - 1].rfind('\n').map_or(0, |at| at + 1);
        let line = text[above..top - 1].trim_start();
        let lead = line.starts_with("//") || (lang == Lang::Rust && line.starts_with("#["));
        if !lead {
            break;
        }
        top = above;
    }
    let dedent = |from: usize| {
        let lines = text[from..last].lines().map(|line| match line.get(..line.len().min(indent)) {
            Some(lead) if lead.trim().is_empty() => &line[lead.len()..],
            _ => line,
        });
        lines.collect::<Vec<&str>>().join("\n")
    };
    Item { bare: dedent(first), documented: dedent(top) }
}

/// Whether `quote` is `full` or a leading run of its whole lines. Space
/// at the end of a line is not compared.
fn leads(quote: &str, full: &str) -> bool {
    let quote: Vec<&str> = quote.trim_end().lines().map(str::trim_end).collect();
    let mut full = full.lines().map(str::trim_end);
    !quote.is_empty() && quote.iter().all(|line| full.next() == Some(*line))
}

/// Checks the quote `quote` of `wanted` against `source`, the text of
/// the file it names. `Err` says what is wrong, with the item's current
/// text when the quote has drifted from it.
pub(crate) fn verify(source: &str, lang: Lang, wanted: &str, quote: &str) -> Result<(), String> {
    let items = find(source, lang, wanted);
    let Some(first) = items.first() else {
        return Err(format!("there is no item `{wanted}` in the file"));
    };
    if items.iter().any(|item| leads(quote, &item.bare) || leads(quote, &item.documented)) {
        return Ok(());
    }
    let others = match items.len() {
        1 => String::new(),
        n => format!(" (the first of {n} items of that name: name its owner, as `Owner::name`, to pick one)"),
    };
    let lines = first.bare.lines().count();
    let mut fresh = first.bare.lines().take(SHOWN).collect::<Vec<_>>().join("\n");
    if lines > SHOWN {
        fresh.push_str(&format!("\n(cut after {SHOWN} of its {lines} lines)"));
    }
    Err(format!("the excerpt is not the text of `{wanted}`, or its first lines. The item now reads{others}:\n{fresh}"))
}
