//! Fenced code: plain code, a live block, or an excerpt of the
//! repository's own source.
//!
//! The fence line decides which:
//!
//! - ```` ```rust ```` is code in a language, shown as it is.
//! - ```` ```turbo run NAME ```` or ```` ```turbo figure NAME ```` is a
//!   live block (see `live.rs`).
//! - ```` ```rust source=PATH item=NAME ```` is an excerpt: the block
//!   quotes the item `NAME` from the file `PATH`, and the tree check
//!   holds the quote to the file (see `excerpt.rs`).

use crate::block::{Excerpt, Renderer};
use crate::links::Target;
use crate::live;
use crate::problem::escape;

pub(crate) fn write(r: &mut Renderer<'_>, i: usize) {
    let (start, end) = r.span(i);
    let raw = &r.text[start..end];
    let line = r.line(start);
    let fence = raw.as_bytes()[0];
    if fence != b'`' && fence != b'~' {
        r.fault(line, "code indented by four spaces: fence it with ``` so it can name its language");
        return;
    }
    let width = raw.bytes().take_while(|&b| b == fence).count();
    let mut lines: Vec<&str> = raw.split('\n').collect();
    let info = lines[0][width..].trim();
    // What stands before the fence on its line (a list's indentation, a
    // quote's marker) stands before each line of the code as well.
    let before = &r.text[r.line_start(start)..start];
    let closes = |last: &str| {
        let last = strip(last, before).trim();
        last.len() >= width && last.bytes().all(|b| b == fence)
    };
    if lines.len() < 2 || !closes(lines[lines.len() - 1]) {
        r.fault(line, "a code fence that is never closed");
        return;
    }
    lines.pop();
    let mut body = String::new();
    for content in &lines[1..] {
        body.push_str(strip(content, before));
        body.push('\n');
    }
    let words: Vec<&str> = info.split_whitespace().collect();
    match words.split_first() {
        Some((&"turbo", rest)) => live_block(r, rest, info, &body, line),
        Some((language, attributes)) if !attributes.is_empty() => excerpt(r, language, attributes, &body, line),
        Some((language, _)) => plain(r, Some(language), &body, line),
        None => plain(r, None, &body, line),
    }
}

/// `line` without the container prefix `before`: a `>` where the prefix
/// has one, white space where it has anything else.
fn strip<'a>(line: &'a str, before: &str) -> &'a str {
    let mut rest = line;
    for mark in before.chars() {
        match rest.chars().next() {
            Some('>') if mark == '>' => rest = &rest[1..],
            Some(' ' | '\t') if mark != '>' => rest = &rest[1..],
            _ => break,
        }
    }
    rest
}

fn language_ok(language: &str) -> bool {
    !language.is_empty() && language.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '#' | '-' | '.'))
}

fn plain(r: &mut Renderer<'_>, language: Option<&str>, body: &str, line: u32) {
    match language {
        Some(language) if !language_ok(language) => {
            r.fault(line, format!("`{language}` is not a language name"));
            return;
        }
        Some(language) => r.out.html.push_str(&format!("<pre><code class=\"language-{language}\">")),
        None => r.out.html.push_str("<pre><code>"),
    }
    escape(body, &mut r.out.html);
    r.out.html.push_str("</code></pre>\n");
}

fn live_block(r: &mut Renderer<'_>, words: &[&str], info: &str, body: &str, line: u32) {
    let block = match live::parse(r.context.registry, words, body, line) {
        Ok(block) => block,
        Err(faults) => {
            for fault in faults {
                r.fault(fault.line, fault.message);
            }
            return;
        }
    };
    let image = block.image.as_ref().map(|path| {
        r.out.targets.push((line, Target::Figure(path.clone())));
        format!("{}{path}", r.context.options.base)
    });
    if block.image.as_ref().is_some_and(|path| !path.starts_with("figures/")) {
        r.fault(line, "a block's `image` is a path under the manual folder that starts with `figures/`");
        return;
    }
    let source = format!("{info}\n{body}");
    let example = r.context.registry.find(block.kind, &block.name).and_then(|spec| spec.example.as_deref());
    live::write(&block, &source, image.as_deref(), example, &mut r.out.html);
    r.out.blocks.push(block);
}

fn excerpt(r: &mut Renderer<'_>, language: &str, attributes: &[&str], body: &str, line: u32) {
    let (mut source, mut item) = (None, None);
    for attribute in attributes {
        let slot = match attribute.split_once('=') {
            Some(("source", value)) if !value.is_empty() => source.replace(value),
            Some(("item", value)) if !value.is_empty() => item.replace(value),
            _ => {
                r.fault(
                    line,
                    format!("`{attribute}` on a fence line: after the language come only `source=PATH` and `item=NAME`, for an excerpt"),
                );
                return;
            }
        };
        if slot.is_some() {
            r.fault(line, format!("`{attribute}` is given twice"));
            return;
        }
    }
    let (Some(source), Some(item)) = (source, item) else {
        r.fault(line, "an excerpt names both its file and its item: `source=PATH item=NAME`");
        return;
    };
    if !language_ok(language) {
        r.fault(line, format!("`{language}` is not a language name"));
        return;
    }
    // A `:` would be a drive or a scheme, an empty part a path that
    // prints doubled in the link, and a `.` part one some hosts do not
    // resolve.
    let segments_ok = source.split('/').all(|part| !part.is_empty() && part != "." && part != "..");
    if source.starts_with('.') || !segments_ok || source.contains(['\\', ':']) {
        r.fault(line, format!("`source={source}`: give the file's path from the root of the repository"));
        return;
    }
    if body.trim().is_empty() {
        r.fault(line, "an excerpt with no text");
        return;
    }
    let href = format!("{}{source}", r.context.options.repository);
    r.out.html.push_str("<figure class=\"excerpt\">\n<figcaption><a href=\"");
    escape(&href, &mut r.out.html);
    r.out.html.push_str("\"><code>");
    escape(source, &mut r.out.html);
    r.out.html.push_str("</code></a>, <code>");
    escape(item, &mut r.out.html);
    r.out.html.push_str(&format!("</code></figcaption>\n<pre><code class=\"language-{language}\">"));
    escape(body, &mut r.out.html);
    r.out.html.push_str("</code></pre>\n</figure>\n");
    r.out.targets.push((line, Target::Repository(source.to_owned())));
    r.out.excerpts.push(Excerpt { source: source.to_owned(), item: item.to_owned(), text: body.to_owned(), line });
}
