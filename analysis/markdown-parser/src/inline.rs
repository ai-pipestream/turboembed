//! Markdown inline markup in prose, with positions in the original UTF-8 source.
use std::{borrow::Cow, collections::HashSet, ops::Range};

use turbo_analysis_layers::Block;

use crate::Syntax;
use crate::parse::Parser;
use crate::table::{closing_tick, tick_runs};

mod markup;

/// A code span found in a Markdown paragraph, heading, or pipe-table cell.
pub struct InlineCode<'a> {
    /// Original byte range, including the opening and closing backticks.
    pub source: Range<usize>,
    /// Original byte offset of the first retained content byte.
    pub content_start: usize,
    /// Code text after Markdown line-ending and edge-space normalization.
    pub text: &'a str,
}

/// Visit inline code in document order. Backticks in code blocks, HTML
/// markup and link destinations are literal. Source offsets include any
/// list and quote markers on continuation lines.
///
/// # Panics
///
/// When the source is longer than `u32::MAX` bytes.
pub fn for_each_code_span(text: &str, visit: impl FnMut(InlineCode<'_>)) {
    scan_inlines(text, visit, None);
}

/// Visit explicit inline link and image destinations in document order.
/// The destination excludes angle brackets and the optional title. Escapes,
/// entities, and URL components are passed through as written.
///
/// # Panics
///
/// When the source is longer than `u32::MAX` bytes.
pub fn for_each_inline_destination(text: &str, mut visit: impl FnMut(&str)) {
    scan_inlines(text, |_| {}, Some(&mut visit));
}

fn scan_inlines(
    text: &str,
    mut visit_code: impl FnMut(InlineCode<'_>),
    mut visit_destination: Option<&mut dyn FnMut(&str)>,
) {
    assert!(u32::try_from(text.len()).is_ok(), "a text of at most u32::MAX bytes");
    let marker = if visit_destination.is_some() { "](" } else { "`" };
    if !text.contains(marker) {
        return;
    }
    let mut lines = Vec::new();
    let tree = Parser::new(text, Syntax::Markdown).for_inline_code(&mut lines).run();
    let mut blocks = Vec::new();
    let mut labels = HashSet::new();
    for node in &tree.nodes {
        if !matches!(node.kind, Block::Paragraph | Block::Heading | Block::TableCell) {
            continue;
        }
        let source = node.start as usize..node.end as usize;
        let raw = &text[source.clone()];
        if !raw.contains(marker) && !raw.contains("]:") {
            continue;
        }
        let first = lines.partition_point(|line| line.end <= source.start);
        let count = lines[first..].partition_point(|line| line.start < source.end);
        let mut paragraph = InlineBlock::new(text, source, &lines[first..first + count], node.kind == Block::TableCell);
        if matches!(node.kind, Block::Paragraph | Block::Heading) {
            paragraph.start = markup::definitions(&paragraph.text, &mut labels);
        }
        if paragraph.text[paragraph.start..].contains(marker) {
            blocks.push(paragraph);
        }
    }
    let mut runs = Vec::new();
    for paragraph in blocks {
        scan(&paragraph, &labels, &mut runs, &mut visit_code, &mut visit_destination);
    }
}

/// A logical leaf with source positions for its continuation lines.
struct InlineBlock<'a> {
    text: Cow<'a, str>,
    source_start: usize,
    continuations: Vec<(usize, usize)>,
    table: bool,
    start: usize,
}

impl<'a> InlineBlock<'a> {
    fn new(text: &'a str, source: Range<usize>, lines: &[Range<usize>], table: bool) -> Self {
        let source_start = source.start;
        let mut continuations = Vec::new();
        let text = if lines.len() <= 1 || table {
            Cow::Borrowed(&text[source])
        } else {
            let mut logical = String::new();
            for (i, line) in lines.iter().enumerate() {
                let from = line.start.max(source.start);
                if i > 0 {
                    logical.push('\n');
                    continuations.push((logical.len(), from));
                }
                logical.push_str(&text[from..line.end.min(source.end)]);
            }
            Cow::Owned(logical)
        };
        Self { text, source_start, continuations, table, start: 0 }
    }
    fn original(&self, at: usize) -> usize {
        let n = self.continuations.partition_point(|&(offset, _)| offset <= at);
        let (offset, source) = n.checked_sub(1).map_or((0, self.source_start), |i| self.continuations[i]);
        source + (at - offset)
    }
}

fn scan(
    paragraph: &InlineBlock<'_>,
    labels: &HashSet<String>,
    runs: &mut Vec<(usize, usize)>,
    visit_code: &mut impl FnMut(InlineCode<'_>),
    visit_destination: &mut Option<&mut dyn FnMut(&str)>,
) {
    let block = paragraph.text.as_ref();
    let table = paragraph.table;
    let bytes = block.as_bytes();
    tick_runs(bytes, 0, bytes.len(), runs);
    let mut at = paragraph.start;
    let mut brackets = Vec::new();
    let mut last_link = 0;
    while at < bytes.len() {
        match bytes[at] {
            b'\\' if bytes.get(at + 1).is_some_and(u8::is_ascii_punctuation) => at += 2,
            b'<' => at += markup::angle(&block[at..]).unwrap_or(1),
            b'!' if bytes.get(at + 1) == Some(&b'[') => {
                brackets.push((at + 1, true));
                at += 2;
            }
            b'[' => {
                brackets.push((at, false));
                at += 1;
            }
            b']' => {
                let close = at;
                at += 1;
                let Some((open, image)) = brackets.pop() else { continue };
                if !image && open < last_link {
                    continue;
                }
                let tail = &block[at..];
                let end = if let Some((destination, end)) = markup::link_tail(tail) {
                    if let Some(visit) = visit_destination {
                        visit(&tail[destination]);
                    }
                    Some(end)
                } else {
                    markup::reference_end(tail, &block[open + 1..close], labels)
                };
                if let Some(end) = end {
                    at += end;
                    if !image {
                        last_link = at;
                    }
                }
            }
            b'`' => {
                let width = bytes[at..].iter().take_while(|&&b| b == b'`').count();
                let from = at + width;
                let Some(close) = closing_tick(runs, width, at) else {
                    at = from;
                    continue;
                };
                let raw = &block[from..close];
                let normalized;
                let value = if raw.contains('\n') || (table && raw.contains("\\|")) {
                    let mut value = raw.replace('\n', " ");
                    if table {
                        value = value.replace("\\|", "|");
                    }
                    normalized = value;
                    normalized.as_str()
                } else {
                    raw
                };
                let pad =
                    usize::from(value.starts_with(' ') && value.ends_with(' ') && value.bytes().any(|b| b != b' '));
                visit_code(InlineCode {
                    source: paragraph.original(at)..paragraph.original(close + width - 1) + 1,
                    content_start: paragraph.original(from + pad + usize::from(table && raw[pad..].starts_with("\\|"))),
                    text: &value[pad..value.len() - pad],
                });
                at = close + width;
            }
            _ => at += 1,
        }
    }
}
