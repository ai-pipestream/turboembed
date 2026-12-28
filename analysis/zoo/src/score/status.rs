//! Lines that only give a status, like `Planned, not yet run.` or `Not
//! shipped:`, and the text they are about.

use std::ops::Range;

use super::index_block::IndexText;
use super::measure::find_hardware_measurement;
use super::said::is_status;
use super::structure::{Line, LineKind, is_list_item, wraps};
use super::text::{extract_paths_and_urls, is_metric_token};
use super::visible::as_read;

/// A run of lines that is read as one: a paragraph, a list item, a table row.
struct Block {
    lines: Range<usize>,
    kind: BlockKind,
    is_item: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum BlockKind {
    Heading(usize),
    Blank,
    Status,
    Other,
}

/// Tells for each of `lines` whether a status line sets it aside. A status
/// that ends in a colon is about the text after it. The first text of a
/// section is about the whole section, one under the card's title up to the
/// next heading. Any other is about the text before it, or, when that names
/// no evidence, the text after it.
pub(super) fn set_aside(lines: &[Line<'_>], index: &IndexText) -> Vec<bool> {
    let blocks = blocks(lines, index);
    let mut aside = vec![false; lines.len()];
    if !blocks.iter().any(|block| block.kind == BlockKind::Status) {
        return aside;
    }
    let texts = texts(&blocks);
    // How many of the blocks before each one name evidence.
    let mut named = vec![0usize];
    for block in &blocks {
        let names_one = block.kind != BlockKind::Blank && names_evidence(&joined(&lines[block.lines.clone()]));
        named.push(named[named.len() - 1] + usize::from(names_one));
    }
    // How many ranges that are set aside open and close at each block.
    let mut opens = vec![0usize; blocks.len() + 1];
    let mut closes = vec![0usize; blocks.len() + 1];
    for (at, block) in blocks.iter().enumerate().filter(|(_, block)| block.kind == BlockKind::Status) {
        let is_text = |block: &Block| block.kind != BlockKind::Blank;
        let last = blocks[..at].iter().rposition(is_text);
        let after = blocks[at + 1..].iter().position(is_text).map_or(0..0, |next| {
            let next = at + 1 + next;
            next..texts[next].end.max(next)
        });
        let about = if joined(&lines[block.lines.clone()]).trim_end_matches(['*', '_', ' ']).ends_with(':') {
            after
        } else {
            match last.map(|last| (last, blocks[last].kind)) {
                None => section_after(&blocks, at, 6),
                Some((_, BlockKind::Heading(level))) => section_after(&blocks, at, if level > 1 { level } else { 6 }),
                Some((last, _)) if named[last + 1] > named[texts[last].start] => texts[last].start..last + 1,
                Some(_) => after,
            }
        };
        opens[about.start] += 1;
        closes[about.end] += 1;
    }
    let mut open = 0;
    for (at, block) in blocks.iter().enumerate() {
        open = open + opens[at] - closes[at];
        aside[block.lines.clone()].fill(open > 0);
    }
    aside
}

fn blocks(lines: &[Line<'_>], index: &IndexText) -> Vec<Block> {
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(line) = lines.get(at) {
        let (end, kind) = if let Some(end) = index.block_end(lines, at) {
            (end + 1, BlockKind::Other)
        } else {
            let end = at + 1 + lines[at + 1..].iter().take_while(|next| wraps(line, next)).count();
            let kind = match &line.kind {
                LineKind::Heading { level, .. } => BlockKind::Heading(*level),
                LineKind::Text if line.raw.trim().is_empty() => BlockKind::Blank,
                LineKind::Text if is_status(&joined(&lines[at..end])) => BlockKind::Status,
                _ => BlockKind::Other,
            };
            (end, kind)
        };
        out.push(Block { lines: at..end, kind, is_item: line.text().is_some_and(is_list_item) });
        at = end;
    }
    out
}

/// The paragraph, table or list each of `blocks` is in. Blank lines between
/// the items of a list do not end it. A heading is in none.
fn texts(blocks: &[Block]) -> Vec<Range<usize>> {
    let mut out: Vec<Range<usize>> = vec![0..0; blocks.len()];
    let mut start: Option<usize> = None;
    let mut last = 0;
    for (at, block) in blocks.iter().enumerate() {
        let goes_on = match block.kind {
            BlockKind::Blank => continue,
            BlockKind::Heading(_) => false,
            _ => start.is_some() && (last + 1 == at || blocks[last].is_item && block.is_item),
        };
        if !goes_on && let Some(from) = start.take() {
            out[from..=last].fill(from..last + 1);
        }
        if !matches!(block.kind, BlockKind::Heading(_)) {
            start.get_or_insert(at);
        }
        last = at;
    }
    if let Some(from) = start {
        out[from..=last].fill(from..last + 1);
    }
    out
}

/// The blocks after `at` up to the next heading of `level` or above.
fn section_after(blocks: &[Block], at: usize, level: usize) -> Range<usize> {
    let ends = |block: &Block| matches!(block.kind, BlockKind::Heading(next) if next <= level);
    at + 1..blocks[at + 1..].iter().position(ends).map_or(blocks.len(), |n| at + 1 + n)
}

fn joined(lines: &[Line<'_>]) -> String {
    lines.iter().map(|line| line.raw.trim()).collect::<Vec<_>>().join(" ")
}

/// Whether `text` names a number, a metric or a file that a status can be about.
fn names_evidence(text: &str) -> bool {
    let read = as_read(text).to_ascii_lowercase();
    find_hardware_measurement(&read).is_some()
        || !extract_paths_and_urls(text).is_empty()
        || read.split(|c: char| c.is_whitespace() || c == '|').any(is_metric_token)
}
