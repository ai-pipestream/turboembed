//! Fence-aware stripping of rendered or forged `Card Quality Score` sections
//! and HTML comment markers.

use super::text::{normalize_words, parse_atx_heading, update_fence};
use super::{SCORE_MARKER_END, SCORE_MARKER_START};

/// Removes inline `<!-- ... -->` HTML comments from a single line or heading
/// title so hidden comments cannot disguise section headings.
pub(super) fn strip_html_comments_inline(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(start) = rest.find("<!--") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 4..];
        match after.find("-->") {
            Some(end) => rest = &after[end + 3..],
            None => return out,
        }
    }
    out.push_str(rest);
    out
}

pub(super) fn is_score_heading(title: &str) -> bool {
    let clean = strip_html_comments_inline(title);
    let norm = normalize_words(&clean);
    matches!(norm.as_str(), "card quality score" | "zoo card quality score" | "quality score")
}

/// Removes any rendered `Card Quality Score` section or marker block from
/// `markdown` while respecting fenced code blocks so re-scoring a rendered
/// Hugging Face card is byte-for-byte idempotent and forged score blocks
/// cannot leak rows into the card body.
pub fn strip_rendered_score_section(markdown: &str) -> String {
    let without_headings = strip_score_heading_sections(markdown);
    strip_marker_blocks_outside_fences(&without_headings)
}

fn strip_score_heading_sections(markdown: &str) -> String {
    let mut out: Vec<&str> = Vec::new();
    let mut fence: Option<(u8, usize)> = None;
    let mut skipping: Option<(usize, bool)> = None;
    let mut saw_end_in_skip = false;

    for line in markdown.split_inclusive('\n') {
        let bare = line.trim_end_matches(['\r', '\n']);
        let trimmed = bare.trim();
        let was_fenced = fence.is_some();
        update_fence(&mut fence, bare);
        let outside_fence = !was_fenced && fence.is_none();

        if outside_fence {
            if skipping.is_none()
                && let Some(level) = parse_setext_underline(bare)
                && out.last().is_some_and(|prev| is_setext_score_title(prev))
            {
                out.pop();
                let had_start = out.last().is_some_and(|l| l.trim() == SCORE_MARKER_START);
                skipping = Some((level, had_start));
                saw_end_in_skip = false;
                continue;
            }
            if let Some((level, title)) = parse_atx_heading(bare) {
                if is_score_heading(title) {
                    skipping = match skipping {
                        Some((active, had_start)) => Some((active.min(level), had_start)),
                        None => {
                            saw_end_in_skip = false;
                            let had_start = out.last().is_some_and(|l| l.trim() == SCORE_MARKER_START);
                            Some((level, had_start))
                        }
                    };
                    continue;
                }
                if let Some((active, had_start)) = skipping
                    && level <= active
                {
                    if saw_end_in_skip && had_start && out.last().is_some_and(|l| l.trim() == SCORE_MARKER_START) {
                        out.pop();
                    }
                    skipping = None;
                    saw_end_in_skip = false;
                }
            }
        }

        if skipping.is_some() {
            if trimmed.contains(SCORE_MARKER_END) {
                saw_end_in_skip = true;
            }
            continue;
        }
        out.push(line);
    }

    if let Some((_, had_start)) = skipping
        && saw_end_in_skip
        && had_start
        && out.last().is_some_and(|l| l.trim() == SCORE_MARKER_START)
    {
        out.pop();
    }
    out.concat()
}

fn parse_setext_underline(bare: &str) -> Option<usize> {
    let lead = bare.trim_start_matches(' ');
    if bare.len() - lead.len() > 3 {
        return None;
    }
    let trimmed = lead.trim_end();
    if trimmed.len() >= 3 && trimmed.bytes().all(|b| b == b'=') {
        Some(1)
    } else if trimmed.len() >= 3 && trimmed.bytes().all(|b| b == b'-') {
        Some(2)
    } else {
        None
    }
}

fn is_setext_score_title(prev_line: &str) -> bool {
    let trimmed = prev_line.trim();
    !trimmed.is_empty() && !trimmed.starts_with(['#', '|', '-', '*', '+', '>']) && is_score_heading(trimmed)
}

fn strip_marker_blocks_outside_fences(text: &str) -> String {
    let mut lines: Vec<(&str, bool)> = Vec::new();
    let mut fence: Option<(u8, usize)> = None;
    for line in text.split_inclusive('\n') {
        let bare = line.trim_end_matches(['\r', '\n']);
        let was_fenced = fence.is_some();
        update_fence(&mut fence, bare);
        lines.push((line, !was_fenced && fence.is_none()));
    }

    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < lines.len() {
        let (line, outside_fence) = lines[i];
        if !outside_fence {
            out.push_str(line);
            i += 1;
            continue;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']).trim();
        if trimmed == SCORE_MARKER_START {
            if let Some(j) = find_closing_marker_line(&lines, i + 1) {
                append_after_end_marker(&mut out, lines[j].0);
                i = j + 1;
            } else {
                i += 1;
            }
            continue;
        }
        if trimmed == SCORE_MARKER_END {
            i += 1;
            continue;
        }
        if line.contains(SCORE_MARKER_START) {
            let cleaned = strip_same_line_marker_pairs(line);
            if let Some(start_idx) = cleaned.find(SCORE_MARKER_START)
                && let Some(j) = find_closing_marker_line(&lines, i + 1)
            {
                out.push_str(&cleaned[..start_idx]);
                append_after_end_marker(&mut out, lines[j].0);
                i = j + 1;
                continue;
            }
            out.push_str(&cleaned);
            i += 1;
            continue;
        }
        out.push_str(line);
        i += 1;
    }
    out
}

fn find_closing_marker_line(lines: &[(&str, bool)], from: usize) -> Option<usize> {
    (from..lines.len()).find(|&j| lines[j].1 && lines[j].0.contains(SCORE_MARKER_END))
}

fn append_after_end_marker(out: &mut String, line: &str) {
    if line.trim_end_matches(['\r', '\n']).trim() == SCORE_MARKER_END {
        return;
    }
    if let Some(at) = line.find(SCORE_MARKER_END) {
        out.push_str(&line[at + SCORE_MARKER_END.len()..]);
    }
}

fn strip_same_line_marker_pairs(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    while let Some(start) = rest.find(SCORE_MARKER_START) {
        let after = &rest[start + SCORE_MARKER_START.len()..];
        let Some(end) = after.find(SCORE_MARKER_END) else {
            break;
        };
        out.push_str(&rest[..start]);
        rest = &after[end + SCORE_MARKER_END.len()..];
    }
    out.push_str(rest);
    out
}
