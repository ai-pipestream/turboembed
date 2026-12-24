//! Removal of rendered or typed `Card Quality Score` sections from a card.

use super::frontmatter::body_offset;
use super::structure::{Line, LineKind, is_score_table_header, is_separator_row, lines};
use super::text::normalize_words;
use super::{SCORE_MARKER_END, SCORE_MARKER_START};

/// Removes inline `<!-- ... -->` HTML comments from a heading title, so a
/// hidden comment cannot disguise which section it opens.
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

/// Removes every `Card Quality Score` section from `markdown`: a rendered
/// block between its markers, a section typed under such a heading, and a
/// table with the score's own header row. The frontmatter and fenced code
/// are left as they are, and so is any text after a rendered block.
pub fn strip_rendered_score_section(markdown: &str) -> String {
    let mut card = markdown.to_owned();
    // Removing a section can join two lines into a heading, or put a marker
    // next to a score heading or a `---` at the start of the card, so this
    // runs until nothing is left to remove.
    loop {
        let (frontmatter, body) = card.split_at(body_offset(&card));
        let body_left = strip_once(body);
        if body_left.len() == body.len() {
            return card;
        }
        card = format!("{frontmatter}{body_left}");
    }
}

fn strip_once(body: &str) -> String {
    let lines = lines(body);
    let mut out = String::with_capacity(body.len());
    let mut at = 0;
    while let Some(line) = lines.get(at) {
        at = if let Some(level) = score_heading_level(line) {
            typed_section_end(&lines, at, level, &mut out)
        } else if is_start_marker(line) {
            rendered_block_end(&lines, at).map_or(at + 1, |end| {
                out.push_str(after_end_marker(&lines[end]));
                end + 1
            })
        } else if is_end_marker(line) {
            out.push_str(after_end_marker(line));
            at + 1
        } else if let Some(end) = score_table_end(&lines, at) {
            end
        } else {
            out.push_str(line.raw);
            at + 1
        };
    }
    out
}

fn is_start_marker(line: &Line<'_>) -> bool {
    line.text() == Some(SCORE_MARKER_START)
}

/// Whether `line` starts with the end marker; text may follow it.
fn is_end_marker(line: &Line<'_>) -> bool {
    line.text().is_some_and(|text| text.starts_with(SCORE_MARKER_END))
}

/// What follows the end marker on its own line, with the line break, or
/// nothing when the marker is alone.
fn after_end_marker<'a>(line: &Line<'a>) -> &'a str {
    let rest = line.raw.trim_start().strip_prefix(SCORE_MARKER_END).unwrap_or("");
    if rest.trim().is_empty() { "" } else { rest }
}

/// The level of a heading that names a score section. A document title that
/// only says `Quality score` may be a model's own name, so it is not one.
fn score_heading_level(line: &Line<'_>) -> Option<usize> {
    let LineKind::Heading { level, title } = &line.kind else { return None };
    let named = match normalize_words(&strip_html_comments_inline(title)).as_str() {
        "card quality score" | "zoo card quality score" => true,
        "quality score" => *level > 1,
        _ => false,
    };
    named.then_some(*level)
}

/// The line of the end marker that closes the rendered block opened at
/// `start`. A start marker with no score heading under it, or with another
/// start marker before the end, opens no block.
fn rendered_block_end(lines: &[Line<'_>], start: usize) -> Option<usize> {
    let first = (start + 1..lines.len()).find(|&i| !lines[i].raw.trim().is_empty())?;
    score_heading_level(&lines[first])?;
    let next = (first..lines.len()).find(|&i| is_start_marker(&lines[i]) || is_end_marker(&lines[i]))?;
    is_end_marker(&lines[next]).then_some(next)
}

/// The end of the score section typed under the heading at `start`: the next
/// heading of its level or above (any heading, under a document title), a
/// marker, or the end of the card.
fn typed_section_end(lines: &[Line<'_>], start: usize, level: usize, out: &mut String) -> usize {
    let ends_at = if level == 1 { 6 } else { level };
    for (i, line) in lines.iter().enumerate().skip(start + 1) {
        if is_end_marker(line) {
            out.push_str(after_end_marker(line));
            return i + 1;
        }
        let closes = matches!(line.kind, LineKind::Heading { level, .. } if level <= ends_at);
        if closes || is_start_marker(line) || score_heading_level(line).is_some() {
            return i;
        }
    }
    lines.len()
}

/// The end of the score table whose header is at `start`, if one is there.
fn score_table_end(lines: &[Line<'_>], start: usize) -> Option<usize> {
    if !lines[start].text().is_some_and(is_score_table_header)
        || !lines.get(start + 1).and_then(Line::text).is_some_and(is_separator_row)
    {
        return None;
    }
    Some((start + 2..lines.len()).find(|&i| !lines[i].text().is_some_and(|t| t.contains('|'))).unwrap_or(lines.len()))
}
