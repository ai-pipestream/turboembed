//! Removal of rendered or typed `Card Quality Score` sections from a card.

use super::frontmatter::{body_offset, opens_with_frontmatter};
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

/// Removes every `Card Quality Score` section from `markdown`: the section
/// under such a heading, rendered or typed, a marker on a line of its own,
/// and a table with the score's own header row. The frontmatter is read once,
/// from `markdown` as given, and left as it is; fenced code is kept too. The
/// card that comes back reads as the same frontmatter and body.
pub fn strip_rendered_score_section(markdown: &str) -> String {
    let (frontmatter, body) = markdown.split_at(body_offset(markdown));
    format!("{frontmatter}{}", body_without_score_sections(frontmatter, body))
}

/// `body` without its score sections, as it goes back behind `frontmatter`.
/// A body that would open like frontmatter, behind none, gets a blank first
/// line: frontmatter is what a card opens with, so the body stays a body
/// when the card is read again.
pub(super) fn body_without_score_sections(frontmatter: &str, body: &str) -> String {
    let stripped = strip_score_sections(body);
    if frontmatter.trim_start_matches('\u{feff}').is_empty() && opens_with_frontmatter(&stripped) {
        return format!("\n{stripped}");
    }
    stripped
}

/// Removes every score section from `body`, a card without its frontmatter.
/// A marker counts only on a line of its own. Where a section between two
/// lines of text goes, a blank line stays, so the lines around it keep the
/// Markdown blocks they were in: they never join into a paragraph, a setext
/// heading or a table. Nothing that is left is a score section, so one pass
/// removes them all.
pub(super) fn strip_score_sections(body: &str) -> String {
    let lines = lines(body);
    let mut out = String::with_capacity(body.len());
    let mut at = 0;
    let mut has_title = false;
    while let Some(line) = lines.get(at) {
        // The first heading that stays is the card's title when it is at the
        // top level, whatever it says.
        let is_title = !has_title && matches!(line.kind, LineKind::Heading { level: 1, .. });
        let Some(end) = section_end(&lines, at).filter(|_| !is_title) else {
            has_title |= matches!(line.kind, LineKind::Heading { .. });
            out.push_str(line.raw);
            at += 1;
            continue;
        };
        if ends_in_text(&out) && lines.get(end).is_some_and(|next| !next.raw.trim().is_empty()) {
            out.push_str(if line.raw.ends_with("\r\n") { "\r\n" } else { "\n" });
        }
        at = end;
    }
    out
}

/// The line after the score section that starts at `at`, if one does.
fn section_end(lines: &[Line<'_>], at: usize) -> Option<usize> {
    let line = &lines[at];
    if let Some(level) = score_heading_level(line) {
        Some(heading_section_end(lines, at, level))
    } else if is_marker(line) {
        Some(at + 1)
    } else {
        score_table_end(lines, at)
    }
}

/// Whether `line`, one line of a card, is the heading of a score section.
pub(super) fn is_score_heading(line: &str) -> bool {
    lines(line).first().is_some_and(|line| score_heading_level(line).is_some())
}

/// Whether the last line of `out` holds text.
fn ends_in_text(out: &str) -> bool {
    let without_break = out.strip_suffix('\n').unwrap_or(out);
    without_break.rsplit('\n').next().is_some_and(|last| !last.trim().is_empty())
}

/// Whether `line` is a score marker on a line of its own.
fn is_marker(line: &Line<'_>) -> bool {
    matches!(line.text(), Some(SCORE_MARKER_START | SCORE_MARKER_END))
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

/// The end of the score section under the heading at `start`: the next
/// heading of its level or above (any heading, under a document title), or
/// the end of the card. A marker ends no section, because a comment closes
/// no heading: what stands under a score heading is the score's, with or
/// without markers. A code fence that never closes is the one thing left at
/// the end of the card. No heading can follow it and code is no evidence, so
/// the block a card gets in front of such a fence takes none of it along.
fn heading_section_end(lines: &[Line<'_>], start: usize, level: usize) -> usize {
    let ends_at = if level == 1 { 6 } else { level };
    let open_fence = |line: &Line<'_>| line.kind == LineKind::Fenced { open: true };
    let text_end = lines.iter().rposition(|line| !open_fence(line)).map_or(0, |last| last + 1);
    (start + 1..text_end)
        .find(|&i| matches!(lines[i].kind, LineKind::Heading { level, .. } if level <= ends_at))
        .unwrap_or(text_end)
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
