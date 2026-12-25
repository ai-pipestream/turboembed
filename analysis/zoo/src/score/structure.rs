//! Line structure of a card's Markdown body: which lines are fenced code,
//! which are headings and which are text.

use std::borrow::Cow;

use super::text::normalize_words;

/// What one line of a Markdown body is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum LineKind<'a> {
    /// A fenced code block's fence, or a line inside the block. `open`
    /// tells whether the block goes on after the line.
    Fenced {
        open: bool,
    },
    /// An ATX heading (`## Title`), or the first line of a setext heading.
    Heading {
        level: usize,
        title: Cow<'a, str>,
    },
    /// A later line of a setext heading: more of its title, or its underline.
    HeadingRest,
    Text,
}

/// One line of a Markdown body, with its line break.
#[derive(Debug)]
pub(super) struct Line<'a> {
    pub raw: &'a str,
    pub kind: LineKind<'a>,
}

impl<'a> Line<'a> {
    /// The line without its line break and outer white space, when it is text.
    pub fn text(&self) -> Option<&'a str> {
        (self.kind == LineKind::Text).then(|| self.raw.trim())
    }
}

/// Reads the line structure of `body`, a card without its frontmatter.
pub(super) fn lines(body: &str) -> Vec<Line<'_>> {
    let raws: Vec<&str> = body.split_inclusive('\n').collect();
    let mut out: Vec<Line<'_>> = Vec::with_capacity(raws.len());
    let mut fence: Option<(u8, usize)> = None;
    while let Some(&raw) = raws.get(out.len()) {
        let was_fenced = fence.is_some();
        update_fence(&mut fence, raw.trim_end());
        if was_fenced || fence.is_some() {
            out.push(Line { raw, kind: LineKind::Fenced { open: fence.is_some() } });
        } else if let Some((level, title)) = parse_atx_heading(raw) {
            out.push(Line { raw, kind: LineKind::Heading { level, title: Cow::Borrowed(title) } });
        } else if is_paragraph_text(raw) {
            push_paragraph(&raws, &mut out);
        } else {
            out.push(Line { raw, kind: LineKind::Text });
        }
    }
    out
}

/// Pushes the paragraph that starts at the next line of `raws`: a setext
/// heading when `===` or `---` underlines it, text otherwise.
fn push_paragraph<'a>(raws: &[&'a str], out: &mut Vec<Line<'a>>) {
    let start = out.len();
    let mut end = start + 1;
    while let Some(&raw) = raws.get(end) {
        if let Some(level) = setext_level(raw) {
            let title = if end == start + 1 {
                Cow::Borrowed(raws[start].trim())
            } else {
                Cow::Owned(raws[start..end].iter().map(|l| l.trim()).collect::<Vec<_>>().join(" "))
            };
            out.push(Line { raw: raws[start], kind: LineKind::Heading { level, title } });
            out.extend(raws[start + 1..=end].iter().map(|&raw| Line { raw, kind: LineKind::HeadingRest }));
            return;
        }
        if !is_paragraph_text(raw) {
            break;
        }
        end += 1;
    }
    out.extend(raws[start..end].iter().map(|&raw| Line { raw, kind: LineKind::Text }));
}

/// Whether `raw` can be a line of a setext heading's text: not blank, not
/// indented code, and not the start of another block.
fn is_paragraph_text(raw: &str) -> bool {
    let line = raw.trim_start_matches(' ');
    let indent = raw.len() - line.len();
    let line = line.trim_end();
    let mut opened = None;
    update_fence(&mut opened, line);
    !line.is_empty()
        && indent <= 3
        && opened.is_none()
        && parse_atx_heading(line).is_none()
        && !line.starts_with(['\t', '|', '>'])
        && !line.starts_with("<!--")
        && !is_list_item(line)
        && !is_thematic_break(line)
}

/// Whether `next` goes on with the paragraph, quote or list item that
/// `first` starts.
pub(super) fn wraps(first: &Line<'_>, next: &Line<'_>) -> bool {
    let (Some(first), Some(text)) = (first.text(), next.text()) else { return false };
    if first.is_empty() || text.is_empty() || first.starts_with("<!--") {
        return false;
    }
    let text = if first.starts_with('>') { text.trim_start_matches(['>', ' ']) } else { text };
    !text.is_empty() && !text.starts_with(['|', '>']) && !text.starts_with("<!--") && !is_list_item(text)
}

pub(super) fn is_list_item(line: &str) -> bool {
    let after = match line.strip_prefix(['-', '*', '+']) {
        Some(rest) => rest,
        None => match line.trim_start_matches(|c: char| c.is_ascii_digit()).strip_prefix(['.', ')']) {
            Some(rest) if line.as_bytes()[0].is_ascii_digit() => rest,
            _ => return false,
        },
    };
    after.is_empty() || after.starts_with([' ', '\t'])
}

fn is_thematic_break(line: &str) -> bool {
    ['-', '*', '_'].iter().any(|&mark| {
        line.chars().all(|c| c == mark || c == ' ' || c == '\t') && line.chars().filter(|&c| c == mark).count() >= 3
    })
}

fn setext_level(raw: &str) -> Option<usize> {
    let line = raw.trim_start_matches(' ');
    if raw.len() - line.len() > 3 {
        return None;
    }
    let line = line.trim_end();
    match line.as_bytes().first()? {
        b'=' if line.bytes().all(|b| b == b'=') => Some(1),
        b'-' if line.bytes().all(|b| b == b'-') => Some(2),
        _ => None,
    }
}

/// Opens or closes `fence` when `line` is a code fence. A backtick fence
/// whose info string has a backtick is an inline code span (CommonMark 4.5).
fn update_fence(fence: &mut Option<(u8, usize)>, line: &str) {
    let trimmed = line.trim_start_matches(' ');
    if line.len() - trimmed.len() > 3 {
        return;
    }
    let bytes = trimmed.as_bytes();
    let Some(&ch @ (b'`' | b'~')) = bytes.first() else {
        return;
    };
    let count = bytes.iter().take_while(|&&b| b == ch).count();
    if count < 3 {
        return;
    }
    let info = &trimmed[count..];
    match *fence {
        None if ch == b'~' || !info.contains('`') => *fence = Some((ch, count)),
        Some((open_ch, open_count)) if open_ch == ch && count >= open_count && info.trim().is_empty() => {
            *fence = None;
        }
        _ => {}
    }
}

fn parse_atx_heading(line: &str) -> Option<(usize, &str)> {
    let trimmed = line.trim_start_matches(' ');
    if line.len() - trimmed.len() > 3 {
        return None;
    }
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let rest = &trimmed[hashes..];
    if !rest.trim_end().is_empty() && !rest.starts_with([' ', '\t']) {
        return None;
    }
    Some((hashes, rest.trim().trim_end_matches('#').trim()))
}

/// The cells of a pipe table row, with or without its outer pipes.
pub(super) fn split_pipe_row(line: &str) -> Vec<&str> {
    let line = line.trim();
    let line = line.strip_prefix('|').unwrap_or(line);
    line.strip_suffix('|').unwrap_or(line).split('|').map(str::trim).collect()
}

/// Whether `line` is the `|---|---|` row under a pipe table's header.
pub(super) fn is_separator_row(line: &str) -> bool {
    split_pipe_row(line).iter().all(|cell| {
        let dashes = cell.trim_matches(':');
        dashes.len() >= 3 && dashes.bytes().all(|b| b == b'-')
    })
}

/// Whether `line` is the header row of a rendered score table.
pub(super) fn is_score_table_header(line: &str) -> bool {
    line.contains('|')
        && split_pipe_row(line).iter().map(|c| normalize_words(c)).eq(["part", "score", "weight", "details"])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `F` fenced, `1`..`6` heading level, `+` rest of a heading, `.` text.
    fn shape(body: &str) -> String {
        lines(body)
            .iter()
            .map(|l| match &l.kind {
                LineKind::Fenced { open: true } => 'F',
                LineKind::Fenced { open: false } => 'f',
                LineKind::Heading { level, .. } => char::from(b'0' + *level as u8),
                LineKind::HeadingRest => '+',
                LineKind::Text => '.',
            })
            .collect()
    }

    #[test]
    fn headings_fences_and_text_are_told_apart() {
        for (body, want) in [
            ("# A\n\n## B ##\ntext\n", "1.2."),
            ("Title\n=====\ntext\n", "1+."),
            ("Two line\ntitle\n---\ntext\n", "2++."),
            ("- item\n---\n", ".."),
            ("| a |\n---\n", ".."),
            ("\n---\n\ntext\n---\n", "...2+"),
            ("**25/100**\r\n\r\nEvaluation\r\n----------\r\n", "..2+"),
            ("```\n## not a heading\n```\n## B\n", "FFf2"),
            ("~~~ a`b\n# x\n~~~\n", "FFf"),
            ("```turbo-zoo fetch``` downloads.\n\n## B\n", "..2"),
            ("    # code\n#tag\n1. item\n---\n", "...."),
        ] {
            assert_eq!(shape(body), want, "{body:?}");
            assert_eq!(lines(body).iter().map(|l| l.raw).collect::<String>(), body);
        }
    }

    #[test]
    fn a_setext_title_is_the_whole_paragraph() {
        let found = lines("Revision\nnotes\n---\n");
        assert_eq!(found[0].kind, LineKind::Heading { level: 2, title: "Revision notes".into() });
    }

    #[test]
    fn only_the_score_table_has_the_score_header() {
        assert!(is_score_table_header("| Part | Score | Weight | Details |"));
        assert!(is_score_table_header("Part | Score | **Weight** | Details"));
        assert!(!is_score_table_header("| Part | Score | Weight |"));
        assert!(!is_score_table_header("Part Score Weight Details"));
    }
}
