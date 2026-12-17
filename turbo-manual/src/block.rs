//! The blocks of a lesson, written as HTML.
//!
//! `turbo-markdown-parser` gives the block tree with byte ranges. This
//! module walks that tree and writes each block of the accepted subset:
//! headings, paragraphs, lists, block quotes, GitHub alerts, fenced code
//! and pipe tables. Anything else is refused with its line, so a lesson
//! never renders wrong in silence.

use std::collections::BTreeMap;

use turbo_markdown_parser::{Block, parse};

use crate::code;
use crate::inline::{self, Inline};
use crate::links::{self, Options, Target};
use crate::live::{LiveBlock, Registry};
use crate::problem::Fault;

/// What the renderer is told about the lesson it renders.
pub(crate) struct Context<'a> {
    /// The lesson's path under the manual folder.
    pub path: &'a str,
    pub options: &'a Options,
    pub registry: &'a Registry,
    /// How many lines of the file come before the Markdown.
    pub lines_before: u32,
}

/// A heading of a lesson.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Heading {
    /// 1 for the lesson's title, 2 for a section, and so on.
    pub level: u8,
    /// The id links point at. It is made from the heading's text and
    /// stays the same while the text does.
    pub id: String,
    pub text: String,
}

/// A code excerpt a lesson quotes from a file of the repository.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Excerpt {
    /// The file, from the repository's root.
    pub source: String,
    /// The item quoted, such as `segment_with_trace` or `Chunker::new`.
    pub item: String,
    /// The quoted text, as the lesson holds it.
    pub text: String,
    /// The line of the opening fence.
    pub line: u32,
}

#[derive(Default)]
pub(crate) struct Rendered {
    pub html: String,
    pub headings: Vec<Heading>,
    pub blocks: Vec<LiveBlock>,
    pub excerpts: Vec<Excerpt>,
    /// Where each link and image leads, with its line.
    pub targets: Vec<(u32, Target)>,
}

pub(crate) fn render(text: &str, context: &Context<'_>) -> (Rendered, Vec<Fault>) {
    let structure = parse(text);
    let (start, end) = structure.spans.columns();
    let count = structure.kind.len();
    let mut children = vec![Vec::new(); count];
    let mut roots = Vec::new();
    for (i, parent) in structure.parent.iter().enumerate() {
        match parent {
            Some(parent) => children[parent.get()].push(i),
            None => roots.push(i),
        }
    }
    let mut renderer = Renderer {
        text,
        context,
        start: start.iter().map(|&x| x as usize).collect(),
        end: end.iter().map(|&x| x as usize).collect(),
        kind: structure.kind,
        depth: structure.depth,
        children,
        line_starts: std::iter::once(0).chain(text.match_indices('\n').map(|(at, _)| at + 1)).collect(),
        out: Rendered::default(),
        faults: Vec::new(),
        ids: BTreeMap::new(),
    };
    renderer.sequence(&roots, 0, text.len(), 0, false);
    (renderer.out, renderer.faults)
}

pub(crate) struct Renderer<'a> {
    pub text: &'a str,
    pub context: &'a Context<'a>,
    start: Vec<usize>,
    end: Vec<usize>,
    kind: Vec<Block>,
    depth: Vec<u8>,
    children: Vec<Vec<usize>>,
    line_starts: Vec<usize>,
    pub out: Rendered,
    faults: Vec<Fault>,
    ids: BTreeMap<String, u32>,
}

const ALERTS: [(&str, &str); 5] =
    [("NOTE", "Note"), ("TIP", "Tip"), ("IMPORTANT", "Important"), ("WARNING", "Warning"), ("CAUTION", "Caution")];

impl Renderer<'_> {
    /// The line of the file that holds byte `offset` of the Markdown.
    pub(crate) fn line(&self, offset: usize) -> u32 {
        self.context.lines_before + self.line_starts.partition_point(|&start| start <= offset) as u32
    }

    pub(crate) fn line_start(&self, offset: usize) -> usize {
        self.line_starts[self.line_starts.partition_point(|&start| start <= offset) - 1]
    }

    pub(crate) fn fault(&mut self, line: u32, message: impl Into<String>) {
        self.faults.push(Fault::new(line, message));
    }

    pub(crate) fn span(&self, i: usize) -> (usize, usize) {
        (self.start[i], self.end[i])
    }

    /// Writes sibling blocks in order. `from..to` is the range they sit
    /// in: whatever of it no block covers must be white space (and, in a
    /// quote, its `>` markers), or the lesson holds something this
    /// renderer does not read.
    fn sequence(&mut self, nodes: &[usize], from: usize, to: usize, quotes: usize, tight: bool) {
        let mut flat = Vec::new();
        self.flatten(nodes, &mut flat);
        let mut cursor = from;
        for i in flat {
            self.gap(cursor, self.start[i], quotes);
            self.block(i, quotes, tight);
            cursor = self.end[i];
        }
        self.gap(cursor, to, quotes);
    }

    /// A section only groups a heading with what follows it: its blocks
    /// are written where the section stands.
    fn flatten(&self, nodes: &[usize], out: &mut Vec<usize>) {
        for &i in nodes {
            if self.kind[i] == Block::Section {
                self.flatten(&self.children[i], out);
            } else {
                out.push(i);
            }
        }
    }

    fn gap(&mut self, from: usize, to: usize, quotes: usize) {
        if from >= to {
            return;
        }
        let stray = self.text[from..to].char_indices().find(|&(_, c)| !c.is_whitespace() && !(quotes > 0 && c == '>'));
        if let Some((at, _)) = stray {
            let line = self.line(from + at);
            self.fault(
                line,
                "this line is no block of the subset (a `---` rule, perhaps): lessons hold headings, paragraphs, lists, quotes, alerts, fenced code and tables",
            );
        }
    }

    fn block(&mut self, i: usize, quotes: usize, tight: bool) {
        match self.kind[i] {
            Block::Heading => self.heading(i),
            Block::Paragraph => self.paragraph(i, quotes, tight, 0),
            Block::List | Block::LooseList => self.list(i, quotes),
            Block::Quote => self.quote(i, quotes),
            Block::Code => code::write(self, i),
            Block::Table => self.table(i),
            Block::Html => {
                let line = self.line(self.start[i]);
                self.fault(line, "raw HTML: lessons are Markdown only");
            }
            Block::Footnote => {
                let line = self.line(self.start[i]);
                self.fault(line, "a footnote: put the note in the text, or in a `> [!NOTE]` quote");
            }
            other => {
                let line = self.line(self.start[i]);
                self.fault(line, format!("a {other:?} block is not in the subset"));
            }
        }
    }

    /// Renders inline content that starts at byte `start` of the
    /// Markdown. A refusal becomes a fault at its own line.
    fn inline(&mut self, content: &str, start: usize, table: bool) -> Option<Inline> {
        let first = self.line(start);
        let at = |offset: usize| first + content[..offset].matches('\n').count() as u32;
        let context = self.context;
        let mut targets = Vec::new();
        let mut resolve = |offset: usize, destination: &str, image: bool| {
            let resolved = links::resolve(context.options, context.path, destination, image)?;
            targets.push((at(offset), resolved.target));
            Ok(resolved.href)
        };
        match inline::render(content, table, &mut resolve) {
            Ok(inline) => {
                self.out.targets.append(&mut targets);
                Some(inline)
            }
            Err(refused) => {
                self.fault(at(refused.offset), refused.message);
                None
            }
        }
    }

    fn heading(&mut self, i: usize) {
        let (start, end) = self.span(i);
        let raw = &self.text[start..end];
        let line = self.line(start);
        let level = self.depth[i];
        let marks = raw.bytes().take_while(|&b| b == b'#').count();
        if marks == 0 || raw.contains('\n') {
            self.fault(line, "a heading underlined with `=` or `-`: write it as `# Heading`, and leave a blank line after a paragraph");
            return;
        }
        let mut content = raw[marks..].trim();
        let open = content.trim_end_matches('#');
        if open.len() < content.len() && (open.is_empty() || open.ends_with(' ')) {
            content = open.trim_end();
        }
        let offset = start + (content.as_ptr() as usize - raw.as_ptr() as usize);
        let Some(inline) = self.inline(content, offset, false) else { return };
        if inline.plain.trim().is_empty() {
            self.fault(line, "a heading with no text");
            return;
        }
        let id = self.id(&inline.plain);
        self.out.html.push_str(&format!("<h{level} id=\"{id}\">{}</h{level}>\n", inline.html));
        self.out.headings.push(Heading { level, id, text: inline.plain });
    }

    /// A heading's id: its text in lower case with spaces as hyphens and
    /// punctuation dropped, as GitHub makes it. A second heading with
    /// the same text gets `-1`, the third `-2`.
    fn id(&mut self, text: &str) -> String {
        let mut id = String::new();
        for c in text.trim().chars() {
            if c.is_alphanumeric() || c == '_' || c == '-' {
                id.extend(c.to_lowercase());
            } else if c == ' ' {
                id.push('-');
            }
        }
        if id.is_empty() {
            id.push_str("section");
        }
        // Reserve generated IDs too. A heading named Step-1 may come
        // either before or after the second heading named Step.
        let mut suffix = self.ids.get(&id).copied().unwrap_or(0);
        let mut candidate = id.clone();
        while self.ids.contains_key(&candidate) {
            suffix += 1;
            candidate = format!("{id}-{suffix}");
        }
        self.ids.insert(id, suffix);
        self.ids.entry(candidate.clone()).or_default();
        candidate
    }

    /// Writes a paragraph. `skip` leading bytes of it are left out: an
    /// alert's `[!NOTE]` line.
    fn paragraph(&mut self, i: usize, quotes: usize, tight: bool, skip: usize) {
        let (start, end) = self.span(i);
        let content = unprefix(&self.text[start + skip..end], quotes, skip > 0);
        if content.starts_with('[') && content.split_once("]:").is_some_and(|(label, _)| !label.contains(['\n', ']'])) {
            let line = self.line(start + skip);
            self.fault(
                line,
                "a link reference definition: write each link's destination inline, as `[text](destination)`",
            );
            return;
        }
        let Some(inline) = self.inline(&content, start + skip, false) else { return };
        if tight {
            self.out.html.push_str(&inline.html);
        } else {
            self.out.html.push_str(&format!("<p>{}</p>\n", inline.html));
        }
    }

    fn list(&mut self, i: usize, quotes: usize) {
        let tight = self.kind[i] == Block::List;
        let items = self.children[i].clone();
        let (start, end) = self.span(i);
        let digits = self.text[start..end].bytes().take_while(u8::is_ascii_digit).count();
        if digits > 0 {
            let first = &self.text[start..start + digits];
            match first.parse::<u64>() {
                Ok(1) | Err(_) => self.out.html.push_str("<ol>\n"),
                Ok(number) => self.out.html.push_str(&format!("<ol start=\"{number}\">\n")),
            }
        } else {
            self.out.html.push_str("<ul>\n");
        }
        let mut cursor = start;
        for item in items {
            self.gap(cursor, self.start[item], quotes);
            cursor = self.end[item];
            let kids = self.children[item].clone();
            self.out.html.push_str("<li>");
            if let Some(&first) = kids.first() {
                let (from, to) = self.span(first);
                let content = &self.text[from..to];
                if self.kind[first] == Block::Paragraph
                    && ["[ ] ", "[x] ", "[X] "].iter().any(|mark| content.starts_with(mark))
                {
                    let line = self.line(from);
                    self.fault(
                        line,
                        "a task list item: lessons have no checkboxes. Write `\\[` if the bracket is text",
                    );
                }
                if !tight {
                    self.out.html.push('\n');
                }
                self.sequence(&kids, from, self.end[item], quotes, tight);
            }
            self.out.html.push_str("</li>\n");
        }
        self.gap(cursor, end, quotes);
        self.out.html.push_str(if digits > 0 { "</ol>\n" } else { "</ul>\n" });
    }

    /// A block quote, or a GitHub alert: a quote whose first line is
    /// `[!NOTE]`, `[!TIP]`, `[!IMPORTANT]`, `[!WARNING]` or `[!CAUTION]`.
    fn quote(&mut self, i: usize, quotes: usize) {
        let kids = self.children[i].clone();
        let (start, end) = self.span(i);
        let first = kids.first().copied().filter(|&k| self.kind[k] == Block::Paragraph);
        let marker = first.and_then(|k| {
            let content = &self.text[self.start[k]..self.end[k]];
            let line = content.lines().next().unwrap_or("").trim_end();
            line.strip_prefix("[!").and_then(|rest| rest.strip_suffix(']')).map(|name| (k, name, line.len()))
        });
        let Some((first, name, len)) = marker else {
            self.out.html.push_str("<blockquote>\n");
            self.sequence(&kids, start, end, quotes + 1, false);
            self.out.html.push_str("</blockquote>\n");
            return;
        };
        let Some((_, title)) = ALERTS.iter().find(|(kind, _)| *kind == name) else {
            let line = self.line(self.start[first]);
            self.fault(line, format!("`[!{name}]` is not an alert: use NOTE, TIP, IMPORTANT, WARNING or CAUTION"));
            return;
        };
        self.out.html.push_str(&format!(
            "<aside class=\"alert alert-{}\">\n<p class=\"alert-title\">{title}</p>\n",
            name.to_lowercase()
        ));
        self.gap(start, self.start[first], quotes + 1);
        let (from, to) = self.span(first);
        if self.text[from + len..to].trim_matches(|c: char| c.is_whitespace() || c == '>').is_empty() {
            if kids.len() == 1 {
                let line = self.line(from);
                self.fault(line, "an alert with no text");
            }
        } else {
            let skip = len + self.text[from + len..to].find('\n').map_or(0, |at| at + 1);
            self.paragraph(first, quotes + 1, false, skip);
        }
        self.sequence(&kids[1..], to, end, quotes + 1, false);
        self.out.html.push_str("</aside>\n");
    }

    fn table(&mut self, i: usize) {
        let rows = self.children[i].clone();
        let (_, end) = self.span(i);
        let Some(&head) = rows.first() else { return };
        // The delimiter row sits between the header and the first body
        // row, and gives each column's alignment.
        let below = self.end[head];
        let until = rows.get(1).map_or(end, |&row| self.start[row]);
        let aligns: Vec<&str> = self.text[below..until]
            .trim()
            .trim_matches('|')
            .split('|')
            .map(|cell| match (cell.trim().starts_with(':'), cell.trim().ends_with(':')) {
                (true, true) => " class=\"align-center\"",
                (false, true) => " class=\"align-right\"",
                _ => "",
            })
            .collect();
        let columns = self.children[head].len();
        self.out.html.push_str("<div class=\"table\"><table>\n");
        for (n, &row) in rows.iter().enumerate() {
            let cells = self.children[row].clone();
            if cells.len() != columns {
                let line = self.line(self.start[row]);
                self.fault(line, format!("this row has {} cells and the table's header has {columns}", cells.len()));
                continue;
            }
            let tag = if n == 0 { "th" } else { "td" };
            self.out.html.push_str(match n {
                0 => "<thead>\n<tr>",
                1 => "<tbody>\n<tr>",
                _ => "<tr>",
            });
            for (column, cell) in cells.into_iter().enumerate() {
                let (from, to) = self.span(cell);
                let content = self.text[from..to].to_owned();
                let html = self.inline(&content, from, true).map(|inline| inline.html).unwrap_or_default();
                let align = aligns.get(column).copied().unwrap_or("");
                self.out.html.push_str(&format!("<{tag}{align}>{html}</{tag}>"));
            }
            self.out.html.push_str(if n == 0 { "</tr>\n</thead>\n" } else { "</tr>\n" });
        }
        if rows.len() > 1 {
            self.out.html.push_str("</tbody>\n");
        }
        self.out.html.push_str("</table></div>\n");
    }
}

/// A paragraph's text without what its containers put before each of
/// its later lines: indentation, and one `>` per enclosing quote. With
/// `first`, the text starts at the start of a line and that line is
/// treated the same way.
fn unprefix(raw: &str, quotes: usize, first: bool) -> String {
    let mut out = String::with_capacity(raw.len());
    for (n, line) in raw.split('\n').enumerate() {
        if n == 0 && !first {
            out.push_str(line);
            continue;
        }
        let mut rest = line.trim_start_matches([' ', '\t']);
        for _ in 0..quotes {
            let Some(inner) = rest.strip_prefix('>') else { break };
            rest = inner.trim_start_matches([' ', '\t']);
        }
        if n > 0 {
            out.push('\n');
        }
        out.push_str(rest);
    }
    out
}
