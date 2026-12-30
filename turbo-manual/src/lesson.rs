//! One lesson: its header, its Markdown, and what rendering found.

use crate::block::{self, Context, Excerpt, Heading};
use crate::header::{self, Need};
use crate::links::{self, Options, Target};
use crate::live::{BlockKind, LiveBlock, Registry};
use crate::problem::Fault;

/// A rendered lesson.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lesson {
    /// The lesson's file under the manual folder: `start/first-call.md`.
    pub path: String,
    /// The lesson's address under the manual's base: `start/first-call`.
    pub slug: String,
    pub title: String,
    /// One or two sentences for the index. Empty when the header has none.
    pub summary: String,
    /// How long the lesson takes, as its header says it: `10 min`.
    pub time: String,
    pub needs: Vec<Need>,
    /// The lesson's body as HTML: the content of the page, without the
    /// page around it.
    pub html: String,
    pub headings: Vec<Heading>,
    /// The live blocks, in the order they appear.
    pub blocks: Vec<LiveBlock>,
    pub excerpts: Vec<Excerpt>,
    /// Where each link and image leads, with its line. The tree check
    /// follows them.
    pub(crate) targets: Vec<(u32, Target)>,
}

/// Renders the lesson file `text`, which lives at `path` under the
/// manual folder. Every fault found is returned.
pub(crate) fn render(path: &str, text: &str, registry: &Registry, options: &Options) -> Result<Lesson, Vec<Fault>> {
    let header = header::parse(text)?;
    let options = &options.for_lesson(path);
    let context = Context { path, options, registry, lines_before: header.lines };
    let (mut rendered, mut faults) = block::render(&text[header.body..], &context);
    let first = header.lines + 1;
    let titles: Vec<&Heading> = rendered.headings.iter().filter(|h| h.level == 1).collect();
    match titles.as_slice() {
        [] => faults.push(Fault::new(first, format!("the lesson has no `# {}` heading", header.title))),
        [title] if title.text != header.title => faults.push(Fault::new(
            first,
            format!("the heading `# {}` and the header's title `{}` differ", title.text, header.title),
        )),
        [_] => {}
        _ => faults.push(Fault::new(first, "the lesson has more than one `#` heading: sections start with `##`")),
    }
    for (line, target) in &rendered.targets {
        if let Target::Here(id) = target
            && !id.is_empty()
            && !rendered.headings.iter().any(|h| h.id == *id)
        {
            faults.push(Fault::new(*line, format!("`#{id}` is no heading of this lesson")));
        }
    }
    if !faults.is_empty() {
        faults.sort_by_key(|fault| fault.line);
        return Err(faults);
    }
    // Let the blocks exercise inspect the very Markdown it was rendered from,
    // including in an exported manual. Keep the source inert, even inside a fence.
    if rendered.blocks.iter().any(|b| b.kind == BlockKind::Run && b.name == "blocks") {
        rendered.html.push_str(r#"<template class="lesson-markdown">"#);
        crate::problem::escape(text.trim_end_matches('\n'), &mut rendered.html);
        rendered.html.push_str("</template>");
    }
    Ok(Lesson {
        path: path.to_owned(),
        slug: links::slug(path).to_owned(),
        title: header.title,
        summary: header.summary,
        time: header.time,
        needs: header.needs,
        html: rendered.html,
        headings: rendered.headings,
        blocks: rendered.blocks,
        excerpts: rendered.excerpts,
        targets: rendered.targets,
    })
}
