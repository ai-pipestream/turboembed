//! The run block `views` as a program: the text through
//! `AnalyzeDocumentProgressive` with normalization steps and then the step
//! that finds the words, the answer asked for on the last view. Each
//! normalization step makes a copy of the text, a view, from the one before.
//! It prints every place the text as sent and the last view differ, and
//! every word whose bytes in the text as sent are not what it reads in
//! the view, with its place in both. The walk between the two is the
//! library's own (`Alignment` in `turbo-analysis`).

use turbo_analysis::{Alignment, Edit, Span};
use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::mapping_payload::Payload;
use turbo_client::proto::result::{
    AnalyzePipelineRequest, DocumentGraphResponse, EditRun, OffsetMode, TypedDocumentResult, TypedResultOptions,
};
use turbo_manual_examples::{Answer, Settings, finish};

/// The block's settings, as `manual/blocks.md` lists them.
pub const SETTINGS: [&str; 3] = ["fold", "step+", "text+"];

/// The normalization step the block runs when it names none.
pub const CLEAN: &str = "turbo:normalize";

/// The normalization step that folds capitals, which `fold: yes` adds last.
pub const FOLD: &str = "turbo:normalize:case-fold";

/// The step that finds the words. It needs no model.
pub const WORDS: &str = "turbo-tokenize:uax29-untyped";

/// The most characters a `was` or `now` cell shows before `...`.
pub const SHOWN: usize = 8;

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let text = text_of(settings)?;
    let steps = steps_of(settings)?;
    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text,
        steps: steps.iter().cloned().chain([WORDS.to_owned()]).collect(),
        // Each normalization step makes one view from the one before, so the
        // last view's number is how many there are.
        typed_result: Some(TypedResultOptions {
            view: steps.len() as u32,
            offsets: OffsetMode::Utf8 as i32,
            ..Default::default()
        }),
        ..Default::default()
    };
    let answer = analyzed(&settings.server(), request).await?;
    let doc = Doc::read(&answer)?;
    Ok(doc.printed())
}

/// The final answer of `AnalyzeDocumentProgressive` for `request`.
pub async fn analyzed(
    server: &str,
    request: AnalyzePipelineRequest,
) -> Result<DocumentGraphResponse, Box<dyn std::error::Error>> {
    let mut client = AnalysisServiceClient::connect(server.to_owned()).await?;
    let mut stream = client.analyze_document_progressive(request).await?.into_inner();
    let mut complete = None;
    while let Some(event) = stream.message().await? {
        if let Some(Event::Complete(answer)) = event.event {
            complete = Some(answer);
        }
    }
    Ok(complete.ok_or("the stream ended without its final answer")?)
}

/// The text the block's `text` lines stand for: each line with its
/// escapes read, the lines joined by line breaks.
pub fn text_of(settings: &Settings) -> Result<String, String> {
    let lines = settings.all("text");
    if lines.is_empty() {
        return Err("the block has no text: give one or more --text 'line'".into());
    }
    Ok(lines.iter().map(|line| unescaped(line)).collect::<Vec<_>>().join("\n"))
}

/// A line as the text it stands for: `\u{AD}`, one to six hex digits in
/// braces, is the character U+00AD. A number that is no character (a
/// surrogate, or past U+10FFFF) is left as written, and so is anything
/// else.
pub fn unescaped(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    while let Some(at) = rest.find("\\u{") {
        out.push_str(&rest[..at]);
        let after = &rest[at + 3..];
        let hex = after.find('}').map(|close| &after[..close]);
        let point = hex
            .filter(|h| (1..=6).contains(&h.len()) && h.bytes().all(|b| b.is_ascii_hexdigit()))
            .and_then(|h| u32::from_str_radix(h, 16).ok())
            .and_then(char::from_u32);
        match (hex, point) {
            (Some(hex), Some(c)) => {
                out.push(c);
                rest = &after[hex.len() + 1..];
            }
            _ => {
                out.push_str("\\u{");
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// The normalization steps the block asks for, in order: its `step` lines,
/// or `turbo:normalize`, and case folding last when `fold` is `yes`.
pub fn steps_of(settings: &Settings) -> Result<Vec<String>, String> {
    let fold = match settings.one("fold") {
        None | Some("no") => false,
        Some("yes") => true,
        Some(other) => {
            return Err(format!("--fold `{other}` is not yes or no: yes folds capitals to small letters last"));
        }
    };
    let mut steps: Vec<String> = settings.all("step").into_iter().map(str::to_owned).collect();
    if steps.is_empty() {
        steps.push(CLEAN.to_owned());
    }
    if fold && !steps.iter().any(|s| s == FOLD) {
        steps.push(FOLD.to_owned());
    }
    Ok(steps)
}

/// One view of the answer: its number, its parent's, its length in
/// bytes, what made it and its edits to its parent.
#[derive(Clone, Debug)]
pub struct View {
    pub view: u32,
    pub parent: Option<u32>,
    pub len: u32,
    pub annotator: String,
    pub alignment: Alignment,
}

/// The edits a list of runs stands for, in text order, checked by
/// `Alignment::from_edits`.
pub fn decode(runs: &[EditRun]) -> Result<Alignment, String> {
    let mut edits = Vec::new();
    for r in runs {
        if r.count == 0 {
            return Err("an edit run holds no edit".into());
        }
        for k in 0..r.count {
            let (p, c) = (r.parent_start + k * r.parent_width, r.child_start + k * r.child_width);
            edits.push(Edit { parent: Span::new(p, p + r.parent_width), child: Span::new(c, c + r.child_width) });
        }
    }
    Alignment::from_edits(edits)
}

/// One place where the text as sent and the last view differ.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Change {
    pub sent: Span,
    pub view: Span,
}

/// One word: its bytes in the last view and in the text as sent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Word {
    pub view: Span,
    pub sent: Span,
}

/// What the program reads from the answer.
#[derive(Clone, Debug)]
pub struct Doc {
    /// The text as it was sent.
    pub source: String,
    /// The text of the last view.
    pub text: String,
    /// The views from the first below the text as sent down to the last.
    pub path: Vec<View>,
    pub changes: Vec<Change>,
    pub words: Vec<Word>,
}

impl Doc {
    pub fn read(answer: &DocumentGraphResponse) -> Result<Doc, String> {
        let typed = answer.typed.as_ref().ok_or("the answer has no typed projection")?;
        let Some(Payload::Inline(mapping)) = typed.mapping.as_ref().and_then(|m| m.payload.as_ref()) else {
            return Err("the answer has no mapping between its views".into());
        };
        let mut views = Vec::with_capacity(mapping.views.len());
        for v in &mapping.views {
            let info = typed.views.iter().find(|i| i.instance == v.instance);
            let annotator = info.map(|i| i.annotator.clone()).unwrap_or_default();
            let alignment = decode(&v.edits).map_err(|why| format!("view {}: {why}", v.view))?;
            views.push(View { view: v.view, parent: v.parent, len: v.text_len, annotator, alignment });
        }
        let find = |view: u32| views.iter().find(|v| v.view == view).ok_or(format!("the answer has no view {view}"));
        // The views from the last up to the text as sent, turned round.
        let mut path = Vec::new();
        let mut at = find(typed.view)?;
        while let Some(parent) = at.parent {
            if path.len() > views.len() {
                return Err("the views of the answer do not form a tree".into());
            }
            path.push(at.clone());
            at = find(parent)?;
        }
        path.reverse();
        let (source, text) = (answer.source_text.clone(), typed.raw_text.clone());
        if at.view != 0 || at.len as usize != source.len() || find(typed.view)?.len as usize != text.len() {
            return Err("the answer's mapping does not fit its texts".into());
        }
        let mut doc = Doc { source, text, path, changes: Vec::new(), words: Vec::new() };
        for a in layer(typed, "turbo:tokens")? {
            let (first, last) = (a.spans.first(), a.spans.last());
            let (Some(first), Some(last)) = (first, last) else { return Err("a word has no span".into()) };
            let view = Span::new(first.start, last.end);
            doc.words.push(Word { view, sent: doc.up(doc.path.len(), view) });
        }
        doc.changes = doc.changed();
        Ok(doc)
    }

    /// A span of the view `path[depth - 1]` (`depth` 0 is the text as
    /// sent) in the bytes of the text as sent, one view at a time.
    pub fn up(&self, depth: usize, span: Span) -> Span {
        self.path[..depth].iter().rev().fold(span, |s, v| v.alignment.span_to_parent(s))
    }

    /// A span of the view at `depth` in the bytes of the last view.
    pub fn down(&self, depth: usize, span: Span) -> Span {
        self.path[depth..].iter().fold(span, |s, v| v.alignment.span_to_child(s))
    }

    /// Every edit of every view on the way, mapped to the text as sent
    /// and to the last view, in text order, those that touch the same
    /// bytes joined into one change.
    fn changed(&self) -> Vec<Change> {
        let mut all: Vec<Change> = Vec::new();
        for (k, v) in self.path.iter().enumerate() {
            for e in v.alignment.edits() {
                all.push(Change { sent: self.up(k, e.parent), view: self.down(k + 1, e.child) });
            }
        }
        all.sort_by_key(|c| (c.sent.start, c.view.start, c.sent.end));
        let mut joined: Vec<Change> = Vec::new();
        for c in all {
            match joined.last_mut() {
                Some(last) if last == &c || c.sent.start < last.sent.end || c.view.start < last.view.end => {
                    last.sent = Span::new(last.sent.start.min(c.sent.start), last.sent.end.max(c.sent.end));
                    last.view = Span::new(last.view.start.min(c.view.start), last.view.end.max(c.view.end));
                }
                _ => joined.push(c),
            }
        }
        joined
    }

    /// The program's printout.
    pub fn printed(&self) -> String {
        let made: Vec<&str> = self.path.iter().map(|v| v.annotator.as_str()).collect();
        let mut out = format!(
            "{} sent, a view of {} made by {}\n\n",
            count(self.source.len(), "byte"),
            count(self.text.len(), "byte"),
            listed(&made)
        );
        out.push_str(&count(self.changes.len(), "change"));
        out.push('\n');
        if !self.changes.is_empty() {
            let rows: Vec<[String; 4]> = self
                .changes
                .iter()
                .map(|c| {
                    let was = points(cut(&self.source, c.sent));
                    let now = points(cut(&self.text, c.view));
                    [range(c.sent), range(c.view), was, now]
                })
                .collect();
            out.push_str(&table(["sent", "view", "was", "now"], &rows));
        }
        let differ: Vec<&Word> =
            self.words.iter().filter(|w| cut(&self.source, w.sent) != cut(&self.text, w.view)).collect();
        out.push_str(&format!("\n{}, ", count(self.words.len(), "word")));
        if differ.is_empty() {
            out.push_str("all written as they were sent\n");
            return out;
        }
        out.push_str(&format!("{} of them written differently in the text sent\n", differ.len()));
        let rows: Vec<[String; 3]> =
            differ.iter().map(|w| [range(w.sent), range(w.view), cut(&self.text, w.view).to_owned()]).collect();
        out.push_str(&table(["sent", "view", "word"], &rows));
        out
    }
}

/// The annotations of layer `id`: its default instance, or the first.
fn layer<'a>(
    typed: &'a TypedDocumentResult,
    id: &str,
) -> Result<&'a [turbo_client::proto::result::TypedAnnotation], String> {
    let all: Vec<_> = typed.layers.iter().filter(|l| l.id == id).collect();
    let layer = all.iter().find(|l| l.instance.is_empty()).or(all.first());
    Ok(&layer.ok_or_else(|| format!("the answer has no {id} layer"))?.annotations)
}

/// The bytes `span` of `text`, which the mapping keeps on character
/// boundaries; nothing when they are not.
pub fn cut(text: &str, span: Span) -> &str {
    text.get(span.start as usize..span.end as usize).unwrap_or_default()
}

/// Characters as their code points, `U+00AD U+0020`, the first eight
/// and `...` when there are more, and `nothing` for none.
pub fn points(text: &str) -> String {
    if text.is_empty() {
        return "nothing".into();
    }
    let shown: Vec<String> = text.chars().take(SHOWN).map(|c| format!("U+{:04X}", c as u32)).collect();
    let more = if text.chars().count() > SHOWN { "..." } else { "" };
    format!("{}{more}", shown.join(" "))
}

/// `5..7`, as a table writes a span.
pub fn range(span: Span) -> String {
    format!("{}..{}", span.start, span.end)
}

/// Two spans right-aligned in columns at least nine wide, two spaces
/// apart, then text columns left-aligned, the last unpadded.
pub fn table<const N: usize>(headings: [&str; N], rows: &[[String; N]]) -> String {
    let widths: Vec<usize> = (0..N)
        .map(|c| {
            let least = if c < 2 { 9 } else { headings[c].chars().count() };
            rows.iter().map(|r| r[c].chars().count()).fold(least, usize::max)
        })
        .collect();
    let line = |cells: Vec<&str>| {
        let mut out = String::new();
        for (c, cell) in cells.iter().enumerate() {
            let pad = " ".repeat(widths[c] - cell.chars().count());
            match c {
                0 => out.push_str(&format!("{pad}{cell}")),
                1 => out.push_str(&format!("  {pad}{cell}")),
                _ if c + 1 == N => out.push_str(&format!("  {cell}")),
                _ => out.push_str(&format!("  {cell}{pad}")),
            }
        }
        out.push('\n');
        out
    };
    let mut out = line(headings.to_vec());
    for row in rows {
        out.push_str(&line(row.iter().map(String::as_str).collect()));
    }
    out
}

/// `a`, `a and b`, `a, b and c`.
pub fn listed(names: &[&str]) -> String {
    match names {
        [] => String::new(),
        [one] => (*one).to_owned(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
    }
}

/// `1 byte`, `2 bytes`: a count and its noun, plural when it is not 1.
fn count(n: usize, noun: &str) -> String {
    if n == 1 { format!("1 {noun}") } else { format!("{n} {noun}s") }
}
