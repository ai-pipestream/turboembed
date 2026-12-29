//! The run block `context` as a program: the passages of a page ranked
//! against a question twice, each embedded by itself and then with its
//! context in front: the headings of the sections it is in, the first
//! paragraph of every list item or quote it is in, and the column names
//! of a table's row. The page and its blocks come out of the graph that
//! the `blocks` program saved, by `InspectDocumentWindow`, which
//! analyzes nothing again. The vectors come from `ModelInfer`.

use std::collections::BTreeMap;
use std::error::Error;

use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::{CombinedSegmentProto, DocumentWindowRequest, OffsetMode};
use turbo_manual_examples::book::{MAX_MESSAGE, Model, cosine, one_line, table, wide};
use turbo_manual_examples::{Answer, Settings, finish};

/// The block's settings, as `manual/blocks.md` lists them.
pub const SETTINGS: [&str; 3] = ["graph", "model", "query"];

/// The layer that has the blocks.
pub const LAYER: &str = "turbo:structure";

/// How many of the texts sent with their context the program prints.
const SHOWN: usize = 3;

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let question = settings.one("query").ok_or("the block has no question: give --query 'words'")?;
    let name = settings.one("graph").ok_or("the block has no graph: give --graph FILE")?;
    let graph = std::fs::read(name).map_err(|why| {
        format!("cannot read {name}: {why}. The blocks program writes it when it runs with --save {name}")
    })?;
    let page = page_of(&settings.server(), graph).await?;
    let passages = page.passages();
    if passages.is_empty() {
        return Err("the page has no paragraph, nonempty data row or code to search".into());
    }
    let within: Vec<String> = passages.iter().map(in_context).collect();

    // The question, every passage by itself, and every passage in its context.
    let mut texts = vec![question];
    texts.extend(passages.iter().map(|passage| passage.text.as_str()));
    texts.extend(within.iter().map(String::as_str));
    let model = Model::of(settings).await?;
    let vectors = model.vectors(&texts).await?;
    check_vectors(&vectors, passages.len())?;
    let scores: Vec<f64> = vectors[1..].iter().map(|v| cosine(wide(&vectors[0]), wide(v))).collect();
    let (by_itself, in_context) = scores.split_at(passages.len());

    let (first, then) = (places(by_itself), places(in_context));
    let mut order: Vec<usize> = (0..passages.len()).collect();
    order.sort_by_key(|&p| then[p]);
    let row = |&p: &usize| {
        let numbers = [first[p].to_string(), f3(by_itself[p]), then[p].to_string(), f3(in_context[p])];
        numbers.into_iter().chain([passages[p].text.clone()]).collect()
    };
    let rows: Vec<Vec<String>> = order.iter().map(row).collect();
    let shown: Vec<&str> = order.iter().take(SHOWN).map(|&p| within[p].as_str()).collect();
    let (many, first_ones) = match passages.len() {
        1 => ("1 passage".to_owned(), "The passage, as it was".to_owned()),
        n => (format!("{n} passages"), format!("The first {}, as they were", shown.len())),
    };
    Ok(format!(
        "{question}\n{many}, embedded by {}\n\n{}\n{first_ones} sent in context:\n{}\n",
        model.name,
        table(&["place", "by itself", "place", "in context", "passage"], &rows, 4),
        shown.join("\n"),
    ))
}

/// One block of the page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    /// `Section`, `TableRow`: its kind, as a window writes it.
    pub kind: String,
    /// The number of the smallest block around it.
    pub parent: Option<usize>,
    pub start: usize,
    pub end: usize,
}

/// A page and its blocks by number.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Page {
    pub text: String,
    pub blocks: BTreeMap<usize, Block>,
}

/// One text to search, and what it is part of.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Passage {
    /// Its text as the page has it, on one line.
    pub text: String,
    /// The headings of its sections and the first paragraphs of the
    /// items and quotes it is in, the outermost first.
    pub around: Vec<String>,
    /// Its text, or for a row of a table its cells, each after the name of its column.
    pub named: String,
}

/// The page in `graph`, read one window after the other.
async fn page_of(server: &str, graph: Vec<u8>) -> Result<Page, Box<dyn Error>> {
    let mut client = AnalysisServiceClient::connect(server.to_owned()).await?.max_decoding_message_size(MAX_MESSAGE);
    let mut request = DocumentWindowRequest {
        graph,
        offsets: OffsetMode::Utf8 as i32,
        filter_layers: vec![LAYER.into()],
        ..Default::default()
    };
    let mut page = Page::default();
    loop {
        let answer = client.inspect_document_window(request.clone()).await?.into_inner();
        let window = answer.window.ok_or("the answer has no window")?;
        page.text.push_str(&window.text);
        for segment in &answer.segments {
            page.add(segment);
        }
        request.page += 1;
        if request.page >= window.page_count {
            return Ok(page);
        }
    }
}

/// The text that is sent for a passage in its context.
pub fn in_context(passage: &Passage) -> String {
    let parts: Vec<&str> = passage.around.iter().chain([&passage.named]).map(String::as_str).collect();
    parts.join(" > ")
}

impl Page {
    /// Adds a segment of a window: a stretch of the text, and as its
    /// annotations the blocks around it, the outermost first.
    pub fn add(&mut self, segment: &CombinedSegmentProto) {
        let (start, end) = (segment.start as usize, segment.end as usize);
        let mut parent = None;
        for around in &segment.annotations {
            let number = around.item as usize;
            let new = || Block { kind: around.label.clone(), parent, start, end };
            self.blocks.entry(number).or_insert_with(new).end = end;
            parent = Some(number);
        }
    }

    /// The passages of the page: its paragraphs, its code, and the rows
    /// of its tables. The first row of a table is not one: in Markdown it
    /// has the names of the columns.
    pub fn passages(&self) -> Vec<Passage> {
        let mut passages = Vec::new();
        for (&number, block) in &self.blocks {
            let text = self.text(number);
            let named = match block.kind.as_str() {
                "Paragraph" | "Code" => text.clone(),
                "TableRow" => match block.parent.and_then(|table| self.first(table, "TableRow")) {
                    Some(names) if names != number => self.cells(number, names),
                    _ => continue,
                },
                _ => continue,
            };
            // A row of empty cells has marks and no words.
            if named.is_empty() {
                continue;
            }
            let mut around: Vec<String> = Vec::new();
            let mut up = block.parent;
            while let Some(parent) = up {
                // The first paragraph of an item is what the item is
                // called, and does not go in front of itself.
                around.extend(self.title(parent, number));
                up = self.blocks[&parent].parent;
            }
            around.reverse();
            passages.push(Passage { text, around, named });
        }
        passages
    }

    /// What a block is called by what is in it: a section by its
    /// heading, an item or a quote by its first paragraph.
    fn title(&self, number: usize, passage: usize) -> Option<String> {
        let title = match self.blocks[&number].kind.as_str() {
            "Section" => heading(&self.unquoted(self.first(number, "Heading")?)),
            "ListItem" | "Quote" => self.text(self.first(number, "Paragraph").filter(|&i| i != passage)?),
            _ => return None,
        };
        Some(title).filter(|title| !title.is_empty())
    }

    /// The blocks directly in block `parent`, each with its number. What
    /// is in a block has the numbers after the block's own.
    fn children(&self, parent: usize) -> impl Iterator<Item = (usize, &Block)> {
        let end = self.blocks[&parent].end;
        let after = self.blocks.range(parent + 1..).take_while(move |(_, block)| block.start < end);
        after.filter(move |(_, block)| block.parent == Some(parent)).map(|(&number, block)| (number, block))
    }

    /// The first block of a kind that is directly in block `parent`.
    fn first(&self, parent: usize, kind: &str) -> Option<usize> {
        self.children(parent).find(|(_, block)| block.kind == kind).map(|(number, _)| number)
    }

    /// The cells of a row, each after the name that the row `names` has
    /// for its column. The cells of a row have the numbers after the
    /// row's own, in order. An empty one is in no segment, so there is no
    /// block with its number.
    fn cells(&self, row: usize, names: usize) -> String {
        let named = self.children(row).map(|(number, _)| {
            let name = names + (number - row);
            match self.blocks.get(&name) {
                Some(block) if block.parent == Some(names) => format!("{}: {}", self.text(name), self.text(number)),
                _ => self.text(number),
            }
        });
        named.collect::<Vec<_>>().join(", ")
    }

    /// The text of a block, on one line.
    fn text(&self, number: usize) -> String {
        one_line(&self.unquoted(number))
    }

    /// The text of a block without the marks of the quotes it is in: each
    /// line after its first starts with one for every quote.
    fn unquoted(&self, number: usize) -> String {
        let block = &self.blocks[&number];
        let around = std::iter::successors(block.parent, |up| self.blocks[up].parent);
        let quotes = around.filter(|up| self.blocks[up].kind == "Quote").count();
        let mut lines = self.text[block.start..block.end].split('\n');
        let first = lines.next().unwrap_or_default().to_owned();
        lines.fold(first, |text, line| text + "\n" + without_marks(line, quotes))
    }
}

/// A line without the marks of up to `quotes` quotes at its start.
fn without_marks(line: &str, quotes: usize) -> &str {
    let mut rest = line;
    for _ in 0..quotes {
        let Some(after) = rest.trim_start_matches([' ', '\t']).strip_prefix('>') else { break };
        rest = after;
    }
    rest
}

/// The words of a heading without its marks: `## The route` is The
/// route, and so is a line with a line of dashes under it.
pub fn heading(text: &str) -> String {
    if let Some((words, _)) = text.trim_end().rsplit_once('\n') {
        return one_line(words);
    }
    let words = match text.trim_start().strip_prefix('#') {
        Some(rest) => {
            let rest = rest.trim_start_matches('#').trim();
            // Marks at the end are no words when a space is before them.
            let open = rest.trim_end_matches('#');
            if open.is_empty() || open.ends_with([' ', '\t']) { open } else { rest }
        }
        None => text,
    };
    one_line(words)
}

/// The place of each score, from the highest down: 1 for the first.
pub fn places(scores: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let mut places = vec![0; scores.len()];
    for (place, &score) in order.iter().enumerate() {
        places[score] = place + 1;
    }
    places
}

/// The question comes first, then the passages by themselves, then in context.
/// Refuse the comparison before a missing direction can outrank a negative cosine.
pub fn check_vectors(vectors: &[Vec<f32>], passages: usize) -> Result<(), String> {
    if passages == 0 || vectors.len() != 1 + 2 * passages {
        return Err("expected the question and two vectors per passage".to_owned());
    }
    for (i, v) in vectors.iter().enumerate() {
        if v.iter().all(|x| x.is_finite()) && v.iter().any(|&x| x != 0.) {
            continue;
        }
        let which = if i == 0 {
            "the question".to_owned()
        } else {
            let form = if i > passages { "in context" } else { "by itself" };
            format!("passage {} {form}", (i - 1) % passages + 1)
        };
        return Err(format!("The vector for {which} has no usable direction. Its cosine is undefined."));
    }
    Ok(())
}

/// A cosine with three decimals. One that rounds to zero has no minus sign.
fn f3(cosine: f64) -> String {
    let text = format!("{cosine:.3}");
    if text == "-0.000" { "0.000".into() } else { text }
}
