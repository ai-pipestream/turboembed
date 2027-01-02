//! The `blocks` and `context` examples, run against a real server in this
//! process: the blocks of the lesson's page and what the lesson says of
//! them, the lesson's own Markdown, the passages and their context, and
//! the refusals. The server has the tiny test model under the lesson's
//! model name. The step reads no model, so its blocks are the lesson's;
//! the lesson's cosines need its model, and the browser tests hold them
//! (`demo/web/e2e/learn-structure-numbers.test.ts`).

use std::path::{Path, PathBuf};

use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::{DocumentWindowRequest, DocumentWindowResponse, OffsetMode};
use turbo_client::{RemoteClient, RemoteEndpointConfig};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;
use turbo_scratch::Scratch;

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/blocks.rs"]
mod blocks;
#[allow(dead_code)]
#[path = "../../../manual/examples/context.rs"]
mod context;

use blocks::{Block, path};
use context::{Page, Passage, heading, in_context, places};

const QUESTION: &str = "What is in Fogg's carpet bag?";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A server with the tiny test model under the name of the lesson's, and its address.
async fn served() -> (Server, String) {
    let bundle = root().join("testdata/tiny-bert-bundle");
    let model = ModelConfig::parse(&format!("name=potion-base-8M,bundle={},device=cpu,sessions=1", bundle.display()));
    let listen = "127.0.0.1:0".parse().unwrap();
    let server =
        Server::start(listen, vec![model.unwrap()], DEFAULT_MAX_MESSAGE_BYTES, Serve::default()).await.unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    (server, at)
}

fn lesson() -> String {
    std::fs::read_to_string(root().join("manual/structure/blocks-and-tables.md")).unwrap()
}

/// The lesson says `sentence`, whatever its line breaks.
fn says(sentence: &str) -> String {
    let flat = lesson().split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(flat.contains(sentence), "the lesson no longer says: {sentence}");
    format!("the lesson says: {sentence}")
}

/// The `text` fence after `mark` in the lesson.
fn printed_after(mark: &str) -> String {
    let lesson = lesson();
    let (_, after) = lesson.split_once(mark).unwrap_or_else(|| panic!("the lesson has no {mark}"));
    let (_, fence) = after.split_once("```text\n").expect("a printout");
    fence.split_once("```").expect("the end of the printout").0.to_owned()
}

/// The lesson's page, as the programs and the page send it.
fn fogg() -> String {
    let page = std::fs::read_to_string(turbo_manual_examples::samples::samples().join("around_the_world.md")).unwrap();
    page.trim_end_matches('\n').to_owned()
}

/// A folder of its own for a test's files, deleted at the end.
struct Folder(Scratch);

impl Folder {
    fn new(name: &str) -> Folder {
        let folder = Scratch::at(std::env::temp_dir().join(format!("turbo-lesson-{name}-{}", std::process::id())));
        std::fs::create_dir_all(&folder).unwrap();
        Folder(folder)
    }

    fn file(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_owned()
    }
}

/// Runs the `blocks` program on `page`: its printout, and the graph it saved.
async fn read(at: &str, page: &str, graph: &str) -> (String, Vec<u8>) {
    let out = blocks::run(&Settings::of(&[("server", at), ("text", page), ("save", graph)])).await.unwrap();
    let bytes = std::fs::read(graph).unwrap();
    (out, bytes)
}

/// The windows of a graph, each of at most `page_size` bytes.
async fn windows(at: &str, graph: &[u8], page_size: u32) -> Vec<DocumentWindowResponse> {
    let mut client = AnalysisServiceClient::connect(at.to_owned()).await.unwrap();
    let mut answers: Vec<DocumentWindowResponse> = Vec::new();
    while answers.last().is_none_or(|a| answers.len() < a.window.as_ref().unwrap().page_count as usize) {
        let request = DocumentWindowRequest {
            graph: graph.to_vec(),
            offsets: OffsetMode::Utf8 as i32,
            filter_layers: vec![context::LAYER.into()],
            page_size,
            page: answers.len() as u32,
            ..Default::default()
        };
        answers.push(client.inspect_document_window(request).await.unwrap().into_inner());
    }
    answers
}

/// The page that those windows are of.
fn joined(windows: &[DocumentWindowResponse]) -> Page {
    let mut page = Page::default();
    for answer in windows {
        page.text.push_str(&answer.window.as_ref().unwrap().text);
        answer.segments.iter().for_each(|segment| page.add(segment));
    }
    page
}

/// The passages of a page of Markdown, read as the `context` program reads them.
async fn passages(at: &str, page: &str, folder: &Folder) -> Vec<Passage> {
    let (_, graph) = read(at, page, &folder.file("page.graph")).await;
    joined(&windows(at, &graph, 0).await).passages()
}

/// The rows of a printed outline: number, bytes, and the kind with its indent and its text.
fn rows(out: &str) -> Vec<(usize, String, String)> {
    let row = |line: &str| {
        let (number, rest) = line.trim_start().split_once(' ').unwrap();
        let (bytes, kind) = rest.trim_start().split_once("  ").unwrap();
        (number.parse().unwrap(), bytes.to_owned(), kind.to_owned())
    };
    out.lines().skip(2).take_while(|line| !line.is_empty()).map(row).collect()
}

#[tokio::test]
async fn the_blocks_program_prints_what_the_lesson_shows() {
    let (server, at) = served().await;
    let folder = Folder::new("blocks");
    let graph = folder.file("fogg.graph");
    let out = blocks::run(&Settings::of(&[("server", &at), ("sample", "around_the_world.md"), ("save", &graph)]))
        .await
        .unwrap();
    let (head, end) = (out.lines().next().unwrap(), out.lines().last().unwrap());
    assert_eq!(head, "645 bytes, 56 blocks nested 7 deep, a graph of 3260 bytes");
    assert_eq!(end, format!("The graph is in {graph}."));
    assert_eq!(std::fs::read(&graph).unwrap().len(), 3260, "{}", says("The second one sent only those 3,260 bytes"));
    let shown = printed_after("[blocks program](../examples/blocks.rs)");
    assert_eq!(shown.lines().count(), 14);
    assert!(out.contains(&format!("\n{shown}\nThe graph")), "the lesson shows the end of the outline:\n{out}");
    assert_eq!(rows(&out).len(), 56);
    // Without `save` nothing is written, and the outline is the same.
    let plain = blocks::run(&Settings::of(&[("server", &at), ("sample", "around_the_world.md")])).await.unwrap();
    assert_eq!(out, format!("{plain}\nThe graph is in {graph}.\n"));
    // The same page as `text`, line by line, as the workbench's own command has it.
    let page = fogg();
    let mut settings = vec![("server", at.as_str())];
    settings.extend(page.lines().map(|line| ("text", if line.is_empty() { "\\u{A}" } else { line })));
    assert!(blocks::run(&Settings::of(&settings)).await.unwrap().contains(" paragraph  two shirts\n"));
    server.stop().await;
}

#[tokio::test]
async fn the_blocks_are_what_the_lesson_says_they_are() {
    let (server, at) = served().await;
    let folder = Folder::new("facts");
    let page = fogg();
    let (out, graph) = read(&at, &page, &folder.file("fogg.graph")).await;
    let whole = joined(&windows(&at, &graph, 0).await);
    assert_eq!(whole.text, page, "the graph has the page's text, to the byte");
    let all: Vec<Block> = whole
        .blocks
        .values()
        .map(|b| Block { kind: b.kind.clone(), parent: b.parent, depth: 0, bytes: b.start..b.end })
        .collect();
    assert_eq!(all.len(), 56);
    let text = |i: usize| &page[all[i].bytes.clone()];

    let said = says("For block 49 the path is 0, 42, 44, 45, 47, 48, 49:");
    assert_eq!(path(&all, 49), [0, 42, 44, 45, 47, 48, 49], "{said}");
    let kinds: Vec<&str> = path(&all, 49).iter().map(|&i| all[i].kind.as_str()).collect();
    assert_eq!(kinds, ["Section", "Section", "List", "ListItem", "List", "ListItem", "Paragraph"], "{said}");
    let said = says("it starts at byte 550 and ends before byte 560.");
    assert_eq!((text(49), all[49].bytes.clone()), ("two shirts", 550..560), "{said}");
    let said =
        says("`£` takes two of them. A Python program would ask the server for code points, and gets 549 and 559.");
    assert_eq!([550, 560].map(|byte| page[..byte].chars().count()), [549, 559], "{said}");
    let said = says("Block 33 is the number of days from Yokohama to San Francisco, and its text is `22`");
    assert_eq!((text(33), all[33].kind.as_str()), ("22", "TableCell"), "{said}");
    assert_eq!(text(all[33].parent.unwrap()), "| Yokohama      | San Francisco |   22 |", "{said}");
    let said = says("A list item keeps its dash, and the paragraph in the item starts after it.");
    assert_eq!((text(48), text(49)), ("- two shirts", "two shirts"), "{said}");
    let said = says("The line of dashes in the table belongs to the table, but to none of its rows.");
    let (dashes, table) = (page.find("|--").unwrap(), all.iter().position(|b| b.kind == "Table").unwrap());
    let around: Vec<&str> = all.iter().filter(|b| b.bytes.contains(&dashes)).map(|b| b.kind.as_str()).collect();
    assert_eq!((around, all[table].bytes.contains(&dashes)), (vec!["Section", "Section", "Table"], true), "{said}");

    // "There are 16 kinds of block, and this page has eight of them."
    let said = says("There are 16 kinds of block, and this page has eight of them.");
    let mut here: Vec<&str> = all.iter().map(|b| b.kind.as_str()).collect();
    here.sort_unstable();
    here.dedup();
    let eight = ["Heading", "List", "ListItem", "Paragraph", "Section", "Table", "TableCell", "TableRow"];
    assert_eq!(here, eight, "{said}");
    // Four more, and a list with blank lines between its items.
    let said = says("Quotes, code, HTML and footnotes are four more, and a list with blank lines between its items,");
    let more = "> A wager.\n\n    let days = 80;\n\n<p>Fogg</p>\n\n- one\n\n- two\n\nA note.[^1]\n\n[^1]: Of 1873.\n";
    let (more, _) = read(&at, more, &folder.file("more.graph")).await;
    for kind in ["quote", "code", "html", "footnote", "loose_list"] {
        assert!(more.contains(&format!("  {kind}")), "{said}: no {kind} in\n{more}");
    }

    // What the step does not do, each said of a page of that one line.
    for (said, line) in [
        (
            "It keeps a link definition, such as `[regex]: https://docs.rs/regex`, as a paragraph.",
            "[regex]: https://docs.rs/regex",
        ),
        ("It reads a line like `Stake: £20,000` as a paragraph, not as a key and its value.", "Stake: £20,000"),
    ] {
        let (only, _) = read(&at, line, &folder.file("line.graph")).await;
        assert_eq!(rows(&only), [(0, format!("0..{}", line.len()), format!("paragraph  {line}"))], "{}", says(said));
    }

    // Of any two blocks, one is inside the other or they share nothing, and the parent is the smallest one around it.
    says("Of any two blocks, either one is inside the other or they share nothing.");
    let said = says(
        "On this page every block has one except block 0, the section of the first heading, which is the whole page.",
    );
    for (i, block) in all.iter().enumerate() {
        for other in &all[..i] {
            let (a, b) = (&block.bytes, &other.bytes);
            assert!((b.start <= a.start && a.end <= b.end) || b.end <= a.start, "{block:?} and {other:?}");
        }
        let smallest =
            all[..i].iter().rposition(|b| b.bytes.start <= block.bytes.start && block.bytes.end <= b.bytes.end);
        assert_eq!(block.parent, smallest, "{said}: {block:?}");
    }
    assert_eq!((all[0].kind.as_str(), text(0)), ("Section", page.as_str()), "{said}");
    assert_eq!(rows(&out).len(), all.len());
    let said = says(
        "A page with two `#` headings, or with text before its first heading, has several blocks without a parent.",
    );
    for several in ["# One\n\n# Two\n", "Before.\n\n# One\n"] {
        let (_, graph) = read(&at, several, &folder.file("several.graph")).await;
        let blocks = joined(&windows(&at, &graph, 0).await).blocks;
        assert_eq!(blocks.values().filter(|b| b.parent.is_none()).count(), 2, "{said}: {several:?}");
    }
    server.stop().await;
}

/// The blocks around one segment of a window, and the 16,000 bytes of a window.
#[tokio::test]
async fn a_window_has_the_segments_the_lesson_shows() {
    let (server, at) = served().await;
    let folder = Folder::new("windows");
    let (_, graph) = read(&at, &fogg(), &folder.file("fogg.graph")).await;
    let one = windows(&at, &graph, 0).await;
    assert_eq!(one.len(), 1);
    let segment = one[0].segments.iter().find(|s| s.text == "two shirts").unwrap();
    let around: Vec<String> = segment.annotations.iter().map(|a| format!("{} {}", a.label, a.item)).collect();
    let (last, rest) = around.split_last().unwrap();
    says(&format!(
        "For the segment `two shirts` they are {} and {last}. That is the path from above,",
        rest.join(", ")
    ));
    assert_eq!(around.len(), 7);

    // A page of more than 16,000 bytes comes in several windows, and its blocks are the same however it is cut.
    let said = says(
        "For a long document it returns one window of the text at a time, 16,000 bytes unless you ask for another size.",
    );
    let long: String =
        (1..=40).map(|n| format!("## Day {n}\n\n{}\n\n- a train\n- a boat\n\n", "On. ".repeat(110))).collect();
    let (_, graph) = read(&at, &long, &folder.file("long.graph")).await;
    let cut = windows(&at, &graph, 0).await;
    assert_eq!(cut.len(), long.trim_end().len().div_ceil(16_000), "{said}");
    assert!(cut.iter().all(|w| w.window.as_ref().unwrap().text.len() <= 16_000), "{said}");
    let whole = joined(&windows(&at, &graph, 60_000).await);
    assert_eq!(joined(&cut), whole);
    assert_eq!((whole.text.as_str(), whole.passages().len()), (long.trim_end(), 120));
    server.stop().await;
}

/// The answer for this page is 4.4 MB, and a gRPC client takes only 4 MiB unless it is told to take more.
#[tokio::test]
async fn a_long_page_comes_back_whole() {
    let (server, at) = served().await;
    let folder = Folder::new("long");
    let page: String = (0..20_000).map(|n| format!("- a train on day {n}\n")).collect();
    let (out, _) = read(&at, &page, &folder.file("long.graph")).await;
    let head = format!("{} bytes, 40001 blocks nested 3 deep, ", page.trim_end().len());
    assert!(out.starts_with(&head), "{}", &out[..80]);
    server.stop().await;
}

/// The lesson's last command: its own Markdown.
#[tokio::test]
async fn the_lesson_is_a_page_the_step_reads() {
    let (server, at) = served().await;
    let folder = Folder::new("lesson");
    says("This lesson is a Markdown page too:");
    let lesson = lesson();
    let (out, _) = read(&at, lesson.trim_end(), &folder.file("lesson.graph")).await;
    let rows = rows(&out);
    // Its headings, in order, each opening a section under the title. The
    // lines between the two `---` at the top are no part of the page.
    let mut fenced = false;
    let is_heading = |line: &&str| {
        fenced ^= line.starts_with("```");
        !fenced && line.starts_with('#')
    };
    let headings: Vec<&str> = lesson.lines().filter(is_heading).collect();
    assert!(headings[0] == "# Document structure" && headings.len() > 5, "{headings:?}");
    let found: Vec<&str> = rows.iter().filter_map(|(_, _, kind)| kind.trim_start().strip_prefix("heading  ")).collect();
    assert_eq!(found, headings);
    assert_eq!(rows.iter().filter(|(_, _, kind)| kind.trim_start() == "section").count(), headings.len());
    assert_eq!(rows[0].1, format!("{}..{}", lesson.find("# Document").unwrap(), lesson.trim_end().len()));
    // Its fenced blocks are code, and its tables have their rows.
    let of = |name: &str| rows.iter().filter(|(_, _, kind)| kind.split_whitespace().next() == Some(name)).count();
    let fences = lesson.lines().filter(|line| line.starts_with("```")).count() / 2;
    let table_lines = lesson.lines().filter(|line| line.starts_with('|')).count();
    let tables = lesson.lines().filter(|line| line.starts_with("|---")).count();
    assert_eq!((of("code"), of("table"), of("table_row")), (fences, tables, table_lines - tables));
    server.stop().await;
}

#[test]
fn a_missing_direction_cannot_be_ranked_as_zero() {
    let valid = vec![vec![1.], vec![-1.], vec![2.], vec![3.], vec![4.]];
    context::check_vectors(&valid, 2).unwrap();
    for (i, which) in [(0, "the question"), (1, "passage 1 by itself"), (4, "passage 2 in context")] {
        for x in [0., f32::NAN, f32::INFINITY] {
            let mut rows = valid.clone();
            rows[i][0] = x;
            assert!(context::check_vectors(&rows, 2).unwrap_err().contains(which));
        }
    }
}

#[tokio::test]
async fn the_context_program_ranks_the_lessons_passages_twice() {
    let (server, at) = served().await;
    let folder = Folder::new("context");
    let graph = folder.file("fogg.graph");
    read(&at, &fogg(), &graph).await;
    let settings = [("server", at.as_str()), ("graph", &graph), ("model", "potion-base-8M"), ("query", QUESTION)];
    let out = context::run(&Settings::of(&settings)).await.unwrap();
    // The lesson's printout, but for the numbers and so for the order.
    let shown = printed_after("[context program](../examples/context.rs) reads the file");
    let part = |text: &str, i: usize| text.trim_end().split("\n\n").nth(i).unwrap().to_owned();
    assert_eq!(part(&out, 0), part(&shown, 0));
    assert_eq!(part(&out, 1).lines().next(), part(&shown, 1).lines().next());
    let names = |text: &str| {
        let table = part(text, 1);
        // The last column starts where its heading does. The numbers before it are one byte to a character.
        let from = table.lines().next().unwrap().find("passage").unwrap();
        table.lines().skip(1).map(|line| line[from..].to_owned()).collect::<Vec<_>>()
    };
    let (mut got, mut want) = (names(&out), names(&shown));
    let order = got.clone();
    got.sort_unstable();
    want.sort_unstable();
    assert_eq!(got, want, "{}", says("14 passages"));

    // The numbers, by the client library's own call.
    let page = joined(&windows(&at, &std::fs::read(&graph).unwrap(), 0).await);
    let passages = page.passages();
    assert_eq!(passages.len(), 14);
    let within: Vec<String> = passages.iter().map(in_context).collect();
    let mut texts = vec![QUESTION];
    texts.extend(passages.iter().map(|p| p.text.as_str()));
    texts.extend(within.iter().map(String::as_str));
    let client = RemoteClient::new(RemoteEndpointConfig::new(at.clone()));
    let (flat, width) = client.embed_texts("potion-base-8M", &texts, None, None, None).await.unwrap();
    let vectors: Vec<&[f32]> = flat.chunks(width).collect();
    let cosine = |i: usize| {
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum::<f64>();
        let (a, b) = (vectors[0], vectors[i]);
        dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
    };
    let by_itself: Vec<f64> = (1..=14).map(cosine).collect();
    let in_its_context: Vec<f64> = (15..=28).map(cosine).collect();
    let (first, then) = (places(&by_itself), places(&in_its_context));
    let near = |cell: &str, cosine: f64| {
        assert!((cell.parse::<f64>().unwrap() - cosine).abs() < 6e-4, "{cell} is not {cosine}")
    };
    for (k, line) in part(&out, 1).lines().skip(1).enumerate() {
        let i = passages.iter().position(|p| p.text == order[k]).unwrap();
        let cells: Vec<&str> = line.split_whitespace().take(4).collect();
        assert_eq!((cells[0], cells[2]), (first[i].to_string().as_str(), then[i].to_string().as_str()), "{line}");
        assert_eq!(then[i], k + 1, "in the order of the places in context:\n{out}");
        near(cells[1], by_itself[i]);
        near(cells[3], in_its_context[i]);
    }
    // The first three as they were sent.
    let sent: Vec<String> = part(&out, 2).lines().map(str::to_owned).collect();
    assert_eq!(sent[0], "The first 3, as they were sent in context:");
    let want: Vec<&String> =
        order[..3].iter().map(|t| &within[passages.iter().position(|p| p.text == *t).unwrap()]).collect();
    assert_eq!(sent[1..].iter().collect::<Vec<_>>(), want);
    server.stop().await;
}

#[tokio::test]
async fn a_passage_gets_the_headings_and_items_around_it() {
    let (server, at) = served().await;
    let folder = Folder::new("passages");
    let of = |all: &[Passage], text: &str| {
        let passage = all.iter().find(|p| p.text == text).unwrap_or_else(|| panic!("no passage {text}"));
        in_context(passage)
    };
    let all = passages(&at, &fogg(), &folder).await;
    let shirts = "Around the World in Eighty Days > The luggage > Mr. Fogg's carpet bag > two shirts";
    assert_eq!(of(&all, "two shirts"), shirts);
    says(&format!("The model now gets this for `two shirts`: `{shirts}`"));
    // An item's first paragraph is what the item is called, and is not put in front of itself.
    assert_eq!(
        of(&all, "Mr. Fogg's carpet bag"),
        "Around the World in Eighty Days > The luggage > Mr. Fogg's carpet bag"
    );
    let said = says(
        "`| Yokohama | San Francisco | 22 |` is sent as `From: Yokohama, To: San Francisco, Days: 22`, after the two headings.",
    );
    let row = "Around the World in Eighty Days > The route > From: Yokohama, To: San Francisco, Days: 22";
    assert_eq!(of(&all, "| Yokohama | San Francisco | 22 |"), row, "{said}");
    assert!(all.iter().all(|p| p.text != "| From | To | Days |"), "the row of the column names is no passage");

    // One level lower, and the luggage is a part of the route.
    says("so the luggage becomes a part of `The route`, and `two shirts` gets that heading in front of it as well.");
    let lower = fogg().replace("## The luggage", "### The luggage");
    let route = shirts.replace("The luggage", "The route > The luggage");
    assert_eq!(of(&passages(&at, &lower, &folder).await, "two shirts"), route);

    // An empty cell is in no segment. The cells after it keep the names of their columns.
    // A row that has nothing but empty cells is no passage.
    let gap = "| Ship | Captain | Days |\n|---|---|---|\n| Mongolia | | 7 |\n| | | |\n| | Speedy | |\n";
    let all = passages(&at, gap, &folder).await;
    let named: Vec<&str> = all.iter().map(|p| p.named.as_str()).collect();
    assert_eq!(named, ["Ship: Mongolia, Days: 7", "Captain: Speedy"]);
    // A column with no name in the first row.
    let legs = "| | Days |\n|---|---|\n| Suez | 7 |\n";
    assert_eq!(passages(&at, legs, &folder).await[0].named, "Suez, Days: 7");
    // Code and quotes; a page without a heading has nothing to put in front.
    let mixed = "Fogg set out.\n\n> He took the train.\n>\n> And a boat.\n\n```\nlet days = 80;\n```\n";
    let sent: Vec<String> = passages(&at, mixed, &folder).await.iter().map(in_context).collect();
    let want = ["Fogg set out.", "He took the train.", "He took the train. > And a boat.", "``` let days = 80; ```"];
    assert_eq!(sent, want);
    // The marks at the start of a quote's lines are no words, and a line may leave them out.
    let quoted = "> He took\n> the\ntrain.\n>\n> > And > 1\n> > boat.\n";
    let sent: Vec<String> = passages(&at, quoted, &folder).await.iter().map(in_context).collect();
    assert_eq!(sent, ["He took the train.", "He took the train. > And > 1 boat."]);
    let repeated = "# Shirts\n\nShirts\n\n#Laundry\n========\n\nSocks";
    let sent: Vec<_> = passages(&at, repeated, &folder).await.iter().map(in_context).collect();
    assert_eq!(sent, ["Shirts > Shirts", "#Laundry > Socks"]);
    assert!(passages(&at, "| Day | Ship |\n|---|---|\n", &folder).await.is_empty());
    // A page with one passage.
    let one = folder.file("one.graph");
    read(&at, "# Bag\n\ntwo shirts\n", &one).await;
    let out = context::run(&Settings::of(&[
        ("server", &at),
        ("model", "potion-base-8M"),
        ("graph", &one),
        ("query", "a bag"),
    ]))
    .await
    .unwrap();
    assert!(out.starts_with("a bag\n1 passage, embedded by potion-base-8M\n\n"), "{out}");
    assert!(out.ends_with("\nThe passage, as it was sent in context:\nBag > two shirts\n"), "{out}");
    server.stop().await;
}

#[test]
fn a_heading_loses_its_marks_and_keeps_its_words() {
    for (text, words) in [
        ("## The route", "The route"),
        ("# Around the World ##", "Around the World"),
        ("### C#", "C#"),
        ("##", ""),
        ("  ## Two  spaces ", "Two spaces"),
        ("The luggage\n-----------", "The luggage"),
        ("Two\nlines\n===", "Two lines"),
    ] {
        assert_eq!(heading(text), words, "{text:?}");
    }
}

#[test]
fn the_place_of_a_score_counts_from_the_highest_down() {
    assert_eq!(places(&[0.1, 0.9, -0.3, 0.5]), [3, 1, 4, 2]);
    // Two equal scores keep the order of the page.
    assert_eq!(places(&[0.5, 0.5, 0.7]), [2, 3, 1]);
    assert!(places(&[]).is_empty());
}

#[tokio::test]
async fn a_command_that_cannot_run_says_why() {
    let nowhere = ("server", "http://127.0.0.1:9");
    let blocks_refuse = async |pairs: &[(&str, &str)]| blocks::run(&Settings::of(pairs)).await.unwrap_err().to_string();
    let context_refuses =
        async |pairs: &[(&str, &str)]| context::run(&Settings::of(pairs)).await.unwrap_err().to_string();
    // No server is at that address, and none is asked.
    let why = blocks_refuse(&[nowhere]).await;
    assert!(
        why.starts_with("the block has no sample: give --sample and one of ") && why.contains("around_the_world.md"),
        "{why}"
    );
    let why = blocks_refuse(&[nowhere, ("graph", "a")]).await;
    assert_eq!(why, "--graph is not a setting of this block: it takes --sample, --save, --text, --server");
    assert_eq!(context_refuses(&[nowhere, ("graph", "a")]).await, "the block has no question: give --query 'words'");
    assert_eq!(context_refuses(&[nowhere, ("query", "a")]).await, "the block has no graph: give --graph FILE");
    let folder = Folder::new("refused");
    let none = folder.file("none.graph");
    let why = context_refuses(&[nowhere, ("query", "a"), ("graph", &none)]).await;
    let end = format!("The blocks program writes it when it runs with --save {none}");
    assert!(why.starts_with(&format!("cannot read {none}: ")) && why.ends_with(&end), "{why}");

    let (server, at) = served().await;
    // A page of headings alone has nothing to rank, and a file that is no graph is the server's to refuse.
    let bare = folder.file("bare.graph");
    let (out, _) = read(&at, "# Title\n\n## Part", &bare).await;
    assert!(out.starts_with("16 bytes, 4 blocks nested 3 deep, a graph of "), "{out}");
    let why = context_refuses(&[("server", &at), ("query", "a"), ("graph", &bare)]).await;
    assert_eq!(why, "the page has no paragraph, nonempty data row or code to search");
    let broken = folder.file("broken.graph");
    std::fs::write(&broken, "not a graph").unwrap();
    let why = context_refuses(&[("server", &at), ("query", "a"), ("graph", &broken)]).await;
    assert!(why.contains("graph"), "{why}");
    // The graph cannot be written where there is no folder.
    let lost = folder.file("no/such/folder.graph");
    let why = blocks_refuse(&[("server", &at), ("text", "a"), ("save", &lost)]).await;
    assert!(why.starts_with(&format!("cannot write {lost}: ")), "{why}");
    server.stop().await;
}
