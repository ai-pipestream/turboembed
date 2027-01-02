//! The `cuts` example, run against a real server in this process: its
//! printout held to what this test works out from the same two calls,
//! the greedy chunks held to a packer written out here, and its table
//! and refusals checked by hand.

use std::path::Path;

use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{
    AnalyzePipelineRequest, BudgetSpec, ChunkBudget, ChunkPlanProto, DocumentGraphResponse, ProjectChunksRequest,
    TypedDocumentResult, TypedResultOptions,
};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/cuts.rs"]
mod cuts;

/// A server with the tiny test model loaded, and its address. The test
/// model is not the lesson's: its chunks carry 2 tokens of their own and
/// its window is short, so the numbers here are its own.
async fn served() -> (Server, String) {
    let bundle = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle");
    let model = ModelConfig::parse(&format!("name=tiny-bert,bundle={},device=cpu,sessions=1", bundle.display()));
    let listen = "127.0.0.1:0".parse().unwrap();
    let server =
        Server::start(listen, vec![model.unwrap()], DEFAULT_MAX_MESSAGE_BYTES, Serve::default()).await.unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    (server, at)
}

const TEXT: [&str; 3] = [
    "Phileas Fogg lived alone. He walked to his club every day. The talk turned to a robbery.",
    "His friends did not believe him. He bet twenty thousand pounds.",
    "A detective waited at Suez. He boarded the steamer to Bombay. The warrant would follow him.",
];

/// The final answer of `AnalyzeDocumentProgressive` for these paragraphs
/// at this budget, as the program asks for it.
async fn analyzed(at: &str, text: &[&str], max: u32) -> DocumentGraphResponse {
    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text: text.join("\n\n"),
        profile: "default-v1".into(),
        model: "tiny-bert".into(),
        typed_result: Some(TypedResultOptions::default()),
        chunk_budget: Some(ChunkBudget { max_tokens: max, ..Default::default() }),
        ..Default::default()
    };
    let mut client = AnalysisServiceClient::connect(at.to_owned()).await.unwrap();
    let mut stream = client.analyze_document_progressive(request).await.unwrap().into_inner();
    let mut last = None;
    while let Some(event) = stream.message().await.unwrap() {
        if let Some(Event::Complete(answer)) = event.event {
            last = Some(answer);
        }
    }
    last.expect("a complete event")
}

/// What this test reads from a typed answer, by its own means.
struct Read {
    starts: Vec<u32>,
    /// Sentence i's tokens, counted as the chunker counts a run: subwords
    /// that start before it ends less those that end by its start.
    before: Vec<u32>,
    until: Vec<u32>,
    boundary: Vec<i64>,
    /// Level 0 rows: sentences [start, end), tokens, cost, over.
    chunks: Vec<(usize, usize, u32, i64, bool)>,
    parents: usize,
}

fn read(typed: &TypedDocumentResult) -> Read {
    let layer = |id: &str| &typed.layers.iter().find(|l| l.id == id && l.instance.is_empty()).unwrap().annotations;
    let spans = |id: &str| -> Vec<(u32, u32)> {
        layer(id).iter().map(|a| (a.spans[0].start, a.spans.last().unwrap().end)).collect()
    };
    let (sentences, subwords) = (spans("turbo:sentences"), spans("turbo:subwords"));
    let boundary = layer("turbo:boundaries")
        .iter()
        .map(|a| match &a.value {
            Some(Value::Boundary(b)) => i64::from(b.cost),
            _ => panic!("a boundary row"),
        })
        .collect();
    let mut r =
        Read { starts: Vec::new(), before: Vec::new(), until: Vec::new(), boundary, chunks: Vec::new(), parents: 0 };
    for &(s, e) in &sentences {
        r.starts.push(s);
        r.before.push(subwords.iter().filter(|w| w.1 <= s).count() as u32);
        r.until.push(subwords.iter().filter(|w| w.0 < e).count() as u32);
    }
    for a in layer("turbo:chunks") {
        let Some(Value::Chunk(c)) = &a.value else { panic!("a chunk row") };
        if c.level > 0 {
            r.parents += 1;
        } else {
            let (s, e) = (c.sentence_start as usize, c.sentence_end as usize);
            r.chunks.push((s, e, c.model_tokens, c.cost, c.over_budget));
        }
    }
    r
}

impl Read {
    fn run(&self, i: usize, j: usize) -> u32 {
        self.until[j - 1] - self.before[i]
    }
    fn closing(&self, end: usize) -> i64 {
        if end < self.starts.len() { self.boundary[end - 1] } else { 0 }
    }
    fn names(&self, s: usize, e: usize) -> String {
        if e == s + 1 { format!("{}", s + 1) } else { format!("{}-{e}", s + 1) }
    }
}

/// The size penalty written out: 1000 times the squared distance from the
/// target over the squared target, rounded down.
fn penalty(size: u32, target: u32) -> i64 {
    let (s, t) = (i64::from(size), i64::from(target));
    1000 * (s - t) * (s - t) / (t * t)
}

/// Right-aligned columns at least four wide, as the block prints them.
fn lines(head: &[&str], rows: &[Vec<String>]) -> String {
    let bare = |c: &String| c.trim_end_matches(" over").len();
    let w: Vec<usize> =
        (0..head.len()).map(|c| rows.iter().map(|r| bare(&r[c])).fold(head[c].len().max(4), usize::max)).collect();
    let mut out = String::new();
    let all = std::iter::once(head.iter().map(|h| h.to_string()).collect::<Vec<_>>()).chain(rows.iter().cloned());
    for row in all {
        let cells: Vec<String> = row.iter().zip(&w).map(|(c, w)| format!("{}{c}", " ".repeat(w - bare(c)))).collect();
        out.push_str(&cells.join("  "));
        out.push('\n');
    }
    out
}

/// What the program should print for `text` at `max`, worked out from the
/// test's own two calls.
async fn expected(at: &str, text: &[&str], max: u32) -> String {
    let answer = analyzed(at, text, max).await;
    let r = read(answer.typed.as_ref().unwrap());
    let target = (max / 2).max(1);
    let tokens: u32 = (0..r.starts.len()).map(|i| r.run(i, i + 1)).sum();
    let plural = |n: usize, w: &str| if n == 1 { format!("1 {w}") } else { format!("{n} {w}s") };
    let limit = if r.chunks.iter().any(|c| c.4) {
        format!("budget {max} (long sentences stay whole)")
    } else {
        format!("at most {max} a chunk")
    };
    let mut out = format!(
        "tiny-bert: {}, {}, {limit}, target {target}\n\n",
        plural(r.starts.len(), "sentence"),
        plural(tokens as usize, "token")
    );
    let over = |cost: i64, o: bool| if o { format!("{cost} over") } else { cost.to_string() };
    if r.parents > 1 {
        let rows: Vec<Vec<String>> = (r.chunks.iter().enumerate())
            .map(|(k, &(s, e, t, c, o))| vec![(k + 1).to_string(), r.names(s, e), t.to_string(), over(c, o)])
            .collect();
        out.push_str("the server's chunks\n");
        out.push_str(&lines(&["chunk", "sentences", "tokens", "cost"], &rows));
        let total: i64 = r.chunks.iter().map(|c| c.3).sum();
        out.push_str(&format!("total {total}\n\ngreedy chunking is not shown for a text with sections\n"));
        return out;
    }
    let (s0, e0, t0, _, _) = r.chunks[0];
    let overhead = t0 - r.run(s0, e0);
    // The server's own chunks cost what the chunker's rules say.
    for &(s, e, t, c, _) in &r.chunks {
        assert_eq!(t, r.run(s, e) + overhead, "{text:?}");
        assert_eq!(c, r.closing(e) + penalty(t, target), "{text:?}");
    }
    let costs = |chunks: &[(usize, usize, u32, i64, bool)]| {
        let rows: Vec<Vec<String>> = (chunks.iter().enumerate())
            .map(|(k, &(s, e, t, c, o))| {
                let boundary = r.closing(e);
                vec![
                    (k + 1).to_string(),
                    r.names(s, e),
                    t.to_string(),
                    boundary.to_string(),
                    (c - boundary).to_string(),
                    over(c, o),
                ]
            })
            .collect();
        let total: i64 = chunks.iter().map(|c| c.3).sum();
        format!("{}total {total}\n", lines(&["chunk", "sentences", "tokens", "boundary", "penalty", "cost"], &rows))
    };

    // Greedy chunking, packed here: take sentences until the next would
    // pass the maximum, then start a new chunk.
    let n = r.starts.len();
    let mut packed = Vec::new();
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && r.run(i, j + 1) + overhead <= max {
            j += 1;
        }
        let t = r.run(i, j) + overhead;
        packed.push((i, j, t, r.closing(j) + penalty(t, target), t > max));
        i = j;
    }
    // The server's `fill_and_cut` at the same budget is that.
    let plan = plan_of(at, &answer, max, target, overhead).await;
    let starts: Vec<u32> = packed.iter().map(|c| r.starts[c.0]).collect();
    assert_eq!(plan.cut_starts, starts, "{text:?}");
    assert_eq!(plan.chunk_tokens, packed.iter().map(|c| c.2).collect::<Vec<_>>(), "{text:?}");
    assert_eq!(plan.chunk_costs, packed.iter().map(|c| c.3).collect::<Vec<_>>(), "{text:?}");
    out.push_str("greedy chunking\n");
    out.push_str(&costs(&packed));
    out.push_str("\noptimal chunking (the server's chunks)\n");
    out.push_str(&costs(&r.chunks));
    out
}

async fn plan_of(at: &str, answer: &DocumentGraphResponse, max: u32, target: u32, overhead: u32) -> ChunkPlanProto {
    let budget = BudgetSpec {
        name: "mine".into(),
        max_tokens: max,
        target_tokens: target,
        size_weight: 1000,
        overhead,
        fill_and_cut: true,
    };
    let request = ProjectChunksRequest {
        graph: answer.graph.to_vec(),
        include_strategy_matrix: true,
        strategy_budgets: vec![budget],
        ..Default::default()
    };
    let mut client = AnalysisServiceClient::connect(at.to_owned()).await.unwrap();
    let matrix = client.project_chunks(request).await.unwrap().into_inner().strategy_matrix.unwrap();
    matrix.strategies.into_iter().find(|s| s.name == "mine").unwrap().fill_and_cut.unwrap()
}

/// The program's printout for `text` at `max`, on the tiny model.
async fn printed(at: &str, text: &[&str], max: u32) -> String {
    let max = max.to_string();
    let mut pairs = vec![("server", at), ("model", "tiny-bert"), ("max-tokens", max.as_str())];
    pairs.extend(text.iter().map(|t| ("text", *t)));
    cuts::run(&Settings::of(&pairs)).await.unwrap()
}

#[tokio::test]
async fn cuts_prints_the_greedy_chunks_and_the_servers_with_their_costs() {
    let (server, at) = served().await;
    let answer = analyzed(&at, &TEXT, 24).await;
    let r = read(answer.typed.as_ref().unwrap());
    // The tiny model's chunks carry 2 tokens besides their sentences.
    let (s, e, t, _, _) = r.chunks[0];
    assert_eq!(t - r.run(s, e), 2);
    // Budgets that split the sample differently, up to the model's window of 62.
    let mut seen = Vec::new();
    for max in [12, 16, 24, 40, 62] {
        let out = printed(&at, &TEXT, max).await;
        assert_eq!(out, expected(&at, &TEXT, max).await, "at {max}:\n{out}");
        seen.push(out);
    }
    seen.dedup();
    assert!(seen.len() > 2, "the budgets above all print the same");
    // With no budget: 64, as the lesson's, which is past the tiny model's
    // window, and the server says so in its own words.
    let mut pairs = vec![("server", at.as_str()), ("model", "tiny-bert")];
    pairs.extend(TEXT.map(|t| ("text", t)));
    let why = cuts::run(&Settings::of(&pairs)).await.unwrap_err().to_string();
    assert!(why.contains("chunk_budget.max_tokens 64 is over the 62 tokens"), "{why}");

    // One sentence: one chunk both ways.
    let one = printed(&at, &["The train left at nine."], 24).await;
    assert_eq!(one, expected(&at, &["The train left at nine."], 24).await);
    assert!(one.contains("1 sentence, ") && one.contains("\n    1          1"), "{one}");

    // A sentence longer than the budget is a chunk of its own, marked.
    let long = ["He paid for the elephant with a heavy bag of banknotes from the Bank of England. It walked."];
    let over = printed(&at, &long, 8).await;
    assert_eq!(over, expected(&at, &long, 8).await);
    assert!(over.contains(" over\n"), "{over}");

    // Two top-level sections: the server's chunks with their costs whole.
    let sections =
        ["# Ships", "The steamer left Suez. It sailed to Bombay.", "# Trains", "The train ran. It was late."];
    let both = printed(&at, &sections, 40).await;
    assert_eq!(both, expected(&at, &sections, 40).await);
    assert!(both.ends_with("\ngreedy chunking is not shown for a text with sections\n"), "{both}");
    assert!(both.contains("chunk  sentences  tokens  cost\n"), "{both}");

    let unknown = cuts::run(&Settings::of(&[("server", &at), ("model", "nobody"), ("text", "A ship.")])).await;
    let why = unknown.unwrap_err().to_string();
    assert!(why.contains("nobody"), "{why}");
    server.stop().await;
}

/// Every refusal comes before any call: no server is at this address.
#[tokio::test]
async fn cuts_refuses_what_its_block_refuses_before_it_calls() {
    let nowhere = ("server", "http://127.0.0.1:9");
    let refused = async |pairs: &[(&str, &str)]| cuts::run(&Settings::of(pairs)).await.unwrap_err().to_string();
    assert_eq!(refused(&[nowhere]).await, "the block has no text: give one or more --text 'paragraph'");
    assert_eq!(
        refused(&[nowhere, ("text", "A ship."), ("budget", "8")]).await,
        "--budget is not a setting of this block: it takes --max-tokens, --model, --text, --server"
    );
    for bad in ["0", "-3", "1.5", "many", "99999999999"] {
        assert_eq!(
            refused(&[nowhere, ("text", "A ship."), ("max-tokens", bad)]).await,
            format!("--max-tokens `{bad}` is not a whole number of at least 1: it is the most tokens a chunk holds")
        );
    }
    assert_eq!(
        refused(&[nowhere, ("text", "A ship."), ("model", "a"), ("model", "b")]).await,
        "--model is given twice: this block takes it once"
    );
}

/// The lesson's printout, from the program's own table.
#[test]
fn the_table_lines_up_and_widens_for_a_wide_number() {
    let row = |cells: [&str; 6]| cells.map(str::to_owned).to_vec();
    let head = ["chunk", "sentences", "tokens", "boundary", "penalty", "cost"];
    let rows = [
        row(["1", "1-4", "60", "400", "765", "1165"]),
        row(["2", "5-8", "50", "400", "316", "716"]),
        row(["3", "9-12", "45", "400", "165", "565"]),
        row(["4", "13-17", "58", "0", "660", "660"]),
    ];
    assert_eq!(
        cuts::table(&head, &rows),
        "chunk  sentences  tokens  boundary  penalty  cost\n\
         \x20   1        1-4      60       400      765  1165\n\
         \x20   2        5-8      50       400      316   716\n\
         \x20   3       9-12      45       400      165   565\n\
         \x20   4      13-17      58         0      660   660\n"
    );
    // An eight-figure cost widens its column; ` over` hangs past it.
    let rows = [row(["1", "1", "90", "1000", "12345678", "12346678 over"]), row(["2", "2-3", "7", "0", "4", "4"])];
    assert_eq!(
        cuts::table(&head, &rows),
        "chunk  sentences  tokens  boundary   penalty      cost\n\
         \x20   1          1      90      1000  12345678  12346678 over\n\
         \x20   2        2-3       7         0         4         4\n"
    );
}

/// A `fill_and_cut` plan that splits where no sentence starts is refused,
/// not read onto the wrong sentence.
#[test]
fn a_plan_is_read_onto_the_sentences_it_starts() {
    let doc = cuts::Doc { starts: vec![0, 10, 20], boundary: vec![400, 1000, 1000], ..cuts::Doc::default() };
    let plan = ChunkPlanProto {
        cut_starts: vec![0, 20],
        chunk_tokens: vec![9, 70],
        chunk_costs: vec![1400, 30],
        ..Default::default()
    };
    let chunks = doc.plan(&plan, 64).unwrap();
    assert_eq!((chunks[0].start, chunks[0].end, chunks[0].over), (0, 2, false));
    assert_eq!((chunks[1].start, chunks[1].end, chunks[1].over), (2, 3, true));
    assert_eq!((chunks[0].sentences(), chunks[1].sentences()), ("1-2".to_owned(), "3".to_owned()));
    let off = ChunkPlanProto { cut_starts: vec![0, 15], ..plan.clone() };
    assert_eq!(doc.plan(&off, 64).unwrap_err(), "the fill_and_cut plan splits at 15, where no sentence starts");
    let short = ChunkPlanProto { chunk_costs: vec![1], ..plan };
    assert_eq!(doc.plan(&short, 64).unwrap_err(), "the columns of the fill_and_cut plan differ in length");
}
