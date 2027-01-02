//! The `solve` example, run against a real server in this process: its
//! table held to the cost of every way to split the text, added up here
//! one by one, its check against the server's chunks, and its refusals.

use std::path::Path;

use turbo_chunker::{Budget, Lengths};
use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{AnalyzePipelineRequest, ChunkBudget, TypedDocumentResult, TypedResultOptions};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/solve.rs"]
mod solve;

/// A server with the tiny test model loaded, and its address. Its chunks
/// carry 2 tokens of their own and its window is 62 tokens.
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

/// The sentences' token counts, the boundary costs and the overhead, as
/// this test reads them from its own call.
struct Read {
    before: Vec<u32>,
    until: Vec<u32>,
    boundary: Vec<i64>,
    overhead: u32,
}

async fn read(at: &str, text: &[&str], max: u32) -> Read {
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
    let mut typed: Option<TypedDocumentResult> = None;
    while let Some(event) = stream.message().await.unwrap() {
        if let Some(Event::Complete(answer)) = event.event {
            typed = answer.typed;
        }
    }
    let typed = typed.unwrap();
    let layer = |id: &str| &typed.layers.iter().find(|l| l.id == id && l.instance.is_empty()).unwrap().annotations;
    let spans = |id: &str| -> Vec<(u32, u32)> {
        layer(id).iter().map(|a| (a.spans[0].start, a.spans.last().unwrap().end)).collect()
    };
    let subwords = spans("turbo:subwords");
    let mut r = Read { before: Vec::new(), until: Vec::new(), boundary: Vec::new(), overhead: 0 };
    for (s, e) in spans("turbo:sentences") {
        r.before.push(subwords.iter().filter(|w| w.1 <= s).count() as u32);
        r.until.push(subwords.iter().filter(|w| w.0 < e).count() as u32);
    }
    for a in layer("turbo:boundaries") {
        let Some(Value::Boundary(b)) = &a.value else { panic!("a boundary row") };
        r.boundary.push(i64::from(b.cost));
    }
    let first = layer("turbo:chunks").iter().find_map(|a| match &a.value {
        Some(Value::Chunk(c)) if c.level == 0 => Some(c.clone()),
        _ => None,
    });
    let first = first.unwrap();
    let (s, e) = (first.sentence_start as usize, first.sentence_end as usize);
    r.overhead = first.model_tokens - (r.until[e - 1] - r.before[s]);
    r
}

/// Every way to split the text from sentence `i` on, each chunk of more
/// than one sentence within the budget, as the ends of its chunks.
fn plans(i: usize, n: usize, fits: &dyn Fn(usize, usize) -> bool) -> Vec<Vec<usize>> {
    if i == n {
        return vec![Vec::new()];
    }
    let mut out = Vec::new();
    for j in i + 1..=n {
        if j > i + 1 && !fits(i, j) {
            break;
        }
        for mut rest in plans(j, n, fits) {
            rest.insert(0, j);
            out.push(rest);
        }
    }
    out
}

/// What the program should print, from the cost of every way to split the
/// text: the lowest from each start, the earliest ends winning a tie. Also
/// says whether any start had a tie for its best first end.
fn expected(r: &Read, max: u32) -> (String, bool) {
    let n = r.boundary.len();
    let target = (max / 2).max(1);
    let size = |i: usize, j: usize| r.until[j - 1] - r.before[i] + r.overhead;
    let fits = |i: usize, j: usize| size(i, j) <= max;
    let closing = |j: usize| if j < n { r.boundary[j - 1] } else { 0 };
    let penalty = |s: u32| {
        let (s, t) = (i64::from(s), i64::from(target));
        1000 * (s - t) * (s - t) / (t * t)
    };
    let cost = |i: usize, j: usize| closing(j) + penalty(size(i, j));
    let total = |from: usize, plan: &[usize]| {
        let mut at = from;
        plan.iter().map(|&j| std::mem::replace(&mut at, j)).zip(plan).map(|(i, &j)| cost(i, j)).sum::<i64>()
    };
    let mut tie = false;
    let mut rows = Vec::new();
    let mut best_from = vec![0i64; n + 1];
    let mut chosen = vec![Vec::new(); n + 1];
    let mut ways = vec![1u128; n + 1];
    let mut candidates = 0;
    for i in (0..n).rev() {
        let all = plans(i, n, &fits);
        ways[i] = all.len() as u128;
        let best = all.iter().map(|p| total(i, p)).min().unwrap();
        let lowest: Vec<&Vec<usize>> = all.iter().filter(|p| total(i, p) == best).collect();
        let plan = lowest.iter().min().unwrap();
        tie |= lowest.iter().any(|p| p[0] != plan[0]);
        let j = plan[0];
        let fit = (i + 1..=n).take_while(|&k| k == i + 1 || fits(i, k)).count();
        candidates += fit;
        let end = if j == n { "the end".to_owned() } else { format!("after {j}") };
        let (boundary, penalty) = (closing(j), penalty(size(i, j)));
        rows.push(
            [i + 1, fit]
                .map(|x| x.to_string())
                .into_iter()
                .chain([end])
                .chain([boundary, penalty, best - boundary - penalty, best].map(|x| x.to_string())),
        );
        best_from[i] = best;
        chosen[i] = (*plan).clone();
    }
    let head = ["from", "candidates", "best end", "boundary", "penalty", "rest", "total"];
    let rows: Vec<Vec<String>> = rows.into_iter().map(Iterator::collect).collect();
    let w: Vec<usize> =
        (0..7).map(|c| rows.iter().map(|r| r[c].len()).fold(head[c].len().max(4), usize::max)).collect();
    let tokens: u32 = (0..n).map(|i| size(i, i + 1) - r.overhead).sum();
    let plural = |n: usize, w: &str| if n == 1 { format!("1 {w}") } else { format!("{n} {w}s") };
    let limit = if (0..n).any(|i| size(i, i + 1) > max) {
        format!("budget {max} (long sentences stay whole)")
    } else {
        format!("at most {max} a chunk")
    };
    let mut out = format!(
        "tiny-bert: {}, {}, {limit}, target {target}\n\n",
        plural(n, "sentence"),
        plural(tokens as usize, "token")
    );
    for row in std::iter::once(head.map(str::to_owned).to_vec()).chain(rows) {
        let cells: Vec<String> = row.iter().zip(&w).map(|(c, w)| format!("{c:>w$}")).collect();
        out.push_str(&format!("{}\n", cells.join("  ")));
    }
    let splits: Vec<String> = chosen[0].iter().filter(|&&j| j < n).map(|j| j.to_string()).collect();
    if splits.is_empty() {
        out.push_str(&format!("\none chunk for the whole text: total {}\n", best_from[0]));
    } else {
        out.push_str(&format!("\nsplit after {}: total {}\n", splits.join(", "), best_from[0]));
    }
    out.push_str(&format!(
        "{}, {} to split the text\n",
        plural(candidates, "candidate chunk"),
        plural(ways[0] as usize, "way")
    ));
    (out, tie)
}

/// The program's printout for `text` at `max`, with the model left out.
async fn printed(at: &str, text: &[&str], max: u32) -> Result<String, String> {
    let max = max.to_string();
    let mut pairs = vec![("server", at), ("model", "tiny-bert"), ("max-tokens", max.as_str())];
    pairs.extend(text.iter().map(|t| ("text", *t)));
    solve::run(&Settings::of(&pairs)).await.map_err(|e| e.to_string())
}

#[tokio::test]
async fn solve_prints_the_lowest_cost_of_every_way_to_split_the_text() {
    let (server, at) = served().await;
    let mut seen = Vec::new();
    for max in [8, 12, 16, 24, 40, 62] {
        let r = read(&at, &TEXT, max).await;
        assert_eq!(r.overhead, 2, "the tiny model's chunks carry 2 tokens of their own");
        let out = printed(&at, &TEXT, max).await.unwrap();
        assert_eq!(out, expected(&r, max).0, "at {max}:\n{out}");
        seen.push(out.lines().rev().nth(1).unwrap().to_owned());
    }
    seen.dedup();
    assert!(seen.len() > 2, "the budgets above all split the same: {seen:?}");

    // One sentence: one entry, one chunk.
    let one = ["The train left at nine."];
    let out = printed(&at, &one, 24).await.unwrap();
    assert_eq!(out, expected(&read(&at, &one, 24).await, 24).0);
    assert!(
        out.contains("\none chunk for the whole text: total ")
            && out.ends_with("\n1 candidate chunk, 1 way to split the text\n"),
        "{out}"
    );

    // A sentence longer than the budget is a chunk of its own.
    let long = ["He paid for the elephant with a heavy bag of banknotes from the Bank of England. It walked."];
    let r = read(&at, &long, 8).await;
    assert!(r.until[0] - r.before[0] + r.overhead > 8, "the first sentence is over the budget");
    assert_eq!(printed(&at, &long, 8).await.unwrap(), expected(&r, 8).0);

    // Sentences alike in every way tie: the earliest end wins, as the table keeps it.
    let alike = ["The cat sat. The cat sat. The cat sat. The cat sat. The cat sat."];
    let mut tied = 0;
    for max in [6, 8, 10, 12, 14, 16, 20] {
        let r = read(&at, &alike, max).await;
        let (want, tie) = expected(&r, max);
        assert_eq!(printed(&at, &alike, max).await.unwrap(), want, "at {max}");
        tied += usize::from(tie);
    }
    assert!(tied > 0, "no budget above has a tie");

    // The server splits two top-level sections separately: there is no one table.
    let sections =
        ["# Ships", "The steamer left Suez. It sailed to Bombay.", "# Trains", "The train ran. It was late."];
    assert_eq!(printed(&at, &sections, 40).await.unwrap_err(), solve::SECTIONS);

    // The server's own refusals, in its words.
    let why = printed(&at, &["A ship."], 64).await.unwrap_err();
    assert!(why.contains("chunk_budget.max_tokens 64 is over the 62 tokens"), "{why}");
    let unknown = solve::run(&Settings::of(&[("server", &at), ("model", "nobody"), ("text", "A ship.")])).await;
    let why = unknown.unwrap_err().to_string();
    assert!(why.contains("nobody"), "{why}");
    server.stop().await;
}

/// Every refusal comes before any call: no server is at this address.
#[tokio::test]
async fn solve_refuses_what_its_block_refuses_before_it_calls() {
    let nowhere = ("server", "http://127.0.0.1:9");
    let refused = async |pairs: &[(&str, &str)]| solve::run(&Settings::of(pairs)).await.unwrap_err().to_string();
    assert_eq!(
        refused(&[nowhere, ("max-tokens", "8")]).await,
        "the block has no text: give one or more --text 'paragraph'"
    );
    assert_eq!(
        refused(&[nowhere, ("text", "A ship."), ("target", "8")]).await,
        "--target is not a setting of this block: it takes --max-tokens, --model, --text, --server"
    );
    for bad in ["0", "-1", "2.5", "sixty"] {
        assert_eq!(
            refused(&[nowhere, ("text", "A ship."), ("max-tokens", bad)]).await,
            format!("--max-tokens `{bad}` is not a whole number of at least 1: it is the most tokens a chunk holds")
        );
    }
    assert_eq!(
        refused(&[nowhere, ("text", "A ship."), ("max-tokens", "8"), ("max-tokens", "9")]).await,
        "--max-tokens is given twice: this block takes it once"
    );
    assert_eq!(
        refused(&[nowhere, ("text", "A ship."), ("model", "a"), ("model", "b")]).await,
        "--model is given twice: this block takes it once"
    );
}

/// The lesson's table at 64, from its token counts and boundary costs
/// alone: the program's `fill` and `print` give the block's printout line
/// for line.
#[test]
fn the_lessons_table_is_what_fill_prints_for_its_numbers() {
    let tokens = [15, 13, 16, 16, 7, 12, 14, 17, 7, 15, 13, 10, 8, 13, 14, 12, 11];
    let boundary: Vec<i32> = (1..=17).map(|i| if i % 4 == 0 && i < 16 { 400 } else { 1000 }).collect();
    let lengths = Lengths::of(&tokens).unwrap();
    let budget = Budget { max: 64, target: 32, size_weight: 1000, overhead: 0 };
    let table = solve::fill(&boundary, &lengths, budget);
    assert_eq!(
        solve::print(&table, 17),
        "from  candidates  best end  boundary  penalty  rest  total\n\
         \x20 17           1   the end         0      430     0    430\n\
         \x20 16           2   the end         0       79     0     79\n\
         \x20 15           3   the end         0       24     0     24\n\
         \x20 14           4   the end         0      316     0    316\n\
         \x20 13           5   the end         0      660     0    660\n\
         \x20 12           5  after 14      1000        0    24   1024\n\
         \x20 11           5  after 12       400       79   660   1139\n\
         \x20 10           5  after 12       400       35   660   1095\n\
         \x20  9           5  after 12       400      165   660   1225\n\
         \x20  8           5   after 8       400      219  1225   1844\n\
         \x20  7           4   after 8       400        0  1225   1625\n\
         \x20  6           4   after 8       400      118  1225   1743\n\
         \x20  5           5   after 8       400      316  1225   1941\n\
         \x20  4           4   after 4       400      250  1941   2591\n\
         \x20  3           4   after 4       400        0  1941   2341\n\
         \x20  2           5   after 4       400      165  1941   2506\n\
         \x20  1           4   after 4       400      765  1941   3106\n"
    );
    let walked: Vec<(usize, usize, i64)> = solve::walk(&table);
    assert_eq!(walked, [(0, 4, 1165), (4, 8, 716), (8, 12, 565), (12, 17, 660)]);
    assert_eq!(table.iter().map(|e| e.candidates).sum::<usize>(), 70);
    assert_eq!(table[0].ways, 47146);
}

/// Past a million million the count of ways is not printed as a number,
/// and it saturates instead of overflowing.
#[test]
fn the_count_of_ways_saturates() {
    // 200 sentences of one token, all within one chunk: 2^199 ways.
    let lengths = Lengths::of(&[1; 200]).unwrap();
    let budget = Budget { max: 1000, target: 500, size_weight: 1000, overhead: 0 };
    let table = solve::fill(&[1000; 200], &lengths, budget);
    assert_eq!(table[0].ways, u128::MAX);
    assert_eq!(table[199].ways, 1);
    assert_eq!(table[150].ways, 1 << 49);
    assert!(table[170].ways < solve::MANY && table[150].ways > solve::MANY);
}

#[test]
fn each_row_matches_the_optimizer_even_on_ties_and_long_sentences() {
    use turbo_chunker::{no_term, segment};
    let tokens = [9, 3, 5, 1, 11, 2, 2, 2];
    let lengths = Lengths::of(&tokens).unwrap();
    for boundary in [[0; 8], [400, 1000, 0, 0, 400, 0, 0, 0]] {
        for max in 1..=36 {
            for size_weight in [0, 1000] {
                let b = Budget { max, target: (max / 2).max(1), size_weight, overhead: 2 };
                let table = solve::fill(&boundary, &lengths, b);
                for (i, row) in table.iter().enumerate() {
                    let plan = segment(&boundary[i..], |s, e| lengths.run(i + s, i + e), b, no_term);
                    assert_eq!(row.end, i + plan[0].end);
                    assert_eq!(row.total, plan.iter().map(|c| c.cost).sum::<i128>());
                }
            }
        }
    }
}
