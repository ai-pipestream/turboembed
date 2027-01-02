//! The `recall` example, run against a real server in this process that
//! serves the tiny test model under the lesson's model name: the sizes,
//! which hold for any vectors of that width, the rules that every recall
//! obeys, and the refusals. The lesson's own numbers need its model, and
//! the browser tests hold them
//! (`demo/web/e2e/learn-quantization-numbers.test.ts`).

use std::path::{Path, PathBuf};

use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;
use turbo_manual_examples::book::{Forms, Model, Ranges, evenly, sentences};

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/recall.rs"]
mod recall;

use recall::{Found, hamming, nearest, recall as share, report, rescored, search, sizes};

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

/// The lesson's `turbo run recall` block as settings, and what the lesson says the program prints for it.
fn lesson() -> (Vec<(String, String)>, String) {
    let page = std::fs::read_to_string(root().join("manual/vectors/quantization.md")).unwrap();
    let (_, block) = page.split_once("```turbo run recall\n").expect("a recall block");
    let lines = block.lines().take_while(|line| *line != "```").filter_map(|line| line.split_once(": "));
    let settings = lines.filter(|(key, _)| !["caption", "image"].contains(key));
    let (_, after) = page.split_once("[recall program](../examples/recall.rs) searches").expect("the program");
    let (_, printed) = after.split_once("```text\n").expect("the printout");
    let settings = settings.map(|(key, value)| (key.to_owned(), value.to_owned())).collect();
    (settings, printed.split("```").next().unwrap().to_owned())
}

async fn refused(pairs: &[(&str, &str)]) -> String {
    recall::run(&Settings::of(pairs)).await.unwrap_err().to_string()
}

#[tokio::test]
async fn the_lessons_command_prints_the_sizes_and_a_row_for_every_query() {
    let (server, at) = served().await;
    let (block, lesson) = lesson();
    let mut pairs: Vec<(&str, &str)> = block.iter().map(|(key, value)| (key.as_str(), value.as_str())).collect();
    pairs.push(("server", &at));
    let out = recall::run(&Settings::of(&pairs)).await.unwrap();
    // The lesson's printout, part by part. This model's vectors have 32
    // numbers and the lesson's have 256, so each size is an eighth.
    let parts = |text: &str| text.trim_end().split("\n\n").map(str::to_owned).collect::<Vec<_>>();
    let (got, want) = (parts(&out), parts(&lesson));
    assert_eq!((got.len(), want.len()), (4, 4), "{out}");
    assert_eq!(got[0], want[0].replace("256 dimensions", "32 dimensions"));
    let table = "         bytes a vector  bytes in all\n\
                 float32             128       178,304\n\
                 int8                 32        44,576\n\
                 binary                4         5,572";
    assert_eq!(got[1], table);
    // This test bundle has a shorter token limit than Potion.
    let warning =
        "Some sentences or queries were cut to the model's token limit. The search compares only the parts that fit.";
    assert_eq!(got[2], format!("{warning}\n{}", want[2]));
    let queries = |part: &str| part.lines().map(|line| line[line.len().min(23)..].to_owned()).collect::<Vec<_>>();
    assert_eq!(queries(&got[3]), queries(&want[3]), "the queries in their order, then the average");
    // Each average is that of its column.
    let numbers = |line: &str| line.split_whitespace().take(3).map(|n| n.parse::<f64>().unwrap()).collect::<Vec<_>>();
    let rows: Vec<Vec<f64>> = got[3].lines().skip(1).map(numbers).collect();
    let (average, rows) = rows.split_last().unwrap();
    for (c, average) in average.iter().enumerate() {
        // Every recall is a tenth, so with five queries the average has two decimals and needs no rounding.
        let mean = rows.iter().map(|row| row[c]).sum::<f64>() / rows.len() as f64;
        assert!((average - mean).abs() < 1e-9, "column {c} of\n{out}");
    }
    server.stop().await;
}

#[tokio::test]
async fn more_candidates_never_find_less_and_the_whole_book_finds_everything() {
    let (server, at) = served().await;
    let model = Model::of(&Settings::of(&[("server", &at), ("model", "potion-base-8M")])).await.unwrap();
    // The model takes 64 texts in one call.
    assert_eq!(model, Model { server: at.clone(), name: "potion-base-8M".into(), per_call: 64 });
    let text = std::fs::read_to_string(turbo_manual_examples::samples::samples().join("constitution.txt")).unwrap();
    let book = sentences(&at, text).await.unwrap();
    let ranges = Ranges::of(&model.vectors(&evenly(&book, 100)).await.unwrap());
    let texts: Vec<&str> = book.iter().map(String::as_str).collect();
    let index = model.forms(&texts, &ranges).await.unwrap();
    let asked = model.forms(&["how a law is made", "who can be president"], &ranges).await.unwrap();
    assert_eq!((index.float32.len(), index.int8.len(), index.binary.len()), (book.len(), book.len(), book.len()));
    for q in 0..2 {
        let found = |candidates| search(&index, &asked, q, &ranges, candidates);
        // Ten candidates are the ten that binary answers with.
        assert_eq!(found(10).rescored, found(10).binary);
        let mut before = 0;
        for candidates in [10, 20, 40, 80, 160, book.len()] {
            let now = found(candidates);
            assert!(now.rescored >= before, "query {q}: {candidates} candidates find {}", now.rescored);
            assert_eq!((now.int8, now.binary), (found(10).int8, found(10).binary));
            before = now.rescored;
        }
        assert_eq!((before, found(10).wanted), (10, 10));
    }
    server.stop().await;
}

#[tokio::test]
async fn a_call_waits_while_every_session_of_the_model_is_in_use() {
    // One session, and four programs that each send it a dozen calls.
    let (server, at) = served().await;
    let pairs = [
        ("server", at.as_str()),
        ("model", "potion-base-8M"),
        ("sample", "constitution.txt"),
        ("query", "how a law is made"),
    ];
    let settings = Settings::of(&pairs);
    let runs =
        tokio::join!(recall::run(&settings), recall::run(&settings), recall::run(&settings), recall::run(&settings));
    let first = runs.0.unwrap();
    for other in [runs.1, runs.2, runs.3] {
        assert_eq!(other.unwrap(), first);
    }
    server.stop().await;
}

#[tokio::test]
async fn a_text_of_two_sentences_is_found_whole_and_one_query_has_no_average() {
    let (server, at) = served().await;
    let one = Settings::of(&[
        ("server", &at),
        ("model", "potion-base-8M"),
        ("sample", "company.txt"),
        ("query", "who made the phone"),
    ]);
    let out = recall::run(&one).await.unwrap();
    assert!(out.starts_with("company.txt: 2 sentences, vectors of 32 dimensions from potion-base-8M\n\n"), "{out}");
    let end = "\nrecall@2, with int8 calibrated on 2 sentences and 2 candidates for rescoring\n\n\
               int8  binary  rescored  query\n\
               1.00    1.00      1.00  who made the phone\n";
    assert!(out.contains("The whole text fits in the result list."));
    assert!(out.ends_with(end), "{out}");
    // A model that is not served is refused in the server's words.
    let why = refused(&[("server", &at), ("sample", "company.txt"), ("query", "a"), ("model", "nobody")]).await;
    assert!(why.contains("nobody"), "{why}");
    server.stop().await;
}

#[tokio::test]
async fn a_malformed_command_is_refused_before_any_call() {
    // No server is at this address, and none is asked.
    let base = [("server", "http://127.0.0.1:9"), ("query", "a cat")];
    let with = |more: &[(&'static str, &'static str)]| [&base[..], more].concat();
    let samples = "alice_in_wonderland.txt, around_the_world.md, company.txt, constitution.txt, flood_levy.txt, pride_and_prejudice.txt";
    assert_eq!(
        refused(&[base[0], ("sample", "company.txt")]).await,
        "the block has no query: give one or more --query 'text'"
    );
    assert_eq!(refused(&base).await, format!("the block has no sample: give --sample and one of {samples}"));
    assert_eq!(
        refused(&with(&[("sample", "moby_dick.txt")])).await,
        format!("--sample `moby_dick.txt` is not one of the sample texts: they are {samples}")
    );
    let sample = ("sample", "company.txt");
    assert_eq!(
        refused(&with(&[sample, ("calibrate", "0")])).await,
        "--calibrate `0` is not a whole number of at least 1: it is how many sentences int8 is calibrated on"
    );
    assert_eq!(
        refused(&with(&[sample, ("candidates", "all")])).await,
        "--candidates `all` is not a whole number of at least 1: it is how many sentences are rescored"
    );
    assert_eq!(
        refused(&with(&[sample, ("text", "a cat")])).await,
        "--text is not a setting of this block: it takes --calibrate, --candidates, --model, --query, --sample, --server"
    );
    assert_eq!(refused(&with(&[sample, sample])).await, "--sample is given twice: this block takes it once");
}

/// The code of `x` by the server's rule (`core/src/quantize.rs`).
fn code(x: f32, ranges: &Ranges, d: usize) -> i8 {
    (((x - ranges.low[d]) / ranges.step(d)).floor().clamp(0.0, 255.0) as i32 - 128) as i8
}

/// Ten rows point the way of the query and are shorter, and ten others
/// are nearly as long and point elsewhere. Compared as they are, the
/// codes put the second ten first, because a value of 0 has the code
/// -128 here.
#[test]
fn int8_codes_are_compared_by_the_values_they_stand_for() {
    let ranges = Ranges { low: vec![0.0, 0.0], high: vec![1.0, 1.0] };
    let forms = |rows: &[[f32; 2]]| Forms {
        truncated: 0,
        float32: rows.iter().map(|row| row.to_vec()).collect(),
        int8: rows.iter().map(|row| (0..2).map(|d| code(row[d], &ranges, d)).collect()).collect(),
        binary: rows.iter().map(|row| vec![u8::from(row[0] > 0.0) << 7 | u8::from(row[1] > 0.0) << 6]).collect(),
    };
    let (index, asked) = (forms(&[[[0.05, 1.0]; 10], [[0.0, 0.5]; 10]].concat()), forms(&[[0.0, 1.0]]));
    // 1.0 is the end of the range, and 32-bit division puts it into the last step, not past it.
    assert_eq!((index.int8[0].as_slice(), index.int8[10].as_slice()), (&[-116, 126][..], &[-128, -1][..]));
    let found = search(&index, &asked, 0, &ranges, 10);
    assert_eq!(found, Found { wanted: 10, int8: 10, binary: 10, rescored: 10 });
    let raw = |v: &[i8]| v.iter().map(|&c| f64::from(c)).collect::<Vec<_>>();
    let cosine = |i: usize| turbo_manual_examples::book::cosine(raw(&index.int8[i]), raw(&asked.int8[0]));
    assert!(cosine(0) > cosine(10), "{} against {}", cosine(0), cosine(10));
}

#[test]
fn an_order_keeps_equal_scores_as_they_come_and_rescoring_sorts_the_candidates_alone() {
    assert_eq!(nearest(&[0.2, 0.9, 0.2, 0.5]), [1, 3, 0, 2]);
    assert!(nearest(&[]).is_empty());
    let scores = [0.9, 0.1, 0.5, 0.5, 1.0];
    assert_eq!(rescored(&[1, 3, 2, 0, 4], 4, &scores), [0, 2, 3, 1], "the fifth is no candidate, however good");
    assert_eq!(rescored(&[1, 3], 40, &scores), [3, 1]);
}

#[test]
fn the_hamming_distance_counts_the_bits_that_differ() {
    assert_eq!(hamming(&[0b1010_0000, 0xff], &[0b0110_0000, 0xff]), 2);
    assert_eq!(hamming(&[0, 0], &[0xff, 0xff]), 16);
    assert_eq!(hamming(&[7], &[7]), 0);
}

#[test]
fn the_tables_have_the_bytes_and_the_shares() {
    let forms = Forms {
        truncated: 0,
        float32: vec![vec![0.0; 256]; 1393],
        int8: vec![vec![0; 256]; 1393],
        binary: vec![vec![0; 32]; 1393],
    };
    let (_, lesson) = lesson();
    assert!(lesson.contains(&format!("\n\n{}\n", sizes(&forms))), "{}", sizes(&forms));
    let of = |int8, binary, rescored| Found { wanted: 10, int8, binary, rescored };
    let found = [of(10, 6, 8), of(9, 5, 10)];
    let table = "int8  binary  rescored  query\n\
                 1.00    0.60      0.80  a deep hole\n\
                 0.90    0.50      1.00  a queen\n\
                 0.95    0.55      0.90  average\n";
    assert_eq!(report(&["a deep hole", "a queen"], &found), table);
}

#[test]
fn half_a_hundredth_of_recall_is_rounded_up_as_on_the_page() {
    // 21 of 40, the average of four queries, is 0.525, and formatting it as it is gives 0.53 or 0.52 by the last bit.
    assert_eq!([share(21, 40), share(39, 40), share(1, 40)], ["0.53", "0.98", "0.03"]);
    assert_eq!([share(0, 10), share(9, 10), share(10, 10), share(2, 3)], ["0.00", "0.90", "1.00", "0.67"]);
}

#[tokio::test]
async fn a_single_calibration_sentence_and_large_pool_are_named_as_used() {
    let (server, at) = served().await;
    let out = recall::run(&Settings::of(&[
        ("server", &at),
        ("model", "potion-base-8M"),
        ("sample", "company.txt"),
        ("query", "a\ncat"),
        ("candidates", "3000"),
        ("calibrate", "1"),
    ]))
    .await
    .unwrap();
    assert!(out.contains("One calibration sentence gives every int8 dimension a constant value."), "{out}");
    assert!(out.contains("calibrated on 1 sentence and 2 candidates"), "{out}");
    assert!(out.ends_with("a\\u{A}cat\n"), "{out}");
    server.stop().await;
}
