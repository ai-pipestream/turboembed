//! The `tiers` and `trips` examples, run against real servers in this
//! process: the test model under two names, whose copies give the same
//! vectors, what the programs refuse, and, when the lesson's bundle is
//! on this machine, the numbers of the lesson. The speeds the lesson
//! quotes are held to the records they come from. No test measures a
//! time or expects one.

use std::path::{Path, PathBuf};

use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;
use turbo_manual_examples::copies::{Served, degrees_of};

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/tiers.rs"]
mod tiers;
#[allow(dead_code)]
#[path = "../../../manual/examples/trips.rs"]
mod trips;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A server with the models as `--model` takes them, and its address.
async fn serving(models: &[String]) -> (Server, String) {
    let models = models.iter().map(|spec| ModelConfig::parse(spec).unwrap()).collect();
    let listen = "127.0.0.1:0".parse().unwrap();
    let server = Server::start(listen, models, DEFAULT_MAX_MESSAGE_BYTES, Serve::default()).await.unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    (server, at)
}

/// The test model under two names on the CPU.
async fn twice() -> (Server, String) {
    let bundle = root().join("testdata/tiny-bert-bundle");
    serving(&["one", "two"].map(|name| format!("name={name},bundle={},device=cpu,sessions=1", bundle.display()))).await
}

fn lesson() -> String {
    std::fs::read_to_string(root().join("manual/devices/precision-and-devices.md")).unwrap()
}

/// The lesson says `sentence`, whatever its line breaks.
fn says(sentence: &str) {
    let flat = lesson().split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(flat.contains(sentence), "the lesson no longer says: {sentence}");
}

/// The settings of the lesson's first block of `kind`, `tiers` or `trips`.
fn block(kind: &str) -> Vec<(String, String)> {
    let page = lesson();
    let (_, block) = page.split_once(&format!("```turbo run {kind}\n")).expect("the block");
    let lines = block.lines().take_while(|line| *line != "```").filter_map(|line| line.split_once(": "));
    let settings = lines.filter(|(key, _)| !["caption", "image"].contains(key));
    settings.map(|(key, value)| (key.to_owned(), value.to_owned())).collect()
}

/// What the lesson says the program `name` prints.
fn printout(name: &str) -> String {
    let page = lesson();
    let mark = format!("[{name} program](../examples/{name}.rs)");
    let (_, after) = page.split_once(&mark).expect("the program");
    let (_, printed) = after.split_once("```text\n").expect("the printout");
    printed.split("```").next().unwrap().to_owned()
}

async fn run_tiers(at: &str, pairs: &[(&str, &str)]) -> Result<String, String> {
    tiers::run(&Settings::of(&[&[("server", at)], pairs].concat())).await.map_err(|why| why.to_string())
}

async fn run_trips(at: &str, pairs: &[(&str, &str)]) -> Result<String, String> {
    trips::run(&Settings::of(&[&[("server", at)], pairs].concat())).await.map_err(|why| why.to_string())
}

#[tokio::test]
async fn two_copies_in_one_type_give_the_same_vectors_and_the_sentences_differ_alike_in_both() {
    let (server, at) = twice().await;
    let sentences = [("text", "The cat sat on the mat."), ("other", "Interest rates rose again in March.")];
    let out = run_tiers(&at, &[&[("models", "one, two")][..], &sentences].concat()).await.unwrap();
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[..2], ["one: CPU, float32", "two: CPU, float32"], "{out}");
    assert_eq!(lines[3], "The first sentence, each copy against one");
    let cells = |line: &str| line.split_whitespace().map(str::to_owned).collect::<Vec<_>>();
    assert_eq!(cells(lines[5]), ["one", "1.000000", "0°"]);
    assert_eq!(cells(lines[6]), ["two", "1.000000", "0°"]);
    assert_eq!(lines[8], "The second sentence against the first, both from the same copy");
    let [first, second] = [cells(lines[10]), cells(lines[11])];
    assert_eq!((first[0].as_str(), second[0].as_str()), ("one", "two"));
    assert_eq!(first[1..], second[1..]);
    let degrees: f64 = first[2].trim_end_matches('°').parse().unwrap();
    assert!(degrees > 0.0, "{out}");
    // A copy may be compared with itself under its own name only once.
    let twice = run_tiers(&at, &[&[("models", "one, one")][..], &sentences].concat()).await.unwrap_err();
    assert_eq!(twice, "--models has one twice");
    server.stop().await;
}

#[tokio::test]
async fn every_round_trip_is_counted_and_the_warm_up_is_not() {
    let (server, at) = twice().await;
    let asked = [("models", "one, two"), ("text", "The cat sat on the mat.")];
    let out = run_trips(&at, &[&asked[..], &[("rounds", "3")]].concat()).await.unwrap();
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[..2], ["one: CPU, float32", "two: CPU, float32"], "{out}");
    assert_eq!(lines[3], "3 rounds, one call to each copy in a round");
    assert_eq!(
        lines[4].split("  ").map(str::trim).filter(|h| !h.is_empty()).collect::<Vec<_>>(),
        ["copy", "median", "shortest", "longest", "back before one"]
    );
    assert!(lines[5].starts_with("one ") && lines[6].starts_with("two "), "{out}");
    assert!(lines[6].ends_with(" of 3"), "{out}");
    // Three rounds can never tell two copies apart: a coin lands three times on one side in one of four tries.
    let last = lines.last().unwrap();
    assert!(last.contains("A tossed coin can do that too") || last.contains("took the same time in all"), "{out}");
    // Left out, there are twenty.
    let out = run_trips(&at, &asked).await.unwrap();
    assert!(out.contains("\n20 rounds, one call to each copy in a round\n"), "{out}");
    server.stop().await;
}

#[tokio::test]
async fn what_the_programs_cannot_do_is_a_sentence_that_says_why() {
    let (server, at) = twice().await;
    let tiers = |pairs: &'static [(&str, &str)]| {
        let at = at.clone();
        async move { run_tiers(&at, pairs).await.unwrap_err() }
    };
    let trips = |pairs: &'static [(&str, &str)]| {
        let at = at.clone();
        async move { run_trips(&at, pairs).await.unwrap_err() }
    };
    let (first, second) = ("there is no first sentence: give --text", "there is no second sentence: give --other");
    assert!(tiers(&[("models", "one, two"), ("other", "b")]).await.starts_with(first));
    assert!(tiers(&[("models", "one, two"), ("text", "a")]).await.starts_with(second));
    assert_eq!(
        tiers(&[("models", "one, three, four"), ("text", "a"), ("other", "b")]).await,
        "the server has no embedding model under the name three or four"
    );
    // This test is built for the CPU, so a block that needs a GPU says so before it looks for its names.
    assert_eq!(
        tiers(&[("models", "gpu, gpu-fast"), ("text", "a"), ("other", "b"), ("device", "gpu")]).await,
        "this server is built for the CPU alone"
    );
    assert_eq!(
        trips(&[("models", "one, two"), ("text", "a"), ("device", "npu")]).await,
        "--device is npu, and the only one a block can ask for is gpu"
    );
    assert!(trips(&[("models", "one, two")]).await.starts_with("there is no sentence: give --text"));
    assert_eq!(
        trips(&[("models", "one, two"), ("text", "a"), ("rounds", "41")]).await,
        "--rounds is 41, and a run has at most 40"
    );
    assert!(trips(&[("models", "one, two"), ("text", "a"), ("rounds", "0")]).await.contains("at least 1"));
    // The tier is the served name's, and no setting of a call.
    let precision = &[("models", "one, two"), ("text", "a"), ("other", "b"), ("precision", "PRECISION_FASTEST")];
    assert!(tiers(precision).await.starts_with("--precision is not a setting of this block"));
    server.stop().await;
}

/// The lesson's first command against its own two copies: the whole
/// printout.
#[tokio::test]
async fn the_lessons_two_copies_are_as_far_apart_as_it_says() {
    let folder =
        std::env::var_os("TURBO_E2E_LESSON_BUNDLES").map_or_else(|| root().join(".lessons/bundles"), PathBuf::from);
    let bundle = folder.join("potion-base-8M");
    if !bundle.join("manifest.json").is_file() {
        eprintln!("skipped: no potion-base-8M bundle in {}; set TURBO_E2E_LESSON_BUNDLES", folder.display());
        return;
    }
    let bundle = turbo_pins::require(bundle);
    let (server, at) = serving(&[
        format!("name=potion-base-8M,bundle={},device=cpu,sessions=2", bundle.display()),
        format!(
            "name=potion-base-8M-fast,bundle={},device=cpu,sessions=2,precision=PRECISION_FASTEST",
            bundle.display()
        ),
    ])
    .await;
    let asked = block("tiers");
    let pairs: Vec<(&str, &str)> = asked.iter().map(|(key, value)| (key.as_str(), value.as_str())).collect();
    let out = run_tiers(&at, &pairs).await.unwrap();
    assert_eq!(out, printout("tiers"));
    server.stop().await;
}

/// The lesson's second printout is of one run, whose times no test can
/// repeat. What follows from them does not depend on the machine.
#[test]
fn the_lessons_round_trips_add_up() {
    let printed = printout("trips");
    let lines: Vec<&str> = printed.lines().collect();
    let ms = |cell: &str| cell.trim_end_matches(" ms").parse::<f64>().unwrap();
    let row = |line: &str| line.split("  ").map(str::trim).filter(|c| !c.is_empty()).map(str::to_owned).collect();
    let [first, second]: [Vec<String>; 2] = [row(lines[5]), row(lines[6])];
    for copy in [&first, &second] {
        assert!(
            ms(&copy[2]) <= ms(&copy[1]) && ms(&copy[1]) <= ms(&copy[3]),
            "the median is between the two: {copy:?}"
        );
    }
    let before: usize = second[4].trim_end_matches(" of 20").parse().unwrap();
    // The program's own words for a run with as many rounds won.
    let faster: Vec<f64> = (0..20).map(|round| if round < before { 1.0 } else { 3.0 }).collect();
    let verdict = trips::verdict("potion-base-8M", "potion-base-8M-fast", &[2.0; 20], &faster);
    assert_eq!(lines.last().unwrap(), &verdict);
}

#[test]
fn every_round_starts_with_the_next_copy() {
    let order = [0, 1, 2, 3].map(|round| trips::turns(round, 3).collect::<Vec<_>>());
    assert_eq!(order, [[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 1, 2]]);
}

#[test]
fn a_verdict_needs_more_rounds_than_a_coin_would_win() {
    says("With 20 rounds and no ties the page calls it a difference when one copy wins at least 15.");
    says("A coin comes out that one-sided about once in 24 tries");
    assert!((1.0 / trips::chance(20, 15) - 24.0).abs() < 0.5);
    assert!(trips::chance(20, 15) <= 0.05 && trips::chance(20, 14) > 0.05);
    assert_eq!(trips::chance(20, 15), trips::chance(20, 5));
    assert_eq!((trips::chance(20, 10), trips::chance(1, 1), trips::chance(3, 0)), (1.0, 1.0, 0.25));

    // The copy's times against a first copy that always takes 2 ms.
    let said = |ms: &[f64]| trips::verdict("a", "b", &vec![2.0; ms.len()], ms);
    let rounds =
        |before: usize, after: usize, same: usize| [vec![1.0; before], vec![3.0; after], vec![2.0; same]].concat();
    let (sure, coin) = (
        "A tossed coin hardly ever does that.",
        "A tossed coin can do that too, so these round trips don't tell the two copies apart.",
    );
    assert_eq!(said(&rounds(20, 0, 0)), format!("b was back before a in all 20 rounds. {sure}"));
    assert_eq!(said(&rounds(15, 5, 0)), format!("b was back before a in 15 of 20 rounds. {sure}"));
    assert_eq!(said(&rounds(14, 6, 0)), format!("b was back before a in 14 of 20 rounds. {coin}"));
    assert_eq!(said(&rounds(5, 15, 0)), format!("b was back after a in 15 of 20 rounds. {sure}"));
    assert_eq!(
        said(&rounds(8, 11, 1)),
        format!(
            "b was back before a in 8 of 20 rounds, and in 1 they took the same time. The sign test counts 19 rounds. {coin}"
        )
    );
    assert_eq!(trips::chance(6, 6), 2.0 / 64.0);
    assert_eq!(
        said(&rounds(6, 0, 14)),
        format!(
            "b was back before a in 6 of 20 rounds, and in 14 they took the same time. The sign test counts 6 rounds. {sure}"
        )
    );
    assert_eq!(
        said(&rounds(0, 0, 20)),
        "b and a took the same time in all 20 rounds, as far as this program's clock can tell. No round had a winner."
    );
    assert_eq!((trips::median(&[3.0, 1.0, 2.0]), trips::median(&[4.0, 1.0, 2.0, 3.0])), (2.0, 2.5));
}

#[test]
fn a_report_has_a_line_for_every_copy_after_the_first() {
    let copy = |name: &str, on, computes| Served { name: name.into(), on, computes };
    let copies = [copy("cpu", "CPU", "float32"), copy("gpu", "GPU", "float32"), copy("gpu-fast", "GPU", "float16")];
    let ms = [vec![60.0, 62.0, 61.0, 63.0, 64.0, 65.0], vec![8.0; 6], vec![7.96, 0.994, 0.5, 4.0, 4.0, 4.0]];
    let want = "\
6 rounds, one call to each copy in a round
copy      median  shortest  longest  back before cpu
cpu        62 ms     60 ms    65 ms
gpu       8.0 ms    8.0 ms   8.0 ms           6 of 6
gpu-fast  4.0 ms   0.50 ms   8.0 ms           6 of 6

gpu was back before cpu in all 6 rounds. A tossed coin hardly ever does that.

gpu-fast was back before cpu in all 6 rounds. A tossed coin hardly ever does that.
";
    assert_eq!(trips::report(&copies, &ms), want);
}

/// What the lesson says of the bounds that the project's tests ask for.
#[test]
fn the_bounds_are_the_angles_that_the_lesson_says() {
    let angle = |cosine: f64| degrees_of(cosine.acos().to_degrees());
    says("of at least 0.999 between its vectors and those of the original model. That's an angle of 2.56°.");
    assert_eq!(angle(0.999), "2.56°");
    says("at least 0.9999, an angle of 0.81°");
    assert_eq!(angle(0.9999), "0.81°");
    says("and those of the original model is 0.999997, an angle of 0.14°.");
    assert_eq!(angle(0.999997), "0.14°");
    let bounds = std::fs::read_to_string(root().join("docs/conformance.md")).unwrap();
    assert!(bounds.contains("| F32 | 0.9999 |") && bounds.contains("| F16, BF16 | 0.999 |"));
}

/// The lesson's table of GPUs has the names that the server is built
/// with and that `device=` takes, and its command has three of them to
/// replace.
#[test]
fn the_names_in_the_table_of_gpus_are_the_servers() {
    let manifest = std::fs::read_to_string(root().join("server/Cargo.toml")).unwrap();
    let page = lesson();
    for name in ["cuda", "metal", "levelzero"] {
        assert!(page.contains(&format!("| `{name}` |")), "the table has no {name}");
        assert!(manifest.contains(&format!("\n{name} = [")), "the server has no feature {name}");
        ModelConfig::parse(&format!("name=a,bundle=b,device={name},sessions=1")).unwrap();
    }
    says("replace `cuda` with its name from the table, in all three places.");
    let (_, command) = page.split_once("cargo run --release -p turbo-kserve --features cuda ").expect("the command");
    assert_eq!(command.split("```").next().unwrap().matches("cuda").count(), 2);
}

/// The two commands that measure without a server have only options
/// that `turbo-bench` reads, and each puts its record into a new folder:
/// the tool never replaces one, so a second run would end in an error.
#[test]
fn the_measuring_commands_are_ones_that_turbo_bench_takes() {
    let page = lesson();
    let bench = |file: &str| std::fs::read_to_string(root().join("bench/src").join(file)).unwrap();
    for (command, reads) in [("static", bench("static_cmd.rs")), ("record", bench("main.rs"))] {
        let (_, after) = page.split_once(&format!("-- {command} \\\n")).expect("the command");
        let command = after.split("```").next().unwrap();
        for option in command.split_whitespace().filter(|word| word.starts_with("--")) {
            assert!(reads.contains(&format!("\"{option}\"")), "turbo-bench does not read {option}: {command}");
        }
        assert!(command.contains("--out \"$(mktemp -d)\""), "{command}");
    }
    says("write `--no-mlx` for Metal or `--no-openvino` for Level Zero in place of `--no-tensorrt`.");
    let compared = bench("lib.rs");
    for (devices, with) in [("\"cuda\"", "tensorrt"), ("\"metal\"", "mlx"), ("\"levelzero\" | \"npu\"", "openvino")] {
        assert!(compared.contains(&format!("{devices} => &[tei::NAME, {with}::NAME]")), "{devices} and {with}");
    }
}

/// The median time of a benchmark record, and its lowest cosine: the
/// newest record whose name starts with `cell`.
fn record(cell: &str) -> (f64, f64) {
    let folder = root().join("benchmarks/records");
    let names = std::fs::read_dir(&folder).unwrap().map(|entry| entry.unwrap().path());
    let mut found: Vec<PathBuf> =
        names.filter(|path| path.file_name().unwrap().to_str().unwrap().starts_with(cell)).collect();
    assert_eq!(found.len(), 1, "one record of {cell}: {found:?}");
    let text = std::fs::read_to_string(found.remove(0)).unwrap();
    let value = |after: &str, key: &str| {
        let (_, part) = text.split_once(after).unwrap();
        let (_, number) = part.split_once(key).unwrap();
        number.split([',', '\n']).next().unwrap().trim().parse::<f64>().unwrap()
    };
    let (batch, length) = (value("\"rows\"", "\"batch\": "), value("\"rows\"", "\"seq\": "));
    assert_eq!((batch, length, value("\"timing\"", "\"iterations\": ")), (32.0, 256.0, 200.0), "{cell}");
    (value("\"timing\"", "\"p50_ms\": "), value("\"conformance\"", "\"min_cosine\": "))
}

#[test]
fn the_speeds_the_lesson_quotes_are_those_of_the_records() {
    says("with 32 texts of 256 tokens in one call. Each is the median of 200 runs:");
    let (cpu, _) = record("x86-64-4d6f19dd.cpu.embed.model-dense.all-minilm-l6-v2-");
    let (gpu, _) = record("rtx4080super.cuda.embed.model-dense.all-minilm-l6-v2-");
    let (half, cosine) = record("rtx4080super.cuda.embed.fastest-dense.all-minilm-l6-v2-");
    let page = lesson();
    for row in [
        format!("| AMD Ryzen 9 9950X, 8 of its 16 cores | float32 | {cpu:.1} ms |"),
        format!("| NVIDIA RTX 4080 SUPER | float32 | {gpu:.1} ms |"),
        format!("| NVIDIA RTX 4080 SUPER | float16 | {half:.1} ms |"),
    ] {
        assert!(page.contains(&row), "the lesson's table has no row {row}");
    }
    says(&format!(
        "The GPU is {:.0} times as fast as the 8 cores, and with float16 it's {:.0} times as fast again.",
        cpu / gpu,
        gpu / half
    ));
    // Each core runs two threads, and the record was made with 16.
    let cores = std::fs::read_to_string(root().join("docs/cpu.md")).unwrap();
    assert!(cores.contains("16 threads (`--cpus 8-15,24-31`"));
    says("and five sixths of the time for `all-MiniLM-L6-v2` on our GPU");
    assert_eq!(((1.0 - half / gpu) * 6.0).round(), 5.0);
    assert_eq!(format!("{cosine:.6}"), "0.999997");

    // The static models, from the table in docs/static.md.
    let speeds = std::fs::read_to_string(root().join("docs/static.md")).unwrap();
    let (_, table) = speeds.split_once("Texts a second on `t60`, one text a call:").unwrap();
    for name in ["potion-base-8M", "potion-code-16M"] {
        let row = table.lines().find(|line| line.starts_with(&format!("| {name} |"))).unwrap();
        let cells: Vec<&str> = row.split('|').map(str::trim).collect();
        let whole = |cell: &str| format!("{},000 texts a second", cell.strip_suffix('k').unwrap());
        let want = format!("| `{name}` | {} | {} |", whole(cells[2]), whole(cells[3]));
        assert!(page.contains(&want), "the lesson's table has no row {want}");
    }
    says("For `potion-code-16M`, int8 is 27% faster.");
    assert_eq!((333.0f64 / 262.0 * 100.0 - 100.0).round(), 27.0);
    says("a text takes 2.7 microseconds with float32 and 2.8 with int8.");
    assert_eq!([374.0, 362.0].map(|k| format!("{:.1}", 1000.0 / k)), ["2.7", "2.8"]);
}
