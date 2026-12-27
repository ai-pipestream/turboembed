//! The `stream` example, run against a real server in this process. The
//! order of events inside a stage and every time vary from run to run,
//! so these tests hold the stream's structure, read from the program's
//! own printed lines: every event once, in an order the stages allow,
//! and the counts the lesson states that do not depend on the model.

use std::path::{Path, PathBuf};

use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::{
    AnalysisLayerBatch, AnalysisStarted, AnalysisStepFailure, AnalyzeFailure, AnalyzePipelineRequest,
    CapabilitiesRequest, LayerInfo, ProcessingReceipt, ProcessingStatus,
};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/stream.rs"]
mod stream;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The model the lesson's block names.
const LESSON_MODEL: &str = "potion-base-8M";

/// A server with the tiny test model loaded, and its address. The tiny
/// model is also served under the lesson's model name, so that the
/// header line the program prints can be held to the lesson's whole;
/// only the counts that do not depend on the model are compared.
async fn served() -> (Server, String) {
    let bundle = root().join("testdata/tiny-bert-bundle");
    let models = ["tiny-bert", LESSON_MODEL]
        .map(|name| ModelConfig::parse(&format!("name={name},bundle={},device=cpu,sessions=1", bundle.display())))
        .map(Result::unwrap);
    let listen = "127.0.0.1:0".parse().unwrap();
    let server = Server::start(listen, models.into(), DEFAULT_MAX_MESSAGE_BYTES, Serve::default()).await.unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    (server, at)
}

/// The program's printout for `sample` with `extra` settings.
async fn printed(at: &str, sample: &str, extra: &[(&str, &str)]) -> String {
    let mut pairs = vec![("server", at), ("sample", sample)];
    pairs.extend_from_slice(extra);
    match stream::run(&Settings::of(&pairs)).await {
        Ok(out) => out,
        Err(why) => panic!("{sample} {extra:?}: {why}"),
    }
}

/// One event line as the program prints it, cut at its columns.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Line {
    ms: u128,
    sequence: u64,
    event: String,
    step: String,
    stage: Option<u32>,
    ran: Option<String>,
    wrote: String,
}

/// The headings line, as the program prints it.
fn heads() -> String {
    stream::row(&stream::HEADINGS.map(str::to_owned))
}

/// The event lines of a printout: the lines between the headings and the
/// blank line that closes them.
fn events(out: &str) -> Vec<Line> {
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[1], "", "{out}");
    assert_eq!(lines[2], "    ms   #  event         step                          stage  run ms  wrote", "{out}");
    assert_eq!(lines[2], heads());
    columns(&lines[3..])
}

/// Event lines up to the first blank one, each held to its columns: the
/// time, the number, the stage and the run time right-aligned, the event
/// and the step left-aligned, two spaces apart, with no spaces at the end.
fn columns(lines: &[&str]) -> Vec<Line> {
    let mut read = Vec::new();
    for line in lines.iter().take_while(|l| !l.is_empty()) {
        assert_eq!(line.trim_end(), *line, "a trailing space: {line:?}");
        let cell = |from: usize, to: usize| line.get(from..to.min(line.len())).unwrap_or("");
        let ms = cell(0, 6);
        assert_eq!(ms.len(), 6, "the time in {line:?}");
        let ms = ms.trim_start().parse().unwrap_or_else(|_| panic!("the time in {line:?}"));
        assert_eq!(&line[6..8], "  ", "{line:?}");
        let sequence = cell(8, 10).trim_start().parse().unwrap_or_else(|_| panic!("the number in {line:?}"));
        let event = cell(12, 24).trim_end().to_owned();
        let (mut step, mut stage, mut ran, mut wrote) = (cell(26, line.len()).to_owned(), None, None, String::new());
        if event == "layers_ready" || event == "step_failed" {
            step = cell(26, 54).trim_end().to_owned();
            assert!(!step.contains(' '), "{line:?}");
            stage = Some(cell(56, 61).trim_start().parse().unwrap_or_else(|_| panic!("the stage in {line:?}")));
            let time = cell(63, 69).trim_start();
            let decimals = time.split_once('.').map(|(_, d)| d.len());
            assert!(time.parse::<f64>().is_ok() && decimals == Some(1), "the run time in {line:?}");
            ran = Some(time.to_owned());
            wrote = cell(71, line.len()).to_owned();
        }
        read.push(Line { ms, sequence, event, step, stage, ran, wrote });
    }
    read
}

/// The steps of the profile `default-v1`, as `Capabilities` lists them.
async fn profile(at: &str) -> Vec<String> {
    let mut client = AnalysisServiceClient::connect(at.to_owned()).await.unwrap();
    let caps = client.capabilities(CapabilitiesRequest::default()).await.unwrap().into_inner();
    caps.profiles.into_iter().find(|p| p.name == "default-v1").expect("the profile default-v1").steps
}

/// What a whole stream must hold: sequence 1 to 12 with no gap, the plan
/// first, one `layers_ready` for each step of the plan, every step of
/// stage n after at least one of stage n - 1, then `complete` and the
/// receipt last. Returns each step's line, by step.
fn whole(out: &str, steps: &[String]) -> Vec<Line> {
    let read = events(out);
    let sequences: Vec<u64> = read.iter().map(|l| l.sequence).collect();
    assert_eq!(sequences, (1..=12).collect::<Vec<u64>>(), "{out}");
    assert_eq!((read[0].event.as_str(), read[0].step.as_str()), ("started", "9 steps"), "{out}");
    let ready = &read[1..10];
    assert!(ready.iter().all(|l| l.event == "layers_ready"), "{out}");
    let mut reported: Vec<&str> = ready.iter().map(|l| l.step.as_str()).collect();
    reported.sort_unstable();
    let mut planned: Vec<&str> = steps.iter().map(String::as_str).collect();
    planned.sort_unstable();
    assert_eq!(reported, planned, "one layers_ready for each step of the plan:\n{out}");
    for (k, line) in ready.iter().enumerate() {
        let stage = line.stage.unwrap();
        if stage > 0 {
            let before = ready[..k].iter().any(|l| l.stage == Some(stage - 1));
            assert!(before, "{} of stage {stage} came before any step of stage {}:\n{out}", line.step, stage - 1);
        }
    }
    assert_eq!(read[10].event, "complete", "{out}");
    assert!(read[10].step.starts_with("9 layers, a document of "), "{out}");
    assert_eq!((read[11].event.as_str(), read[11].step.as_str()), ("receipt", "COMPLETE, 9 of 9 steps ran"), "{out}");
    let last = out.lines().last().unwrap();
    let ms = last.strip_prefix("12 events in ").and_then(|rest| rest.strip_suffix(" ms"));
    assert!(ms.is_some_and(|ms| ms.parse::<u64>().is_ok()), "the last line: {last:?}");
    assert!(out.ends_with(" ms\n") && out.lines().rev().nth(1) == Some(""), "{out}");
    ready.to_vec()
}

/// A table of the lesson, by its heading row: each row's cells, with the
/// backticks and the outer bars taken off.
fn table(lesson: &str, heading: &str) -> Vec<Vec<String>> {
    let rows = lesson.lines().skip_while(|l| *l != heading).skip(2);
    let rows = rows.take_while(|l| l.starts_with('|'));
    rows.map(|l| l.trim_matches('|').split('|').map(|c| c.trim().replace('`', "")).collect()).collect()
}

fn lesson() -> String {
    std::fs::read_to_string(root().join("manual/document/streaming.md")).unwrap()
}

/// The layers the lesson's numbers hold and the model does not change.
const PLAIN: [&str; 5] = ["turbo:structure", "turbo:sentences", "turbo:tokens", "turbo:boundaries", "turbo:entities"];

#[tokio::test]
async fn stream_prints_every_event_of_a_whole_book_once_in_an_order_the_stages_allow() {
    let (server, at) = served().await;
    let steps = profile(&at).await;
    assert_eq!(steps.len(), 9, "{steps:?}");
    let out = printed(&at, "alice_in_wonderland.txt", &[("model", LESSON_MODEL)]).await;
    let first = out.lines().next().unwrap();
    assert_eq!(first, "sent alice_in_wonderland.txt: 170566 bytes, profile default-v1, model potion-base-8M");
    let ready = whole(&out, &steps);

    // The plan the program counted is the profile's, in its order.
    let mut client = AnalysisServiceClient::connect(at.clone()).await.unwrap();
    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text: "One sentence.".into(),
        profile: "default-v1".into(),
        model: "tiny-bert".into(),
        ..Default::default()
    };
    let mut answer = client.analyze_document_progressive(request).await.unwrap().into_inner();
    let Some(Event::Started(started)) = answer.message().await.unwrap().unwrap().event else { panic!("started") };
    assert_eq!(started.step_ids, steps);

    // What each step wrote, against the lesson's table, for the layers
    // that do not depend on the model.
    let lesson = lesson();
    let wrote = table(&lesson, "| Step | Layer | What it wrote |");
    assert_eq!(wrote.len(), 9, "{wrote:?}");
    for row in &wrote {
        let (step, layer) = (&row[0], &row[1]);
        let line = ready.iter().find(|l| &l.step == step).unwrap_or_else(|| panic!("{step} in\n{out}"));
        let printed = line.wrote.strip_prefix(&format!("{layer} ")).unwrap_or_else(|| panic!("{layer} in {line:?}"));
        if PLAIN.contains(&layer.as_str()) {
            let stated = row[2].split(' ').next().unwrap().replace(',', "");
            assert_eq!(printed, stated, "{step} wrote {printed} {layer}, the lesson says {}", row[2]);
        }
    }
    let plain: Vec<&String> = wrote.iter().map(|r| &r[1]).filter(|l| PLAIN.contains(&l.as_str())).collect();
    assert_eq!(plain.len(), PLAIN.len(), "{wrote:?}");

    // The stage of every step, against the lesson's table of stages.
    let stages = table(&lesson, "| Stage | Steps | What they read |");
    let mut listed = 0;
    for row in &stages {
        let stage: u32 = row[0].parse().unwrap();
        for step in row[1].split(", ") {
            let line = ready.iter().find(|l| l.step == step).unwrap_or_else(|| panic!("{step} in\n{out}"));
            assert_eq!(line.stage, Some(stage), "{step}: the lesson says stage {stage}\n{out}");
            listed += 1;
        }
    }
    assert_eq!(listed, 9, "{stages:?}");

    // A second run is the same run in the sense the lesson's printed
    // block is held to below.
    let again = printed(&at, "alice_in_wonderland.txt", &[("model", LESSON_MODEL)]).await;
    same_run(&again, &out, &steps);

    // The small sample: twelve events too. With no model named, the
    // first embedding model served.
    let small = printed(&at, "company.txt", &[]).await;
    assert!(small.starts_with("sent company.txt: 65 bytes, profile default-v1, model tiny-bert\n"), "{small}");
    whole(&small, &steps);
    server.stop().await;
}

/// The block the lesson prints under its `cargo run` command, once a
/// real run has been pasted in, against a run here: the same header, the
/// same events and steps, the same `wrote` for the layers that do not
/// depend on the model, and the same count of events.
#[tokio::test]
async fn the_lessons_printed_block_is_a_run_of_this_program() {
    let lesson = lesson();
    let (_, after) = lesson.split_once("--example stream -- \\\n").expect("the lesson's cargo run command");
    let (_, block) = after.split_once("```text\n").expect("the text block after the command");
    let (block, _) = block.split_once("\n```").unwrap();
    assert!(
        !block.contains("PLACEHOLDER"),
        "manual/document/streaming.md still holds PLACEHOLDER where a real run of the stream program belongs"
    );
    let (server, at) = served().await;
    let steps = profile(&at).await;
    let out = printed(&at, "alice_in_wonderland.txt", &[("model", LESSON_MODEL)]).await;
    same_run(block, &out, &steps);
    // Its last line has the time of its last event, or a moment more, and
    // the sentence after it two of its times.
    let shown = events(block);
    let (sentences, last) = (shown.iter().find(|l| l.step == "turbo-sentdetect:rules").unwrap().ms, shown[11].ms);
    let ended = block.lines().last().unwrap();
    assert!((last..last + 3).any(|ms| ended == stream::total(12, ms)), "{ended:?} after an event at {last} ms");
    let said = format!("there after {sentences} ms, and everything after {last}.");
    assert!(after.replace('\n', " ").contains(&said), "the lesson does not say: {said}");
    server.stop().await;
}

/// Holds a printed run `shown` to a run `out` of this program: the same
/// header line, both whole streams of the same events and steps (the
/// order inside a stage and the times are not compared), each step at
/// the same stage, and the same `wrote` for the layers that do not
/// depend on the model.
fn same_run(shown: &str, out: &str, steps: &[String]) {
    assert_eq!(shown.lines().next(), out.lines().next(), "the header line");
    let shown = whole(&format!("{}\n", shown.trim_end()), steps);
    let ran = whole(out, steps);
    for line in &shown {
        let here = ran.iter().find(|l| l.step == line.step).unwrap();
        assert_eq!(line.stage, here.stage, "{}", line.step);
        let layer = line.wrote.split(' ').next().unwrap();
        if PLAIN.contains(&layer) {
            assert_eq!(line.wrote, here.wrote, "{}", line.step);
        }
    }
}

#[tokio::test]
async fn stream_cancels_the_call_after_the_events_it_was_asked_for() {
    let (server, at) = served().await;
    for n in [4u64, 1] {
        let out = printed(&at, "alice_in_wonderland.txt", &[("stop-after", &n.to_string())]).await;
        let read = events(&out);
        assert_eq!(read.iter().map(|l| l.sequence).collect::<Vec<_>>(), (1..=n).collect::<Vec<_>>(), "{out}");
        assert_eq!(read[0].event, "started", "{out}");
        let last = out.lines().last().unwrap();
        let plural = if n == 1 { "event" } else { "events" };
        let at_ms =
            last.strip_prefix(&format!("cancelled after {n} {plural}, at ")).and_then(|r| r.strip_suffix(" ms"));
        assert!(at_ms.is_some_and(|ms| ms.parse::<u64>().is_ok()), "{out}");
        assert_eq!(out.lines().count(), 3 + n as usize + 2, "{out}");
    }
    // The same server still answers a whole call.
    let steps = profile(&at).await;
    whole(&printed(&at, "alice_in_wonderland.txt", &[]).await, &steps);
    // A terminal receipt at the requested count is already the end of the run.
    whole(&printed(&at, "company.txt", &[("stop-after", "12")]).await, &steps);
    // A number past the stream's end: the call ends by itself.
    whole(&printed(&at, "company.txt", &[("stop-after", "99")]).await, &steps);
    server.stop().await;
}

#[tokio::test]
async fn a_deadline_ends_the_call_or_is_never_reached() {
    let (server, at) = served().await;
    // One that cannot be met. Against the development server tonic's own
    // timer ends the call before the server has sent its headers, as
    // `CANCELLED: Timeout expired`; a server that answers within the
    // millisecond ends it with its own `DEADLINE_EXCEEDED`. Either
    // way no `complete` arrives and the program does not fail.
    let out = printed(&at, "alice_in_wonderland.txt", &[("deadline-ms", "1")]).await;
    let read = events(&out);
    assert!(read.iter().all(|l| l.event != "complete"), "{out}");
    let ended = out.lines().rev().nth(1).unwrap();
    assert!(
        ended == "the call ended with CANCELLED: Timeout expired"
            || ended == "the call ended with DEADLINE_EXCEEDED: gRPC deadline exceeded",
        "{out}"
    );
    let last = out.lines().last().unwrap();
    let count = if read.len() == 1 { "1 event".to_owned() } else { format!("{} events", read.len()) };
    assert!(last.starts_with(&format!("{count} in ")) && last.ends_with(" ms"), "{out}");
    // A receipt, when one came, says the run was cancelled.
    for line in read.iter().filter(|l| l.event == "receipt") {
        assert!(line.step.starts_with("CANCELLED, "), "{out}");
    }
    // One that is never reached: the whole stream.
    let steps = profile(&at).await;
    whole(&printed(&at, "alice_in_wonderland.txt", &[("deadline-ms", "60000")]).await, &steps);
    server.stop().await;
}

#[tokio::test]
async fn a_model_the_server_does_not_serve_is_refused_in_the_servers_words() {
    let (server, at) = served().await;
    let pairs = [("server", at.as_str()), ("sample", "company.txt"), ("model", "nobody")];
    let why = stream::run(&Settings::of(&pairs)).await.unwrap_err().to_string();
    assert!(why.contains("nobody"), "{why}");
    server.stop().await;
}

/// Every refusal comes before any call: no server is at this address.
#[tokio::test]
async fn stream_refuses_what_its_block_refuses_before_it_calls() {
    let nowhere = ("server", "http://127.0.0.1:9");
    let refused = async |pairs: &[(&str, &str)]| stream::run(&Settings::of(pairs)).await.unwrap_err().to_string();
    let names = "alice_in_wonderland.txt, around_the_world.md, company.txt, constitution.txt, flood_levy.txt, pride_and_prejudice.txt";
    assert_eq!(refused(&[nowhere]).await, format!("the block has no sample: give --sample and one of {names}"));
    assert_eq!(
        refused(&[nowhere, ("sample", "moby_dick.txt")]).await,
        format!("--sample `moby_dick.txt` is not one of the sample texts: they are {names}")
    );
    for bad in ["../company.txt", "texts/company.txt", "..", "a\\b.txt", "/etc/passwd"] {
        assert_eq!(
            refused(&[nowhere, ("sample", bad)]).await,
            format!("--sample `{bad}` is not a sample's name: give the file name alone, one of {names}")
        );
    }
    assert_eq!(
        refused(&[nowhere, ("sample", "company.txt"), ("deadline", "5")]).await,
        "--deadline is not a setting of this block: it takes --deadline-ms, --model, --sample, --stop-after, --server"
    );
    for (key, one, two) in [
        ("sample", "company.txt", "constitution.txt"),
        ("model", "a", "b"),
        ("stop-after", "3", "4"),
        ("deadline-ms", "3", "4"),
    ] {
        let pairs = [nowhere, ("sample", "company.txt"), (key, one), (key, two)];
        assert_eq!(refused(&pairs).await, format!("--{key} is given twice: this block takes it once"));
    }
    for bad in ["0", "-3", "1.5", "many", "99999999999"] {
        assert_eq!(
            refused(&[nowhere, ("sample", "company.txt"), ("stop-after", bad)]).await,
            format!(
                "--stop-after `{bad}` is not a whole number of at least 1: it is how many events arrive before the \
                 program cancels the call"
            )
        );
        assert_eq!(
            refused(&[nowhere, ("sample", "company.txt"), ("deadline-ms", bad)]).await,
            format!(
                "--deadline-ms `{bad}` is not a whole number of at least 1: it is the call's deadline in milliseconds"
            )
        );
    }
    // With every setting right, the call is made and fails: nobody is there.
    assert!(refused(&[nowhere, ("sample", "company.txt"), ("model", "m")]).await.contains("transport error"));
}

/// A step that fails is drawn as the server reports it, though nothing a
/// lesson sends makes one fail; and every line keeps its columns.
#[test]
fn every_kind_of_event_keeps_its_columns() {
    let layer = |id: &str, items: u32| LayerInfo { layer: id.into(), items, ..Default::default() };
    let batch = AnalysisLayerBatch {
        completed_step: "turbo-structure:blocks".into(),
        stage: 0,
        duration_us: 22873,
        layers: vec![layer("turbo:structure", 867)],
        ..Default::default()
    };
    assert_eq!(
        stream::line(184, 2, Some(&Event::LayersReady(batch))),
        "   184   2  layers_ready  turbo-structure:blocks            0    22.9  turbo:structure 867"
    );
    let two = AnalysisLayerBatch {
        completed_step: "turbo-tokenize:uax29-untyped".into(),
        stage: 1,
        duration_us: 50,
        layers: vec![layer("a", 1), layer("b", 29948)],
        ..Default::default()
    };
    assert_eq!(
        stream::line(1341, 11, Some(&Event::LayersReady(two))),
        "  1341  11  layers_ready  turbo-tokenize:uax29-untyped      1     0.1  a 1, b 29948"
    );
    let failed = AnalysisStepFailure {
        step_id: "turbo-geo:names".into(),
        stage: 2,
        duration_us: 1500,
        failure: Some(AnalyzeFailure { message: "turbo-geo:names failed: out of memory".into(), ..Default::default() }),
        skipped_dependents: vec!["turbo:x".into(), "turbo:y".into()],
        ..Default::default()
    };
    assert_eq!(
        stream::line(90, 6, Some(&Event::StepFailed(failed))),
        "    90   6  step_failed   turbo-geo:names                   2     1.5  turbo-geo:names failed: out of memory; \
         did not run: turbo:x, turbo:y"
    );
    assert_eq!(stream::line(5, 1, None), "     5   1  unknown       an event this program does not know");
    let empty = AnalysisLayerBatch { completed_step: "s".into(), ..Default::default() };
    assert_eq!(
        stream::line(5, 3, Some(&Event::LayersReady(empty))),
        "     5   3  layers_ready  s                                 0     0.0"
    );
    assert!(stream::by_deadline(Some(std::time::Duration::from_millis(1)), 4));
    assert!(stream::by_deadline(Some(std::time::Duration::from_millis(1)), 1));
    assert!(!stream::by_deadline(None, 4) && !stream::by_deadline(Some(std::time::Duration::from_millis(1)), 5));
}

/// The line `stream::line` prints for a parsed event line, built back
/// from its cells: an event line is one this program can print when it
/// is the line printed for the event it describes.
fn reprinted(line: &Line, steps: &[String]) -> String {
    let event = match line.event.as_str() {
        "started" => Event::Started(AnalysisStarted { step_ids: steps.to_vec(), ..Default::default() }),
        "layers_ready" => {
            let ran: f64 = line.ran.as_deref().unwrap().parse().unwrap();
            let layers = line.wrote.split(", ").map(|each| {
                let (id, items) = each.rsplit_once(' ').unwrap_or_else(|| panic!("{line:?}"));
                LayerInfo { layer: id.into(), items: items.parse().unwrap(), ..Default::default() }
            });
            Event::LayersReady(AnalysisLayerBatch {
                completed_step: line.step.clone(),
                stage: line.stage.unwrap(),
                duration_us: (ran * 1000.0).round() as u64,
                layers: layers.collect(),
                ..Default::default()
            })
        }
        "receipt" => {
            let (status, rest) = line.step.split_once(", ").unwrap_or_else(|| panic!("{line:?}"));
            let ran = rest.strip_suffix(" steps ran").unwrap_or_else(|| panic!("{line:?}"));
            let (executed, requested) = ran.split_once(" of ").unwrap_or_else(|| panic!("{line:?}"));
            let status = ProcessingStatus::from_str_name(&format!("PROCESSING_STATUS_{status}")).unwrap();
            let n = |count: &str| vec![String::new(); count.parse().unwrap()];
            Event::Receipt(ProcessingReceipt {
                status: status as i32,
                executed_steps: n(executed),
                requested_steps: n(requested),
                ..Default::default()
            })
        }
        other => panic!("a printed deadline run holds no {other} line"),
    };
    stream::line(line.ms, line.sequence, Some(&event))
}

/// What the program prints when tonic's own timer ends a call: a server
/// that accepts the connection and never answers, so the deadline always
/// passes before any headers arrive, with no race.
async fn tonics_own_ending() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let at = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        let mut held = Vec::new();
        for socket in listener.incoming().flatten() {
            held.push(socket);
        }
    });
    let out = printed(&at, "company.txt", &[("model", "m"), ("deadline-ms", "50")]).await;
    assert!(events(&out).is_empty(), "{out}");
    let ended: Vec<&str> = out.lines().rev().take(3).collect();
    let total = ended[0].strip_prefix("0 events in ").and_then(|r| r.strip_suffix(" ms"));
    assert!(total.is_some_and(|ms| ms.parse::<u64>().is_ok()) && ended[2].is_empty(), "{out}");
    ended[1].to_owned()
}

/// The lesson's run with `--deadline-ms 10`, held to the program: every
/// line one the program prints, a stream the server's deadline cut short,
/// its receipt counting the steps that reported, the program's own
/// ending, and the lesson's sentence after it naming the same count and
/// quoting the program's words for a deadline of 1 ms.
#[tokio::test]
async fn the_lessons_deadline_run_is_one_this_program_prints() {
    let lesson = lesson();
    let (_, after) = lesson.split_once("Add `--deadline-ms 10`").expect("the lesson's deadline paragraph");
    let (_, block) = after.split_once("```text\n").expect("the text block of the deadline run");
    let (block, prose) = block.split_once("\n```").unwrap();
    let (server, at) = served().await;
    let steps = profile(&at).await;
    let stages: Vec<Line> = whole(&printed(&at, "company.txt", &[]).await, &steps);

    let lines: Vec<&str> = block.lines().collect();
    assert_eq!(lines[0], heads(), "the headings of the deadline run");
    let read = columns(&lines[1..]);
    for line in &read {
        assert_eq!(lines[line.sequence as usize], reprinted(line, &steps), "not a line this program prints");
    }
    let sequences: Vec<u64> = read.iter().map(|l| l.sequence).collect();
    assert_eq!(sequences, (1..=read.len() as u64).collect::<Vec<_>>(), "{block}");
    assert_eq!((read[0].event.as_str(), read[0].step.as_str()), ("started", "9 steps"), "{block}");
    let (receipt, ready) = read[1..].split_last().unwrap();
    let mut seen: Vec<&str> = Vec::new();
    for line in ready {
        assert_eq!(line.event, "layers_ready", "{block}");
        let served =
            stages.iter().find(|l| l.step == line.step).unwrap_or_else(|| panic!("{} in default-v1", line.step));
        assert_eq!(line.stage, served.stage, "the stage of {}", line.step);
        // It is the book of the whole run above it, where the step wrote the same.
        let [step, wrote] = [format!("  {}  ", line.step), format!("  {}", line.wrote)];
        assert_eq!(lesson.lines().filter(|l| l.contains(&step) && l.ends_with(&wrote)).count(), 2, "{line:?}");
        assert!(!seen.contains(&line.step.as_str()), "{} twice", line.step);
        seen.push(&line.step);
    }
    let n = ready.len();
    assert_eq!(receipt.event, "receipt", "{block}");
    assert_eq!(receipt.step, format!("CANCELLED, {n} of 9 steps ran"), "{block}");

    let rest = &lines[read.len() + 1..];
    assert_eq!(rest.len(), 3, "{block}");
    assert_eq!(rest[0], "", "{block}");
    assert_eq!(rest[1], stream::ending(4, "gRPC deadline exceeded"), "{block}");
    let totals = (receipt.ms..receipt.ms + 3).map(|ms| stream::total(n as u64 + 2, ms));
    assert!(totals.into_iter().any(|total| rest[2] == total), "{block}");

    // The sentence after it names the same count, and quotes what the
    // program prints when tonic's own timer ends the call.
    let next = prose.split("\n```").next().unwrap();
    assert!(next.contains(&format!("here {n} of the 9")), "the lesson's count after the run:\n{next}");
    let late: Vec<u128> = ready.iter().map(|l| l.ms).filter(|ms| *ms > 10).collect();
    let two = format!("like the two at {} ms here", late[0]);
    assert!(late == [late[0]; 2] && next.replace('\n', " ").contains(&two), "after the deadline: {late:?}\n{next}");
    let short = tonics_own_ending().await;
    let words = short.strip_prefix("the call ended with ").unwrap();
    assert_eq!(short, stream::ending(1, "Timeout expired"));
    assert!(next.contains(&format!("`{words}`")), "the lesson does not quote `{words}`:\n{next}");
    server.stop().await;
}

/// A deadline long enough for the server to start answering and far too
/// short for the longest book: the call ends with one of the two endings
/// a deadline has, and when the server ends it, its receipt counts the
/// steps whose events were printed. A build that finishes the book in
/// time gives the whole stream, and that is held too. In this
/// test's build the server's first event for this book came after about
/// 0.5 s and its whole answer after about 14 s, the tiny model's 3,194
/// chunk vectors most of it; a slower start ends the call by tonic's
/// timer instead, which is the other ending.
#[tokio::test]
async fn a_deadline_between_the_two_endings_ends_with_one_of_them() {
    let (server, at) = served().await;
    let out = printed(&at, "pride_and_prejudice.txt", &[("deadline-ms", "2000")]).await;
    let read = events(&out);
    let ended = out.lines().rev().nth(1).unwrap();
    if read.iter().any(|l| l.event == "complete") {
        // A build fast enough to finish the book inside the deadline: the
        // deadline was never reached, and the stream is the whole one.
        assert_eq!(read.last().unwrap().step, "COMPLETE, 9 of 9 steps ran", "{out}");
        assert_eq!(read.len(), 12, "{out}");
    } else if ended == stream::ending(4, "gRPC deadline exceeded") {
        let ready = read.iter().filter(|l| l.event == "layers_ready").count();
        for receipt in read.iter().filter(|l| l.event == "receipt") {
            assert_eq!(receipt.step, format!("CANCELLED, {ready} of 9 steps ran"), "{out}");
        }
    } else {
        assert_eq!(ended, stream::ending(1, "Timeout expired"), "{out}");
        assert!(read.is_empty(), "{out}");
    }
    server.stop().await;
}
