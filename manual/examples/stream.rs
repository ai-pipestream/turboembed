//! The run block `stream` as a program: a whole sample text through
//! `AnalyzeDocumentProgressive` with the profile `default-v1`, every
//! event of the stream printed the moment it arrives. With `stop-after`
//! it cancels the call once that many events have arrived; with
//! `deadline-ms` it gives the call a deadline, which the server reads as
//! `grpc-timeout`.

use std::error::Error;
use std::io::Write;
use std::time::{Duration, Instant};

use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::{AnalyzePipelineRequest, LayerInfo};
use turbo_client::{RemoteClient, RemoteEndpointConfig};
use turbo_manual_examples::samples::sample;
use turbo_manual_examples::{Answer, Settings, default_embed_model, finish};

/// The block's settings, as `manual/blocks.md` lists them.
pub const SETTINGS: [&str; 4] = ["deadline-ms", "model", "sample", "stop-after"];

/// The plan the call runs: nine steps, from the text's blocks to a vector
/// for each chunk.
pub const PROFILE: &str = "default-v1";

/// The width of each column but the last, which is as long as it needs:
/// the time, the event's number, the event, the step (the longest step id
/// of the profile has 28 characters), the stage and the step's run time.
pub const WIDTHS: [usize; 6] = [6, 2, 12, 28, 5, 6];

/// The largest event the program reads: 256 MiB.
pub const MAX_MESSAGE: usize = 256 << 20;

/// The headings, in the order the columns are printed.
pub const HEADINGS: [&str; 7] = ["ms", "#", "event", "step", "stage", "run ms", "wrote"];

#[tokio::main]
async fn main() {
    let settings = Settings::from_args();
    finish(stream(&settings, &mut std::io::stdout()).await.map(|()| String::new()))
}

/// The program's printout as one text, for a caller that reads it whole.
pub async fn run(settings: &Settings) -> Answer {
    let mut out = Vec::new();
    stream(settings, &mut out).await?;
    Ok(String::from_utf8(out)?)
}

/// Makes the call and writes a line to `out` the moment each event
/// arrives, each line flushed as it is written.
pub async fn stream(settings: &Settings, out: &mut impl Write) -> Result<(), Box<dyn Error>> {
    // A setting the block does not have is a slip of the hand, not a
    // run without it.
    settings.only(&SETTINGS)?;
    let (name, text) = sample(settings)?;
    let stop = settings.whole("stop-after", "how many events arrive before the program cancels the call")?;
    let deadline = settings.whole("deadline-ms", "the call's deadline in milliseconds")?;
    let server = settings.server();
    // The model the block names, or the server's default embedding model.
    let model = match settings.one("model") {
        Some(model) => model.to_owned(),
        None => default_embed_model(&server).await?,
    };

    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text,
        profile: PROFILE.into(),
        model: model.clone(),
        ..Default::default()
    };
    let bytes = request.text.len();
    say(out, &format!("sent {name}: {bytes} bytes, profile {PROFILE}, model {model}\n"))?;
    say(out, &format!("\n{}\n", row(&HEADINGS.map(str::to_owned))))?;

    // The deadline goes on the request as `grpc-timeout`, the header the
    // server reads it from.
    let deadline = deadline.map(|ms| Duration::from_millis(u64::from(ms)));
    let prepared =
        RemoteClient::new(RemoteEndpointConfig::new(server.clone())).prepare_request(request, None, deadline)?;
    // Each event carries the whole document so far: for the longest
    // sample that is more than the client's default limit of 4 MiB.
    let mut client = AnalysisServiceClient::connect(server).await?.max_decoding_message_size(MAX_MESSAGE);
    let sent = Instant::now();
    let ms = || sent.elapsed().as_millis();
    let mut events = 0u64;
    let mut stream = match client.analyze_document_progressive(prepared).await {
        Ok(answer) => answer.into_inner(),
        Err(status) if by_deadline(deadline, i32::from(status.code())) => {
            return ended(out, i32::from(status.code()), status.message(), events, ms());
        }
        Err(status) => return Err(status.into()),
    };
    loop {
        let event = match stream.message().await {
            Ok(Some(event)) => event,
            Ok(None) => break,
            Err(status) if by_deadline(deadline, i32::from(status.code())) => {
                return ended(out, i32::from(status.code()), status.message(), events, ms());
            }
            Err(status) => return Err(status.into()),
        };
        events += 1;
        let at = ms();
        say(out, &format!("{}\n", line(at, event.sequence, event.event.as_ref())))?;
        // A receipt is terminal. Read the final RPC status, including any deadline error.
        if matches!(event.event, Some(Event::Receipt(_))) {
            continue;
        }
        if stop.is_some_and(|n| events >= u64::from(n)) {
            // Dropping the stream tells the server we have stopped reading.
            drop(stream);
            say(out, &format!("\ncancelled after {}, at {at} ms\n", count(events, "event")))?;
            return Ok(());
        }
    }
    say(out, &format!("\n{}\n", total(events, ms())))
}

/// Whether a call that ended with status `code` was ended by the
/// deadline the program set: the server's `DEADLINE_EXCEEDED`, or
/// tonic's own `CANCELLED` when its timer ends the call before the
/// server has answered at all. Any other end is a failure, passed on in
/// the server's words.
pub fn by_deadline(deadline: Option<Duration>, code: i32) -> bool {
    deadline.is_some() && matches!(code, 1 | 4)
}

/// The last lines of a call its deadline ended: the status and its
/// message, then how many events arrived and when the call ended.
fn ended(out: &mut impl Write, code: i32, message: &str, events: u64, at: u128) -> Answered {
    say(out, &format!("\n{}\n", ending(code, message)))?;
    say(out, &format!("{}\n", total(events, at)))
}

/// The line that names how a call ended: its status by gRPC's name, and
/// the message that came with it.
pub fn ending(code: i32, message: &str) -> String {
    let name = CODES.get(code as usize).copied().unwrap_or("UNKNOWN");
    format!("the call ended with {name}: {message}")
}

/// The last line of a call the program did not cancel: how many events
/// arrived, and when the call ended.
pub fn total(events: u64, at: u128) -> String {
    format!("{} in {at} ms", count(events, "event"))
}

/// What writing the printout answers: nothing, or why it failed.
pub type Answered = Result<(), Box<dyn Error>>;

/// gRPC's names for its status codes, by number.
pub const CODES: [&str; 17] = [
    "OK",
    "CANCELLED",
    "UNKNOWN",
    "INVALID_ARGUMENT",
    "DEADLINE_EXCEEDED",
    "NOT_FOUND",
    "ALREADY_EXISTS",
    "PERMISSION_DENIED",
    "RESOURCE_EXHAUSTED",
    "FAILED_PRECONDITION",
    "ABORTED",
    "OUT_OF_RANGE",
    "UNIMPLEMENTED",
    "INTERNAL",
    "UNAVAILABLE",
    "DATA_LOSS",
    "UNAUTHENTICATED",
];

/// One event's line: the time it arrived, its number, and what it says.
pub fn line(at: u128, sequence: u64, event: Option<&Event>) -> String {
    let (at, number) = (at.to_string(), sequence.to_string());
    let cells: Vec<String> = match event {
        Some(Event::Started(s)) => vec![at, number, "started".into(), count(s.step_ids.len() as u64, "step")],
        Some(Event::LayersReady(b)) => vec![
            at,
            number,
            "layers_ready".into(),
            b.completed_step.clone(),
            b.stage.to_string(),
            ran(b.duration_us),
            wrote(&b.layers),
        ],
        Some(Event::StepFailed(f)) => {
            let mut why = f.failure.as_ref().map_or_else(String::new, |f| f.message.clone());
            if !f.skipped_dependents.is_empty() {
                why.push_str(&format!("; did not run: {}", f.skipped_dependents.join(", ")));
            }
            vec![at, number, "step_failed".into(), f.step_id.clone(), f.stage.to_string(), ran(f.duration_us), why]
        }
        Some(Event::Complete(c)) => {
            let what = format!("{}, a document of {} bytes", count(c.layers.len() as u64, "layer"), c.graph.len());
            vec![at, number, "complete".into(), what]
        }
        Some(Event::Receipt(r)) => {
            let status = r.status().as_str_name();
            let status = status.strip_prefix("PROCESSING_STATUS_").unwrap_or(status);
            let steps = format!("{status}, {} of {} steps ran", r.executed_steps.len(), r.requested_steps.len());
            vec![at, number, "receipt".into(), steps]
        }
        None => vec![at, number, "unknown".into(), "an event this program does not know".into()],
    };
    row(&cells)
}

/// Cells in their columns: the time, the number, the stage and the run
/// time right-aligned, the event and the step left-aligned, two spaces
/// apart, with no spaces at the end. A cell wider than its column pushes
/// the rest along.
pub fn row(cells: &[String]) -> String {
    let mut out = String::new();
    for (k, cell) in cells.iter().enumerate() {
        if k > 0 {
            out.push_str("  ");
        }
        let width = WIDTHS.get(k).copied().unwrap_or(0);
        let pad = " ".repeat(width.saturating_sub(cell.chars().count()));
        if matches!(k, 2 | 3) {
            out.push_str(&format!("{cell}{pad}"));
        } else {
            out.push_str(&format!("{pad}{cell}"));
        }
    }
    // Nothing after the last cell, however short it is.
    out.truncate(out.trim_end().len());
    out
}

/// How long a step ran, from microseconds to milliseconds with one
/// decimal. A half rounds up, as it does on the lesson's page, so the two
/// print one number for one step.
pub fn ran(us: u64) -> String {
    let tenths = (us + 50) / 100;
    format!("{}.{}", tenths / 10, tenths % 10)
}

/// What a step wrote: each layer as `id items`, joined by `, `.
pub fn wrote(layers: &[LayerInfo]) -> String {
    let each: Vec<String> = layers.iter().map(|l| format!("{} {}", l.layer, l.items)).collect();
    each.join(", ")
}

/// Writes `text` and flushes it, so a line is seen when it is printed.
fn say(out: &mut impl Write, text: &str) -> Result<(), Box<dyn Error>> {
    out.write_all(text.as_bytes())?;
    out.flush()?;
    Ok(())
}

/// `1 event`, `12 events`: a count and its noun, plural when it is not 1.
pub fn count(n: u64, noun: &str) -> String {
    if n == 1 { format!("1 {noun}") } else { format!("{n} {noun}s") }
}
