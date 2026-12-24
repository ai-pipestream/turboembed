//! The run block `roundtrip` as a program: the graph that the `graph`
//! program saved, read from its file and sent to
//! `RoundTripDocumentGraph`, which reads it, builds the document again
//! and writes it out a second time. It prints one line: what was sent,
//! what the server read and whether the bytes that came back are the
//! bytes sent. With `change` it flips the lowest bit of one byte first,
//! and a graph the server refuses is an answer it prints.

use turbo_client::proto::result::DocumentGraphRequest;
use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_manual_examples::{Answer, Settings, finish};

/// The block's settings, as `manual/blocks.md` lists them.
pub const SETTINGS: [&str; 2] = ["change", "graph"];

/// gRPC's `INVALID_ARGUMENT`: the server read the graph and refused it.
pub const INVALID_ARGUMENT: i32 = 3;

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let name = settings.one("graph").ok_or("the block has no graph: give --graph FILE")?;
    let mut graph = read_graph(name)?;
    let change = change_of(settings.one("change"), graph.len())?;
    if let Some(at) = change {
        graph[at] ^= 1;
    }
    let sent = match change {
        None => format!("Sent {} bytes.", graph.len()),
        Some(at) => format!("Sent {} bytes with one bit of byte {at} flipped.", graph.len()),
    };
    let mut client = AnalysisServiceClient::connect(settings.server()).await?;
    let request = DocumentGraphRequest { graph: graph.clone().into(), ..Default::default() };
    let answer = match client.round_trip_document_graph(request).await {
        Ok(answer) => answer.into_inner(),
        // A graph the server will not read is this block's answer, not a failure.
        Err(status) if i32::from(status.code()) == INVALID_ARGUMENT => {
            return Ok(format!("{sent} The server refused the graph: INVALID_ARGUMENT, {}.\n", why(status.message())));
        }
        Err(status) => return Err(status.into()),
    };
    let read =
        format!("The server read {} and {}", count(answer.layers.len(), "layer"), count(answer.views.len(), "view"));
    let same =
        if change.is_some() { "every byte is the same as the byte that was sent" } else { "every byte is the same" };
    let compared = match differs(&graph, &answer.graph) {
        None => same.to_owned(),
        Some(k) => format!("byte {k} differs"),
    };
    Ok(format!("{sent} {read} and sent back {} bytes: {compared}.\n", answer.graph.len()))
}

/// The bytes of the file `name`. A file that is not there is the graph
/// program's to write, and the sentence says so.
pub fn read_graph(name: &str) -> Result<Vec<u8>, String> {
    match std::fs::read(name) {
        Ok(bytes) if bytes.is_empty() => {
            Err(format!("The file {name} is empty: the graph program writes a graph to it."))
        }
        Ok(bytes) => Ok(bytes),
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => {
            Err(format!("There is no file {name}: the graph program writes it when it runs with --save {name}."))
        }
        Err(why) => Err(format!("cannot read {name}: {why}")),
    }
}

/// The byte `change` names: none when it is left out, else a whole
/// number from 0 to the graph's length less one, written in digits.
pub fn change_of(change: Option<&str>, len: usize) -> Result<Option<usize>, String> {
    let Some(value) = change else { return Ok(None) };
    let value = value.trim();
    let at = value.parse::<usize>().ok().filter(|&at| value.bytes().all(|b| b.is_ascii_digit()) && at < len);
    match at {
        Some(at) => Ok(Some(at)),
        None => Err(format!("Change byte must be a whole number from 0 to {}.", len - 1)),
    }
}

/// The reason in a refusal: the server's message from after its last `: `.
pub fn why(message: &str) -> &str {
    message.rsplit_once(": ").map_or(message, |(_, reason)| reason)
}

/// The first place where the bytes that came back are not the bytes
/// sent, or where one of the two ends first: none when they are equal.
pub fn differs(sent: &[u8], back: &[u8]) -> Option<usize> {
    let first = sent.iter().zip(back).position(|(a, b)| a != b);
    first.or_else(|| (sent.len() != back.len()).then(|| sent.len().min(back.len())))
}

/// `1 layer`, `9 layers`: a count and its noun, plural when it is not 1.
fn count(n: usize, noun: &str) -> String {
    if n == 1 { format!("1 {noun}") } else { format!("{n} {noun}s") }
}
