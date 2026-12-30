//! The run block `export` as a program: the graph that the `graph`
//! program saved, read from its file and sent to `FormatDocument`, which
//! writes it out as a file another tool reads. It prints the format, the
//! file's media type, its size in bytes and in lines, and then the file
//! itself as text.

use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::{FormatDocumentRequest, OffsetMode};
use turbo_manual_examples::{Answer, Settings, finish};

/// The block's settings, as `manual/blocks.md` lists them.
pub const SETTINGS: [&str; 2] = ["format", "graph"];

/// The format when the block names none: one line a word, with tabs.
pub const FORMAT: &str = "tsv";

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let name = settings.one("graph").ok_or("the block has no graph: give --graph FILE")?;
    let graph = read_graph(name)?;
    let format = settings.one("format").map(str::trim).unwrap_or(FORMAT);
    let offsets = if format == "brat" { OffsetMode::CodePoint } else { OffsetMode::Utf8 };
    let request = FormatDocumentRequest {
        doc_id: "lesson".into(),
        graph,
        format_id: format.to_owned(),
        offsets: offsets as i32,
        ..Default::default()
    };
    let mut client = AnalysisServiceClient::connect(settings.server()).await?;
    let answer = match client.format_document(request).await {
        Ok(answer) => answer.into_inner(),
        Err(status) => return Err(format!("the server did not write {format}: {}", status.message()).into()),
    };
    let content = String::from_utf8_lossy(&answer.content);
    let mut out = format!(
        "{}, {}, {} bytes, {}.\n\n{content}",
        answer.format_id,
        answer.media_type,
        answer.content.len(),
        lines(&answer.content)
    );
    if !out.ends_with('\n') {
        out.push('\n');
    }
    Ok(out)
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

/// How many lines a file has: one for each line break, and one more for
/// a last line that has none. `1 line`, `72 lines`.
pub fn lines(content: &[u8]) -> String {
    let breaks = content.iter().filter(|&&b| b == b'\n').count();
    let n = breaks + usize::from(content.last().is_some_and(|&b| b != b'\n'));
    if n == 1 { "1 line".to_owned() } else { format!("{n} lines") }
}
