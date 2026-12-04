use std::borrow::Cow;

use turbo_analysis::Document;
use turbo_analysis::export::{DocumentGraph, import};

use crate::api::{Failure, Result};
use crate::results::MAX_GRAPH_BYTES;
use crate::results::document::codecs;
use crate::search::registry::corrupt_snapshot;

/// Bytes of a `doc_id` an error message quotes. An id may be as long as a
/// request allows, but a status message travels in a response header, which
/// clients cap (16 KiB by default), so a longer id is cut and marked.
pub(crate) const SHOWN_ID_BYTES: usize = 256;

pub(super) fn shown_id(id: &str) -> Cow<'_, str> {
    if id.len() <= SHOWN_ID_BYTES {
        return id.into();
    }
    format!("{}... ({} bytes)", &id[..id.floor_char_boundary(SHOWN_ID_BYTES)], id.len()).into()
}

/// Decodes non-empty `DocumentGraph` bytes using the server's standard codecs.
/// Returns `Ok(None)` when `bytes` is empty.
pub(super) fn import_graph(bytes: &[u8], failure: impl Fn(String) -> Failure) -> Result<Option<Document>> {
    if bytes.is_empty() {
        return Ok(None);
    }
    let graph = parse_graph(bytes, &failure)?;
    import_parsed_graph(&graph, failure).map(Some)
}

fn parse_graph(bytes: &[u8], failure: impl Fn(String) -> Failure) -> Result<DocumentGraph> {
    DocumentGraph::from_bytes(bytes).map_err(|e| failure(format!("invalid DocumentGraph: {e}")))
}

fn import_parsed_graph(graph: &DocumentGraph, failure: impl Fn(String) -> Failure) -> Result<Document> {
    import(graph, codecs()).map_err(|e| failure(format!("DocumentGraph import failed: {e}")))
}

/// Checks that `text` equals the `DocumentGraph`'s own source text byte-for-byte.
pub(super) fn check_graph_source_text(
    doc_id: &str,
    position: usize,
    text: &str,
    source: &str,
    context: &str,
    suffix: &str,
    failure: impl Fn(String) -> Failure,
) -> Result<()> {
    if text != source {
        return Err(failure(format!(
            "{context} {position} (doc_id `{}`): text ({} bytes) is not the source text of graph ({} bytes){suffix}",
            shown_id(doc_id),
            text.len(),
            source.len()
        )));
    }
    Ok(())
}

/// Validates a persisted document's stored text against its stored graph bytes
/// during snapshot restore. Compare the source before importing layers,
/// since import interns instance names for the lifetime of the process.
/// With `check_graph` false only the size cap is enforced: the graph is
/// neither parsed, compared nor imported.
pub(super) fn validate_snapshot_graph(
    doc_id: &str,
    position: usize,
    text: &str,
    graph: &[u8],
    check_graph: bool,
) -> Result<()> {
    if graph.len() as u64 > MAX_GRAPH_BYTES {
        return Err(corrupt_snapshot(format!(
            "snapshot document {position} (doc_id `{}`): graph ({} bytes) exceeds max_graph_bytes ({MAX_GRAPH_BYTES})",
            shown_id(doc_id),
            graph.len()
        )));
    }
    if graph.is_empty() || !check_graph {
        return Ok(());
    }
    let graph = parse_graph(graph, corrupt_snapshot)?;
    check_graph_source_text(doc_id, position, text, &graph.source.text, "snapshot document", "", corrupt_snapshot)?;
    import_parsed_graph(&graph, corrupt_snapshot)?;
    Ok(())
}
