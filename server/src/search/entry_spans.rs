use turbo_analysis::Span;

use crate::api::{Failure, Result};
use crate::proto::search::{SparseEntryProto, TokenVectorInput};

/// The spans a chunk's sparse terms and token vectors carry, when set, are
/// spans of the document text, as the chunk span is, and lie inside the
/// chunk: `Search` returns them for a client to slice the text with. Ingest
/// and snapshot load both hold entries to this one check; `label` names the
/// chunk in the message and `failure` picks the status.
pub(super) fn validate_entry_spans(
    text: Option<&str>,
    label: &str,
    chunk: Span,
    sparse: &[SparseEntryProto],
    tokens: &[TokenVectorInput],
    failure: impl Fn(String) -> Failure,
) -> Result<()> {
    let sparse = sparse
        .iter()
        .enumerate()
        .filter(|(_, t)| t.has_span)
        .map(|(i, t)| ("sparse_term", i, t.span_start, t.span_end));
    let tokens = tokens
        .iter()
        .enumerate()
        .filter(|(_, t)| t.has_span)
        .map(|(i, t)| ("token_vector", i, t.span_start, t.span_end));
    for (kind, i, start, end) in sparse.chain(tokens) {
        let what = format!("{label} {kind} {i} span {start}..{end}");
        let Some(text) = text else {
            return Err(failure(format!("{what} has no source document")));
        };
        let (s, e) = (start as usize, end as usize);
        if s > e || e > text.len() {
            return Err(failure(format!("{what} is out of bounds for document length {}", text.len())));
        }
        if !text.is_char_boundary(s) || !text.is_char_boundary(e) {
            return Err(failure(format!("{what} is not on UTF-8 char boundaries")));
        }
        if start < chunk.start || end > chunk.end {
            return Err(failure(format!("{what} lies outside the chunk span {}..{}", chunk.start, chunk.end)));
        }
    }
    Ok(())
}
