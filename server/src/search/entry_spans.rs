use turbo_analysis::Span;

use crate::api::{Failure, Result};
use crate::proto::search::{SparseEntryProto, TokenVectorInput};

/// Entry citations use document-relative bytes and stay within their chunk.
pub(super) fn validate_entry_spans(
    text: Option<&str>,
    chunk: Span,
    sparse: &[SparseEntryProto],
    tokens: &[TokenVectorInput],
    failure: impl Fn(String) -> Failure,
) -> Result<()> {
    let sparse = sparse
        .iter()
        .enumerate()
        .filter(|(_, entry)| entry.has_span)
        .map(|(i, entry)| ("sparse term", i, entry.span_start, entry.span_end));
    let tokens = tokens
        .iter()
        .enumerate()
        .filter(|(_, entry)| entry.has_span)
        .map(|(i, entry)| ("token vector", i, entry.span_start, entry.span_end));
    for (kind, i, start, end) in sparse.chain(tokens) {
        let text = text.ok_or_else(|| failure(format!("{kind} {i} has no source document")))?;
        if start < chunk.start || end > chunk.end || text.get(start as usize..end as usize).is_none() {
            return Err(failure(format!(
                "{kind} {i} has invalid span {start}..{end} for chunk {}..{} and document length {}",
                chunk.start,
                chunk.end,
                text.len()
            )));
        }
    }
    Ok(())
}
