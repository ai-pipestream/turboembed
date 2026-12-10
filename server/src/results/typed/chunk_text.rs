//! `ChunkAnnotation.text` (#3692): each chunk's text, filled into a
//! projection whose request asked for it (`TypedResultOptions.chunk_text`
//! on AnalyzeDocumentProgressive). It is `raw_text` from a chunk's first
//! span's start to its last span's end, so it carries nothing `raw_text`
//! does not: a projection whose text is withheld for PII (#1904) lists
//! its chunk layers bare, and so does a rewrite view for a chunk layer
//! made from another view's text, so neither has a chunk to fill.

use crate::api::{Failure, TURBO_E_INTERNAL};
use crate::offsets::{OffsetMode, Offsetter};
use crate::proto::result::TypedDocumentResult;
use crate::proto::result::typed_annotation::Value;

/// Writes the text of every chunk annotation of `typed`, in any layer
/// instance. A span the projection's own text does not hold is an
/// internal error: the projection made it.
pub fn fill_chunk_text(typed: &mut TypedDocumentResult) -> Result<(), Failure> {
    if typed.withheld_text_len.is_some() {
        return Ok(());
    }
    let offsetter = Offsetter::new(&typed.raw_text, OffsetMode::from_proto(typed.offsets)?);
    let TypedDocumentResult { raw_text, layers, .. } = typed;
    for layer in layers.iter_mut() {
        for (i, annotation) in layer.annotations.iter_mut().enumerate() {
            let Some(Value::Chunk(chunk)) = &mut annotation.value else { continue };
            let (Some(first), Some(last)) = (annotation.spans.first(), annotation.spans.last()) else { continue };
            let span = offsetter.from_wire(raw_text, &layer.id, first.start, last.end).map_err(|e| {
                Failure::new(TURBO_E_INTERNAL, 0, format!("the text of {}[{i}]: {}", layer.id, e.message))
            })?;
            chunk.text = raw_text[span.range()].to_owned();
        }
    }
    Ok(())
}
