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
            let (Some(first), Some(last)) = (annotation.spans.first(), annotation.spans.last()) else {
                return Err(Failure::new(
                    TURBO_E_INTERNAL,
                    0,
                    format!("the text of {}[{i}]: chunk has no spans", layer.id),
                ));
            };
            let span = offsetter.from_wire(raw_text, &layer.id, first.start, last.end).map_err(|e| {
                Failure::new(TURBO_E_INTERNAL, 0, format!("the text of {}[{i}]: {}", layer.id, e.message))
            })?;
            chunk.text = raw_text[span.range()].to_owned();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proto::result::typed_annotation::Value;
    use crate::proto::result::{ChunkAnnotation, SpanFragment, TypedAnnotation, TypedLayer};

    fn chunk(spans: &[(u32, u32)]) -> TypedAnnotation {
        TypedAnnotation {
            spans: spans.iter().map(|&(start, end)| SpanFragment { start, end, ..Default::default() }).collect(),
            value: Some(Value::Chunk(ChunkAnnotation::default())),
            ..Default::default()
        }
    }

    fn typed(raw_text: &str, annotations: Vec<TypedAnnotation>) -> TypedDocumentResult {
        TypedDocumentResult {
            raw_text: raw_text.to_owned(),
            offsets: OffsetMode::Utf8.to_proto(),
            layers: vec![TypedLayer { id: "turbo:chunks".to_owned(), annotations, ..Default::default() }],
            ..Default::default()
        }
    }

    fn chunk_text(typed: &TypedDocumentResult) -> &str {
        let Some(Value::Chunk(chunk)) = &typed.layers[0].annotations[0].value else { panic!("not a chunk") };
        &chunk.text
    }

    #[test]
    fn a_multi_fragment_chunk_takes_the_hull_of_its_spans() {
        let mut typed = typed("aaa GAP bbb", vec![chunk(&[(0, 3), (8, 11)])]);
        fill_chunk_text(&mut typed).unwrap();
        assert_eq!(chunk_text(&typed), "aaa GAP bbb");
    }

    #[test]
    fn a_chunk_without_spans_is_refused() {
        let mut typed = typed("aaa", vec![chunk(&[])]);
        let e = fill_chunk_text(&mut typed).unwrap_err();
        assert_eq!(e.code, TURBO_E_INTERNAL);
        assert!(e.message.contains("turbo:chunks[0]") && e.message.contains("no spans"), "{}", e.message);
    }

    /// Wire offsets of `raw` for one byte span, in each unit. "é" is two
    /// bytes and one UTF-16 unit; "🚀" is four bytes, a surrogate pair,
    /// and one code point, so the three units disagree.
    fn wire(raw: &str, mode: OffsetMode, start: u32, end: u32) -> (u32, u32) {
        let offsetter = Offsetter::new(raw, mode);
        offsetter.to_wire(raw, turbo_analysis::Span::new(start, end))
    }

    #[test]
    fn utf16_and_code_points_are_the_source_slice() {
        // Café 🚀
        // bytes: C a f é(2) space rocket(4) => "é 🚀" is 3..10
        let raw = "Caf\u{e9} \u{1F680}";
        for mode in [OffsetMode::Utf8, OffsetMode::Utf16, OffsetMode::CodePoint] {
            let (start, end) = wire(raw, mode, 3, 10);
            let mut typed =
                TypedDocumentResult { offsets: mode.to_proto(), ..typed(raw, vec![chunk(&[(start, end)])]) };
            fill_chunk_text(&mut typed).unwrap();
            assert_eq!(chunk_text(&typed), "\u{e9} \u{1F680}", "{mode:?} {start}..{end}");
        }
    }

    #[test]
    fn an_empty_layer_invents_no_chunk_and_withheld_text_is_not_copied() {
        let mut empty = typed("Caf\u{e9} \u{1F680}", vec![]);
        fill_chunk_text(&mut empty).unwrap();
        assert!(empty.layers[0].annotations.is_empty());

        // A findings answer has no raw_text. A chunk row left beside it
        // must not be given the text the projection withheld.
        let mut withheld = typed("secret", vec![chunk(&[(0, 6)])]);
        withheld.raw_text.clear();
        withheld.withheld_text_len = Some(6);
        fill_chunk_text(&mut withheld).unwrap();
        assert!(chunk_text(&withheld).is_empty());
    }
}
