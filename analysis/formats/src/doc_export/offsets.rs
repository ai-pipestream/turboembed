//! Source-text character offset conversion mode ([`ExportOffsetMode`]) for
//! document format exporters and round-trip parsers.

use turbo_analysis::{CodePointOffset, CodePointSpan, Document, Span, Utf16Offset, Utf16Span, ViewId};

use super::FormatExportError;

/// Offset unit used when exporting character spans from [`ViewId::SOURCE`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ExportOffsetMode {
    /// Zero-based UTF-8 byte offsets in the source text.
    #[default]
    Utf8,
    /// Zero-based UTF-16 code-unit offsets in the source text.
    Utf16,
    /// Zero-based Unicode scalar value (code point) offsets in the source text.
    CodePoint,
}

impl ExportOffsetMode {
    /// Short lowercase identifier (`"utf8"`, `"utf16"`, `"codepoint"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            ExportOffsetMode::Utf8 => "utf8",
            ExportOffsetMode::Utf16 => "utf16",
            ExportOffsetMode::CodePoint => "codepoint",
        }
    }

    /// Parses `"utf8"`, `"utf16"`, or `"codepoint"` into an [`ExportOffsetMode`].
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "utf8" => Some(ExportOffsetMode::Utf8),
            "utf16" => Some(ExportOffsetMode::Utf16),
            "codepoint" => Some(ExportOffsetMode::CodePoint),
            _ => None,
        }
    }

    /// Converts a UTF-8 byte [`Span`] on `ViewId::SOURCE` into `(start, end)`
    /// in this offset unit using the document's cached
    /// [`OffsetTable`](turbo_analysis::OffsetTable).
    pub fn convert_source_span(self, doc: &Document, source_span: Span) -> Result<(u32, u32), FormatExportError> {
        let source_text = doc.source();
        let len = source_text.len();
        let s = source_span.start as usize;
        let e = source_span.end as usize;
        if s > e || e > len || !source_text.is_char_boundary(s) || !source_text.is_char_boundary(e) {
            return Err(FormatExportError::InvalidData(format!(
                "source span {}..{} is out of bounds or not on a UTF-8 character boundary (source len {})",
                source_span.start, source_span.end, len
            )));
        }
        let table = doc.offsets(ViewId::SOURCE);
        Ok(match self {
            ExportOffsetMode::Utf8 => (source_span.start, source_span.end),
            ExportOffsetMode::Utf16 => {
                let (u_start, u_end) = table.span_to_utf16(source_text, source_span);
                (u_start.0, u_end.0)
            }
            ExportOffsetMode::CodePoint => {
                let (cp_start, cp_end) = table.span_to_code_point(source_text, source_span);
                (cp_start.0, cp_end.0)
            }
        })
    }

    /// Converts `(start, end)` in this offset unit back into a UTF-8 byte
    /// [`Span`] on [`ViewId::SOURCE`].
    pub fn parse_source_span(self, doc: &Document, start: u32, end: u32) -> Result<Span, FormatExportError> {
        let source_text = doc.source();
        let table = doc.offsets(ViewId::SOURCE);
        match self {
            ExportOffsetMode::Utf8 => {
                let s = start as usize;
                let e = end as usize;
                if s > e
                    || e > source_text.len()
                    || !source_text.is_char_boundary(s)
                    || !source_text.is_char_boundary(e)
                {
                    return Err(FormatExportError::InvalidData(format!(
                        "UTF-8 span {start}..{end} is out of bounds or not on a character boundary (source len {})",
                        source_text.len()
                    )));
                }
                Ok(Span::new(start, end))
            }
            ExportOffsetMode::Utf16 => {
                let sp = Utf16Span::try_new(Utf16Offset(start), Utf16Offset(end)).ok_or_else(|| {
                    FormatExportError::InvalidData(format!("UTF-16 span {start}..{end} ends before it starts"))
                })?;
                table
                    .span_from_utf16(source_text, sp)
                    .map_err(|e| FormatExportError::InvalidData(format!("invalid UTF-16 span {start}..{end}: {e}")))
            }
            ExportOffsetMode::CodePoint => {
                let sp = CodePointSpan::try_new(CodePointOffset(start), CodePointOffset(end)).ok_or_else(|| {
                    FormatExportError::InvalidData(format!("code point span {start}..{end} ends before it starts"))
                })?;
                table
                    .span_from_code_point(source_text, sp)
                    .map_err(|e| FormatExportError::InvalidData(format!("invalid code point span {start}..{end}: {e}")))
            }
        }
    }

    /// Projects `span` from `view` to [`ViewId::SOURCE`] via
    /// [`Document::to_source`] and converts the resulting byte span into
    /// `(start, end)` in this offset unit.
    pub fn project_and_convert(
        self,
        doc: &Document,
        view: ViewId,
        span: Span,
    ) -> Result<(u32, u32), FormatExportError> {
        let src_span = doc.to_source(view, span);
        self.convert_source_span(doc, src_span)
    }
}
