//! JSON-LD section builder, JSONL (`concepts-jsonl`), and RFC 4180 CSV
//! (`concepts-csv`) exporters for the [`Concepts`] (`turbo:concepts`) layer.

use std::borrow::Cow;
use std::fmt::Write as _;
use std::io::Write;

use turbo_analysis::{Document, ViewId};
use turbo_analysis_layers::Concepts;

use super::jsonld_export::{format_json_f64, json_string};
use super::tabular_export::write_csv_field;
use super::{DocumentFormatter, ExportOffsetMode, FormatExportError, OutputFormatDescriptor};

const REQUIRED_LAYERS: &[&str] = &["turbo:concepts"];
const CSV_HEADERS: [&str; 13] = [
    "doc_id",
    "offset_mode",
    "index",
    "start",
    "end",
    "text",
    "scheme_id",
    "concept_iri",
    "pref_label",
    "score",
    "provider_id",
    "candidate_path",
    "input_source",
];

struct ExportedConceptRow<'a> {
    index: usize,
    start: u32,
    end: u32,
    fragments: Vec<(u32, u32)>,
    text: String,
    scheme_id: &'a str,
    concept_iri: &'a str,
    pref_label: &'a str,
    score: f64,
    provider_id: &'a str,
    candidate_path: &'static str,
    input_source: &'static str,
}

fn source_concepts<'a>(doc: &Document, concepts: &'a Concepts) -> Result<Cow<'a, Concepts>, FormatExportError> {
    if concepts.spans.view() == ViewId::SOURCE {
        Ok(Cow::Borrowed(concepts))
    } else {
        doc.project_layer(concepts, ViewId::SOURCE).map(Cow::Owned).map_err(|e| {
            FormatExportError::InvalidData(format!("failed to project turbo:concepts to source view: {e}"))
        })
    }
}

fn collect_concept_rows<'a>(
    doc: &Document,
    concepts: &'a Concepts,
    offsets: ExportOffsetMode,
) -> Result<Vec<ExportedConceptRow<'a>>, FormatExportError> {
    debug_assert_eq!(concepts.spans.view(), ViewId::SOURCE);
    let source_text = doc.source();
    let mut rows = Vec::with_capacity(concepts.spans.len());

    for (ix, occ) in concepts.iter() {
        let (start, end) = offsets.convert_source_span(doc, occ.span)?;
        let mut fragments = Vec::new();
        let mut parts = Vec::new();
        for src_frag in concepts.spans.fragments(ix) {
            let converted = offsets.convert_source_span(doc, src_frag)?;
            fragments.push(converted);
            let part = &source_text[src_frag.range()];
            if !part.is_empty() {
                parts.push(part);
            }
        }
        rows.push(ExportedConceptRow {
            index: ix.get(),
            start,
            end,
            fragments,
            text: parts.join(" "),
            scheme_id: occ.scheme_id,
            concept_iri: occ.concept_iri,
            pref_label: occ.pref_label,
            score: occ.score,
            provider_id: occ.provider_id,
            candidate_path: occ.candidate_path.as_str(),
            input_source: occ.input_source.as_str(),
        });
    }
    Ok(rows)
}

fn format_fragments_json(fragments: &[(u32, u32)]) -> String {
    let mut out = String::from("[");
    for (i, &(fs, fe)) in fragments.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "{{\"start\": {fs}, \"end\": {fe}}}");
    }
    out.push(']');
    out
}

pub(super) fn append_jsonld_concepts(
    doc: &Document,
    offsets: ExportOffsetMode,
    sections: &mut Vec<String>,
) -> Result<(), FormatExportError> {
    let Some(raw_concepts) = doc.get::<Concepts>() else {
        return Ok(());
    };
    let concepts = source_concepts(doc, raw_concepts)?;
    let rows = collect_concept_rows(doc, &concepts, offsets)?;
    let mut s = String::from("    \"turbo:concepts\": [");
    for (pos, r) in rows.iter().enumerate() {
        if pos > 0 {
            s.push_str(", ");
        }
        let frags_json = format_fragments_json(&r.fragments);
        let _ = write!(
            s,
            "{{\"@id\": {}, \"@type\": \"turbo:ConceptTag\", \"index\": {}, \"start\": {}, \"end\": {}, \"fragments\": {frags_json}, \"text\": {}, \"schemeId\": {}, \"prefLabel\": {}, \"score\": {}, \"providerId\": {}, \"candidatePath\": {}, \"inputSource\": {}}}",
            json_string(r.concept_iri),
            r.index,
            r.start,
            r.end,
            json_string(&r.text),
            json_string(r.scheme_id),
            json_string(r.pref_label),
            format_json_f64(r.score),
            json_string(r.provider_id),
            json_string(r.candidate_path),
            json_string(r.input_source),
        );
    }
    s.push(']');
    sections.push(s);
    Ok(())
}

/// Canonical newline-delimited JSON (`concepts-jsonl`) exporter for [`Concepts`].
#[derive(Copy, Clone, Debug, Default)]
pub struct ConceptsJsonlFormatter;

impl DocumentFormatter for ConceptsJsonlFormatter {
    fn descriptor(&self) -> OutputFormatDescriptor {
        OutputFormatDescriptor {
            format_id: "concepts-jsonl",
            display_name: "Concept Tags JSON Lines",
            media_type: "application/x-ndjson; charset=utf-8",
            file_extension: "jsonl",
            binary: false,
            lossless: false,
            required_layers: REQUIRED_LAYERS,
            description: "Newline-delimited JSON export of turbo:concepts with source offsets, scheme ID, concept IRI, preferred label, score, provider ID, candidate path, and input source.",
        }
    }

    fn format_document(
        &self,
        doc_id: &str,
        doc: &Document,
        offsets: ExportOffsetMode,
        out: &mut dyn Write,
    ) -> Result<(), FormatExportError> {
        format_concepts_jsonl(doc_id, doc, offsets, out)
    }
}

/// Formats `doc`'s [`Concepts`] (`turbo:concepts`) layer as LF-terminated JSON Lines.
pub fn format_concepts_jsonl(
    doc_id: &str,
    doc: &Document,
    offsets: ExportOffsetMode,
    out: &mut dyn Write,
) -> Result<(), FormatExportError> {
    let raw_concepts = doc.get::<Concepts>().ok_or(FormatExportError::MissingLayer("turbo:concepts"))?;
    let concepts = source_concepts(doc, raw_concepts)?;
    let rows = collect_concept_rows(doc, &concepts, offsets)?;
    let mut buf = String::new();
    let mode_json = json_string(offsets.as_str());
    let doc_json = json_string(doc_id);
    for r in &rows {
        let frags_json = format_fragments_json(&r.fragments);
        let _ = writeln!(
            buf,
            "{{\"doc_id\": {doc_json}, \"offset_mode\": {mode_json}, \"index\": {}, \"start\": {}, \"end\": {}, \"fragments\": {frags_json}, \"text\": {}, \"scheme_id\": {}, \"concept_iri\": {}, \"pref_label\": {}, \"score\": {}, \"provider_id\": {}, \"candidate_path\": {}, \"input_source\": {}}}",
            r.index,
            r.start,
            r.end,
            json_string(&r.text),
            json_string(r.scheme_id),
            json_string(r.concept_iri),
            json_string(r.pref_label),
            format_json_f64(r.score),
            json_string(r.provider_id),
            json_string(r.candidate_path),
            json_string(r.input_source),
        );
    }
    out.write_all(buf.as_bytes())?;
    Ok(())
}

/// RFC 4180 CSV (`concepts-csv`) exporter for [`Concepts`].
#[derive(Copy, Clone, Debug, Default)]
pub struct ConceptsCsvFormatter;

impl DocumentFormatter for ConceptsCsvFormatter {
    fn descriptor(&self) -> OutputFormatDescriptor {
        OutputFormatDescriptor {
            format_id: "concepts-csv",
            display_name: "Concept Tags CSV Table (RFC 4180)",
            media_type: "text/csv; charset=utf-8",
            file_extension: "csv",
            binary: false,
            lossless: false,
            required_layers: REQUIRED_LAYERS,
            description: "RFC 4180 CSV export of turbo:concepts with CRLF line endings, doubled quote escaping, source offsets, scheme ID, concept IRI, preferred label, score, provider ID, candidate path, and input source.",
        }
    }

    fn format_document(
        &self,
        doc_id: &str,
        doc: &Document,
        offsets: ExportOffsetMode,
        out: &mut dyn Write,
    ) -> Result<(), FormatExportError> {
        format_concepts_csv(doc_id, doc, offsets, out)
    }
}

/// Formats `doc`'s [`Concepts`] (`turbo:concepts`) layer as RFC 4180 CSV with CRLF line endings.
pub fn format_concepts_csv(
    doc_id: &str,
    doc: &Document,
    offsets: ExportOffsetMode,
    out: &mut dyn Write,
) -> Result<(), FormatExportError> {
    let raw_concepts = doc.get::<Concepts>().ok_or(FormatExportError::MissingLayer("turbo:concepts"))?;
    let concepts = source_concepts(doc, raw_concepts)?;
    let rows = collect_concept_rows(doc, &concepts, offsets)?;
    let mut buf = String::new();
    buf.push_str(&CSV_HEADERS.join(","));
    buf.push_str("\r\n");
    let mode_str = offsets.as_str();
    for r in &rows {
        let score_str = format_json_f64(r.score);
        let idx_str = r.index.to_string();
        let start_str = r.start.to_string();
        let end_str = r.end.to_string();
        let fields = [
            doc_id,
            mode_str,
            idx_str.as_str(),
            start_str.as_str(),
            end_str.as_str(),
            r.text.as_str(),
            r.scheme_id,
            r.concept_iri,
            r.pref_label,
            score_str.as_str(),
            r.provider_id,
            r.candidate_path,
            r.input_source,
        ];
        for (i, field) in fields.iter().enumerate() {
            if i > 0 {
                buf.push(',');
            }
            write_csv_field(&mut buf, field);
        }
        buf.push_str("\r\n");
    }
    out.write_all(buf.as_bytes())?;
    Ok(())
}
