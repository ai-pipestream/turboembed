use super::*;
use crate::{ConceptCandidatePath, ConceptInputSource, Concepts};

impl LayerCodec for Concepts {
    fn export(&self, cx: &ExportCx) -> Result<Vec<u8>, ExportError> {
        let mut w = Writer::new();
        put_spans(&mut w, &self.spans, cx)?;
        put_strs(&mut w, &self.scheme_id)?;
        put_strs(&mut w, &self.concept_iri)?;
        put_strs(&mut w, &self.pref_label)?;
        put_f64s(&mut w, &self.score)?;
        put_strs(&mut w, &self.provider_id)?;
        w.usize(self.candidate_path.len())?;
        for &p in &self.candidate_path {
            w.u8(p.to_byte());
        }
        w.usize(self.input_source.len())?;
        for &s in &self.input_source {
            w.u8(s.to_byte());
        }
        Ok(w.finish())
    }

    fn import(data: &[u8], cx: &mut ImportCx, _doc: &Document) -> Result<Self, ExportError> {
        let mut r = Reader::new(data);
        let spans = get_spans(&mut r, cx)?;
        let n = spans.len();
        let scheme_id = get_strs(&mut r)?;
        let concept_iri = get_strs(&mut r)?;
        let pref_label = get_strs(&mut r)?;
        let score = get_f64s(&mut r)?;
        let provider_id = get_strs(&mut r)?;
        want_len(scheme_id.len(), n, "concept scheme_ids")?;
        want_len(concept_iri.len(), n, "concept IRIs")?;
        want_len(pref_label.len(), n, "concept pref_labels")?;
        want_len(score.len(), n, "concept scores")?;
        want_len(provider_id.len(), n, "concept provider_ids")?;

        let path_len = r.usize()?;
        want_len(path_len, n, "concept candidate_paths")?;
        let mut candidate_path = Vec::with_capacity(n.min(1024));
        for _ in 0..path_len {
            let b = r.u8()?;
            let path = ConceptCandidatePath::from_byte(b)
                .ok_or_else(|| malformed(format!("invalid ConceptCandidatePath byte {b}")))?;
            candidate_path.push(path);
        }

        let src_len = r.usize()?;
        want_len(src_len, n, "concept input_sources")?;
        let mut input_source = Vec::with_capacity(n.min(1024));
        for _ in 0..src_len {
            let b = r.u8()?;
            let src = ConceptInputSource::from_byte(b)
                .ok_or_else(|| malformed(format!("invalid ConceptInputSource byte {b}")))?;
            input_source.push(src);
        }

        done(&r, "concepts")?;
        let layer =
            Concepts { spans, scheme_id, concept_iri, pref_label, score, provider_id, candidate_path, input_source };
        layer.check().map_err(|detail| ExportError::InvalidLayer { layer: cx.layer().to_owned(), detail })?;
        Ok(layer)
    }
}
