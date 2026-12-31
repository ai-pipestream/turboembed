use super::*;
use crate::SourceItems;

impl LayerCodec for SourceItems {
    fn export(&self, cx: &ExportCx) -> Result<Vec<u8>, ExportError> {
        let mut w = Writer::new();
        put_spans(&mut w, &self.spans, cx)?;
        put_strs(&mut w, &self.self_ref)?;
        put_strs(&mut w, &self.container_ref)?;
        put_strs(&mut w, &self.label)?;
        put_bools(&mut w, &self.furniture)?;
        Ok(w.finish())
    }
    fn import(data: &[u8], cx: &mut ImportCx, _doc: &Document) -> Result<Self, ExportError> {
        let mut r = Reader::new(data);
        let spans = get_spans(&mut r, cx)?;
        let n = spans.len();
        let self_ref = get_strs(&mut r)?;
        let container_ref = get_strs(&mut r)?;
        let label = get_strs(&mut r)?;
        let furniture = get_bools(&mut r)?;
        want_len(self_ref.len(), n, "references")?;
        want_len(container_ref.len(), n, "container references")?;
        want_len(label.len(), n, "labels")?;
        want_len(furniture.len(), n, "furniture flags")?;
        done(&r, "source items")?;
        Ok(SourceItems { spans, self_ref, container_ref, label, furniture })
    }
}
