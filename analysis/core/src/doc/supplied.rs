//! Occupancy during ordinary stores with masked optional reads.
use super::{Document, KeyId, Status};
use crate::bytes::SourceBytes;
use std::sync::{Arc, Weak};

/// Both decoded bytes and a masked store are uncommon. Share one optional slot so
/// documents built from text keep their original layout and clone cost.
pub(super) enum DocumentContext {
    Decoded(SourceBytes),
    Masked { outer: Option<Arc<DocumentContext>>, keys: Weak<Vec<KeyId>> },
}

impl Document {
    pub(crate) fn reserve_outputs(&mut self, keys: &Arc<Vec<KeyId>>) {
        // A callback may retain a clone from a completed run. Reuse its underlying
        // context rather than accumulating an expired frame at each subsequent run.
        while let Some(DocumentContext::Masked { outer, keys }) = self.context.as_deref()
            && keys.strong_count() == 0
        {
            self.context = outer.clone();
        }
        let outer = self.context.take();
        self.context = Some(Arc::new(DocumentContext::Masked { outer, keys: Arc::downgrade(keys) }));
    }

    pub(crate) fn release_outputs(&mut self, keys: &Arc<Vec<KeyId>>) {
        if let Some(DocumentContext::Masked { outer, keys: current }) = self.context.as_deref()
            && std::ptr::eq(current.as_ptr(), Arc::as_ptr(keys))
        {
            self.context = outer.clone();
        }
    }

    /// The bytes the document was decoded from, with their alignment to view 0.
    pub fn source_bytes(&self) -> Option<&SourceBytes> {
        let mut context = self.context.as_deref();
        while let Some(value) = context {
            match value {
                DocumentContext::Decoded(source) => return Some(source),
                DocumentContext::Masked { outer, .. } => context = outer.as_deref(),
            }
        }
        None
    }

    fn output_supplied(&self, key: KeyId) -> bool {
        let mut context = self.context.as_deref();
        while let Some(DocumentContext::Masked { outer, keys }) = context {
            if keys.upgrade().is_some_and(|keys| keys.contains(&key)) {
                return true;
            }
            context = outer.as_deref();
        }
        false
    }

    pub(super) fn output_occupied(&self, key: KeyId) -> bool {
        self.has(key) || self.output_supplied(key)
    }

    pub(crate) fn mark_pipeline_stored(&mut self, key: KeyId) {
        if let Some(pos) = self.entries.iter().rposition(|e| e.key == key)
            && matches!(self.entries[pos].status, Status::Complete)
            && !self.entries[pos].from_pipeline
            && !self.output_supplied(key)
        {
            Arc::make_mut(&mut self.entries[pos]).from_pipeline = true;
        }
    }
}
