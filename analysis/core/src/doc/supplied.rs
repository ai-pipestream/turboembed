//! Occupancy during ordinary stores with masked optional reads.
use super::{Document, KeyId, Status};
use std::sync::Arc;

impl Document {
    fn output_supplied(&self, key: KeyId) -> bool {
        self.masked_outputs.upgrade().is_some_and(|keys| keys.contains(&key))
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
