//! The order a run leaves a document's layers in.
//!
//! A run that stores its steps' outputs as they finish sorts each
//! document afterwards, so the order does not depend on which step
//! finished first: what came with the document first, in the order it
//! came, then what the steps stored, in step order. That is the order a
//! run that stores stage by stage leaves without sorting.

use super::Analyzer;
use crate::doc::Document;
use crate::layer::KeyId;

/// For each document of a run, the keys that came with it among those
/// the pipeline writes. A store onto such a key is refused, so the run
/// does not put that layer there. No document of nearly every run
/// brings one, and then nothing is kept.
pub(super) struct Arrived(Option<Vec<Vec<KeyId>>>);

impl Analyzer {
    /// What came with `docs` under keys the pipeline writes, taken
    /// before the run stores anything.
    pub(super) fn arrived(&self, docs: &[Document]) -> Arrived {
        if docs.iter().all(|d| self.written(d).next().is_none()) {
            return Arrived(None);
        }
        Arrived(Some(docs.iter().map(|d| self.written(d).collect()).collect()))
    }

    /// The keys of `doc`'s layers that a step of the pipeline writes.
    fn written<'a>(&'a self, doc: &'a Document) -> impl Iterator<Item = KeyId> + 'a {
        doc.entries.iter().map(|e| e.key).filter(|k| self.order_map.contains_key(k))
    }

    /// Sorts each document's layers into the pipeline's order. A layer
    /// in `arrived` keeps the place it came in.
    pub(super) fn settle_order(&self, docs: &mut [Document], arrived: &Arrived) {
        let place = |key: &KeyId, came: &[KeyId]| match self.order_map.get(key) {
            Some(&pos) if !came.contains(key) => (1, pos),
            _ => (0, 0),
        };
        match &arrived.0 {
            None => docs.iter_mut().for_each(|doc| doc.entries.sort_by_key(|e| place(&e.key, &[]))),
            Some(all) => {
                for (doc, came) in docs.iter_mut().zip(all) {
                    doc.entries.sort_by_key(|e| place(&e.key, came));
                }
            }
        }
    }
}
