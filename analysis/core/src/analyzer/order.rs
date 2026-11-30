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
/// does not put that layer there. Empty for nearly every document, and
/// then nothing is allocated for it.
pub(super) struct Arrived(Vec<Vec<KeyId>>);

impl Analyzer {
    /// What came with `docs` under keys the pipeline writes, taken
    /// before the run stores anything.
    pub(super) fn arrived(&self, docs: &[Document]) -> Arrived {
        let came = |d: &Document| d.entries.iter().map(|e| e.key).filter(|k| self.order_map.contains_key(k)).collect();
        Arrived(docs.iter().map(came).collect())
    }

    /// Sorts each document's layers into the pipeline's order. A layer
    /// in `arrived` keeps the place it came in.
    pub(super) fn settle_order(&self, docs: &mut [Document], arrived: &Arrived) {
        for (doc, came) in docs.iter_mut().zip(&arrived.0) {
            doc.entries.sort_by_key(|e| match self.order_map.get(&e.key) {
                Some(&pos) if !came.contains(&e.key) => (1, pos),
                _ => (0, 0),
            });
        }
    }
}
