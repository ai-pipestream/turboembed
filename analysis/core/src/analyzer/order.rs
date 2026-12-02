//! The order a run leaves a document's layers in.
//!
//! A run that stores its steps' outputs as they finish sorts each
//! document afterwards, so the order does not depend on which step
//! finished first: what came with the document first, in the order it
//! came, then what the steps stored, in step order. That is the order a
//! run that stores stage by stage leaves without sorting.

use std::any::Any;
use std::sync::{Arc, Weak};

use super::Analyzer;
use crate::annotate::Step;
use crate::doc::{Document, Entry};
use crate::error::Error;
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

/// Keep an incoming key occupied during stores even when the scheduler hides
/// its optional read. Conditional steps store into clones, so the reservation
/// follows clones and expires for all of them when the run returns.
pub(super) struct OrdinaryRun<'a> {
    pub(super) docs: &'a mut [Document],
    reserved: Vec<Reservation>,
}

struct Reservation {
    index: usize,
    /// Owns the keys until the run ends, including stores that operate on document clones.
    _keys: Arc<Vec<KeyId>>,
    outer: Weak<Vec<KeyId>>,
}

impl Drop for OrdinaryRun<'_> {
    fn drop(&mut self) {
        for reservation in self.reserved.drain(..) {
            self.docs[reservation.index].masked_outputs = reservation.outer;
        }
    }
}

impl Analyzer {
    pub(super) fn ordinary_run<'a>(&self, docs: &'a mut [Document]) -> OrdinaryRun<'a> {
        let mut run = OrdinaryRun { docs, reserved: Vec::new() };
        if !self.masked_keys.is_empty() {
            for (index, doc) in run.docs.iter_mut().enumerate() {
                let mut keys: Vec<_> =
                    doc.entries.iter().map(|e| e.key).filter(|k| self.masked_keys.contains(k)).collect();
                if !keys.is_empty() {
                    if let Some(outer) = doc.masked_outputs.upgrade() {
                        keys.extend_from_slice(&outer);
                    }
                    let keys = Arc::new(keys);
                    let outer = std::mem::replace(&mut doc.masked_outputs, Arc::downgrade(&keys));
                    run.reserved.push(Reservation { index, _keys: keys, outer });
                }
            }
        }
        run
    }
}

pub(super) fn compute_with_mask(step: &dyn Step, docs: &[Document], mask: &[KeyId]) -> Box<dyn Any + Send> {
    if mask.is_empty() {
        return step.compute(docs);
    }
    let mut snapshot = docs.to_vec();
    for doc in &mut snapshot {
        doc.take_entries(mask);
    }
    step.compute(&snapshot)
}

pub(super) fn store_with_mask(
    step: &dyn Step,
    output: Box<dyn Any + Send>,
    docs: &mut [Document],
    status: &mut [Result<(), Error>],
    written: &[KeyId],
    mask: &[KeyId],
) {
    let hidden: Vec<_> =
        if mask.is_empty() { Vec::new() } else { docs.iter_mut().map(|doc| doc.hide_entries(mask)).collect() };
    let masked = MaskedStore { docs, hidden };
    step.store(output, masked.docs, status);
    for doc in masked.docs.iter_mut() {
        for &key in written {
            doc.mark_pipeline_stored(key);
        }
    }
}

struct MaskedStore<'a> {
    docs: &'a mut [Document],
    hidden: Vec<Vec<(usize, Arc<Entry>)>>,
}

impl Drop for MaskedStore<'_> {
    fn drop(&mut self) {
        for (doc, entries) in self.docs.iter_mut().zip(self.hidden.drain(..)) {
            doc.unhide_entries(entries);
        }
    }
}
