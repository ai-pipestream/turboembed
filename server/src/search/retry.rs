//! Retries of search writes whose commit outlived the call's deadline
//! (`#2634`). The transport answers `DEADLINE_EXCEEDED` at the deadline
//! even while a commit that already started goes on to finish, so a client
//! that retries must not get a second copy of what that commit wrote: a
//! document the index already holds with the same content is skipped, and
//! a `Reindex` whose target an identical `Reindex` built answers again.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::{Arc, RwLock, Weak};

use crate::api::Result;
use crate::proto::search::{IndexSpec, IndexSummary};
use crate::search::ingest::StagedDocument;
use crate::search::registry::{HybridIndex, RetainedDocument, SearchRegistry, already_exists, bad_arg};

/// The `Reindex` request that built an index: the source as the caller
/// named it, the source index it resolved to then, and the target spec.
/// The source is held weakly and compared by identity, so a source that was
/// deleted and created again under the same name is another source.
#[derive(Clone, Debug)]
pub struct ReindexOrigin {
    requested_source: String,
    source: Weak<RwLock<HybridIndex>>,
    spec: IndexSpec,
}

impl ReindexOrigin {
    pub(crate) fn new(requested_source: String, source: &Arc<RwLock<HybridIndex>>, spec: IndexSpec) -> Self {
        Self { requested_source, source: Arc::downgrade(source), spec }
    }
}

/// Whether two documents were sent with the same content. The chunks
/// compared are the ones the request carried, not the ones the server
/// derived or embedded from them.
fn same_content(a: &RetainedDocument, b: &RetainedDocument) -> bool {
    a.text == b.text && a.graph == b.graph && a.raw_chunks == b.raw_chunks && a.attributes == b.attributes
}

/// The staged documents that are not yet in `docs`. A document already in
/// `docs`, or earlier in the batch, with the same `doc_id` and content is
/// dropped; with the same `doc_id` and other content it refuses the batch.
pub(crate) fn drop_already_indexed(
    index_name: &str,
    docs: &[RetainedDocument],
    staged: Vec<StagedDocument>,
) -> Result<Vec<StagedDocument>> {
    let mut keep = vec![true; staged.len()];
    let mut first: HashMap<&str, usize> = HashMap::with_capacity(staged.len());
    for (i, sd) in staged.iter().enumerate() {
        match first.entry(sd.retained.doc_id.as_str()) {
            Entry::Vacant(v) => {
                v.insert(i);
            }
            Entry::Occupied(o) => {
                if !same_content(&staged[*o.get()].retained, &sd.retained) {
                    return Err(bad_arg(format!(
                        "doc_id `{}` is sent twice in one stream with different content",
                        sd.retained.doc_id
                    )));
                }
                keep[i] = false;
            }
        }
    }
    for d in docs {
        if let Some(&i) = first.get(d.doc_id.as_str()) {
            if !same_content(d, &staged[i].retained) {
                return Err(already_exists(format!(
                    "doc_id `{}` is already in search index `{index_name}` with different content",
                    d.doc_id
                )));
            }
            keep[i] = false;
        }
    }
    if keep.iter().all(|&k| k) {
        return Ok(staged);
    }
    Ok(staged.into_iter().zip(keep).filter_map(|(sd, k)| k.then_some(sd)).collect())
}

/// The summary of the index `spec` names, when a `Reindex` with the same
/// `source_index` and `spec` built it and the index it read is still
/// registered. The name is not resolved again: the first call may have
/// moved an alias named as its source onto this target.
pub(crate) fn rebuilt_target(registry: &SearchRegistry, source_index: &str, spec: &IndexSpec) -> Option<IndexSummary> {
    let target = {
        let indexes = registry.indexes.read().unwrap_or_else(|e| e.into_inner());
        Arc::clone(indexes.get(&spec.index_name)?)
    };
    let (source, summary) = {
        let ix = target.read().unwrap_or_else(|e| e.into_inner());
        let origin = ix.origin.as_ref()?;
        if origin.requested_source != source_index || origin.spec != *spec {
            return None;
        }
        (origin.source.upgrade()?, ix.summary())
    };
    let indexes = registry.indexes.read().unwrap_or_else(|e| e.into_inner());
    indexes.values().any(|ix| Arc::ptr_eq(ix, &source)).then_some(summary)
}
