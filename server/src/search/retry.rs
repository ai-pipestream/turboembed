//! Retries of search writes whose commit outlived the call's deadline
//! (`#2634`). The transport answers `DEADLINE_EXCEEDED` at the deadline
//! even while a commit that already started goes on to finish, so a client
//! that retries must not get a second copy of what that commit wrote: a
//! document the index already holds with the same content is skipped, and
//! a `Reindex` whose target an identical `Reindex` built answers again.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard, TryLockError, TryLockResult, Weak};
use std::time::Duration;

use crate::api::Result;
use crate::deadline::Deadline;
use crate::proto::search::{IndexSpec, IndexSummary};
use crate::search::ingest::StagedDocument;
use crate::search::registry::{
    ALREADY_EXISTS_FIELD, HybridIndex, RetainedDocument, SearchRegistry, already_exists, bad_arg, bad_state, not_found,
};

/// The `Reindex` request that built an index and the state it left: the
/// source as the caller named it, the source index it read (held weakly and
/// compared by identity, so a source deleted and created again under the
/// same name is another source) and that source's generation then, the
/// target spec, the alias it moved, and the target's generation once built.
#[derive(Clone, Debug)]
pub struct ReindexOrigin {
    requested_source: String,
    source: Weak<RwLock<HybridIndex>>,
    source_generation: u64,
    spec: IndexSpec,
    swap_alias: String,
    pub(crate) target_generation: u64,
}

impl ReindexOrigin {
    pub(crate) fn new(
        requested_source: String,
        source: &Arc<RwLock<HybridIndex>>,
        source_generation: u64,
        spec: IndexSpec,
        swap_alias: &str,
    ) -> Self {
        Self {
            requested_source,
            source: Arc::downgrade(source),
            source_generation,
            spec,
            swap_alias: swap_alias.to_owned(),
            target_generation: 0,
        }
    }
}

/// Whether two documents were sent with the same content. The chunks
/// compared are the ones the request carried, not the ones the server
/// derived or embedded from them.
fn same_content(a: &RetainedDocument, b: &RetainedDocument) -> bool {
    a.text == b.text
        && a.graph == b.graph
        && a.raw_chunks == b.raw_chunks
        && a.attributes == b.attributes
        && a.layout_boxes == b.layout_boxes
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

/// The fields of a `Reindex` request that decide whether it is a retry, and
/// its deadline.
#[derive(Clone, Copy)]
pub(crate) struct ReindexCall<'a> {
    pub source_index: &'a str,
    pub spec: &'a IndexSpec,
    pub swap_alias: &'a str,
    pub deadline: &'a Deadline,
}

/// The summary of the index `spec` names, when this request is a retry of
/// the `Reindex` that built it: the same `source_index`, `spec` and
/// `swap_alias`, and nothing changed since. The source index it read is
/// still registered and no write reached it, no write reached the target,
/// the target is not sealed, and `swap_alias`, when set, still names the
/// target. `source_index` still resolves to the index that call read,
/// unless it is the alias that call moved onto this target.
pub(crate) fn rebuilt_target(registry: &SearchRegistry, call: ReindexCall<'_>) -> Result<Option<IndexSummary>> {
    // A busy pass held no lock it could not take at once. Wait with no
    // guard held, then check again from the start: a write that changed
    // nothing (an identical replay) leaves a retry.
    poll_until(call.deadline, || match check_once(registry, call) {
        Check::Retry(summary) => Some(Some(summary)),
        Check::Other => Some(None),
        Check::Busy => None,
    })
}

/// Calls `ready` until it yields, sleeping a short, growing pause between
/// calls. The wait ends at `deadline`, which a cancelled call trips too,
/// so no lock a write holds keeps a call past its deadline.
fn poll_until<T>(deadline: &Deadline, mut ready: impl FnMut() -> Option<T>) -> Result<T> {
    let mut pause = Duration::from_millis(1);
    loop {
        if let Some(value) = ready() {
            return Ok(value);
        }
        deadline.check_alive()?;
        std::thread::sleep(pause);
        pause = (pause * 2).min(Duration::from_millis(20));
    }
}

/// `lock`'s read guard, waited for by polling until `deadline`.
pub(crate) fn read_until<'a, T>(lock: &'a RwLock<T>, deadline: &Deadline) -> Result<RwLockReadGuard<'a, T>> {
    poll_until(deadline, || available(lock.try_read()))
}

/// The publication writer, waited for with the same cancellable backoff as reads.
pub(super) fn write_until<'a, T>(lock: &'a RwLock<T>, deadline: &Deadline) -> Result<RwLockWriteGuard<'a, T>> {
    poll_until(deadline, || available(lock.try_write()))
}

/// [`SearchRegistry::resolve_index`], with each registry read waited for
/// by polling until `deadline`.
pub(crate) fn resolve_until(
    registry: &SearchRegistry,
    name_or_alias: &str,
    deadline: &Deadline,
) -> Result<Arc<RwLock<HybridIndex>>> {
    if name_or_alias.is_empty() {
        return Err(bad_arg("index_name must not be empty"));
    }
    let target = read_until(&registry.aliases, deadline)?.get(name_or_alias).cloned();
    let target = target.as_deref().unwrap_or(name_or_alias);
    let ix = read_until(&registry.indexes, deadline)?.get(target).cloned();
    ix.ok_or_else(|| not_found(format!("no search index or alias `{name_or_alias}` exists")))
}

enum Check {
    Retry(IndexSummary),
    Other,
    Busy,
}

/// One pass of [`rebuilt_target`]. Every check reads one view: the index
/// map, then the alias map, then the indexes' own locks, the order every
/// other path takes them in, so no alias move or registration lands between
/// two of the checks. An index lock is never waited for under the
/// registry's guards, and neither are the guards themselves: a lock a
/// write holds or waits for ends the pass as `Busy`.
fn check_once(registry: &SearchRegistry, call: ReindexCall<'_>) -> Check {
    let ReindexCall { source_index, spec, swap_alias, .. } = call;
    let Some(indexes) = available(registry.indexes.try_read()) else { return Check::Busy };
    let Some(aliases) = available(registry.aliases.try_read()) else { return Check::Busy };
    let Some(target) = indexes.get(&spec.index_name).map(Arc::clone) else { return Check::Other };
    let Some(ix) = available(target.try_read()) else { return Check::Busy };
    let Some(origin) = ix.origin.as_ref() else { return Check::Other };
    let same_request =
        origin.requested_source == source_index && origin.spec == *spec && origin.swap_alias == swap_alias;
    if !same_request || ix.sealed || ix.generation != origin.target_generation {
        return Check::Other;
    }
    if !swap_alias.is_empty() && aliases.get(swap_alias) != Some(&spec.index_name) {
        return Check::Other;
    }
    let Some(source) = origin.source.upgrade() else { return Check::Other };
    let reads_the_same_source = if !swap_alias.is_empty() && source_index == swap_alias {
        indexes.values().any(|ix| Arc::ptr_eq(ix, &source))
    } else {
        let name = aliases.get(source_index).map_or(source_index, String::as_str);
        indexes.get(name).is_some_and(|ix| Arc::ptr_eq(ix, &source))
    };
    if !reads_the_same_source {
        return Check::Other;
    }
    // The source is never the target: a Reindex builds a new index.
    let Some(src) = available(source.try_read()) else { return Check::Busy };
    if src.generation != origin.source_generation {
        return Check::Other;
    }
    // The registry's guards cover the checks only; the summary scans the
    // target's chunks under its own read lock.
    drop((src, aliases, indexes));
    Check::Retry(ix.summary())
}

/// Recover poisoned guards as on the blocking path. Only contention needs a retry.
fn available<T>(guard: TryLockResult<T>) -> Option<T> {
    match guard {
        Ok(guard) => Some(guard),
        Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

/// [`rebuilt_target`], failed once the deadline passed: a retry writes
/// nothing, so it cannot answer after its deadline.
pub(crate) fn retry_answer(registry: &SearchRegistry, call: ReindexCall<'_>) -> Result<Option<IndexSummary>> {
    let Some(summary) = rebuilt_target(registry, call)? else { return Ok(None) };
    call.deadline.check_alive()?;
    Ok(Some(summary))
}

/// Before a `Reindex` stages its target: `None` when no index has the
/// target's name, the retry's answer when an identical `Reindex` built it,
/// and `ALREADY_EXISTS` otherwise. The name is looked up first, so a target
/// published by an identical call between the two checks still answers.
pub(crate) fn target_free(registry: &SearchRegistry, call: ReindexCall<'_>) -> Result<Option<IndexSummary>> {
    let name = &call.spec.index_name;
    if !read_until(&registry.indexes, call.deadline)?.contains_key(name) {
        return Ok(None);
    }
    match retry_answer(registry, call)? {
        Some(summary) => Ok(Some(summary)),
        None => Err(already_exists(format!("search index `{name}` already exists"))),
    }
}

/// Publishes a built target and binds `swap_alias` to it. The deadline is
/// checked under the registry's index writer, so a call already answered
/// `DEADLINE_EXCEEDED` publishes nothing and swaps no alias. When an
/// identical `Reindex` published first, its target answers this one.
pub(crate) fn publish_or_retry(
    registry: &SearchRegistry,
    dst: HybridIndex,
    call: ReindexCall<'_>,
) -> Result<IndexSummary> {
    match registry.publish_if(dst, call.swap_alias, Some(call.deadline)) {
        Err(f) if f.field == ALREADY_EXISTS_FIELD => retry_answer(registry, call)?.ok_or(f),
        other => other,
    }
}

/// The retained documents of a `Reindex` source, each `doc_id` once. An
/// index written before `doc_id` was unique can hold one twice: identical
/// copies are carried once, and copies with different content refuse the
/// `Reindex`, naming the source.
pub(crate) fn unique_source_documents(source: &str, docs: &[RetainedDocument]) -> Result<Vec<RetainedDocument>> {
    let mut first: HashMap<&str, &RetainedDocument> = HashMap::with_capacity(docs.len());
    let mut out = Vec::with_capacity(docs.len());
    for d in docs {
        match first.entry(d.doc_id.as_str()) {
            Entry::Vacant(v) => {
                v.insert(d);
                out.push(d.clone());
            }
            Entry::Occupied(o) if same_content(o.get(), d) => {}
            Entry::Occupied(_) => {
                return Err(bad_state(format!(
                    "source index `{source}` holds doc_id `{}` twice with different content",
                    d.doc_id
                )));
            }
        }
    }
    Ok(out)
}
