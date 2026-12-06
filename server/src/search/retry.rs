//! Retries of search writes whose commit outlived the call's deadline
//! (`#2634`). The transport answers `DEADLINE_EXCEEDED` at the deadline
//! even while a commit that already started goes on to finish, so a client
//! that retries must not get a second copy of what that commit wrote: a
//! document the index already holds with the same content is skipped, and
//! a `Reindex` whose target an identical `Reindex` built answers again.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::{Arc, RwLock, RwLockReadGuard, TryLockError, TryLockResult, Weak};
use std::time::Duration;

use crate::api::Result;
use crate::deadline::Deadline;
use crate::proto::search::{IndexSpec, IndexSummary};
use crate::search::ingest::StagedDocument;
use crate::search::registry::{
    ALREADY_EXISTS_FIELD, HybridIndex, RetainedDocument, SearchRegistry, alias_is_available, already_exists, bad_arg,
    bad_state, name_is_free, not_found,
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
    match settled(registry, call)? {
        Check::Retry(summary) => Ok(Some(summary)),
        _ => Ok(None),
    }
}

/// The first pass of [`check_once`] that answers. A pass that found a lock
/// held answers nothing and keeps no guard: wait, then check again from the
/// start, so a write that changed nothing (an identical replay) leaves a
/// retry.
fn settled(registry: &SearchRegistry, call: ReindexCall<'_>) -> Result<Check> {
    poll_until(call.deadline, || check_once(registry, call))
}

/// Calls `ready` until it yields, sleeping a short, growing pause between
/// calls. The wait ends at `deadline`, which a cancelled call trips too,
/// so no lock a write holds keeps a call past its deadline. The deadline is
/// checked before each attempt and again once `ready` yields a value.
/// If the call has ended, the value is discarded and any guard it holds
/// is dropped. The callback itself can do guarded work before yielding.
pub(crate) fn poll_until<T>(deadline: &Deadline, ready: impl FnMut() -> Option<T>) -> Result<T> {
    poll_paced(Duration::from_millis(1), Duration::from_millis(20), deadline, ready)
}

/// [`poll_until`] with pauses that start at `first` and double up to `max`.
pub(crate) fn poll_paced<T>(
    first: Duration,
    max: Duration,
    deadline: &Deadline,
    mut ready: impl FnMut() -> Option<T>,
) -> Result<T> {
    let mut pause = first;
    loop {
        deadline.check_alive()?;
        if let Some(value) = ready() {
            deadline.check_alive()?;
            return Ok(value);
        }
        std::thread::sleep(pause);
        pause = (pause * 2).min(max);
    }
}

/// `lock`'s read guard, waited for by polling until `deadline`.
pub(crate) fn read_until<'a, T>(lock: &'a RwLock<T>, deadline: &Deadline) -> Result<RwLockReadGuard<'a, T>> {
    poll_until(deadline, || available(lock.try_read()))
}

/// [`SearchRegistry::resolve_index`], with the registry's guards waited
/// for by polling until `deadline`. The alias and its target are read in
/// one view, the index map then the alias map as every other path takes
/// them, so a target repointed and deleted between the two reads is not
/// resolved.
pub(crate) fn resolve_until(
    registry: &SearchRegistry,
    name_or_alias: &str,
    deadline: &Deadline,
) -> Result<Arc<RwLock<HybridIndex>>> {
    if name_or_alias.is_empty() {
        return Err(bad_arg("index_name must not be empty"));
    }
    let ix = poll_until(deadline, || {
        if !registry.admission.open() {
            return None;
        }
        let indexes = available(registry.indexes.try_read())?;
        let aliases = available(registry.aliases.try_read())?;
        let target = aliases.get(name_or_alias).map_or(name_or_alias, String::as_str);
        Some(indexes.get(target).cloned())
    })?;
    ix.ok_or_else(|| not_found(format!("no search index or alias `{name_or_alias}` exists")))
}

enum Check {
    Retry(IndexSummary),
    /// No index has the target's name: whether the name and swap alias are
    /// free of every other index and alias.
    Absent(Result<()>),
    /// An index has the target's name and this call is not its retry.
    Other,
}

/// One pass of [`settled`]. Every check reads one view: the index
/// map, then the alias map, then the indexes' own locks, the order every
/// other path takes them in, so no alias move or registration lands between
/// two of the checks. An index lock is never waited for under the
/// registry's guards, and neither are the guards themselves: a lock a
/// write holds or waits for ends the pass with `None`.
fn check_once(registry: &SearchRegistry, call: ReindexCall<'_>) -> Option<Check> {
    let ReindexCall { source_index, spec, swap_alias, .. } = call;
    if !registry.admission.open() {
        return None;
    }
    let indexes = available(registry.indexes.try_read())?;
    let aliases = available(registry.aliases.try_read())?;
    let Some(target) = indexes.get(&spec.index_name).map(Arc::clone) else {
        let name = &spec.index_name;
        let free = name_is_free(&indexes, &aliases, name).and_then(|()| alias_is_available(&indexes, name, swap_alias));
        return Some(Check::Absent(free));
    };
    let ix = available(target.try_read())?;
    let Some(origin) = ix.origin.as_ref() else { return Some(Check::Other) };
    let same_request =
        origin.requested_source == source_index && origin.spec == *spec && origin.swap_alias == swap_alias;
    if !same_request || ix.sealed || ix.generation != origin.target_generation {
        return Some(Check::Other);
    }
    if !swap_alias.is_empty() && aliases.get(swap_alias) != Some(&spec.index_name) {
        return Some(Check::Other);
    }
    let Some(source) = origin.source.upgrade() else { return Some(Check::Other) };
    let reads_the_same_source = if !swap_alias.is_empty() && source_index == swap_alias {
        indexes.values().any(|ix| Arc::ptr_eq(ix, &source))
    } else {
        let name = aliases.get(source_index).map_or(source_index, String::as_str);
        indexes.get(name).is_some_and(|ix| Arc::ptr_eq(ix, &source))
    };
    if !reads_the_same_source {
        return Some(Check::Other);
    }
    // The source is never the target: a Reindex builds a new index.
    let src = available(source.try_read())?;
    if src.generation != origin.source_generation {
        return Some(Check::Other);
    }
    // The registry's guards cover the checks only; the summary scans the
    // target's chunks under its own read lock.
    drop((src, aliases, indexes));
    Some(Check::Retry(ix.summary()))
}

/// Recover poisoned guards as on the blocking path. Only contention needs a retry.
pub(super) fn available<T>(guard: TryLockResult<T>) -> Option<T> {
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
/// target's name or alias, the retry's answer when an identical `Reindex`
/// built it, and `ALREADY_EXISTS` otherwise. Publication checks both names
/// again under the writers. All three are told apart in one view of
/// the registry, so a target deleted or published while the check waits is
/// seen as it is when the check answers.
pub(crate) fn target_free(registry: &SearchRegistry, call: ReindexCall<'_>) -> Result<Option<IndexSummary>> {
    match settled(registry, call)? {
        Check::Absent(free) => free.map(|()| None),
        Check::Retry(summary) => {
            call.deadline.check_alive()?;
            Ok(Some(summary))
        }
        Check::Other => Err(already_exists(format!("search index `{}` already exists", call.spec.index_name))),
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
    let name = dst.spec.index_name.clone();
    let summary = publication_summary(&dst, registry, call.deadline);
    // Never wait for the alias writer while holding the index writer:
    // a pass that finds either held lets both go and tries again. Readers
    // that arrive meanwhile queue behind this publication.
    let (mut indexes, mut aliases) = registry.admission.publish(call.deadline, || {
        let indexes = available(registry.indexes.try_write())?;
        let aliases = available(registry.aliases.try_write())?;
        Some((indexes, aliases))
    })?;
    let free =
        name_is_free(&indexes, &aliases, &name).and_then(|()| alias_is_available(&indexes, &name, call.swap_alias));
    if let Err(f) = free {
        drop((indexes, aliases));
        return if f.field == ALREADY_EXISTS_FIELD { retry_answer(registry, call)?.ok_or(f) } else { Err(f) };
    }
    call.deadline.check_alive()?;
    indexes.insert(name.clone(), Arc::new(RwLock::new(dst)));
    if !call.swap_alias.is_empty() {
        aliases.insert(call.swap_alias.to_owned(), name);
    }
    Ok(summary)
}

/// The reply summary scans every chunk, so it is built before either
/// registry writer is taken: nothing else waits on the registry for it,
/// and a call that ends meanwhile is refused before anything is published.
fn publication_summary(dst: &HybridIndex, registry: &SearchRegistry, deadline: &Deadline) -> IndexSummary {
    #[cfg(test)]
    if let Some(hook) = WHILE_SUMMARY.with(|h| h.take()) {
        hook(registry, deadline);
    }
    #[cfg(not(test))]
    let _ = (registry, deadline);
    dst.summary()
}

#[cfg(test)]
type SummaryHook = fn(&SearchRegistry, &Deadline);

#[cfg(test)]
thread_local! {
    /// Runs once, as the next publication summary is built.
    pub(super) static WHILE_SUMMARY: std::cell::Cell<Option<SummaryHook>> = const { std::cell::Cell::new(None) };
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
