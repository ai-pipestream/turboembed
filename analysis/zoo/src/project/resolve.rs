//! Resolving `turbo-zoo.yaml` and companion artifacts (standalone tokenizers
//! and base encoders for unbundled heads) into a pinned [`Lockfile`].

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::error::ZooError;
use crate::index::{Artifact, ArtifactId, ArtifactRef, Component, File, Format, Index, Kind, MANIFEST};

use super::lock::{LockedArtifact, Lockfile};
use super::yaml::Project;

/// How [`resolve_lock`] treats entries already present in an existing
/// [`Lockfile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LockMode {
    /// Keep already-locked entries that still satisfy `turbo-zoo.yaml`;
    /// resolve only newly added or changed selectors against the index.
    Preserve,
    /// Re-resolve every entry in `turbo-zoo.yaml` (and its companions)
    /// against the index so unpinned selectors move to the newest revision.
    Upgrade,
}

impl Index {
    /// Companion artifacts in this index that `artifact` requires at runtime:
    /// - For an unbundled [`Kind::Head`] (one without its own `manifest.json`),
    ///   any base encoder [`Kind::Model`] named in `trained_on`;
    /// - For a [`Kind::Model`] or [`Kind::Head`] without a complete embedded
    ///   tokenizer, any standalone `<encoder>-tokenizer` entry named in
    ///   `trained_on`.
    pub fn companions<'a>(&'a self, artifact: &Artifact) -> Result<Vec<&'a Artifact>, ZooError> {
        let mut out: Vec<&'a Artifact> = Vec::new();
        let mut push_unique = |cand: &'a Artifact| {
            if cand.id != artifact.id && !out.iter().any(|e| e.id == cand.id) {
                out.push(cand);
            }
        };

        if artifact.kind == Kind::Head && !has_bundle_manifest(&artifact.files) {
            for t in &artifact.trained_on {
                if let Some(enc) = self.find_base_encoder(&artifact.id, &t.name)? {
                    push_unique(enc);
                }
            }
        }

        if !has_complete_tokenizer(artifact) {
            for t in &artifact.trained_on {
                if let Some(tok) = self.find_companion_tokenizer(&artifact.id, &t.name)? {
                    push_unique(tok);
                }
            }
        }

        Ok(out)
    }

    fn check_not_refused(&self, candidate_id: &str) -> Result<(), ZooError> {
        if let Some(r) = self.refused().iter().find(|r| r.id.as_str() == candidate_id) {
            return Err(ZooError::Refused { id: r.id.clone(), licences: r.licences.clone() });
        }
        Ok(())
    }

    fn find_base_encoder(&self, owner_id: &ArtifactId, trained_name: &str) -> Result<Option<&Artifact>, ZooError> {
        let name = trained_name.trim();
        if name.is_empty() {
            return Ok(None);
        }
        let full_slug = slug_of(name);
        if let Some(s) = &full_slug {
            self.check_not_refused(s)?;
        }
        let models = || {
            self.latest().iter().filter(|m| m.kind == Kind::Model && &m.id != owner_id && !is_standalone_tokenizer(m))
        };

        if let Some(by_bundle) =
            models().find(|m| m.bundle.as_ref().is_some_and(|b| b.model.eq_ignore_ascii_case(name)))
        {
            return Ok(Some(by_bundle));
        }
        if let Some(s) = &full_slug
            && let Some(by_slug) = models().find(|m| m.id.as_str() == s)
        {
            return Ok(Some(by_slug));
        }
        if let Some((_, repo)) = name.rsplit_once('/')
            && let Some(tail_slug) = slug_of(repo)
        {
            self.check_not_refused(&tail_slug)?;
            let matches: Vec<&Artifact> = models().filter(|m| m.id.as_str() == tail_slug).collect();
            if let [single] = matches.as_slice() {
                return Ok(Some(*single));
            }
        }
        Ok(None)
    }

    fn find_companion_tokenizer(
        &self,
        owner_id: &ArtifactId,
        trained_name: &str,
    ) -> Result<Option<&Artifact>, ZooError> {
        let name = trained_name.trim();
        if name.is_empty() {
            return Ok(None);
        }
        let mut candidates = Vec::new();
        if let Some(s) = slug_of(name) {
            candidates.push(format!("{s}-tokenizer"));
        }
        if let Some((_, repo)) = name.rsplit_once('/')
            && let Some(tail) = slug_of(repo)
        {
            let tok = format!("{tail}-tokenizer");
            if !candidates.contains(&tok) {
                candidates.push(tok);
            }
        }
        for tok_id in &candidates {
            self.check_not_refused(tok_id)?;
            if let Some(found) = self
                .latest()
                .iter()
                .find(|m| &m.id != owner_id && is_standalone_tokenizer(m) && m.id.as_str() == tok_id)
            {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }
}

fn has_bundle_manifest(files: &[File]) -> bool {
    files.iter().any(|f| f.path.as_str() == MANIFEST)
}

fn is_standalone_tokenizer(a: &Artifact) -> bool {
    tokenizer(a.format, a.component, &a.id)
}

fn tokenizer(format: Format, component: Option<Component>, id: &ArtifactId) -> bool {
    format == Format::Sentencepiece || component == Some(Component::Tokenizer) || id.as_str().ends_with("-tokenizer")
}

impl Lockfile {
    /// Heads with neither a bundled manifest nor a base encoder among their
    /// direct companions. A standalone tokenizer can also be a model.
    pub fn heads_without_encoder(&self) -> impl Iterator<Item = &LockedArtifact> {
        let covered: BTreeSet<_> = self
            .entries()
            .iter()
            .filter(|a| a.kind == Kind::Model && !tokenizer(a.format, a.component, &a.id))
            .flat_map(|a| &a.dependency_of)
            .collect();
        self.entries()
            .iter()
            .filter(move |a| a.kind == Kind::Head && !has_bundle_manifest(&a.files) && !covered.contains(&a.id))
    }
}

fn has_complete_tokenizer(a: &Artifact) -> bool {
    if !matches!(a.kind, Kind::Model | Kind::Head) || is_standalone_tokenizer(a) || has_bundle_manifest(&a.files) {
        return true;
    }
    if a.files.iter().any(|f| matches!(f.path.as_str(), "tokenizer.json" | "vocab.json")) {
        return true;
    }
    let has_spm = a.files.iter().any(|f| f.path.as_str() == "spm.model");
    let has_cfg = a.files.iter().any(|f| f.path.as_str() == "config.json");
    has_spm && has_cfg
}

/// Converts a publisher repository or model identifier (`BAAI/bge-small-en-v1.5`,
/// `microsoft/deberta-v3-small`) to a canonical zoo id slug when all characters
/// map cleanly to `[a-z0-9._-]`.
fn slug_of(name: &str) -> Option<String> {
    if name.is_empty() || name.contains(' ') {
        return None;
    }
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        match ch {
            'A'..='Z' => out.push(ch.to_ascii_lowercase()),
            'a'..='z' | '0'..='9' | '.' | '-' => out.push(ch),
            '/' | '_' => out.push('-'),
            _ => return None,
        }
    }
    out.parse::<ArtifactId>().ok().map(|id| id.to_string())
}

/// Resolves `project` against `index` (and optional `existing` lockfile) into
/// a complete pinned [`Lockfile`], including transitive companion artifacts.
pub fn resolve_lock(
    project: &Project,
    existing: Option<&Lockfile>,
    index: &Index,
    mode: LockMode,
) -> Result<Lockfile, ZooError> {
    resolve_with_fresh(project, existing, index, mode, &BTreeSet::new())
}

/// Adds or updates `refs` in `project` and resolves the updated [`Lockfile`],
/// freshly resolving every added/updated reference against `index` while
/// preserving untouched entries from `existing`.
pub fn add_to_project(
    project: &mut Project,
    existing: Option<&Lockfile>,
    index: &Index,
    refs: &[ArtifactRef],
) -> Result<Lockfile, ZooError> {
    if refs.is_empty() {
        return Err(ZooError::Project("at least one artifact reference is required".into()));
    }
    let mut batch_ids: BTreeMap<&ArtifactId, &ArtifactRef> = BTreeMap::new();
    for r in refs {
        if let Some(prev) = batch_ids.insert(&r.id, r)
            && prev != r
        {
            return Err(ZooError::Project(format!("conflicting selectors for `{}`: `{prev}` and `{r}`", r.id)));
        }
        index.resolve_ref(r)?;
    }
    let mut fresh_ids = BTreeSet::new();
    for r in refs {
        fresh_ids.insert(r.id.clone());
        project.set(r.clone());
    }
    resolve_with_fresh(project, existing, index, LockMode::Preserve, &fresh_ids)
}

fn resolve_with_fresh(
    project: &Project,
    existing: Option<&Lockfile>,
    index: &Index,
    mode: LockMode,
    fresh_ids: &BTreeSet<ArtifactId>,
) -> Result<Lockfile, ZooError> {
    let mut chosen: BTreeMap<ArtifactId, Artifact> = BTreeMap::new();
    let mut requested_ids: BTreeSet<ArtifactId> = BTreeSet::new();
    let mut queue: VecDeque<ArtifactId> = VecDeque::new();

    for reference in project.artifacts() {
        let preserve = mode == LockMode::Preserve && !fresh_ids.contains(&reference.id);
        let artifact = match existing.and_then(|l| l.get(&reference.id)).filter(|e| preserve && e.satisfies(reference))
        {
            Some(locked) => locked.to_artifact(),
            None => index.resolve_ref(reference)?.clone(),
        };
        requested_ids.insert(reference.id.clone());
        chosen.insert(reference.id.clone(), artifact);
        queue.push_back(reference.id.clone());
    }

    let mut dependency_of: BTreeMap<ArtifactId, BTreeSet<ArtifactId>> = BTreeMap::new();
    while let Some(parent_id) = queue.pop_front() {
        let parent = chosen.get(&parent_id).expect("queued id is in chosen").clone();
        let companions = index.companions(&parent)?;
        let parent_is_fresh = mode == LockMode::Upgrade || fresh_ids.contains(&parent_id);
        for comp in companions {
            dependency_of.entry(comp.id.clone()).or_default().insert(parent_id.clone());
            if !chosen.contains_key(&comp.id) {
                let comp_artifact = match existing.and_then(|l| l.get(&comp.id)).filter(|_| !parent_is_fresh) {
                    Some(locked) => locked.to_artifact(),
                    None => comp.clone(),
                };
                chosen.insert(comp.id.clone(), comp_artifact);
                queue.push_back(comp.id.clone());
            }
        }
    }

    let entries: Vec<LockedArtifact> = chosen
        .into_iter()
        .map(|(id, artifact)| {
            let requested = requested_ids.contains(&id);
            let deps = dependency_of.remove(&id).unwrap_or_default().into_iter().collect();
            LockedArtifact::from_artifact(&artifact, requested, deps)
        })
        .collect();
    Lockfile::new(entries)
}
