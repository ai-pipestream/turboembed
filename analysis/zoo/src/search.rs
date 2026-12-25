//! Local index search with multi-field text ranking, facet counts,
//! revision collapsing, and paging.

mod facets;
mod revisions;

pub use facets::{FacetCount, SearchFacets};
use serde::Serialize;

use crate::index::{Artifact, Component, DeviceTier, Index, Language, ZooTask};
use crate::licence::LicenceClass;

/// Default page size (`limit`) for [`SearchQuery`].
pub const DEFAULT_SEARCH_LIMIT: usize = 20;

/// Parameters for [`Index::search`]: optional free-text query, structured
/// filters across five facet dimensions, revision visibility, and paging.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchQuery {
    /// Free-text query matched case-insensitively across artifact `id`,
    /// `title`, and `description`. Empty or whitespace-only matches all entries.
    pub text: String,
    /// Keep only entries serving this [`Component`].
    pub component: Option<Component>,
    /// Keep only entries carrying this [`Language`] tag.
    pub language: Option<Language>,
    /// Keep only entries of this [`LicenceClass`].
    pub licence_class: Option<LicenceClass>,
    /// Keep only entries serving this high-level [`ZooTask`].
    pub task: Option<ZooTask>,
    /// Keep only entries targeting this [`DeviceTier`].
    pub device_tier: Option<DeviceTier>,
    /// When `false` (the default), superseded older revisions of an artifact
    /// are excluded; when `true`, all revisions in the index are searched.
    pub all_revisions: bool,
    /// Zero-based index of the first item returned in [`SearchResults::items`].
    pub offset: usize,
    /// Maximum number of items returned in [`SearchResults::items`]. A `limit`
    /// of `0` performs a count-and-facets-only query returning an empty slice.
    pub limit: usize,
}

impl Default for SearchQuery {
    fn default() -> Self {
        SearchQuery {
            text: String::new(),
            component: None,
            language: None,
            licence_class: None,
            task: None,
            device_tier: None,
            all_revisions: false,
            offset: 0,
            limit: DEFAULT_SEARCH_LIMIT,
        }
    }
}

impl SearchQuery {
    /// Starts a query with free-text `text` and default paging (`offset = 0`,
    /// `limit = DEFAULT_SEARCH_LIMIT`, `all_revisions = false`).
    pub fn new(text: impl Into<String>) -> Self {
        SearchQuery { text: text.into(), ..Self::default() }
    }

    pub fn with_component(mut self, component: Component) -> Self {
        self.component = Some(component);
        self
    }

    pub fn with_language(mut self, language: Language) -> Self {
        self.language = Some(language);
        self
    }

    pub fn with_licence_class(mut self, class: LicenceClass) -> Self {
        self.licence_class = Some(class);
        self
    }

    pub fn with_task(mut self, task: ZooTask) -> Self {
        self.task = Some(task);
        self
    }

    pub fn with_device_tier(mut self, tier: DeviceTier) -> Self {
        self.device_tier = Some(tier);
        self
    }

    pub fn with_all_revisions(mut self, all_revisions: bool) -> Self {
        self.all_revisions = all_revisions;
        self
    }

    pub fn with_offset(mut self, offset: usize) -> Self {
        self.offset = offset;
        self
    }

    pub fn with_limit(mut self, limit: usize) -> Self {
        self.limit = limit;
        self
    }
}

/// Paged results and unpaged facet counts returned by [`Index::search`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SearchResults<'a> {
    /// Total number of matched entries across all pages.
    pub total: usize,
    /// Echoed zero-based page offset from [`SearchQuery::offset`].
    pub offset: usize,
    /// Echoed page limit from [`SearchQuery::limit`].
    pub limit: usize,
    /// Matched entries on the requested page, ordered by relevance then `id`.
    pub items: Vec<&'a Artifact>,
    /// Facet counts computed over all `total` matched entries (before paging).
    pub facets: SearchFacets,
}

impl Index {
    /// Searches the local index with multi-term text matching over `id`,
    /// `title`, and `description`, structured filters, facet aggregation
    /// across the full unpaged result set, and `offset`/`limit` paging.
    pub fn search(&self, query: &SearchQuery) -> SearchResults<'_> {
        let pool = if query.all_revisions { self.all_revisions() } else { self.latest() };
        let candidates = revisions::select_revisions(pool, query.all_revisions);
        let terms = query_terms(&query.text);
        let joined = terms.join(" ");

        let mut scored: Vec<(MatchRank, &Artifact)> = candidates
            .into_iter()
            .filter(|a| matches_filters(a, query))
            .filter_map(|a| score_entry(a, &terms, &joined).map(|rank| (rank, a)))
            .collect();

        scored.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| a.1.id.cmp(&b.1.id))
                .then_with(|| a.1.active_revision().map(|r| r.date).cmp(&b.1.active_revision().map(|r| r.date)))
        });
        let matched: Vec<&Artifact> = scored.into_iter().map(|(_, a)| a).collect();
        let total = matched.len();
        let facets = SearchFacets::of(&matched);
        let items = if query.limit == 0 || query.offset >= total {
            Vec::new()
        } else {
            let end = query.offset.saturating_add(query.limit).min(total);
            matched[query.offset..end].to_vec()
        };

        SearchResults { total, offset: query.offset, limit: query.limit, items, facets }
    }
}

fn matches_filters(a: &Artifact, query: &SearchQuery) -> bool {
    if let Some(c) = query.component
        && a.component != Some(c)
    {
        return false;
    }
    if let Some(lang) = &query.language
        && !a.language.as_ref().is_some_and(|l| l.as_str().eq_ignore_ascii_case(lang.as_str()))
    {
        return false;
    }
    if let Some(class) = query.licence_class
        && a.class != class
    {
        return false;
    }
    if let Some(task) = query.task
        && a.zoo_task() != Some(task)
    {
        return false;
    }
    if let Some(tier) = query.device_tier
        && a.effective_device_tier() != Some(tier)
    {
        return false;
    }
    true
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
struct MatchRank {
    exact_id: bool,
    prefix_id: bool,
    all_in_id: bool,
    exact_title: bool,
    prefix_title: bool,
    all_in_title: bool,
    field_score: usize,
    boundary_score: usize,
}

fn score_entry(a: &Artifact, terms: &[String], joined_query: &str) -> Option<MatchRank> {
    if terms.is_empty() {
        return Some(MatchRank::default());
    }
    let id = fold_text(a.id.as_str());
    let title = fold_text(&a.effective_title());
    let mut raw_desc = a.effective_description().into_owned();
    if let Some(rev) = a.active_revision() {
        raw_desc.push(' ');
        raw_desc.push_str(&rev.reason);
    }
    let desc = fold_text(&raw_desc);

    let mut all_in_id = true;
    let mut all_in_title = true;
    let mut field_score = 0usize;
    let mut boundary_score = 0usize;

    for term in terms {
        let in_id = id.contains(term.as_str());
        let in_title = title.contains(term.as_str());
        let in_desc = desc.contains(term.as_str());
        if !in_id && !in_title && !in_desc {
            return None;
        }
        all_in_id &= in_id;
        all_in_title &= in_title;
        if in_id {
            field_score += 100;
            boundary_score += token_boundary_score(&id, term) * 4;
        } else if in_title {
            field_score += 20;
            boundary_score += token_boundary_score(&title, term) * 2;
        } else {
            field_score += 1;
            boundary_score += token_boundary_score(&desc, term);
        }
    }

    Some(MatchRank {
        exact_id: id == joined_query,
        prefix_id: id.starts_with(joined_query),
        all_in_id,
        exact_title: title == joined_query,
        prefix_title: title.starts_with(joined_query),
        all_in_title,
        field_score,
        boundary_score,
    })
}

/// Scores how cleanly `needle` aligns with alphanumeric token boundaries in
/// `haystack`: `2` for a full-token match, `1` for a token-prefix match, `0`
/// for an interior substring.
fn token_boundary_score(haystack: &str, needle: &str) -> usize {
    let mut best = 0usize;
    for (start, _) in haystack.match_indices(needle) {
        let end = start + needle.len();
        let left_boundary = start == 0 || !haystack[..start].chars().next_back().is_some_and(char::is_alphanumeric);
        if left_boundary {
            let right_boundary =
                end == haystack.len() || !haystack[end..].chars().next().is_some_and(char::is_alphanumeric);
            if right_boundary {
                return 2;
            }
            best = 1;
        }
    }
    best
}

/// Unicode case-folding without external crates: fast lowercase for pure
/// ASCII, and full lower-upper-lower folding for non-ASCII so `ẞ`/`ß`/`SS`,
/// dotted `İ`, and final Greek sigma `ς`/`σ` compare equal.
pub(crate) fn fold_text(text: &str) -> String {
    if text.is_ascii() {
        return text.to_ascii_lowercase();
    }
    let cased = text.to_lowercase().to_uppercase().to_lowercase();
    let mut out = String::with_capacity(cased.len());
    let mut chars = cased.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == 'i' && chars.peek() == Some(&'\u{0307}') {
            chars.next();
            out.push('i');
        } else if ch == '\u{03c2}' {
            out.push('\u{03c3}');
        } else {
            out.push(ch);
        }
    }
    out
}

fn query_terms(text: &str) -> Vec<String> {
    text.split_whitespace().map(fold_text).filter(|t| !t.is_empty()).collect()
}
