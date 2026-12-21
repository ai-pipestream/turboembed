//! Facet aggregation over the full unpaged result set of an [`Index::search`](crate::Index::search).

use std::collections::BTreeMap;
use std::fmt::Display;

use serde::Serialize;

use crate::index::{Artifact, Component, DeviceTier, Language, ZooTask};
use crate::licence::LicenceClass;

/// Count of matched entries carrying `value` in one facet dimension.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FacetCount<T> {
    pub value: T,
    pub count: usize,
}

/// Facet counts across all matched entries before paging (`offset` and `limit`).
///
/// Within each dimension, buckets are ordered by descending `count` and
/// tie-broken by ascending `value`. Values with zero matches are omitted.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct SearchFacets {
    pub component: Vec<FacetCount<Component>>,
    pub language: Vec<FacetCount<Language>>,
    pub licence_class: Vec<FacetCount<LicenceClass>>,
    pub task: Vec<FacetCount<ZooTask>>,
    pub device_tier: Vec<FacetCount<DeviceTier>>,
}

impl SearchFacets {
    /// Computes facet counts across all five dimensions over `matched`.
    pub fn of(matched: &[&Artifact]) -> SearchFacets {
        SearchFacets {
            component: count_by(matched.iter().filter_map(|a| a.component)),
            language: count_by(matched.iter().filter_map(|a| a.language.clone())),
            licence_class: count_by(matched.iter().map(|a| a.class)),
            task: count_by(matched.iter().filter_map(|a| a.zoo_task())),
            device_tier: count_by(matched.iter().filter_map(|a| a.effective_device_tier())),
        }
    }
}

fn count_by<T: Ord + Display>(values: impl IntoIterator<Item = T>) -> Vec<FacetCount<T>> {
    let mut counts: BTreeMap<T, usize> = BTreeMap::new();
    for value in values {
        *counts.entry(value).or_insert(0) += 1;
    }
    let mut out: Vec<FacetCount<T>> = counts.into_iter().map(|(value, count)| FacetCount { value, count }).collect();
    out.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.value.to_string().cmp(&b.value.to_string())));
    out
}
