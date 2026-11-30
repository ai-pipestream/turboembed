//! Per-collection term statistics for vocabulary drift reports (`#1221`).

use std::collections::{BTreeMap, BTreeSet};

use crate::proto::search::{CollectionInfo, TermFrequencyEntry};

#[derive(Clone)]
pub struct CollectionState {
    pub name: String,
    pub baseline_terms: BTreeSet<String>,
    pub known_terms: BTreeSet<String>,
    pub term_df: BTreeMap<String, u64>,
    pub total_units: u64,
    pub total_length: u64,
    pub oov_alert_threshold: f64,
}

impl CollectionState {
    pub fn to_info(&self) -> CollectionInfo {
        let mean_length = if self.total_units == 0 { 0.0 } else { self.total_length as f64 / self.total_units as f64 };
        CollectionInfo {
            collection_name: self.name.clone(),
            total_units: self.total_units,
            mean_length,
            vocabulary_size: self.known_terms.len() as u64,
            oov_alert_threshold: self.oov_alert_threshold,
            top_terms: top_df_entries(&self.term_df, 16),
        }
    }
}

pub fn top_df_entries(df: &BTreeMap<String, u64>, limit: usize) -> Vec<TermFrequencyEntry> {
    let mut items: Vec<(&String, &u64)> = df.iter().collect();
    items.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
    items.into_iter().take(limit).map(|(t, &c)| TermFrequencyEntry { term: t.clone(), document_frequency: c }).collect()
}
