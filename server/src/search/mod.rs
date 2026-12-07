//! Hybrid search, index lifecycle, aliases, snapshots, and collection drift
//! over gRPC (`TurboSearchService`, issue `#1221`).

mod admission;
#[cfg(test)]
mod admission_tests;
pub mod clauses;
pub mod collection;
#[cfg(test)]
mod create_tests;
#[cfg(test)]
mod entry_span_tests;
mod entry_spans;
pub(crate) mod exec;
#[cfg(test)]
mod exec_tests;
#[cfg(test)]
mod fold_tests;
mod graph_text;
#[cfg(test)]
mod graph_text_tests;
pub mod ingest;
#[cfg(test)]
mod namespace_tests;
#[cfg(test)]
mod phrase_tests;
pub mod query;
pub mod registry;
pub(crate) mod retry;
#[cfg(test)]
mod retry_race_tests;
#[cfg(test)]
mod retry_tests;
pub mod segment;
pub mod service;
pub mod snapshot;
#[cfg(test)]
mod snapshot_finite_tests;
#[cfg(test)]
mod snapshot_graph_check_tests;
#[cfg(test)]
mod snapshot_graph_text_tests;
mod snapshot_io;
#[cfg(test)]
mod snapshot_lock_tests;
#[cfg(test)]
mod snapshot_rows_tests;
#[cfg(test)]
mod snapshot_size_tests;
#[cfg(test)]
mod snapshot_span_tests;
mod snapshot_staging;
#[cfg(test)]
mod view_span_entry_tests;
#[cfg(test)]
mod view_span_tests;

pub use registry::SearchRegistry;
pub use service::SearchService;
