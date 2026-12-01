//! Hybrid search, index lifecycle, aliases, snapshots, and collection drift
//! over gRPC (`TurboSearchService`, issue `#1221`).

pub mod clauses;
pub mod collection;
mod entry_spans;
pub(crate) mod exec;
#[cfg(test)]
mod exec_tests;
pub mod ingest;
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
mod snapshot_io;
#[cfg(test)]
mod snapshot_span_tests;

pub use registry::SearchRegistry;
pub use service::SearchService;
