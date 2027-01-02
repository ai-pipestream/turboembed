//! The lesson examples' tests, in one program. Each file here is a module of
//! it, so the server is linked once for all of them. `--test suite money::`
//! runs the tests of `money.rs`.

/// The examples. Each is a program: its `main` is not called here, its `run`
/// is.
#[allow(dead_code)]
#[path = "../../../manual/examples"]
mod examples {
    pub mod answers;
    pub mod atlas;
    pub mod blocks;
    pub mod catalog;
    pub mod centroids;
    pub mod checks;
    pub mod clients;
    pub mod context;
    pub mod cosine;
    pub mod cuts;
    pub mod distill;
    pub mod drift;
    pub mod entities;
    pub mod export;
    pub mod filters;
    pub mod graph;
    pub mod kmeans;
    pub mod lemmas;
    pub mod models;
    pub mod money;
    pub mod nearest;
    pub mod normalize;
    pub mod offsets;
    pub mod pairs;
    pub mod parse;
    pub mod pii;
    pub mod pooled;
    pub mod quantize;
    pub mod recall;
    pub mod relations;
    pub mod roundtrip;
    pub mod salience;
    pub mod search;
    pub mod solve;
    pub mod stems;
    pub mod stream;
    pub mod tiers;
    pub mod tokens;
    pub mod triples;
    pub mod trips;
    pub mod values;
    pub mod views;
    pub mod widths;
}

mod answers;
mod atlas;
mod blocks;
mod catalog;
mod centroids;
mod clients;
mod copies;
mod cosine;
mod cuts;
mod distill;
mod drift;
mod entities;
mod export;
mod filters;
mod graph;
mod kmeans;
mod lemmas;
mod models;
mod money;
mod nearest;
mod normalize;
mod offsets;
mod pairs;
mod pii;
mod pooled;
mod quantize;
mod recall;
mod relations;
mod roundtrip;
mod salience;
mod search;
mod solve;
mod stems;
mod stream;
mod structure;
mod tokens;
mod trees;
mod values;
mod views;
mod widths;
