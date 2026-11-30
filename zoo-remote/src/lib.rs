//! Remote sources for the model zoo (#1613): a turboembed zoo server read
//! over gRPC, and the `TURBO_ZOO_SOURCE` list that names the places a
//! model loads from, the way DJL loads one from an `s3://` address.
//!
//! - [`ZooServer`]: a [`turbo_zoo::Transport`] that reads each file with
//!   the server's `ReadModelFile`, naming the artifact, the path and the
//!   SHA-256 the local index pins, so a server whose index pins other
//!   bytes refuses before sending any. The zoo verifies what arrives by
//!   size, SHA-256 and SHA-512, as it verifies a download from anywhere.
#![cfg_attr(feature = "s3", doc = " - [`S3Bucket`] (the `s3` feature, turbo-zoo's own): an S3 bucket or")]
#![cfg_attr(not(feature = "s3"), doc = " - `S3Bucket` (the `s3` feature, turbo-zoo's own): an S3 bucket or")]
//!   prefix, on AWS or an S3-compatible store such as RustFS, holding
//!   files in the same `blobs/sha256/<hex>` layout, read with one
//!   SigV4-signed GET each.
#![cfg_attr(feature = "gdrive", doc = " - [`GoogleDrive`] (the `gdrive` feature, turbo-zoo's own): a Google")]
#![cfg_attr(not(feature = "gdrive"), doc = " - `GoogleDrive` (the `gdrive` feature, turbo-zoo's own): a Google")]
//!   Drive folder in the same layout, read through the Drive API v3.
//! - [`sources`]: `file:///dir` (a content-addressed store),
//!   `grpc://host:port` and `grpcs://host:port` (a zoo server),
//!   `s3://bucket/prefix`, `gdrive://<folder-id>` and `origin` (the
//!   index's own addresses), tried in the order given. The first
//!   `file://` store also keeps what the sources after it serve.
//! - [`Registry`] (#1744): the kinds of source by scheme, built in and
//!   added by an application ([`Kind`]); `sources` parses through it,
//!   and [`Registry::sources`] opens a user's registered [`Holders`]
//!   (a Drive among them, signed in with a stored Google grant).
//!
//! The licence check stays the local zoo's: no source is asked for an
//! artifact whose terms the user has not accepted, and a zoo server makes
//! its own check before it sends a byte.

#![deny(
    rustdoc::broken_intra_doc_links,
    rustdoc::private_intra_doc_links,
    rustdoc::bare_urls,
    rustdoc::redundant_explicit_links,
    rustdoc::invalid_html_tags
)]

mod registry;
mod server;
mod spec;

pub use registry::{DriveKind, FileKind, Kind, Opened, Registry, S3Kind, Store, ZooServerKind};
pub use server::ZooServer;
pub use spec::{ENV_SOURCE, sources};
#[cfg(feature = "gdrive")]
pub use turbo_zoo::{DriveAuth, GoogleDrive, GoogleOAuth, Grant, Pkce, Renewing};
pub use turbo_zoo::{Holder, Holders, SignIn};
#[cfg(feature = "s3")]
pub use turbo_zoo::{S3Bucket, sigv4};

/// The zoo server's messages and client, generated from
/// server/proto/turbo_training.proto.
pub mod proto {
    #![allow(clippy::all, rustdoc::invalid_html_tags)]
    tonic::include_proto!("turbo.training.v1");
}
