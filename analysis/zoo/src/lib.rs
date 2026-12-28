//! The model zoo: a licence-aware index of the models, classifier heads,
//! lexicons, label centroid sets and datasets the analysis add-ons use,
//! and a fetcher that enforces the licence policy recorded on #326.
//!
//! - [`Licence`] and [`LicenceClass`]: each artifact's licence, by SPDX
//!   identifier, and the class it falls in. An artifact's class is the
//!   most restrictive of its own licence and the licences of the data it
//!   was trained on; the index records both, and the class.
//! - [`Index`]: the artifacts, parsed strictly from the JSON format
//!   docs/zoo.md describes. Refused
//!   artifacts are never listed.
//! - [`Acceptances`]: which user accepted which terms, in a strict JSON
//!   file of its own.
//! - [`Zoo`]: hands out an artifact by id as verified local files, after
//!   checking the user accepted every licence its class needs. Every file
//!   is checked by size, SHA-256 and SHA-512, cached or fetched; a file
//!   served compressed is also checked on the wire before it is unpacked
//!   ([`transfer`]).
//! - [`Holders`]: the sources each user registered, and how each signs
//!   in, in a strict JSON file of its own.
//! - [`Home`]: where the `turbo-zoo` command keeps the cache and the
//!   acceptance file, found from the environment.
//!
//! docs/licences.md is the table of approved and refused datasets and
//! checkpoints the index is built from.

pub mod accept;
pub mod digest;
pub mod error;
pub mod fetch;
pub mod holders;
pub mod home;
pub mod import;
pub mod index;
pub mod licence;
pub mod project;
pub mod score;
pub mod search;
pub mod transfer;

pub use accept::{Acceptance, Acceptances, Shown, UserId};
pub use digest::{GitBlob, Sha256, Sha512};
pub use error::{Check, ZooError};
pub use fetch::{
    Blobs, CacheStatus, Directory, Fetched, Keep, Offline, Sources, Transport, Zoo, most_bytes, unpack, verify,
};
#[cfg(feature = "http")]
pub use fetch::{
    DRIVE_ENDPOINT, DRIVE_READONLY, DriveAuth, GOOGLE_AUTH_ENDPOINT, GOOGLE_TOKEN_ENDPOINT, GoogleDrive, GoogleOAuth,
    Grant, Http, Mirror, OciRegistry, Pkce, Renewing, S3Bucket, sigv4,
};
pub use holders::{HOLDERS_VERSION, Holder, Holders, SignIn};
pub use home::Home;
pub use index::{
    Artifact, ArtifactId, ArtifactRef, Bundle, CPU_TIER_MAX_BYTES, Component, DeviceTier, EDGE_TIER_MAX_BYTES, File,
    Format, Index, Kind, Language, ModelType, RefSelector, Revision, RevisionDate, RevisionNote, Revisions, Task,
    TrainingData, Url, ZooTask, check_manifest,
};
pub use licence::{
    GplAcceptance, Licence, LicenceClass, LocalOnlyReason, Policy, RefusalReason, Requirement, class_of,
};
pub use project::{
    LOCK_FILE, LOCK_VERSION, LockMode, LockedArtifact, LockedRevision, Lockfile, PROJECT_FILE, PROJECT_VERSION,
    Project, ProjectPaths, SyncOptions, SyncedArtifact,
};
pub use score::{
    ArtifactScoreReport, CardEvidence, CardQualityScore, CardScorePart, CatalogScoreReport, EVAL_RECEIPTS_WEIGHT,
    HARDWARE_RECORDS_WEIGHT, HfCardOptions, HfEvalRow, HfHardwareRow, HfReceiptLink, HfRevisionNote,
    LICENCE_AND_DATA_WEIGHT, METRICS_WEIGHT, OwnedCardEvidence, REVISION_NOTES_WEIGHT, SCORE_MARKER_END,
    SCORE_MARKER_START, SCORE_MAX, ScorePartId, ScoreSource, render_hugging_face_card, render_score_section,
    strip_rendered_score_section, upsert_score_section, upsert_score_section_with,
};
pub use search::{DEFAULT_SEARCH_LIMIT, FacetCount, SearchFacets, SearchQuery, SearchResults};
pub use transfer::{Compression, Download};
