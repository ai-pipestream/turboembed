//! Optional server capabilities and listener configuration ([`Serve`]) passed
//! to [`crate::Server::start`].

use std::net::SocketAddr;
use std::path::PathBuf;

#[cfg(feature = "full")]
use crate::sink::{SinkConfig, SinkReceiver};
#[cfg(feature = "workbench")]
use crate::workbench;
use crate::{AuthConfig, TlsConfig, catalog, config, otel, results};
#[cfg(feature = "full")]
use crate::{concept_schemes, pii_policy, release, sink};

/// What the server serves beyond inference and analysis. `admin` is the
/// explicit opt-in this listener needs before any client may add or remove
/// bundles or vocabulary artifacts, record a licence acceptance or install
/// a model. `vocabulary` is the vocabulary store's directory; without one
/// the store holds nothing and refuses writes. `catalog` is the model
/// catalog, which refuses every call when absent. `training` is the
/// directory static models are trained into; without one only
/// ListTeachers is served. `sink` forwards every
/// document an analysis stream completes to a downstream TurboSinkService;
/// `sink_receiver` serves that service here, handing it each accepted item.
/// The light build has no field for what only a full-only service reads.
#[derive(Debug, Clone, Default)]
pub struct Serve {
    pub admin: bool,
    /// Whether to sync persisted search snapshots; the registry defaults to off.
    #[cfg(feature = "full")]
    pub search_snapshot_sync: Option<bool>,
    /// Zoo mode, which needs a catalog: any user records their own
    /// acceptance and installs, a read fetches a permitted artifact not yet
    /// cached, and the server starts with no model (docs/grpc-catalog.md).
    pub zoo: bool,
    /// Installs every permissive artifact in the background at start,
    /// which needs a catalog (docs/grpc-catalog.md, Prefetch).
    pub prefetch: bool,
    /// The start user whose recorded licence acceptances govern the
    /// models the server loads itself: the binary gives `--catalog-user
    /// USER`, else `$USER` when a catalog or a zoo home is configured, as
    /// the by-id resolution reads it.
    pub catalog_user: Option<String>,
    /// Startup `--accept-terms`: records missing acceptable licences for
    /// `--catalog-user`, else `$USER`, in the acceptance file, and admits
    /// terms it cannot hold for this start only (docs/kserve.md, Licences
    /// at load).
    pub accept_terms: bool,
    /// Without a catalog, the zoo home whose `acceptances.json` the
    /// licence check of a load reads and `--accept-terms` records into, as
    /// `--model id=` does: the binary gives `$TURBO_ZOO_HOME`, else the
    /// default home (docs/zoo.md). None reads no acceptance file.
    pub zoo_home: Option<PathBuf>,
    #[cfg(feature = "full")]
    pub vocabulary: Option<PathBuf>,
    pub catalog: Option<catalog::Catalog>,
    /// Google sign-in for users' Drive sources (docs/grpc-catalog.md).
    pub drive: Option<catalog::DriveSignIn>,
    #[cfg(feature = "full")]
    pub training: Option<PathBuf>,
    /// How long a TrainComponent upload may go without a message before
    /// it is refused and the training slot freed (docs/grpc-training.md);
    /// one minute when `None`.
    #[cfg(feature = "full")]
    pub upload_idle: Option<std::time::Duration>,
    #[cfg(feature = "full")]
    pub sink: Option<SinkConfig>,
    #[cfg(feature = "full")]
    pub sink_search_projection: Option<sink::SinkSearch>,
    #[cfg(feature = "full")]
    pub sink_receiver: Option<SinkReceiver>,
    /// What a request's PiiOutputOptions may turn on
    /// (`--pii-output-allow`, docs/grpc-analysis.md, PII output).
    pub pii_output: results::disclosure::PiiOutputPolicy,
    /// PII value release to granted services (`--pii-grant`, #1909); none
    /// withholds every value.
    #[cfg(feature = "full")]
    pub pii_release: Option<release::ReleaseConfig>,
    /// The encryption keys of the redaction policies' AES-256-GCM and FF1
    /// arms on a server with no `pii_release` (#2111); with one, its
    /// `encryption_keys` serve and this must be empty.
    #[cfg(feature = "full")]
    pub pii_encryption_keys: Vec<release::keys::TokenKeyFile>,
    /// The most bytes one call's request may carry in all, frames
    /// included; `config::DEFAULT_MAX_STREAM_BYTES` when `None`.
    pub max_stream_bytes: Option<u64>,
    pub tls: Option<TlsConfig>,
    pub auth: Option<AuthConfig>,
    pub metrics_listen: Option<SocketAddr>,
    /// Where the external HTTP/JSON edge listens (`--http-listen`,
    /// docs/http-json.md): the OpenAI-style routes, each an adapter over a
    /// gRPC call, under this server's TLS and bearer tokens. Off when `None`.
    pub http_listen: Option<SocketAddr>,
    /// The browser workbench on a port of its own (`--workbench-listen`,
    /// docs/demo.md): the page, and a Connect bridge that calls this
    /// server's gRPC listener as any client does. Off when `None`.
    #[cfg(feature = "workbench")]
    pub workbench: Option<workbench::Workbench>,
    /// Which models gather concurrent `ModelInfer` calls into one device
    /// batch (`--batching`, docs/grpc.md, Request batching); none is no
    /// batching.
    pub batching: Vec<config::BatchingConfig>,
    /// The encoded redaction policies `turbo-pii:redact` serves by name
    /// (`--pii-policy`), converted at start: their key references resolve
    /// through `pii_release`'s token keys or the encryption keys, their
    /// dictionary references through the vocabulary store, and a bad
    /// reference fails start.
    #[cfg(feature = "full")]
    pub pii_policies: pii_policy::PolicyFiles,
    /// The exchange rates `turbo-numeric:converted-money` converts with
    /// (`--exchange-rates`); without them that step fails and names the flag.
    #[cfg(feature = "full")]
    pub exchange_rates: Option<std::sync::Arc<turbo_numeric::EcbRates>>,
    /// Optional OTLP trace export (`--otlp-endpoint` or `OTEL_EXPORTER_OTLP_*`); off when `None`.
    pub otlp: Option<otel::OtlpConfig>,
    /// The operator's analysis profiles (the config file's `profiles`,
    /// #3523), served by `AnalyzeDocumentProgressive` by name once `load`
    /// has checked each against the loaded models.
    #[cfg(feature = "full")]
    pub profiles: Vec<config::ProfileConfig>,
    /// Pre-registered ontology concept schemes served for `turbo:concepts`.
    #[cfg(feature = "full")]
    pub concept_schemes: Vec<concept_schemes::ConceptSchemeSpec>,
    /// Mounts `TurboSinkService.StreamDocuments` feeding accepted items into
    /// [`crate::ontology_trainer::OntologyTrainerRuntime`] (composing with `sink_receiver` if set).
    #[cfg(feature = "full")]
    pub ontology_trainer_sink: bool,
    /// Optional persistence directory for the ontology trainer's `evidence.tevs` snapshot.
    #[cfg(feature = "full")]
    pub ontology_trainer_dir: Option<PathBuf>,
    /// The `--config` file a reload reads again (SIGHUP, ReloadConfig).
    pub reload: Option<config::Reload>,
}
