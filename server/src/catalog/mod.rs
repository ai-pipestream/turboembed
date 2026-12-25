//! The TurboCatalogService rpcs (proto/turbo_training.proto,
//! docs/grpc-catalog.md): the zoo index the server was started with, the
//! artifacts in its cache, licence acceptances, and installs. Recording
//! and revoking an acceptance and installing are served only with the
//! admin flag or in zoo mode. Listing acceptances and describing,
//! resolving and reading a model are not; in zoo mode a read of a
//! permitted artifact not yet cached fetches it first. Without a catalog
//! every call refuses UNIMPLEMENTED.

// The light build reaches only part of this module (lib.rs).
#![cfg_attr(not(feature = "full"), allow(dead_code, unused_imports))]

mod accept;
pub mod by_id;
mod data;
mod disk;
mod entry;
mod gate;
mod install;
mod read;
mod sources;
mod through;

pub use data::{ByClass, DataDir};
pub(crate) use gate::{Store, Yes, check_load, store};
pub use read::READ_CHUNK_BYTES;
pub use sources::{DriveSignIn, ENV_DRIVE_CLIENT_ID, ENV_DRIVE_CLIENT_SECRET, ENV_DRIVE_REDIRECT, SIGN_IN_SECONDS};

use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use tonic::{Request, Response, Status};
use turbo_zoo::{Acceptances, Index, Licence, LicenceClass, Requirement, Transport, UserId, ZooError};

use crate::api::{
    Failure, TURBO_E_BUNDLE_INTEGRITY, TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_INTERNAL, TURBO_E_INVALID_ARGUMENT,
    TURBO_E_INVALID_STATE, TURBO_E_RUNTIME, TURBO_E_UNSUPPORTED,
};
use crate::kserve::Reply;
use crate::proto::training::turbo_catalog_service_server::TurboCatalogService;
use crate::proto::training::{
    DescribeModelRequest, DescribeModelResponse, FinishDriveSignInRequest, FinishDriveSignInResponse,
    InstallModelRequest, LicenceTerms, ListInstalledModelsRequest, ListInstalledModelsResponse,
    ListLicenceAcceptancesRequest, ListLicenceAcceptancesResponse, ListModelCatalogRequest, ListModelCatalogResponse,
    ListModelSourcesRequest, ListModelSourcesResponse, ReadModelFileRequest, RecordLicenceAcceptanceRequest,
    RecordLicenceAcceptanceResponse, RegisterModelSourceRequest, RegisterModelSourceResponse, RemoveModelSourceRequest,
    RemoveModelSourceResponse, ResolveModelRequest, ResolveModelResponse, RevokeLicenceAcceptanceRequest,
    RevokeLicenceAcceptanceResponse, StartDriveSignInRequest, StartDriveSignInResponse,
};
use crate::status::to_status;

/// What the catalog serves: a zoo index, the zoo's home directory, and how
/// files are fetched. The home holds the cache under `artifacts/` and the
/// acceptance file `acceptances.json`, as the turbo-zoo command keeps them.
/// With a data directory, the acceptances are the directory's instead,
/// shared by every server that opens it (data.rs).
#[derive(Clone)]
pub struct Catalog {
    pub home: PathBuf,
    pub index: Arc<Index>,
    pub transport: Arc<dyn Transport + Send + Sync>,
    pub data: Option<Arc<DataDir>>,
}

impl fmt::Debug for Catalog {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Catalog").field("home", &self.home).field("artifacts", &self.index.list().len()).finish()
    }
}

impl Catalog {
    /// The catalog over HTTPS: the index at `index`, or the built-in one.
    /// With `store` (`file:///dir` or `s3://bucket/prefix`, docs/zoo.md),
    /// each file is read from the store first, and the store keeps every
    /// file fetched from its index address, so a store several servers
    /// share, or one seeded ahead, saves the fetch.
    /// With `data` in place of a store, each file is read from and kept in
    /// that data directory, which also holds the acceptances.
    #[cfg(feature = "catalog-http")]
    pub fn http(
        home: PathBuf,
        index: Option<&std::path::Path>,
        store: Option<&str>,
        data: Option<&std::path::Path>,
    ) -> Result<Catalog, String> {
        let index = match index {
            Some(p) => {
                let bytes = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
                Index::parse(&bytes).map_err(|e| format!("{}: {e}", p.display()))?
            }
            None => Index::builtin(),
        };
        // An entry's address may be a registry's blob, which is read with
        // the anonymous token the registry asks for.
        let origin = turbo_zoo::Sources::https();
        let transport: Arc<dyn Transport + Send + Sync> = match (store, data) {
            (Some(_), Some(_)) => return Err("--catalog-store and --catalog-data are two stores; give one".into()),
            (None, Some(dir)) => return Ok(Catalog::on_data(home, index, Arc::new(origin), DataDir::open(dir)?)),
            (None, None) => Arc::new(origin),
            (Some(store), None) => Arc::new(store_first(store, origin)?),
        };
        Ok(Catalog { home, index: Arc::new(index), transport, data: None })
    }

    /// The catalog on the data directory `data`, fetching what it lacks
    /// from the index's addresses through `origin`.
    pub fn on_data(home: PathBuf, index: Index, origin: Arc<dyn Transport + Send + Sync>, data: DataDir) -> Catalog {
        let transport = Arc::new(data.transport(origin));
        Catalog { home, index: Arc::new(index), transport, data: Some(Arc::new(data)) }
    }

    fn cache(&self) -> PathBuf {
        self.home.join("artifacts")
    }

    fn acceptances_path(&self) -> PathBuf {
        self.home.join("acceptances.json")
    }

    /// The acceptances: the data directory's when there is one, else the
    /// home's acceptance file, empty when there is none yet.
    pub(crate) fn acceptances(&self) -> Result<Acceptances, ZooError> {
        if let Some(d) = &self.data {
            return d.acceptances();
        }
        let p = self.acceptances_path();
        if p.exists() { Acceptances::load(&p) } else { Ok(Acceptances::default()) }
    }
}

/// `store`, which keeps what it lacks, then the index's own addresses.
#[cfg(feature = "catalog-http")]
fn store_first(store: &str, origin: turbo_zoo::Sources) -> Result<turbo_zoo::Sources, String> {
    let list = turbo_zoo::Sources::new();
    let list = if let Some(dir) = store.strip_prefix("file://") {
        if !dir.starts_with('/') && !std::path::Path::new(dir).is_absolute() {
            return Err(format!("{store}: a file:// store names an absolute directory"));
        }
        list.then_keep(store, turbo_zoo::Blobs::new(dir))
    } else if store.starts_with("s3://") {
        list.then_keep(store, turbo_zoo::S3Bucket::new(store)?)
    } else {
        return Err(format!("{store}: a catalog store is file:///dir or s3://bucket/prefix"));
    };
    Ok(list.then("origin", origin))
}

pub(crate) struct CatalogService {
    catalog: Option<Catalog>,
    admin: bool,
    /// The read-through gates and sources in zoo mode; `None` refuses a
    /// read of a file not yet cached.
    through: Option<through::ReadThrough>,
    /// Held by the one install that may run.
    installing: Arc<AtomicBool>,
    /// Held across each read, change and write of the acceptance file.
    accepting: Arc<Mutex<()>>,
    /// Users' registered sources and the Google sign-ins waiting.
    sources: Arc<sources::Sources>,
}

impl CatalogService {
    /// With `prefetch`, every permissive artifact is installed in the
    /// background from now on (through.rs).
    pub(crate) fn new(
        catalog: Option<Catalog>,
        admin: bool,
        zoo: bool,
        prefetch: bool,
        drive: Option<DriveSignIn>,
    ) -> CatalogService {
        let sources = sources::Sources::new(drive);
        let through =
            zoo.then(|| through::ReadThrough { gates: through::Fetching::default(), sources: sources.clone() });
        if prefetch && let Some(c) = &catalog {
            let (c, gates) = (c.clone(), through.as_ref().map(|t| t.gates.clone()).unwrap_or_default());
            tokio::task::spawn_blocking(move || through::prefetch(&c, &gates));
        }
        CatalogService {
            catalog,
            admin,
            through,
            installing: Arc::new(AtomicBool::new(false)),
            accepting: Arc::new(Mutex::new(())),
            sources,
        }
    }

    fn catalog(&self) -> Result<Catalog, Status> {
        self.catalog.clone().ok_or_else(|| {
            plain(Failure::new(TURBO_E_UNSUPPORTED, 0, "no model catalog: start the server with --catalog-dir"))
        })
    }

    /// Admits an acceptance or an install: with the admin flag, or in zoo
    /// mode, where the user a request names is the caller's own word.
    fn admin(&self, what: &str) -> Result<(), Status> {
        if self.admin || self.through.is_some() {
            return Ok(());
        }
        Err(plain(Failure::new(
            TURBO_E_UNSUPPORTED,
            0,
            format!("{what} is admin-only: start the server with --admin or --zoo to serve it"),
        )))
    }
}

pub(crate) fn plain(f: Failure) -> Status {
    to_status(&f, &[])
}

pub(crate) fn invalid(field: u32, m: impl Into<String>) -> Status {
    plain(Failure::new(TURBO_E_INVALID_ARGUMENT, field, m.into()))
}

/// A zoo error as the status it is answered with.
pub(crate) fn zoo_status(e: ZooError) -> Status {
    let code = match &e {
        ZooError::InvalidReference(_) => TURBO_E_INVALID_ARGUMENT,
        ZooError::NotFound(_) => TURBO_E_BUNDLE_NOT_FOUND,
        ZooError::Integrity { .. } | ZooError::Bundle { .. } => TURBO_E_BUNDLE_INTEGRITY,
        ZooError::Index(_)
        | ZooError::Acceptances(_)
        | ZooError::Holders(_)
        | ZooError::Project(_)
        | ZooError::Lock(_)
        | ZooError::Import { .. }
        | ZooError::Refused { .. }
        | ZooError::NotAccepted { .. }
        | ZooError::LocalOnly { .. } => TURBO_E_INVALID_STATE,
        ZooError::Transport { .. } | ZooError::Io { .. } => TURBO_E_RUNTIME,
    };
    plain(Failure::new(code, 0, e.to_string()))
}

pub(crate) fn user(field: u32, s: &str) -> Result<UserId, Status> {
    s.parse().map_err(|e: String| invalid(field, format!("user: {e}")))
}

pub(crate) fn terms(r: &Requirement) -> LicenceTerms {
    LicenceTerms { licence: r.licence.to_string(), text: r.text.clone() }
}

/// The terms a request names, as the turbo-zoo command's `accept` reads
/// them: a licence a user can accept, and a terms address only for a
/// licence without a text of its own.
fn requirement(licence: &str, text: &str) -> Result<Requirement, Status> {
    let licence: Licence = licence.parse().map_err(|e: String| invalid(2, e))?;
    if let Some(reason) = licence.refusal() {
        return Err(invalid(2, format!("{licence}: refused ({reason}); the zoo fetches nothing under it")));
    }
    if licence.class() == LicenceClass::Permissive {
        return Err(invalid(2, format!("{licence} is {}: there is nothing to accept", LicenceClass::Permissive)));
    }
    match (Requirement::of(licence), text) {
        (Some(r), "") => Ok(r),
        (Some(_), _) => Err(invalid(3, format!("{licence} has its own text; give no terms address"))),
        (None, "") => Err(invalid(3, format!("{licence} needs the terms address its catalog entry gives"))),
        (None, t) => Ok(Requirement { licence, text: t.to_owned() }),
    }
}

async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Result<T, Status> + Send + 'static) -> Result<T, Status> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| plain(Failure::new(TURBO_E_INTERNAL, 0, format!("the catalog's task failed: {e}"))))?
}

#[tonic::async_trait]
impl TurboCatalogService for CatalogService {
    type InstallModelStream = install::UpdateStream;
    type ReadModelFileStream = read::ChunkStream;

    async fn list_model_catalog(&self, req: Request<ListModelCatalogRequest>) -> Reply<ListModelCatalogResponse> {
        let catalog = self.catalog()?;
        let req = req.into_inner();
        let who = if req.user.is_empty() { None } else { Some(user(1, &req.user)?) };
        let entries = blocking(move || entry::list(&catalog, who.as_ref(), &req.kind, &req.language)).await?;
        Ok(Response::new(ListModelCatalogResponse { entries }))
    }

    async fn list_installed_models(
        &self,
        _: Request<ListInstalledModelsRequest>,
    ) -> Reply<ListInstalledModelsResponse> {
        let catalog = self.catalog()?;
        let models = blocking(move || {
            Ok(catalog.index.all_revisions().iter().filter_map(|a| entry::installed(&catalog.cache(), a)).collect())
        })
        .await?;
        Ok(Response::new(ListInstalledModelsResponse { models }))
    }

    async fn record_licence_acceptance(
        &self,
        req: Request<RecordLicenceAcceptanceRequest>,
    ) -> Reply<RecordLicenceAcceptanceResponse> {
        self.admin("RecordLicenceAcceptance")?;
        let catalog = self.catalog()?;
        let req = req.into_inner();
        let who = user(1, &req.user)?;
        let r = requirement(&req.licence, &req.terms)?;
        let shown = accept::shown(&catalog, &r, &req.artifact_id, &req.text_sha256)?;
        let lock = self.accepting.clone();
        blocking(move || {
            let _held = lock.lock().unwrap_or_else(|p| p.into_inner());
            accept::record(&catalog, &who, &r, &shown).map(Response::new)
        })
        .await
    }

    async fn revoke_licence_acceptance(
        &self,
        req: Request<RevokeLicenceAcceptanceRequest>,
    ) -> Reply<RevokeLicenceAcceptanceResponse> {
        self.admin("RevokeLicenceAcceptance")?;
        let catalog = self.catalog()?;
        let req = req.into_inner();
        let who = user(1, &req.user)?;
        let r = requirement(&req.licence, &req.terms)?;
        let lock = self.accepting.clone();
        blocking(move || {
            let _held = lock.lock().unwrap_or_else(|p| p.into_inner());
            accept::revoke(&catalog, &who, &r).map(Response::new)
        })
        .await
    }

    async fn list_licence_acceptances(
        &self,
        req: Request<ListLicenceAcceptancesRequest>,
    ) -> Reply<ListLicenceAcceptancesResponse> {
        let catalog = self.catalog()?;
        let req = req.into_inner();
        let who = if req.user.is_empty() { None } else { Some(user(1, &req.user)?) };
        let admin = self.admin || self.through.is_some();
        blocking(move || accept::list(&catalog, who.as_ref(), admin).map(Response::new)).await
    }

    async fn install_model(&self, req: Request<InstallModelRequest>) -> Reply<Self::InstallModelStream> {
        self.admin("InstallModel")?;
        let catalog = self.catalog()?;
        let req = req.into_inner();
        let who = user(1, &req.user)?;
        let stream =
            install::start(catalog, who, req.artifact_id, self.installing.clone(), self.sources.clone()).await?;
        Ok(Response::new(stream))
    }

    async fn describe_model(&self, req: Request<DescribeModelRequest>) -> Reply<DescribeModelResponse> {
        let catalog = self.catalog()?;
        let req = req.into_inner();
        let who = if req.user.is_empty() { None } else { Some(user(1, &req.user)?) };
        let entry = blocking(move || read::describe(&catalog, who.as_ref(), &req.artifact_id)).await?;
        Ok(Response::new(DescribeModelResponse { entry: Some(entry) }))
    }

    async fn resolve_model(&self, req: Request<ResolveModelRequest>) -> Reply<ResolveModelResponse> {
        let catalog = self.catalog()?;
        let req = req.into_inner();
        let who = if req.user.is_empty() { None } else { Some(user(3, &req.user)?) };
        let (entry, path) =
            blocking(move || read::resolve(&catalog, who.as_ref(), &req.sha256, &req.artifact_id)).await?;
        Ok(Response::new(ResolveModelResponse { entry: Some(entry), path }))
    }

    async fn read_model_file(&self, req: Request<ReadModelFileRequest>) -> Reply<Self::ReadModelFileStream> {
        let catalog = self.catalog()?;
        let req = req.into_inner();
        let who = user(1, &req.user)?;
        let through = self.through.clone();
        let stream = read::start(catalog, who, req.artifact_id, req.path, req.sha256, through).await?;
        Ok(Response::new(stream))
    }

    async fn list_model_sources(&self, req: Request<ListModelSourcesRequest>) -> Reply<ListModelSourcesResponse> {
        let catalog = self.catalog()?;
        let req = req.into_inner();
        let who = if req.user.is_empty() { None } else { Some(user(1, &req.user)?) };
        let (s, admin) = (self.sources.clone(), self.admin || self.through.is_some());
        blocking(move || sources::list(&catalog, &s, who.as_ref(), admin).map(Response::new)).await
    }

    async fn register_model_source(
        &self,
        req: Request<RegisterModelSourceRequest>,
    ) -> Reply<RegisterModelSourceResponse> {
        self.admin("RegisterModelSource")?;
        let catalog = self.catalog()?;
        let req = req.into_inner();
        let who = user(1, &req.user)?;
        let (s, operator) = (self.sources.clone(), self.admin);
        blocking(move || {
            let sign_in = sources::SignInAsked { api_key: &req.api_key, s3_keys: req.s3_keys.as_ref() };
            let source = sources::register(&catalog, &s, &who, &req.name, &req.address, sign_in, operator)?;
            Ok(Response::new(RegisterModelSourceResponse { user: who.to_string(), source: Some(source) }))
        })
        .await
    }

    async fn remove_model_source(&self, req: Request<RemoveModelSourceRequest>) -> Reply<RemoveModelSourceResponse> {
        self.admin("RemoveModelSource")?;
        let catalog = self.catalog()?;
        let req = req.into_inner();
        let who = user(1, &req.user)?;
        let s = self.sources.clone();
        blocking(move || {
            let was_registered = sources::remove(&catalog, &s, &who, &req.name)?;
            Ok(Response::new(RemoveModelSourceResponse { user: who.to_string(), was_registered }))
        })
        .await
    }

    async fn start_drive_sign_in(&self, req: Request<StartDriveSignInRequest>) -> Reply<StartDriveSignInResponse> {
        self.admin("StartDriveSignIn")?;
        self.catalog()?;
        let req = req.into_inner();
        let who = user(1, &req.user)?;
        let (authorize_url, state) = sources::start(&self.sources, &who, &req.name, &req.address)?;
        Ok(Response::new(StartDriveSignInResponse { authorize_url, state, expires_in: SIGN_IN_SECONDS as u32 }))
    }

    async fn finish_drive_sign_in(&self, req: Request<FinishDriveSignInRequest>) -> Reply<FinishDriveSignInResponse> {
        self.admin("FinishDriveSignIn")?;
        let catalog = self.catalog()?;
        let req = req.into_inner();
        let who = user(1, &req.user)?;
        let s = self.sources.clone();
        blocking(move || {
            let source = sources::finish(&catalog, &s, &who, &req.state, &req.code)?;
            Ok(Response::new(FinishDriveSignInResponse { user: who.to_string(), source: Some(source) }))
        })
        .await
    }
}
