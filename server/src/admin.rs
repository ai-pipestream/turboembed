//! The admin calls of AnalysisService, LoadBundle, UnloadBundle and
//! ReloadConfig, as both builds serve them (docs/grpc-analysis.md,
//! docs/kserve-lite.md). The server serves them only when started with
//! the admin flag (default off), and a request's registration is its own
//! Arc identity from registration through loading and rollback. The light
//! build loads no GLiNER or relation package and binds no vocabulary: it
//! refuses either by name, naming the build.

use std::sync::Arc;

use tonic::{Response, Status};

use crate::api::{Failure, TURBO_E_INTERNAL, TURBO_E_INVALID_STATE, TURBO_E_UNSUPPORTED};
use crate::capabilities::{bundle_capabilities, load_config};
use crate::catalog::Catalog;
use crate::kserve::Reply;
use crate::proto::result::{
    LoadBundleRequest, LoadBundleResponse, ReloadConfigResponse, UnloadBundleRequest, UnloadBundleResponse,
};
use crate::state::{BoundVocabulary, Served, State};
use crate::status::to_status;

fn plain(f: Failure) -> Status {
    to_status(&f, &[])
}

/// The refusal every admin call gets when the server was not started
/// with the admin flag.
pub(crate) fn not_admin(what: &str) -> Status {
    plain(Failure::new(
        TURBO_E_UNSUPPORTED,
        0,
        format!("{what} is admin-only: start the server with --admin to serve it"),
    ))
}

/// Loads the request's bundle under its name and answers its capability
/// entry. The bundle's licences are checked first, for the request's user
/// and the licences it accepts for this load (catalog/gate.rs), with or
/// without a catalog; a failed load leaves nothing registered.
pub(crate) async fn load_bundle(
    state: &Arc<State>,
    admin: bool,
    catalog: Option<&Catalog>,
    req: LoadBundleRequest,
) -> Reply<LoadBundleResponse> {
    if !admin {
        return Err(not_admin("LoadBundle"));
    }
    let (name, config) = load_config(&req).map_err(plain)?;
    if asks_licences(&req.bundle) {
        let store = crate::catalog::store(catalog, state.zoo_home.as_deref());
        let (bundle, user, accepted) = (req.bundle.clone(), req.user.clone(), req.accept_licences.clone());
        tokio::task::spawn_blocking(move || {
            crate::catalog::check_load(&store, &bundle, &crate::catalog::Yes::request(&user, &accepted))
        })
        .await
        .map_err(|e| plain(Failure::new(TURBO_E_INTERNAL, 0, format!("the licence check failed: {e}"))))?
        .map_err(|r| r.to_status())?;
    }
    let vocabulary = vocabulary(state, &req).await?;
    // The registration this request owns, by identity, through loading,
    // the answer, and rollback: a same-named replacement is a different
    // Arc and is never touched.
    let registered = state.add_with_user_and_vocabulary(name, config, Some(req.user), vocabulary).map_err(plain)?;
    let (loader, loading) = (state.clone(), registered.clone());
    let loaded = tokio::task::spawn_blocking(move || loader.load_one(&loading)).await;
    let loaded =
        loaded.map_err(|e| plain(Failure::new(TURBO_E_INTERNAL, 0, format!("the load's task failed: {e}"))))?;
    if let Err(e) = loaded {
        let _ = state.remove_if(&registered);
        return Err(e.to_status());
    }
    let capabilities = capabilities(&registered)?;
    Ok(Response::new(LoadBundleResponse { capabilities: Some(capabilities) }))
}

/// Whether a load of `bundle` asks about its licences first. The light
/// build serves no GLiNER, GLiNER2 or GLiREL package and refuses one by
/// the build's name when it loads (state.rs), so it asks nothing first:
/// a yes would not make it load.
fn asks_licences(bundle: &str) -> bool {
    cfg!(feature = "full") || crate::state::PackageKind::at(std::path::Path::new(bundle)).is_none()
}

/// The vocabulary the request binds, resolved from the store.
#[cfg(feature = "full")]
async fn vocabulary(state: &State, req: &LoadBundleRequest) -> Result<BoundVocabulary, Status> {
    let Some(v) = req.vocabulary.clone() else { return Ok(Default::default()) };
    let resolver = state.vocabulary_resolver.clone();
    tokio::task::spawn_blocking(move || resolver.resolve_binding(&v))
        .await
        .map_err(|e| plain(Failure::new(TURBO_E_INTERNAL, 0, format!("the vocabulary check failed: {e}"))))?
        .map_err(plain)
}

/// The light build has no vocabulary store: a request that binds one is
/// refused by the field's name, before anything is registered.
#[cfg(not(feature = "full"))]
async fn vocabulary(_: &State, req: &LoadBundleRequest) -> Result<BoundVocabulary, Status> {
    match req.vocabulary {
        Some(_) => Err(plain(Failure::new(TURBO_E_UNSUPPORTED, 13, crate::config::lite_refusal("vocabulary")))),
        None => Ok(Default::default()),
    }
}

/// The capability entry of a registration `load_one` loaded.
fn capabilities(registered: &Served) -> Result<crate::proto::result::BundleCapabilities, Status> {
    if let Some(loaded) = registered.loaded.get() {
        return bundle_capabilities(&registered.name, loaded).map_err(plain);
    }
    #[cfg(feature = "full")]
    {
        use crate::capabilities::{gliner_capabilities, relation_capabilities};
        let execution = || registered.placement.get().map(|p| p.execution.clone());
        if let Some(model) = registered.gliner.get() {
            return Ok(gliner_capabilities(&registered.name, model, &registered.vocabulary, execution()));
        }
        if let Some(model) = registered.relations.get() {
            return Ok(relation_capabilities(&registered.name, model, &registered.vocabulary, execution()));
        }
    }
    Err(plain(Failure::new(TURBO_E_INVALID_STATE, 0, format!("model {} is not loaded yet", registered.name))))
}

/// Stops serving the request's name; calls holding its sessions finish.
pub(crate) fn unload_bundle(state: &State, admin: bool, req: UnloadBundleRequest) -> Reply<UnloadBundleResponse> {
    if !admin {
        return Err(not_admin("UnloadBundle"));
    }
    state.remove(&req.name).map_err(plain)?;
    Ok(Response::new(UnloadBundleResponse {}))
}

/// Reads the `--config` file again and serves what it lists, as SIGHUP
/// does (docs/grpc.md, Reloading the config file).
pub(crate) async fn reload_config(state: &Arc<State>, admin: bool) -> Reply<ReloadConfigResponse> {
    if !admin {
        return Err(not_admin("ReloadConfig"));
    }
    let r = crate::reload::run(state.clone()).await.map_err(|r| r.to_status())?;
    Ok(Response::new(ReloadConfigResponse {
        added: r.added,
        replaced: r.replaced,
        removed: r.removed,
        unchanged: r.unchanged,
        profiles: r.profiles,
    }))
}
