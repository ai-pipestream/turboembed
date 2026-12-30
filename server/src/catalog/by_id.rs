//! Models named by id (`--model id=ID`, docs/kserve.md, Serving a model
//! by id). The id is a zoo encoder bundle (`TYPE_ENCODER_BUNDLE`) or a
//! catalogue recipe (bundle/src/catalogue.rs), by its zoo id, its model
//! id (`BAAI/bge-small-en-v1.5`) or that id's last component, or by its
//! zoo id alone a bundle of heads the trainer assembled (`holds_bundle`).
//! A zoo bundle is fetched into the zoo's cache as InstallModel fetches it, each
//! file checked by size, SHA-256 and SHA-512 (docs/zoo.md, Fetch rules).
//! For a redistributable static recipe the server checks `--catalog-store`
//! or `--catalog-data` before fetching each file at the pinned commit.
//! It verifies each file against its pin and seals the bundle once under
//! the zoo home's `bundles/`, in a directory named by the recipe's SHA-256
//! (recipe.rs).
//!
//! The licence check runs first on every start, cached files or not,
//! against the catalog's acceptance file (the one turbo-zoo, turbo-bundle
//! and RecordLicenceAcceptance keep): a model whose licence or terms need
//! acceptance is refused before any file is fetched unless `$USER` has
//! accepted them there, or `--accept-terms` records that acceptance. A
//! second start finds every file in the cache and fetches nothing.

#[cfg(feature = "full")]
mod recipe;
#[cfg(feature = "full")]
mod work;

#[cfg(feature = "full")]
pub use recipe::BUNDLES;

use std::path::PathBuf;

use turbo_zoo::{Artifact, Format, Index, Kind, ModelType, Policy, Requirement, Shown, Transport, UserId, Zoo};

use super::Catalog;
use crate::config::{ModelById, ModelConfig};

/// What a model id names.
#[derive(Debug)]
pub enum Found<'a> {
    /// A zoo encoder bundle, or a bundle of heads listed as an analysis
    /// artifact (`holds_bundle`).
    Bundle(&'a Artifact),
    /// A catalogue recipe: its model id and its text.
    Recipe(&'a str, &'a str),
}

#[cfg(feature = "workbench")]
impl Found<'_> {
    /// The teaching preset admits no model on the strength of a
    /// previous acceptance. Use the same terms as the startup resolver.
    pub(crate) fn needs_no_acceptance(&self) -> Result<bool, String> {
        match self {
            Found::Bundle(a) => Ok(a.licences_to_accept(Policy::default()).is_empty()),
            Found::Recipe(id, json) => {
                let recipe = turbo_bundle::recipe::Recipe::parse(id, json.as_bytes())?;
                let (_, needed, unrecorded) = recipe::terms(&recipe)?;
                Ok(needed.is_empty() && unrecorded.is_none())
            }
        }
    }
}

/// Resolves model ids to bundle directories.
pub struct ById<'a> {
    pub catalog: &'a Catalog,
    /// The catalogue's models and their recipes: `turbo_bundle::catalogue::MODELS`
    /// in the full build; the light build seals none.
    pub recipes: &'a [(&'a str, &'a str)],
    /// What fetches a recipe's upstream files, by address.
    pub upstream: &'a (dyn Transport + Sync),
    /// Whose acceptances count: `$USER`.
    pub user: Option<UserId>,
    /// `--accept-terms`.
    pub accept_terms: bool,
    /// The most bytes read of one upstream file: a recipe pins a file's
    /// SHA-256 but not its size, so this bounds what a broken or hostile
    /// upstream can make the start hold before the hash check
    /// ([`UPSTREAM_FILE_CAP`]).
    pub upstream_cap: u64,
}

/// The most bytes a start reads of one recipe upstream file: 1 GiB, twice
/// the largest file a catalogue recipe the server seals fetches today
/// (potion-multilingual-128M's 512 MB `model.safetensors`).
pub const UPSTREAM_FILE_CAP: u64 = 1 << 30;

/// The longest one upstream request of a start may take, the body
/// included: an hour. A host that stops sending fails sooner, at the
/// zoo transport's read timeout.
pub const UPSTREAM_CALL_LIMIT: std::time::Duration = std::time::Duration::from_secs(3600);

impl ById<'_> {
    /// Each model of `by_id` resolved, in order, its entry among `models`
    /// (the one of its name) given the bundle directory.
    pub fn resolve_all(&self, models: &mut [ModelConfig], by_id: &[ModelById]) -> Result<(), String> {
        for b in by_id {
            let Some(m) = models.iter_mut().find(|m| m.name() == Some(b.name.as_str())) else {
                return Err(format!("model {}: no configured model of that name", b.name));
            };
            m.bundle = self.resolve(&b.id)?.to_string_lossy().into_owned();
        }
        Ok(())
    }

    /// The bundle directory of the model `id`, fetched and sealed if the
    /// cache does not hold it yet.
    pub fn resolve(&self, id: &str) -> Result<PathBuf, String> {
        match find(id, &self.catalog.index, self.recipes)? {
            Found::Bundle(a) => self.zoo_bundle(a),
            #[cfg(feature = "full")]
            Found::Recipe(model, json) => recipe::serve(self, model, json),
            #[cfg(not(feature = "full"))]
            Found::Recipe(model, _) => Err(format!("{model}: the light build seals no catalogue recipe")),
        }
    }

    /// A zoo encoder bundle, through the zoo's own fetch: the licence check,
    /// then every file from the cache or the catalog's transport, verified.
    fn zoo_bundle(&self, a: &Artifact) -> Result<PathBuf, String> {
        let target = a.reference().to_string();
        self.admit(&target, &a.licences_to_accept(Policy::default()), None)?;
        let anyone: UserId = "turbo-kserve".parse()?;
        let user = self.user.as_ref().unwrap_or(&anyone);
        let index = (*self.catalog.index).clone();
        let zoo = Zoo::new(index, self.catalog.cache(), Policy::default(), &*self.catalog.transport);
        let fetched = zoo.fetch_with(&target, user, || self.catalog.acceptances()).map_err(|e| e.to_string())?;
        Ok(fetched.dir)
    }

    /// Admits `what` when `$USER` has accepted every term of `needed`, or
    /// records the missing ones with `--accept-terms`. `unrecorded` is
    /// terms with no address to record (a recipe notice without
    /// `notice_terms`), which only `--accept-terms` admits, on each start.
    fn admit(&self, what: &str, needed: &[Requirement], unrecorded: Option<&str>) -> Result<(), String> {
        if let Some(terms) = unrecorded
            && !self.accept_terms
        {
            return Err(format!(
                "{what}: carries terms beyond its licence ({terms}); start with --accept-terms once you have read them"
            ));
        }
        if needed.is_empty() {
            return Ok(());
        }
        let list = needed.iter().map(Requirement::to_string).collect::<Vec<_>>().join("; ");
        let Some(user) = &self.user else {
            return Err(format!("{what}: needs {list} accepted, and no USER is set to say whose acceptance counts"));
        };
        let accepted = self.catalog.acceptances().map_err(|e| e.to_string())?;
        let missing: Vec<&Requirement> = needed.iter().filter(|r| !accepted.has(user, r)).collect();
        if missing.is_empty() {
            return Ok(());
        }
        if !self.accept_terms {
            let list = missing.iter().map(|r| r.to_string()).collect::<Vec<_>>().join("; ");
            return Err(format!(
                "{what}: {user} has not accepted {list}: read the terms, then accept them with `turbo-zoo accept`, \
                 the catalog's RecordLicenceAcceptance, or by starting once with --accept-terms"
            ));
        }
        for r in missing {
            super::accept::record(self.catalog, user, r, &Shown::default()).map_err(|s| s.message().to_owned())?;
            eprintln!("turbo-kserve: {user} accepts {r} for {what}, recorded in the catalog's acceptance file");
        }
        Ok(())
    }
}

/// The model `id` names: a zoo encoder bundle of that id, else the one
/// model whose id is `id` or whose id's last component is `id`, as a zoo
/// encoder bundle when the index has one, else as a catalogue recipe. Two
/// models of that last component, or two zoo bundles of one model, are
/// refused by name. A zoo artifact of that id that is not an encoder
/// bundle is served when no model is named by it and it holds a bundle
/// (`holds_bundle`), and refused otherwise; an id the index
/// refuses is refused naming its licences. An id naming nothing is not
/// repeated: it may be text pasted into the wrong flag (config/refused.rs).
pub fn find<'a>(id: &str, index: &'a Index, recipes: &[(&'a str, &'a str)]) -> Result<Found<'a>, String> {
    let known_base = || id.split_once('@').is_some_and(|(base, _)| !base.contains('@') && index.get(base).is_ok());
    let other = match index.get(id) {
        Ok(a) if a.model_type == ModelType::EncoderBundle => return Ok(Found::Bundle(a)),
        Ok(a) => Some(a),
        Err(e @ turbo_zoo::ZooError::Refused { .. }) => return Err(e.to_string()),
        Err(e @ turbo_zoo::ZooError::InvalidReference(_)) => {
            if known_base() {
                return Err(e.to_string());
            }
            return Err(format!("--model id ({} bytes, not shown) is not a valid zoo artifact reference", id.len()));
        }
        Err(e @ turbo_zoo::ZooError::NotFound(_)) => {
            if known_base() {
                return Err(e.to_string());
            }
            None
        }
        Err(_) => None,
    };
    let bundles: Vec<&'a Artifact> =
        index.latest().iter().filter(|a| a.model_type == ModelType::EncoderBundle).collect();
    let model_of = |a: &'a Artifact| a.bundle.as_ref().map_or("", |b| b.model.as_str());
    let mut names: Vec<&'a str> = bundles.iter().map(|a| model_of(a)).chain(recipes.iter().map(|(m, _)| *m)).collect();
    names.retain(|m| *m == id || m.rsplit('/').next() == Some(id));
    names.sort_unstable();
    names.dedup();
    let model = match names.as_slice() {
        [one] => *one,
        [] => {
            if let Some(a) = other {
                if holds_bundle(a) {
                    return Ok(Found::Bundle(a));
                }
                return Err(format!(
                    "{id}: the zoo lists it as {} {}, not an encoder bundle to serve",
                    a.kind, a.format
                ));
            }
            let build = if recipes.is_empty() { "; this build seals no catalogue recipe" } else { "" };
            return Err(format!(
                "--model id ({} bytes, not shown) names no zoo encoder bundle and no catalogue recipe \
                 (`turbo-bundle catalogue` lists the recipes){build}",
                id.len()
            ));
        }
        several => return Err(format!("{id} names several models: {}; give the whole id", several.join(", "))),
    };
    let zoo: Vec<&'a Artifact> = bundles.into_iter().filter(|a| model_of(a) == model).collect();
    match zoo.as_slice() {
        [a] => Ok(Found::Bundle(a)),
        [] => recipes
            .iter()
            .find(|(m, _)| *m == model)
            .map(|(m, json)| Found::Recipe(m, json))
            .ok_or_else(|| format!("{model}: no recipe")),
        several => {
            let ids = several.iter().map(|a| a.id.as_str()).collect::<Vec<_>>().join(", ");
            Err(format!("{model} is several zoo bundles: {ids}; give one by its zoo id"))
        }
    }
}

/// Whether an analysis artifact is a sealed bundle directory: a model or a
/// head in safetensors whose files include the bundle's `manifest.json`,
/// the bundles `turbo-train-head assemble` writes for the zoo (MASC POS,
/// UD English EWT, #4457, #4461). These are the entries the tagger's zoo
/// lookups open (analysis/tagger/src/zoo.rs). The core verifies the
/// manifest and every file it pins when the bundle loads; the index's
/// pins hold the files to the published bytes first.
fn holds_bundle(a: &Artifact) -> bool {
    a.format == Format::Safetensors
        && matches!(a.kind, Kind::Model | Kind::Head)
        && a.files.iter().any(|f| f.path.as_str() == "manifest.json")
}

/// The models of `by_id` resolved as `turbo-kserve` resolves them at
/// start: through `catalog`, or without one through the zoo home
/// (`$TURBO_ZOO_HOME`, docs/zoo.md) and its built-in index, fetching over
/// HTTPS, for `catalog_user` (`--catalog-user`) when given, else `$USER`.
#[cfg(feature = "catalog-http")]
pub fn resolve_at_start(
    catalog: Option<Catalog>,
    models: &mut [ModelConfig],
    by_id: &[ModelById],
    catalog_user: Option<&str>,
    accept_terms: bool,
) -> Result<(), String> {
    if by_id.is_empty() {
        return Ok(());
    }
    let catalog = match catalog {
        Some(c) => c,
        None => {
            let home = turbo_zoo::Home::from_env()
                .ok_or("a model named by id needs a zoo home: set TURBO_ZOO_HOME or HOME, or give --catalog-dir")?;
            Catalog::http(home.dir().to_path_buf(), None, None, None)?
        }
    };
    #[cfg(feature = "full")]
    let recipes = turbo_bundle::catalogue::MODELS;
    #[cfg(not(feature = "full"))]
    let recipes: &[(&str, &str)] = &[];
    let upstream = turbo_zoo::Http::with_call_limit(UPSTREAM_CALL_LIMIT);
    let user = match catalog_user {
        Some(u) => Some(u.parse::<UserId>()?),
        None => UserId::from_env().ok(),
    };
    let upstream_cap = UPSTREAM_FILE_CAP;
    ById { catalog: &catalog, recipes, upstream: &upstream, user, accept_terms, upstream_cap }
        .resolve_all(models, by_id)
}

#[cfg(test)]
mod tests;
