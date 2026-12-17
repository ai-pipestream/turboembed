//! Licence checks before a load (docs/kserve.md, Licences at load). Each
//! licence a bundle or package names that is not permissive loads only
//! after a person says yes (docs/zoo.md, licence classes): the model's,
//! the data each head was trained on, and each part of a GLiNER, GLiNER2
//! or GLiREL package. Nothing says yes by default.
//!
//! - Accept-first terms (LGPL, CC BY-SA, GPL, CC BY-NC, host terms) are met
//!   by the loading user's acceptance in the acceptance file the
//!   turbo-zoo command, the turbo-bundle tool and RecordLicenceAcceptance
//!   keep: the catalog's, else the zoo home's ([`Store`]).
//! - Restricted terms (the zoo's refused class: research-only,
//!   no-derivatives, proprietary, platform terms, no licence, unconfirmed)
//!   and a licence the zoo does not know have no text that file can hold.
//! - `--accept-terms` says yes at start: it records what the file can hold
//!   for the start user and admits the rest for this start only. A
//!   `LoadBundle` request says yes for its own load by naming each licence
//!   in `accept_licences`; nothing is recorded. Each admission is named on
//!   stderr.
//!
//! A refusal names every licence still to accept, and as a status carries
//! each as a `turbo-licence` metadata value for a page to ask about.

mod named;
mod need;

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use tonic::Status;
use turbo_zoo::{Acceptances, Licence, Requirement, Shown, UserId};

use super::Catalog;
use crate::api::{Failure, TURBO_E_INVALID_ARGUMENT, TURBO_E_INVALID_STATE};
use need::{Asked, Need};

/// Where acceptances are read and `--accept-terms` records them: the
/// catalog's acceptance file, else the zoo home's `acceptances.json`,
/// the one `--model id=` reads without a catalog; nothing when the server
/// has neither.
#[derive(Debug, Clone, Default)]
pub(crate) enum Store {
    Catalog(Catalog),
    Home(PathBuf),
    #[default]
    Nothing,
}

impl Store {
    fn exists(&self) -> bool {
        !matches!(self, Store::Nothing)
    }

    fn acceptances(&self) -> Result<Acceptances, Failure> {
        let read = match self {
            Store::Catalog(c) => c.acceptances(),
            Store::Home(home) => Acceptances::load(&home.join("acceptances.json")),
            Store::Nothing => Ok(Acceptances::default()),
        };
        read.map_err(|e| Failure::new(TURBO_E_INVALID_STATE, 0, e.to_string()))
    }

    fn record(&self, who: &UserId, r: &Requirement) -> Result<(), Failure> {
        let failed = |m: String| Failure::new(TURBO_E_INVALID_STATE, 0, m);
        match self {
            Store::Catalog(c) => super::accept::record(c, who, r, &Shown::default())
                .map(|_| ())
                .map_err(|s| failed(s.message().to_owned())),
            Store::Home(home) => {
                let path = home.join("acceptances.json");
                let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
                let mut all = Acceptances::load(&path).map_err(|e| failed(e.to_string()))?;
                all.accept_terms(who, r, now).map_err(|e| failed(e.to_string()))?;
                std::fs::create_dir_all(home).map_err(|e| failed(format!("{}: {e}", home.display())))?;
                all.save(&path).map_err(|e| failed(e.to_string()))
            }
            Store::Nothing => Err(failed("no acceptance file to record in".into())),
        }
    }
}

/// Who answers for a load and what they said yes to.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Yes<'a> {
    /// The user whose recorded acceptances count; empty for none.
    user: &'a str,
    /// The request field naming that user, 0 at start.
    field: u32,
    /// `--accept-terms`, on this start's own loads only.
    start: bool,
    /// The licences a request accepts for its own load.
    named: &'a [String],
    asked: Asked,
}

impl<'a> Yes<'a> {
    /// A load the server makes itself: at start, and later on a config
    /// reload, where `accept_terms` is off.
    pub(crate) fn start(user: &'a str, accept_terms: bool) -> Self {
        Yes { user, field: 0, start: accept_terms, named: &[], asked: Asked::Start }
    }

    /// A `LoadBundle` request for `user` (field 12) naming `named`.
    pub(crate) fn request(user: &'a str, named: &'a [String]) -> Self {
        Yes { user, field: 12, start: false, named, asked: Asked::Request }
    }
}

/// A load refused for its licences: the failure, and the licences still
/// to accept, by identifier.
#[derive(Debug)]
pub(crate) struct Refusal {
    pub failure: Failure,
    pub licences: Vec<String>,
}

impl From<Failure> for Refusal {
    fn from(failure: Failure) -> Self {
        Refusal { failure, licences: Vec::new() }
    }
}

impl Refusal {
    /// The refusal as a gRPC status: `to_status`'s, with one
    /// `turbo-licence` value per licence to accept.
    pub(crate) fn to_status(&self) -> Status {
        let mut status = crate::status::to_status(&self.failure, &[]);
        for id in &self.licences {
            let value = need::metadata_value(id).parse().expect("percent-encoded text is ASCII");
            status.metadata_mut().append("turbo-licence", value);
        }
        status
    }
}

/// Refuse loading the bundle or package at `bundle` until each licence it
/// names that is not permissive has a yes from `yes`, recording missing
/// acceptable terms for the start user under `--accept-terms`.
pub(crate) fn check_load(store: &Store, bundle: &str, yes: &Yes) -> Result<(), Refusal> {
    let mut acceptances: Option<Acceptances> = None;
    let mut missing: Vec<(String, String)> = Vec::new();
    let mut needs_user = false;
    for n in named::of(bundle)? {
        let need = need::of(&n.id);
        if need == Need::Nothing {
            continue;
        }
        if yes.named.contains(&n.id) {
            eprintln!("turbo-kserve: a LoadBundle request accepts {} for {}, for this load only", n.id, n.part);
            continue;
        }
        let refused = match &need {
            Need::Nothing => None,
            Need::Restricted(_) if yes.start => {
                eprintln!("turbo-kserve: --accept-terms admits {} under {} for this start only", n.part, n.id);
                None
            }
            Need::Restricted(why) => Some(need::restricted(&n.part, &n.id, *why, yes.asked)),
            Need::Recorded(r) => accept_first(store, &mut acceptances, &n, r.licence, Some(r), yes)?,
            Need::Host(licence) => accept_first(store, &mut acceptances, &n, *licence, None, yes)?,
        };
        if let Some(sentence) = refused {
            needs_user |= matches!(need, Need::Recorded(_) | Need::Host(_)) && store.exists() && yes.user.is_empty();
            missing.push((n.id, sentence));
        }
    }
    if missing.is_empty() {
        return Ok(());
    }
    let field = if needs_user { yes.field } else { 0 };
    let message = missing.iter().map(|(_, m)| m.as_str()).collect::<Vec<_>>().join("; ");
    Err(Refusal {
        failure: Failure::new(TURBO_E_INVALID_STATE, field, message),
        licences: missing.into_iter().map(|(id, _)| id).collect(),
    })
}

/// Accept-first terms: met by the user's recorded acceptance of `r`, or
/// for host terms (`r` None) any of the user's acceptances under
/// `licence`; recorded under `--accept-terms` where the store and a user
/// allow, else admitted for this start. The refusal's sentence when unmet.
fn accept_first(
    store: &Store,
    acceptances: &mut Option<Acceptances>,
    n: &named::Named,
    licence: Licence,
    r: Option<&Requirement>,
    yes: &Yes,
) -> Result<Option<String>, Failure> {
    let who = match (store.exists(), yes.user) {
        (true, user) if !user.is_empty() => {
            Some(user.parse::<UserId>().map_err(|e| Failure::new(TURBO_E_INVALID_ARGUMENT, yes.field, e))?)
        }
        _ => None,
    };
    if let Some(who) = &who {
        let all = match acceptances {
            Some(a) => a,
            None => acceptances.insert(store.acceptances()?),
        };
        let accepted = match r {
            Some(r) => all.has(who, r),
            // Host terms are each host's own and a bundle names no host, so
            // any of the user's acceptances under the licence counts.
            None => all.of_user(who).any(|a| a.license == licence),
        };
        if accepted {
            return Ok(None);
        }
    }
    if !yes.start {
        return Ok(Some(need::unaccepted(&n.part, licence, yes.user, store.exists(), yes.asked)));
    }
    match (&who, r) {
        (Some(who), Some(r)) => {
            store.record(who, r)?;
            *acceptances = None;
            eprintln!("turbo-kserve: {who} accepts {r} for {}, recorded in the acceptance file", n.part);
        }
        _ => eprintln!(
            "turbo-kserve: --accept-terms admits {} under {} for this start only: nothing is recorded",
            n.part, n.id
        ),
    }
    Ok(None)
}

/// The acceptance store for a server with `catalog`, else the zoo home
/// `home`.
pub(crate) fn store(catalog: Option<&Catalog>, home: Option<&Path>) -> Store {
    match (catalog, home) {
        (Some(c), _) => Store::Catalog(c.clone()),
        (None, Some(h)) => Store::Home(h.to_path_buf()),
        (None, None) => Store::Nothing,
    }
}
