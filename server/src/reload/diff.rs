//! Which of the file's models a reload keeps, adds or replaces, and which
//! listed ones it removes: the new reading of the file against what the
//! last reload applied and what the server lists now. Pure, so every case
//! is tested without a model.

use std::sync::{Arc, Weak};

use super::{Entry, Settings};
use crate::state::Served;

/// What becomes of one of the file's models.
pub(super) enum Change {
    /// Its registration serves on as it is.
    Keep(Arc<Served>),
    /// Not served: a new load is listed.
    Add,
    /// Its settings changed: a new load takes this registration's place.
    Replace(Arc<Served>),
}

/// One of the file's models and what becomes of it.
pub(super) struct Wanted {
    pub(super) name: String,
    pub(super) settings: Settings,
    pub(super) change: Change,
}

/// Every model of the file, in file order, and the listed registrations
/// the file no longer names.
pub(super) struct Decided {
    pub(super) models: Vec<Wanted>,
    pub(super) removed: Vec<Arc<Served>>,
}

/// Whether `entry` is still the registration the last reload applied.
fn is(entry: &Entry, listed: &Arc<Served>) -> bool {
    Weak::as_ptr(&entry.served) == Arc::as_ptr(listed)
}

/// Decides each of `wanted` against `applied` and `listing`. A name the
/// server lists that the file did not give at the last reload (a
/// `--model`, `--bundle-dir` or LoadBundle model), or one of the file's
/// names a LoadBundle call has since taken over, is refused: the file may
/// not replace a model it does not own. One the file gave and an
/// UnloadBundle call dropped is added again.
pub(super) fn decide(
    applied: &[Entry],
    listing: &[Arc<Served>],
    wanted: Vec<(String, Settings)>,
) -> Result<Decided, String> {
    let mut models = Vec::with_capacity(wanted.len());
    for (name, settings) in wanted {
        let old = applied.iter().find(|e| e.name == name);
        let listed = listing.iter().find(|m| m.name == name);
        let change = match (old, listed) {
            (Some(o), Some(l)) if is(o, l) && o.settings == settings => Change::Keep(Arc::clone(l)),
            (Some(o), Some(l)) if is(o, l) => Change::Replace(Arc::clone(l)),
            (Some(_), Some(_)) => {
                return Err(format!(
                    "model `{name}` is served by a LoadBundle call now, not by the config file; unload it or rename it in the file"
                ));
            }
            (None, Some(_)) => {
                return Err(format!(
                    "model `{name}` is served from --model, --bundle-dir or LoadBundle, not by the config file; the file may not name it"
                ));
            }
            (_, None) => Change::Add,
        };
        models.push(Wanted { name, settings, change });
    }
    let removed = applied
        .iter()
        .filter(|e| !models.iter().any(|w| w.name == e.name))
        .filter_map(|e| listing.iter().find(|l| is(e, l)).cloned())
        .collect();
    Ok(Decided { models, removed })
}

#[cfg(test)]
#[path = "diff_tests.rs"]
mod tests;
