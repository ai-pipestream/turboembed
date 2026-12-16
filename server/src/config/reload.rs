//! What a config reload (SIGHUP and the admin `ReloadConfig` call,
//! docs/grpc.md, Reloading the config file) reads the `--config` file
//! again against: the file as the start read it, and the settings from
//! elsewhere that every reading of it joins.

use std::path::{Path, PathBuf};

use super::batching::BatchingConfig;
use super::file::{self, FileConfig};
use super::profiles::ProfileConfig;
use super::{ModelById, ModelConfig};

/// The lists the flags and environment gave, which the file's models,
/// batching and model ids join at start.
pub(super) type Lists<'a> = (&'a mut Vec<ModelConfig>, &'a mut Vec<BatchingConfig>, &'a mut Vec<ModelById>);

/// The `--config` file as the start read it, and what a reload joins a
/// new reading of it with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reload {
    /// The file a reload reads.
    pub path: PathBuf,
    /// `--max-message-bytes`, the most bytes the file may hold.
    pub limit: usize,
    /// The file's models, their ids and its batching as the start read
    /// them, before any id was resolved. Its profiles are left empty: the
    /// server holds the ones it serves.
    pub start: FileConfig,
    /// The `--batching` entries the flags and environment gave, which the
    /// file's join and may not name again.
    pub flag_batching: Vec<BatchingConfig>,
    /// `--accept-terms` as the start gave it. It covers the start's own
    /// loads only: a reload resolves and gates as if it were off.
    pub accept_terms: bool,
    /// Whether the server may serve no model (`--admin` or `--zoo`).
    pub empty_ok: bool,
}

impl Reload {
    /// Reads the `--config` file at start: its models, batching and model
    /// ids join `lists`, refused as [`file::merge_into`] refuses a name or
    /// target both give, and the file as read is kept for a reload. Its
    /// profiles are answered apart.
    pub(super) fn read(
        path: &Path,
        limit: usize,
        accept_terms: bool,
        empty_ok: bool,
        lists: Lists<'_>,
    ) -> Result<(Reload, Vec<ProfileConfig>), String> {
        let (models, batching, by_id) = lists;
        let mut loaded = file::load(path, limit)?;
        let profiles = std::mem::take(&mut loaded.profiles);
        let (start, flag_batching) = (loaded.clone(), batching.clone());
        by_id.append(&mut loaded.by_id);
        file::merge_into(loaded, models, batching)?;
        Ok((Reload { path: path.to_owned(), limit, start, flag_batching, accept_terms, empty_ok }, profiles))
    }

    /// The batching settings every model loads with once the file gives
    /// `from_file`: the flags' entries and then the file's, refused as the
    /// start refuses them when both name one target.
    pub fn batching(&self, from_file: &[BatchingConfig]) -> Result<Vec<BatchingConfig>, String> {
        let mut all = self.flag_batching.clone();
        file::join_batching(&mut all, from_file.to_vec())?;
        Ok(all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn batching(model: Option<&str>, delay: u32) -> BatchingConfig {
        BatchingConfig {
            model: model.map(String::from),
            max_queue_delay_us: delay,
            preferred_batch_sizes: Vec::new(),
            max_queued_rows: 0,
        }
    }

    fn reload(flag_batching: Vec<BatchingConfig>) -> Reload {
        let start = FileConfig { models: Vec::new(), by_id: Vec::new(), batching: Vec::new(), profiles: Vec::new() };
        Reload { path: "models.json".into(), limit: 1 << 20, start, flag_batching, accept_terms: false, empty_ok: true }
    }

    #[test]
    fn a_reload_joins_the_flags_batching_with_the_files() {
        let r = reload(vec![batching(Some("a"), 100)]);
        let all = r.batching(&[batching(None, 200), batching(Some("b"), 300)]).unwrap();
        assert_eq!(all, vec![batching(Some("a"), 100), batching(None, 200), batching(Some("b"), 300)]);
    }

    #[test]
    fn a_reload_refuses_a_batching_target_the_flags_already_name() {
        let r = reload(vec![batching(Some("a"), 100), batching(None, 50)]);
        let e = r.batching(&[batching(Some("a"), 200)]).unwrap_err();
        assert!(e.contains("batching for model `a` is also given by --batching"), "{e}");
        let e = r.batching(&[batching(None, 200)]).unwrap_err();
        assert!(e.contains("default batching is also given by --batching"), "{e}");
    }
}
