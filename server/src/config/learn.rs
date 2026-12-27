//! Feed the lesson defaults back through the parser after the reader's flags.

use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use super::Args;
use crate::catalog::by_id;

// Start with no deployment stores, exporters or release grants. Inherit
// access controls and check all additional listeners for loopback.
pub(super) fn inherit(key: &str, flags: &Flags) -> bool {
    use super::*;
    if key == ENV_PII_REQUIRE_RECORDED_POLICY {
        return flags.seen.contains("--pii-grant");
    }
    matches!(
        key,
        ENV_BEARER_TOKENS
            | ENV_ADMIN_BEARER_TOKENS
            | ENV_TLS_CERT
            | ENV_TLS_KEY
            | ENV_TLS_CLIENT_CA
            | ENV_WORKBENCH_TOKEN
            | ENV_WORKBENCH_TOKEN_FILE
            | ENV_WORKBENCH_SERVER_TLS_CA
            | ENV_WORKBENCH_SERVER_TLS_CERT
            | ENV_WORKBENCH_SERVER_TLS_KEY
            | ENV_WORKBENCH_SERVER_TLS_NAME
            | ENV_HTTP_LISTEN
            | ENV_METRICS_LISTEN
            | ENV_PII_OUTPUT_ALLOW
            | ENV_MAX_MESSAGE_BYTES
            | ENV_MAX_STREAM_BYTES
    )
}

const WRITES: &[&str] = &[
    "/turbo.result.v1.AnalysisService/LoadBundle",
    "/turbo.search.v1.TurboSearchService/CreateIndex",
    "/turbo.search.v1.TurboSearchService/DeleteCollection",
    "/turbo.search.v1.TurboSearchService/DeleteIndex",
    "/turbo.search.v1.TurboSearchService/IndexDocuments",
    "/turbo.search.v1.TurboSearchService/SetCollection",
    "/turbo.training.v1.TurboCatalogService/InstallModel",
    "/turbo.training.v1.TurboCatalogService/RecordLicenceAcceptance",
    "/turbo.training.v1.TurboTrainingService/DeleteStaticModel",
    "/turbo.training.v1.TurboTrainingService/TrainStaticModel",
    "/turbo.vocabulary.v1.TurboVocabularyService/DeleteVocabularyArtifact",
    "/turbo.vocabulary.v1.TurboVocabularyService/LearnVocabulary",
];

#[derive(Default)]
pub(super) struct Flags {
    seen: HashSet<String>,
    requested: bool,
}

impl Flags {
    pub(super) fn take(&mut self, flag: &str, inline: bool) -> Result<bool, String> {
        if flag == "--learn" {
            if inline || std::mem::replace(&mut self.requested, true) {
                return Err("--learn takes no value and may be given once".into());
            }
            return Ok(true);
        }
        self.seen.insert(flag.to_owned());
        Ok(false)
    }

    pub(super) fn expand(&self, queue: &mut VecDeque<String>) -> Result<Option<Learn>, String> {
        if !self.requested {
            return Ok(None);
        }
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_err(|e| e.to_string())?.as_nanos();
        let root = std::env::temp_dir().join(format!("turbo-learn-{}-{now}", std::process::id()));
        let mut flags = Vec::new();
        let mut add = |key: &str, value: &str| {
            if !self.seen.contains(key) {
                flags.push(if value.is_empty() { key.to_owned() } else { format!("{key}={value}") });
            }
        };
        add("--listen", "127.0.0.1:8081");
        add("--workbench-listen", "127.0.0.1:8080");
        add("--admin", "");
        add("--zoo", "");
        add("--workbench-user", "learner");
        add("--catalog-user", "learner");
        if !self.seen.contains("--config") && !self.seen.contains("--bundle-dir") {
            add("--model", "name=potion-base-8M,id=minishlab-potion-base-8m,device=cpu,sessions=2");
            add(
                "--model",
                "name=potion-base-8M-fast,id=minishlab-potion-base-8m,device=cpu,sessions=2,precision=PRECISION_FASTEST",
            );
        }
        for method in WRITES {
            add("--workbench-allow", method);
        }
        let mut directories = Vec::new();
        for key in ["vocabulary", "training", "catalog"] {
            let flag = format!("--{key}-dir");
            if !self.seen.contains(&flag) {
                let dir = root.join(key);
                add(&flag, dir.to_str().ok_or("--learn needs a UTF-8 temporary path")?);
                directories.push(dir);
            }
        }
        queue.extend(flags.iter().cloned());
        Ok(Some(Learn { root, directories, flags }))
    }
}

/// The scratch directory and the flags supplied by --learn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Learn {
    root: PathBuf,
    directories: Vec<PathBuf>,
    flags: Vec<String>,
}

impl Learn {
    pub(super) fn check(args: &Args) -> Result<(), String> {
        let workbench = args.workbench.as_ref().map(|w| w.listen);
        if [Some(args.listen), workbench, args.metrics_listen, args.http_listen]
            .into_iter()
            .flatten()
            .any(|addr| !addr.ip().is_loopback())
        {
            return Err("--learn requires loopback addresses on all listeners".into());
        }
        if args.accept_terms {
            return Err("--learn cannot be combined with --accept-terms".into());
        }
        Ok(())
    }

    /// Create private directories and refuse a name left by another start.
    pub fn prepare(&self) -> Result<(), String> {
        let builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        let builder = {
            use std::os::unix::fs::DirBuilderExt;
            let mut private = builder;
            private.mode(0o700);
            private
        };
        for dir in std::iter::once(&self.root).chain(&self.directories) {
            builder.create(dir).map_err(|e| format!("--learn: creating {}: {e}", dir.display()))?;
        }
        eprintln!("turbo-kserve: lesson scratch directory: {}", self.root.display());
        eprintln!("turbo-kserve: --learn adds {}", self.command());
        Ok(())
    }

    // Print only our defaults. An explicit override can contain a secret.
    fn command(&self) -> String {
        self.flags.iter().map(|s| format!("'{}'", s.replace('\'', "'\\''"))).collect::<Vec<_>>().join(" ")
    }

    /// A prior acceptance in a shared catalog cannot authorize a preset model.
    pub fn check_models(&self, args: &Args, index: &turbo_zoo::Index) -> Result<(), String> {
        for model in &args.by_id {
            let found = by_id::find(&model.id, index, turbo_bundle::catalogue::MODELS)?;
            if !found.needs_no_acceptance()? {
                return Err("--learn requires a teaching model without terms to accept".into());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use turbo_zoo::Index;

    fn args(flags: &str) -> Args {
        Args::parse_with(flags.split_whitespace().map(String::from), |_| None).unwrap()
    }

    #[test]
    fn printed_defaults_rebuild_the_same_configuration() {
        let mut a = args("--learn");
        let preset = a.learn.take().unwrap();
        let copy = Args::parse_with(preset.flags.clone(), |_| None).unwrap();
        assert_eq!(a, copy);
        let mut writes = a.workbench.unwrap().allow.forwarded_writes();
        writes.sort_unstable();
        assert_eq!(writes, WRITES);
        assert_eq!(a.models[1].name(), Some("potion-base-8M-fast"));
        assert_eq!(a.models[1].precision, turbo::TURBO_PRECISION_FASTEST);
        assert_eq!(a.by_id[1].id, a.by_id[0].id);
        assert_eq!(a.models[1].device, a.models[0].device);
    }

    #[test]
    fn an_explicit_method_list_replaces_the_list_from_the_lessons() {
        let a = args(&format!("--workbench-allow {} --learn --training-dir my-training", WRITES[0]));
        assert_eq!(a.workbench.unwrap().allow.forwarded_writes(), [WRITES[0]]);
        assert_eq!(a.training_dir.as_deref(), Some("my-training"));
        let cmd = a.learn.unwrap().command();
        assert!(!cmd.contains("--workbench-allow") && !cmd.contains("--training-dir"));
    }

    #[test]
    fn scratch_is_created_only_on_start_and_a_collision_is_refused() {
        let preset = args("--learn").learn.unwrap();
        assert!(!preset.root.exists());
        preset.prepare().unwrap();
        assert!(preset.prepare().is_err());
        assert_eq!(std::fs::read_dir(&preset.root).unwrap().count(), 3);
        for dir in &preset.directories {
            assert_eq!(dir.parent(), Some(preset.root.as_path()));
            std::fs::remove_dir(dir).unwrap();
        }
        std::fs::remove_dir(preset.root).unwrap();
    }

    #[test]
    fn models_with_terms_are_refused_before_fetch() {
        let index = Index::builtin();
        let a = args("--learn");
        a.learn.as_ref().unwrap().check_models(&a, &index).unwrap();
        let restricted = args("--learn --model id=turbo-en-ewt-deps-modernbert-base-lora16-1,device=cpu,sessions=1");
        let why = restricted.learn.as_ref().unwrap().check_models(&restricted, &index).unwrap_err();
        assert!(why.contains("terms to accept"), "{why}");
    }

    #[test]
    fn catalogue_models_follow_their_terms_before_fetch() {
        let index = Index::builtin();
        for id in ["potion-multilingual-128M", "minishlab/potion-base-2M", "potion-retrieval-32M"] {
            let a = args(&format!("--learn --model id={id},device=cpu,sessions=1"));
            let allowed = a.learn.as_ref().unwrap().check_models(&a, &index);
            if id == "potion-retrieval-32M" {
                assert!(allowed.unwrap_err().contains("terms to accept"));
            } else {
                allowed.unwrap();
            }
        }
    }

    #[test]
    fn deployment_paths_and_prefetch_are_not_inherited() {
        let a = Args::parse_with(["--learn".into()], |k| match k {
            super::super::ENV_CATALOG_DATA | super::super::ENV_CONFIG | super::super::ENV_BUNDLE_DIR => {
                Some("outside".to_owned())
            }
            super::super::ENV_CATALOG_PREFETCH => Some("permissive".to_owned()),
            _ => None,
        })
        .unwrap();
        assert!(a.catalog_data.is_none() && a.config_file.is_none() && !a.catalog_prefetch);
    }

    #[test]
    fn lessons_do_not_inherit_writers_or_exporters() {
        use super::super::*;
        let a = Args::parse_with(["--learn".into()], |key| match key {
            ENV_PII_GRANTS => Some("audit:clear:email".into()),
            ENV_PII_AUDIT_ENDPOINT => Some("http://127.0.0.1:9009".into()),
            ENV_PII_REQUIRE_RECORDED_POLICY => Some("true".into()),
            ENV_ONTOLOGY_TRAINER_DIR | ENV_EXCHANGE_RATES | ENV_WORKBENCH_MANUAL_DIR => Some("outside".into()),
            ENV_ONTOLOGY_TRAINER_SINK | ENV_SINK_DOCUMENTS => Some("true".into()),
            ENV_SINK_ENDPOINT | "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT" => Some("http://127.0.0.1:9005".into()),
            _ => None,
        })
        .unwrap();
        assert!(a.pii_release.is_none());
        assert_eq!(a.ontology, OntologyConfig::default());
        assert!(a.sink.is_none() && a.otlp.is_none() && a.exchange_rates.is_none());
        let explicit = args("--learn --ontology-trainer-dir chosen --exchange-rates rates.csv");
        assert_eq!(explicit.ontology.dir, Some("chosen".into()));
        assert_eq!(explicit.exchange_rates, Some("rates.csv".into()));
    }

    #[test]
    fn lessons_still_check_listeners_and_access_controls() {
        use super::super::*;
        for name in [ENV_HTTP_LISTEN, ENV_METRICS_LISTEN, ENV_TLS_CLIENT_CA, ENV_PII_OUTPUT_ALLOW] {
            let why = Args::parse_with(["--learn".into()], |key| (key == name).then(|| "0.0.0.0:9999".into()));
            assert!(why.is_err(), "{name}");
        }
    }
}
