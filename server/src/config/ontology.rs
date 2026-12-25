//! The ontology trainer's flags and their variables (docs/entity-graph.md,
//! Vocabulary capture and ontology training): serving the document sink that
//! feeds the evidence store, and the directory the store is kept in.

use std::path::PathBuf;

pub const ENV_ONTOLOGY_TRAINER_SINK: &str = "TURBO_KSERVE_ONTOLOGY_TRAINER_SINK";
pub const ENV_ONTOLOGY_TRAINER_DIR: &str = "TURBO_KSERVE_ONTOLOGY_TRAINER_DIR";

/// The flags as given on the command line, before their variables.
#[derive(Default)]
pub(super) struct OntologyFlags {
    sink: Option<bool>,
    dir: Option<String>,
}

/// What the flags and variables ask for.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OntologyConfig {
    /// `--ontology-trainer-sink`: serve `TurboSinkService.StreamDocuments`
    /// into the evidence store.
    pub sink: bool,
    /// `--ontology-trainer-dir`: where the store is kept, made when absent.
    pub dir: Option<PathBuf>,
}

impl OntologyFlags {
    /// Takes `flag` if it is one of these: `inline` says whether `=value`
    /// followed it, and `value` reads the value the flag needs. Answers false
    /// for any other flag.
    pub(super) fn take(
        &mut self,
        flag: &str,
        inline: bool,
        value: impl FnOnce() -> Result<String, String>,
    ) -> Result<bool, String> {
        match flag {
            "--ontology-trainer-sink" => {
                if inline || self.sink.replace(true).is_some() {
                    return Err("--ontology-trainer-sink takes no value and may be given once".into());
                }
            }
            "--ontology-trainer-dir" => super::path_once(flag, value()?, &mut self.dir)?,
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// The settings, with `env` filling in what the flags leave out.
    pub(super) fn resolve(self, env: impl Fn(&str) -> Option<String>) -> Result<OntologyConfig, String> {
        let set = |k: &str| env(k).filter(|v| !v.is_empty());
        let sink = match (self.sink, set(ENV_ONTOLOGY_TRAINER_SINK)) {
            (Some(on), _) => on,
            (None, Some(v)) => super::switch_value(ENV_ONTOLOGY_TRAINER_SINK, &v)?,
            (None, None) => false,
        };
        Ok(OntologyConfig { sink, dir: self.dir.or_else(|| set(ENV_ONTOLOGY_TRAINER_DIR)).map(PathBuf::from) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Args;

    fn parse(flags: &str, vars: &[(&str, &str)]) -> Result<OntologyConfig, String> {
        let line = format!("--listen 127.0.0.1:0 --model bundle=/b/a,device=0,sessions=1 {flags}");
        Args::parse_with(line.split_whitespace().map(str::to_owned), |k| {
            vars.iter().find(|(name, _)| *name == k).map(|(_, v)| (*v).to_owned())
        })
        .map(|a| a.ontology)
    }

    #[test]
    fn the_trainer_is_fed_and_kept_only_when_asked() {
        assert_eq!(parse("", &[]).unwrap(), OntologyConfig { sink: false, dir: None });
        let both = OntologyConfig { sink: true, dir: Some("/data/terms".into()) };
        assert_eq!(parse("--ontology-trainer-sink --ontology-trainer-dir /data/terms", &[]).unwrap(), both);
        assert_eq!(parse("--ontology-trainer-dir=/data/terms --ontology-trainer-sink", &[]).unwrap(), both);
        let vars = [(ENV_ONTOLOGY_TRAINER_SINK, "true"), (ENV_ONTOLOGY_TRAINER_DIR, "/data/terms")];
        assert_eq!(parse("", &vars).unwrap(), both);
        // The flag wins over its variable, and an empty variable is not set.
        let flag = parse("--ontology-trainer-dir /other", &vars).unwrap();
        assert_eq!(flag, OntologyConfig { sink: true, dir: Some("/other".into()) });
        let empty = [(ENV_ONTOLOGY_TRAINER_SINK, ""), (ENV_ONTOLOGY_TRAINER_DIR, "")];
        assert_eq!(parse("", &empty).unwrap(), OntologyConfig::default());
        assert!(!parse("", &[(ENV_ONTOLOGY_TRAINER_SINK, "no")]).unwrap().sink);
        // A store that was fed before can be trained without serving the sink.
        assert!(!parse("--ontology-trainer-dir /data/terms", &[]).unwrap().sink);
    }

    #[test]
    fn a_wrong_use_is_refused_by_name() {
        for flags in ["--ontology-trainer-sink=true", "--ontology-trainer-sink --ontology-trainer-sink"] {
            let e = parse(flags, &[]).unwrap_err();
            assert!(e.contains("--ontology-trainer-sink takes no value"), "{flags}: {e}");
        }
        for flags in ["--ontology-trainer-dir=", "--ontology-trainer-dir /a --ontology-trainer-dir /b"] {
            let e = parse(flags, &[]).unwrap_err();
            assert!(e.contains("--ontology-trainer-dir needs a path"), "{flags}: {e}");
        }
        let e = parse("", &[(ENV_ONTOLOGY_TRAINER_SINK, "maybe")]).unwrap_err();
        assert!(e.contains(ENV_ONTOLOGY_TRAINER_SINK), "{e}");
    }
}
