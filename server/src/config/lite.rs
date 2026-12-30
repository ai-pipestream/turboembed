//! What the light build refuses of the command line and the environment
//! (docs/kserve-lite.md): every flag and variable of a service it does
//! not serve. A setting that would be read and then do nothing is an
//! error at start, never a silent one.

/// The full-only flags outside the `--sink-` and `--pii-` families.
const FLAGS: [&str; 6] = [
    "--exchange-rates",
    "--ontology-trainer-dir",
    "--ontology-trainer-sink",
    "--search-snapshot-sync",
    "--training-dir",
    "--vocabulary-dir",
];

/// Every known flag the light build accepts, each with an effect there.
/// With the refused ones it covers `KNOWN_FLAGS` exactly, so a new flag
/// fails the light build's tests until it is placed on one side.
#[cfg(test)]
const KEPT_FLAGS: [&str; 29] = [
    "--accept-terms",
    "--admin",
    "--admin-bearer-token",
    "--admin-bearer-token-file",
    "--batching",
    "--bearer-token",
    "--bearer-token-file",
    "--bundle-device",
    "--bundle-dir",
    "--catalog-data",
    "--catalog-dir",
    "--catalog-index",
    "--catalog-prefetch",
    "--catalog-store",
    "--catalog-user",
    "--config",
    "--http-listen",
    "--listen",
    "--max-message-bytes",
    "--max-stream-bytes",
    "--metrics-listen",
    "--model",
    "--otlp-endpoint",
    "--otlp-protocol",
    "--pii-output-allow",
    "--tls-cert",
    "--tls-client-ca",
    "--tls-key",
    "--zoo",
];

/// The variables of the full-only flags.
const VARIABLES: [&str; 34] = [
    "TURBO_KSERVE_EXCHANGE_RATES",
    "TURBO_KSERVE_ONTOLOGY_TRAINER_DIR",
    "TURBO_KSERVE_ONTOLOGY_TRAINER_SINK",
    "TURBO_KSERVE_PII_AUDIT_ENDPOINT",
    "TURBO_KSERVE_PII_AUDIT_TIMEOUT_MS",
    "TURBO_KSERVE_PII_ENCRYPTION_KEYS",
    "TURBO_KSERVE_PII_ENCRYPTION_KEY_ACTIVE",
    "TURBO_KSERVE_PII_GRANTS",
    "TURBO_KSERVE_PII_REQUIRE_RECORDED_POLICY",
    "TURBO_KSERVE_PII_TOKEN_KEYS",
    "TURBO_KSERVE_PII_TOKEN_KEY_ACTIVE",
    "TURBO_KSERVE_SEARCH_SNAPSHOT_SYNC",
    "TURBO_KSERVE_SINK_DOCUMENTS",
    "TURBO_KSERVE_SINK_ENDPOINT",
    "TURBO_KSERVE_SINK_PII_OUTPUT",
    "TURBO_KSERVE_SINK_QUEUE_BYTES",
    "TURBO_KSERVE_SINK_QUEUE_ITEMS",
    "TURBO_KSERVE_SINK_SEARCH_PROJECTION",
    "TURBO_KSERVE_SINK_SEARCH_QUALITY",
    "TURBO_KSERVE_SINK_SEARCH_QUALITY_LANGUAGE",
    "TURBO_KSERVE_SINK_TYPED_OFFSETS",
    "TURBO_KSERVE_SINK_TYPED_VIEW",
    "TURBO_KSERVE_TRAINING_DIR",
    "TURBO_KSERVE_VOCABULARY_DIR",
    "TURBO_KSERVE_WORKBENCH_ALLOW",
    "TURBO_KSERVE_WORKBENCH_LISTEN",
    "TURBO_KSERVE_WORKBENCH_MANUAL_DIR",
    "TURBO_KSERVE_WORKBENCH_SERVER_TLS_CA",
    "TURBO_KSERVE_WORKBENCH_SERVER_TLS_CERT",
    "TURBO_KSERVE_WORKBENCH_SERVER_TLS_KEY",
    "TURBO_KSERVE_WORKBENCH_SERVER_TLS_NAME",
    "TURBO_KSERVE_WORKBENCH_TOKEN",
    "TURBO_KSERVE_WORKBENCH_TOKEN_FILE",
    "TURBO_KSERVE_WORKBENCH_USER",
];

/// The refusal of `name`, a setting or a package, by the build's name.
pub(crate) fn refusal(name: &str) -> String {
    format!("{name}: the kserve-lite build does not serve this; it needs the full turbo-kserve (docs/kserve-lite.md)")
}

/// Whether `flag` belongs to a service the light build does not serve:
/// the sink, the PII release and redaction policies, the workbench,
/// search snapshots, the vocabulary store, exchange rates, training and
/// the ontology trainer.
/// `--pii-output-allow` stays: it governs what ProjectChunks may answer.
fn full_only(flag: &str) -> bool {
    let family = flag.starts_with("--sink-")
        || flag.starts_with("--workbench-")
        || (flag.starts_with("--pii-") && flag != "--pii-output-allow");
    // A flag no build knows stays an unknown argument (config/unknown.rs).
    (family && super::unknown::KNOWN_FLAGS.contains(&flag)) || FLAGS.contains(&flag)
}

/// Refuses a full-only flag by name. The value is not read.
pub(super) fn refuse_flag(flag: &str) -> Result<(), String> {
    if full_only(flag) { Err(refusal(flag)) } else { Ok(()) }
}

/// Refuses the first full-only variable that is set and not empty.
pub(super) fn refuse_env(env: &impl Fn(&str) -> Option<String>) -> Result<(), String> {
    match VARIABLES.iter().find(|k| env(k).is_some_and(|v| !v.is_empty())) {
        Some(k) => Err(refusal(k)),
        None => Ok(()),
    }
}

/// The config file's `profiles` key in the light build. Analysis profiles
/// are served by AnalyzeDocumentProgressive, which this build does not
/// serve, so the key is refused by name as a full-only flag is, and no
/// profile is read.
pub(super) mod profiles {
    use crate::edge::json::{Bad, Read, Reader};

    /// No value: the light build holds no profile.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum ProfileConfig {}

    pub(in crate::config) fn read(_: &mut Reader<'_>) -> Read<Vec<ProfileConfig>> {
        Err(Bad(super::refusal("`profiles`")))
    }
}

#[cfg(test)]
mod tests {
    use super::super::Args;
    use super::*;

    const BASE: &str = "--listen 127.0.0.1:0 --model bundle=/b/a,device=0,sessions=1";

    fn parse(args: &str, env: &[(&str, &str)]) -> Result<Args, String> {
        let env = |k: &str| env.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string());
        Args::parse_with(args.split_whitespace().map(String::from), env)
    }

    #[test]
    fn every_known_flag_of_a_full_only_service_is_refused_by_name() {
        let mut refused = 0;
        for flag in super::super::unknown::KNOWN_FLAGS {
            let e = parse(&format!("{BASE} {flag} secret-value"), &[]);
            if full_only(flag) {
                let e = e.unwrap_err();
                assert!(e.starts_with(&format!("{flag}: the kserve-lite build does not serve this")), "{e}");
                assert!(!e.contains("secret-value"), "{e}");
                refused += 1;
            } else if let Err(e) = e {
                assert!(!e.contains("kserve-lite"), "{flag}: {e}");
            }
        }
        // The sink's ten, the release's eight, the workbench's nine,
        // --pii-policy and FLAGS.
        assert_eq!(refused, 34);
    }

    /// The flags a known name is not refused for are the kept list, in
    /// both directions: a new flag outside the refused families fails
    /// here by name until it is placed on one side.
    #[test]
    fn every_known_flag_is_either_refused_or_kept_by_name() {
        use std::collections::BTreeSet;
        let accepted: BTreeSet<&str> =
            super::super::unknown::KNOWN_FLAGS.iter().copied().filter(|f| !full_only(f)).collect();
        let kept: BTreeSet<&str> = KEPT_FLAGS.into_iter().collect();
        assert_eq!(kept.len(), KEPT_FLAGS.len(), "a flag is kept twice");
        let unplaced: Vec<_> = accepted.difference(&kept).collect();
        assert!(unplaced.is_empty(), "accepted by the light build but neither refused nor kept: {unplaced:?}");
        let unknown: Vec<_> = kept.difference(&accepted).collect();
        assert!(unknown.is_empty(), "kept but refused or not a known flag: {unknown:?}");
    }

    /// The `--flag` names a usage text mentions.
    fn usage_flags(usage: &str) -> std::collections::BTreeSet<&str> {
        usage
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '-'))
            .filter(|w| w.starts_with("--") && w.len() > 2)
            .collect()
    }

    /// The light usage text lists what the light build accepts and
    /// nothing it refuses, and names the build on its first line.
    #[test]
    fn the_light_usage_lists_exactly_the_kept_flags_and_no_refused_variable() {
        let usage = super::super::USAGE;
        let first = usage.lines().next().unwrap();
        assert!(first.starts_with("usage: turbo-kserve (the kserve-lite build"), "{first}");
        let listed = usage_flags(usage);
        let kept: std::collections::BTreeSet<&str> = KEPT_FLAGS.into_iter().collect();
        assert_eq!(listed, kept);
        let words: Vec<&str> = usage.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).collect();
        for k in VARIABLES {
            assert!(!words.contains(&k), "{k} is refused by the light build but in its usage text");
        }
        for k in ["TURBO_KSERVE_LISTEN", "TURBO_KSERVE_BEARER_TOKENS", "TURBO_KSERVE_PII_OUTPUT_ALLOW"] {
            assert!(words.contains(&k), "{k} is read by the light build but not in its usage text");
        }
    }

    #[test]
    fn a_config_file_that_defines_profiles_is_refused_by_name() {
        let file = br#"{"profiles":[{"name":"mine","version":"1","steps":[{"step":"turbo:chunker"}]}]}"#;
        let e = super::super::file::parse(file).unwrap_err();
        assert!(e.contains("`profiles`: the kserve-lite build does not serve this"), "{e}");
        // The models and batching of a file are read as in the full build.
        let file = br#"{"models":[{"bundle":"/b/a","device":"cpu","sessions":1}]}"#;
        let read = super::super::file::parse(file).unwrap();
        assert_eq!((read.models.len(), read.profiles.len()), (1, 0));
    }

    /// The light build's config file messages name only the keys it reads.
    #[test]
    fn a_config_file_message_does_not_point_at_profiles() {
        let e = super::super::file::parse(br#"{"batching":{"max_queue_delay_us":100}}"#).unwrap_err();
        assert_eq!(e, "`models` is required");
        let e = super::super::file::parse(br#"{"model":[]}"#).unwrap_err();
        assert!(e.contains("unknown key `model` (expected `models` or `batching`)"), "{e}");
    }

    #[test]
    fn the_inline_form_of_a_full_only_flag_is_refused_too() {
        let e = parse(&format!("{BASE} --vocabulary-dir=/v"), &[]).unwrap_err();
        assert!(e.starts_with("--vocabulary-dir: the kserve-lite build"), "{e}");
        // A flag no build knows is an unknown argument here too.
        let e = parse(&format!("{BASE} --pii-token-keys=secret-value"), &[]).unwrap_err();
        assert_eq!(e, "unknown argument --pii-token-keys=... (the value is not shown)");
    }

    #[test]
    fn a_set_full_only_variable_is_refused_and_an_empty_one_is_not() {
        for k in VARIABLES {
            let e = parse(BASE, &[(k, "secret-value")]).unwrap_err();
            assert!(e.starts_with(&format!("{k}: the kserve-lite build does not serve this")), "{e}");
            assert!(!e.contains("secret-value"), "{e}");
            parse(BASE, &[(k, "")]).unwrap();
        }
    }

    #[test]
    fn what_the_light_build_serves_still_parses() {
        let a = parse(
            &format!("{BASE} --admin --pii-output-allow none --catalog-dir /z --metrics-listen 127.0.0.1:0"),
            &[("TURBO_KSERVE_BATCHING", "max_queue_delay_us=100")],
        )
        .unwrap();
        assert!(a.admin);
        assert_eq!(a.catalog_dir.as_deref(), Some("/z"));
        assert_eq!(a.batching.len(), 1);
        assert_eq!(a.vocabulary_dir, None);
        assert_eq!(a.training_dir, None);
        assert_eq!(a.search_snapshot_sync, None);
        assert!(a.pii_policies.is_empty());
    }

    /// Trace export is operational, not a service: the light build reads
    /// the OTLP flags and variables as the full build does.
    #[test]
    fn the_light_build_keeps_otlp_trace_export() {
        let a = parse(&format!("{BASE} --otlp-endpoint http://127.0.0.1:4317 --otlp-protocol grpc"), &[]).unwrap();
        let otlp = a.otlp.unwrap();
        assert_eq!((otlp.endpoint.as_str(), otlp.protocol), ("http://127.0.0.1:4317", crate::otel::OtlpProtocol::Grpc));
        let a = parse(BASE, &[("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:4318"), ("OTEL_SERVICE_NAME", "lite")])
            .unwrap();
        let otlp = a.otlp.unwrap();
        assert_eq!((otlp.endpoint.as_str(), otlp.service_name.as_str()), ("http://127.0.0.1:4318", "lite"));
        assert!(refuse_flag("--otlp-endpoint").is_ok() && refuse_flag("--otlp-protocol").is_ok());
    }
}
