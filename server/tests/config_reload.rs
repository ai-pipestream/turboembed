//! Reloading the `--config` file while serving (docs/grpc.md,
//! Reloading the config file): through `Server::reload_config`, which
//! SIGHUP calls, and the admin `ReloadConfig` call, in both builds. A swap
//! under concurrent calls fails none of them and never turns health to
//! NOT_SERVING; a failed load answers its turbo-code and leaves the old
//! model serving.

use crate::common;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tonic::metadata::MetadataValue;
use turbo_kserve::config::Args;
use turbo_kserve::proto::health::HealthCheckRequest;
use turbo_kserve::proto::health::health_check_response::ServingStatus;
use turbo_kserve::proto::health::health_client::HealthClient;
use turbo_kserve::{PRIORITY_HEADER, Serve, Server};

/// A config file the test rewrites, and a second copy of the tiny bundle
/// at another path.
struct Config {
    dir: turbo_scratch::Scratch,
}

impl Config {
    fn new(name: &str) -> Config {
        let dir = std::env::temp_dir().join(format!("turbo-config-reload-{name}-{}", std::process::id()));
        let dir = turbo_scratch::Scratch::at(dir);
        std::fs::create_dir_all(dir.path()).unwrap();
        Config { dir }
    }

    fn path(&self) -> PathBuf {
        self.dir.path().join("models.json")
    }

    /// The tiny bundle copied into the scratch directory, made once.
    fn copy(&self) -> PathBuf {
        let to = self.dir.path().join("tiny-copy");
        if !to.exists() {
            copy_dir(&common::tiny(), &to);
        }
        to
    }

    /// Writes `models`, each `(name, bundle, sessions)`, and `rest` as
    /// more top-level keys.
    fn write(&self, models: &[(&str, &Path, u32)], rest: &str) {
        let esc = |p: &Path| p.to_str().unwrap().replace('\\', "\\\\").replace('"', "\\\"");
        let list: Vec<String> = models
            .iter()
            .map(|(name, bundle, sessions)| {
                format!(r#"{{"name":"{name}","bundle":"{}","device":"cpu","sessions":{sessions}}}"#, esc(bundle))
            })
            .collect();
        std::fs::write(self.path(), format!(r#"{{"models":[{}]{rest}}}"#, list.join(","))).unwrap();
    }
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

/// A loaded server started as `turbo-kserve --config FILE` with `flags`.
async fn start(config: &Config, flags: &[&str]) -> Server {
    let path = config.path();
    let mut argv = vec!["--listen", "127.0.0.1:0", "--config", path.to_str().unwrap()];
    argv.extend_from_slice(flags);
    let args = Args::parse_with(argv.into_iter().map(String::from), |_| None).unwrap();
    let serve = Serve {
        admin: args.admin,
        batching: args.batching,
        reload: args.reload,
        #[cfg(feature = "full")]
        profiles: args.profiles,
        ..Serve::default()
    };
    let s = Server::start(args.listen, args.models, args.max_message_bytes, serve).await.unwrap();
    s.load().await.unwrap();
    s
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_swap_under_concurrent_calls_fails_none_and_health_stays_serving() {
    let config = Config::new("concurrent");
    let (tiny, copy) = (common::tiny(), config.copy());
    config.write(&[("m", &tiny, 2)], "");
    let s = start(&config, &[]).await;
    let endpoint = format!("http://{}", s.local_addr());
    let want = common::kserve(&s).await.model_infer(common::texts_req("m", &[b"hello reload"])).await.unwrap();
    let want = want.into_inner().raw_output_contents;

    let stop = Arc::new(AtomicBool::new(false));
    let failures = Arc::new(Mutex::new(Vec::new()));
    let answered = Arc::new(AtomicUsize::new(0));
    let mut callers = Vec::new();
    for _ in 0..4 {
        let (stop, failures, want, answered) = (stop.clone(), failures.clone(), want.clone(), answered.clone());
        let mut k = common::kserve(&s).await;
        callers.push(tokio::spawn(async move {
            while !stop.load(Ordering::Relaxed) {
                let mut req = tonic::Request::new(common::texts_req("m", &[b"hello reload"]));
                // Queued for a session, not refused BUSY, whatever load holds them.
                req.metadata_mut().insert(PRIORITY_HEADER, MetadataValue::from_static("interactive"));
                match k.model_infer(req).await {
                    Ok(r) => {
                        assert_eq!(r.into_inner().raw_output_contents, want, "the same bundle answers the same");
                        answered.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(e) => failures.lock().unwrap().push(e),
                }
            }
        }));
    }
    let not_serving = Arc::new(Mutex::new(Vec::new()));
    let probe = {
        let (stop, not_serving) = (stop.clone(), not_serving.clone());
        let mut health = HealthClient::connect(endpoint).await.unwrap();
        tokio::spawn(async move {
            while !stop.load(Ordering::Relaxed) {
                let r = health.check(HealthCheckRequest { service: "m".into() }).await.unwrap().into_inner();
                let all = health.check(HealthCheckRequest { service: String::new() }).await.unwrap().into_inner();
                for status in [r.status, all.status] {
                    if status != ServingStatus::Serving as i32 {
                        not_serving.lock().unwrap().push(status);
                    }
                }
            }
        })
    };

    // Calls keep answering between every two swaps, so each swap lands
    // while calls are in flight.
    let flowing = async || {
        let before = answered.load(Ordering::Relaxed);
        for _ in 0..1000 {
            if answered.load(Ordering::Relaxed) >= before + 8 {
                return;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!("calls stopped answering");
    };
    for swap in 0..6u32 {
        flowing().await;
        let bundle = if swap % 2 == 0 { &copy } else { &tiny };
        config.write(&[("m", bundle, 2 + swap % 2)], "");
        let r = s.reload_config().await.unwrap();
        assert_eq!(r.replaced, ["m"], "swap {swap}");
    }
    flowing().await;
    stop.store(true, Ordering::Relaxed);
    for c in callers {
        c.await.unwrap();
    }
    probe.await.unwrap();
    assert_eq!(failures.lock().unwrap().len(), 0, "{:?}", failures.lock().unwrap());
    assert_eq!(*not_serving.lock().unwrap(), Vec::<i32>::new(), "health left SERVING during a swap");
    s.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_failed_reload_changes_nothing_and_names_its_code() {
    let config = Config::new("failed");
    config.write(&[("m", &common::tiny(), 1)], "");
    let s = start(&config, &[]).await;
    config.write(&[("m", &config.dir.path().join("no-such-bundle"), 1)], "");
    let f = s.reload_config().await.unwrap_err();
    assert_eq!(f.code, turbo_kserve::api::TURBO_E_BUNDLE_NOT_FOUND, "{f:?}");
    assert!(f.message.contains("model m"), "{f:?}");
    let shape = common::embed_shape(&mut common::kserve(&s).await, "m", &[b"still serving"]).await;
    assert_eq!(shape[0], 1);
    s.stop().await;
}

/// The admin `ReloadConfig` call, which both builds serve (#3741).
mod rpc {
    use tonic::Code;
    use turbo_kserve::api::{TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_INVALID_ARGUMENT, TURBO_E_INVALID_STATE};
    use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
    use turbo_kserve::proto::result::{CapabilitiesRequest, ReloadConfigRequest};

    use super::*;

    pub(super) async fn analysis(s: &Server) -> common::Analysis {
        AnalysisServiceClient::connect(format!("http://{}", s.local_addr())).await.unwrap()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn reload_config_answers_what_changed() {
        let config = Config::new("rpc");
        let tiny = common::tiny();
        config.write(&[("m", &tiny, 1), ("gone", &tiny, 1), ("same", &tiny, 1)], "");
        let s = start(&config, &["--admin"]).await;
        let (rerank, qa) = (common::make_rerank_bundle("PAIR_BERT"), common::make_qa_bundle());
        config.write(&[("m", &tiny, 2), ("same", &tiny, 1), ("rr", &rerank.0, 1), ("qa", &qa.0, 1)], "");
        let r = analysis(&s).await.reload_config(ReloadConfigRequest {}).await.unwrap().into_inner();
        // The rerank and QA models were warmed as the embedder was.
        assert_eq!(r.added, ["rr", "qa"]);
        assert_eq!((r.replaced, r.removed, r.unchanged), (vec!["m".into()], vec!["gone".into()], vec!["same".into()]));
        let listed = analysis(&s).await.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
        let names: Vec<&str> = listed.bundles.iter().map(|b| b.name.as_str()).collect();
        assert_eq!(names, ["m", "same", "rr", "qa"]);
        s.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_failed_reload_answers_its_turbo_code() {
        let config = Config::new("rpc-failed");
        config.write(&[("m", &common::tiny(), 1)], "");
        let s = start(&config, &["--admin"]).await;
        config.write(&[("m", &config.dir.path().join("no-such-bundle"), 1)], "");
        let e = analysis(&s).await.reload_config(ReloadConfigRequest {}).await.unwrap_err();
        assert_eq!(common::refusal(&e), (Code::NotFound, TURBO_E_BUNDLE_NOT_FOUND), "{e:?}");
        assert!(e.message().contains("model m"), "{e:?}");
        std::fs::write(config.path(), "{").unwrap();
        let e = analysis(&s).await.reload_config(ReloadConfigRequest {}).await.unwrap_err();
        assert_eq!(common::refusal(&e), (Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT), "{e:?}");
        let shape = common::embed_shape(&mut common::kserve(&s).await, "m", &[b"still serving"]).await;
        assert_eq!(shape[0], 1);
        s.stop().await;
    }

    #[tokio::test]
    async fn reload_config_is_admin_only_and_needs_a_config_file() {
        let config = Config::new("rpc-admin");
        config.write(&[("m", &common::tiny(), 1)], "");
        let s = start(&config, &[]).await;
        let e = analysis(&s).await.reload_config(ReloadConfigRequest {}).await.unwrap_err();
        assert_eq!(e.code(), Code::Unimplemented, "{e:?}");
        assert!(e.message().contains("--admin"), "{e:?}");
        s.stop().await;

        let (s, mut c) = common::serve().await;
        let e = c.reload_config(ReloadConfigRequest {}).await.unwrap_err();
        assert_eq!(common::refusal(&e), (Code::FailedPrecondition, TURBO_E_INVALID_STATE), "{e:?}");
        assert!(e.message().contains("without --config"), "{e:?}");
        s.stop().await;
    }
}

/// Profiles, which only the full build serves.
#[cfg(feature = "full")]
mod full {
    use tonic::Code;
    use turbo_kserve::api::TURBO_E_INVALID_ARGUMENT;
    use turbo_kserve::proto::result::{CapabilitiesRequest, ReloadConfigRequest};

    use super::rpc::analysis;
    use super::*;

    /// A profile whose chunk vectors are pinned to `model`.
    fn profile(model: &str, version: &str) -> String {
        format!(
            r#","profiles":[{{"name":"support","version":"{version}","steps":[
            "turbo-structure:blocks","turbo-sentdetect:rules","turbo-tokenize:uax29-untyped",
            "turbo-stem:terms","turbo-stopword:bundled","turbo:structure-boundaries","turbo:subwords","turbo:chunker",
            {{"step":"turbo:chunk-vectors","model":"{model}"}}]}}]"#
        )
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_reload_whose_profile_needs_a_dropped_model_changes_nothing() {
        let config = Config::new("profiles");
        let tiny = common::tiny();
        config.write(&[("m", &tiny, 1)], &profile("m", "1"));
        let s = start(&config, &["--admin"]).await;
        let mut c = analysis(&s).await;
        // The new model list drops the one the profile pins: nothing is
        // swapped, not even the model that would have been added.
        config.write(&[("n", &tiny, 1)], &profile("m", "1"));
        let e = c.reload_config(ReloadConfigRequest {}).await.unwrap_err();
        assert_eq!(common::refusal(&e), (Code::InvalidArgument, TURBO_E_INVALID_ARGUMENT), "{e:?}");
        assert!(e.message().contains("profiles[0] `support`"), "{e:?}");
        let listed = c.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
        assert_eq!(listed.bundles.iter().map(|b| b.name.as_str()).collect::<Vec<_>>(), ["m"]);
        // Moving the profile to the new model under a new version swaps both.
        config.write(&[("n", &tiny, 1)], &profile("n", "2"));
        let r = c.reload_config(ReloadConfigRequest {}).await.unwrap().into_inner();
        assert_eq!((r.added, r.removed, r.profiles), (vec!["n".into()], vec!["m".into()], vec!["support".into()]));
        let listed = c.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
        let support = listed.profiles.iter().find(|p| p.name == "support").unwrap();
        assert_eq!(support.version, "2");
        s.stop().await;
    }
}
