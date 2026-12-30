//! turbo-kserve: the Open Inference Protocol over gRPC for turboembed
//! bundles (docs/kserve.md).

mod zoo;

#[cfg(feature = "full")]
use std::path::PathBuf;
use std::process::ExitCode;

use turbo_kserve::catalog::Catalog;
use turbo_kserve::config::{Args, ModelConfig, USAGE};
#[cfg(feature = "full")]
use turbo_kserve::pii_policy::PolicyFiles;
use turbo_kserve::probe::{self, HEALTH_USAGE, Probe};
use turbo_kserve::proto::health::health_check_response::ServingStatus;
use turbo_kserve::{Serve, Server};
#[cfg(feature = "full")]
use turbo_numeric::EcbRates;

/// Resolves to the name of the first stop signal: SIGINT (Ctrl-C) or, on
/// Unix, SIGTERM as well, what an orchestrator sends to stop a service.
pub(crate) async fn stop_signal() -> &'static str {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut term = match signal(SignalKind::terminate()) {
            Ok(s) => s,
            Err(_) => {
                let _ = tokio::signal::ctrl_c().await;
                return "SIGINT";
            }
        };
        tokio::select! {
            _ = tokio::signal::ctrl_c() => "SIGINT",
            _ = term.recv() => "SIGTERM",
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
        "SIGINT"
    }
}

/// SIGHUP, registered before the models load so a hangup while they do
/// is held for after instead of ending the process; None without a
/// config file to reload, or off Unix. A registration the system refuses
/// is logged, and SIGHUP then keeps its default action of ending the
/// process.
fn hangups(config: bool) -> Option<Hangups> {
    #[cfg(unix)]
    if config {
        return match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup()) {
            Ok(s) => Some(s),
            Err(e) => {
                eprintln!("turbo-kserve: SIGHUP: cannot handle it ({e}), so a SIGHUP ends the process");
                None
            }
        };
    }
    #[cfg(not(unix))]
    let _ = config;
    None
}

#[cfg(unix)]
type Hangups = tokio::signal::unix::Signal;
#[cfg(not(unix))]
type Hangups = std::convert::Infallible;

/// Serves until a stop signal, reloading the config file on each SIGHUP
/// (docs/grpc.md, Reloading the config file), and answers the stop
/// signal's name. A stop during a reload ends this loop at once; the
/// reload, off the runtime, loads nothing more and never swaps in once the
/// server drains.
async fn serve_until_stopped(
    server: &Server,
    stop: tokio::task::JoinHandle<&'static str>,
    hangups: Option<Hangups>,
) -> &'static str {
    #[cfg(unix)]
    if let Some(mut hup) = hangups {
        let mut stop = stop;
        loop {
            tokio::select! {
                name = &mut stop => return name.unwrap_or("SIGINT"),
                Some(()) = hup.recv() => {
                    eprintln!("turbo-kserve: SIGHUP: reloading the config file");
                    tokio::select! {
                        name = &mut stop => return name.unwrap_or("SIGINT"),
                        r = server.reload_config() => match r {
                            Ok(r) => eprintln!("turbo-kserve: reloaded: {r}"),
                            Err(f) => eprintln!(
                                "turbo-kserve: reload refused, nothing changed: {}",
                                turbo_kserve::status::describe(&f, &[])
                            ),
                        },
                    }
                }
            }
        }
    }
    #[cfg(not(unix))]
    let _ = (server, hangups);
    stop.await.unwrap_or("SIGINT")
}

/// The catalog in `dir`, fetching over HTTPS, through the store or the
/// data directory `args` names.
#[cfg(feature = "catalog-http")]
fn catalog(dir: &str, args: &Args) -> Result<Catalog, String> {
    let (index, data) = (args.catalog_index.as_deref(), args.catalog_data.as_deref());
    let path = std::path::Path::new;
    Catalog::http(std::path::PathBuf::from(dir), index.map(path), args.catalog_store.as_deref(), data.map(path))
}

/// A server built without `catalog-http` has no way to fetch a model.
#[cfg(not(feature = "catalog-http"))]
fn catalog(_dir: &str, _args: &Args) -> Result<Catalog, String> {
    Err("this turbo-kserve was built without the catalog-http feature, so it cannot fetch models".into())
}

/// `models` with each model named by id given its cached bundle, fetched
/// and sealed first when the cache lacks it, on a blocking thread
/// (catalog::by_id).
#[cfg(feature = "catalog-http")]
async fn by_id(
    catalog: Option<Catalog>,
    mut models: Vec<ModelConfig>,
    args: &Args,
) -> Result<Vec<ModelConfig>, String> {
    let (by_id, catalog_user, accept_terms) = (args.by_id.clone(), args.catalog_user.clone(), args.accept_terms);
    tokio::task::spawn_blocking(move || {
        turbo_kserve::catalog::by_id::resolve_at_start(
            catalog,
            &mut models,
            &by_id,
            catalog_user.as_deref(),
            accept_terms,
        )
        .map(|()| models)
    })
    .await
    .map_err(|e| e.to_string())?
}

/// A server built without `catalog-http` fetches no model.
#[cfg(not(feature = "catalog-http"))]
async fn by_id(_catalog: Option<Catalog>, models: Vec<ModelConfig>, args: &Args) -> Result<Vec<ModelConfig>, String> {
    match args.by_id.first() {
        None => Ok(models),
        Some(m) => Err(format!(
            "model {}: this turbo-kserve was built without the catalog-http feature, so it cannot fetch a model named by id",
            m.name
        )),
    }
}

/// `turbo-kserve health ...`: one health check against a running server.
async fn health(args: impl Iterator<Item = String>) -> ExitCode {
    let p = match Probe::parse(args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("turbo-kserve health: {e}\n{HEALTH_USAGE}");
            return ExitCode::from(2);
        }
    };
    match probe::check(&p).await {
        Ok(ServingStatus::Serving) => {
            println!("SERVING");
            ExitCode::SUCCESS
        }
        Ok(s) => {
            println!("{}", s.as_str_name());
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("turbo-kserve health: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Reads every `--pii-policy` file; an error names the file by its
/// position among the flags, never by its path or contents. The server
/// converts them at start.
#[cfg(feature = "full")]
fn read_pii_policies(paths: &[PathBuf]) -> Result<PolicyFiles, String> {
    let files = paths
        .iter()
        .enumerate()
        .map(|(i, p)| std::fs::read(p).map_err(|e| format!("--pii-policy {i}: cannot be read ({})", e.kind())))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(PolicyFiles(files))
}

/// Reads the `--exchange-rates` file, the history of reference rates as the
/// European Central Bank publishes it. An error is about the file's rows or
/// how it could not be read, and does not have its path.
#[cfg(feature = "full")]
fn read_exchange_rates(path: Option<&std::path::Path>) -> Result<Option<std::sync::Arc<EcbRates>>, String> {
    let rates = path.map(EcbRates::load).transpose().map_err(|e| format!("--exchange-rates: {e}"))?;
    Ok(rates.map(std::sync::Arc::new))
}

#[tokio::main]
async fn main() -> ExitCode {
    let program = std::env::args_os().next();
    let mut argv = std::env::args().skip(1).peekable();
    if let Some((cmd, consume_first)) = zoo::Subcommand::detect(program.as_deref(), argv.peek().map(String::as_str)) {
        if consume_first {
            argv.next();
        }
        return cmd.run(argv.collect()).await;
    }
    if argv.peek().map(String::as_str) == Some("health") {
        argv.next();
        return health(argv).await;
    }
    let mut args = match Args::parse(argv) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("turbo-kserve: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    #[cfg(feature = "workbench")]
    if let Some(learn) = &args.learn
        && let Err(e) = learn.prepare()
    {
        eprintln!("turbo-kserve: {e}");
        return ExitCode::FAILURE;
    }
    // Before anything slow: a SIGHUP from here on waits for the reload loop.
    let hangups = hangups(args.reload.is_some());
    let catalog = match &args.catalog_dir {
        Some(dir) => match catalog(dir, &args) {
            Ok(c) => Some(c),
            Err(e) => {
                eprintln!("turbo-kserve: catalog: {e}");
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };
    #[cfg(feature = "workbench")]
    if let (Some(learn), Some(catalog)) = (&args.learn, &catalog)
        && let Err(e) = learn.check_models(&args, &catalog.index)
    {
        eprintln!("turbo-kserve: {e}");
        return ExitCode::FAILURE;
    }
    // Without a catalog, a load's licence check reads the zoo home's
    // acceptance file, as the by-id resolution does.
    let zoo_home = match catalog {
        Some(_) => None,
        None => turbo_zoo::Home::from_env().map(|h| h.dir().to_path_buf()),
    };
    // One start user for every startup licence check, the by-id resolution
    // and the load gate alike: `--catalog-user`, else `$USER`.
    if (catalog.is_some() || zoo_home.is_some()) && args.catalog_user.is_none() {
        args.catalog_user = turbo_zoo::UserId::from_env().ok().map(|u| u.to_string());
    }
    let models = match by_id(catalog.clone(), std::mem::take(&mut args.models), &args).await {
        Ok(m) => m,
        Err(e) => {
            eprintln!("turbo-kserve: {e}");
            return ExitCode::FAILURE;
        }
    };
    let drive = match turbo_kserve::catalog::DriveSignIn::from_vars(|k| {
        #[cfg(feature = "workbench")]
        if args.learn.is_some() {
            return None;
        }
        std::env::var(k).ok()
    }) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("turbo-kserve: {e}");
            return ExitCode::from(2);
        }
    };
    #[cfg(feature = "full")]
    let pii_policies = match read_pii_policies(&args.pii_policies) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("turbo-kserve: {e}");
            return ExitCode::FAILURE;
        }
    };
    #[cfg(feature = "full")]
    let exchange_rates = match read_exchange_rates(args.exchange_rates.as_deref()) {
        Ok(rates) => rates,
        Err(e) => {
            eprintln!("turbo-kserve: {e}");
            return ExitCode::FAILURE;
        }
    };
    #[cfg(feature = "workbench")]
    let workbench_token = args.workbench.as_ref().is_some_and(|w| w.token.is_some());
    // The light build's `Serve` has no field this leaves to its default.
    #[cfg_attr(not(feature = "full"), allow(clippy::needless_update))]
    let serve = Serve {
        #[cfg(feature = "full")]
        pii_policies,
        #[cfg(feature = "full")]
        exchange_rates,
        admin: args.admin,
        #[cfg(feature = "full")]
        search_snapshot_sync: args.search_snapshot_sync,
        drive,
        zoo: args.zoo,
        prefetch: args.catalog_prefetch,
        catalog_user: args.catalog_user,
        accept_terms: args.accept_terms,
        zoo_home,
        #[cfg(feature = "full")]
        vocabulary: args.vocabulary_dir.map(PathBuf::from),
        catalog,
        #[cfg(feature = "full")]
        training: args.training_dir.map(PathBuf::from),
        #[cfg(feature = "full")]
        ontology_trainer_sink: args.ontology.sink,
        #[cfg(feature = "full")]
        ontology_trainer_dir: args.ontology.dir,
        #[cfg(feature = "full")]
        sink: args.sink,
        #[cfg(feature = "full")]
        sink_search_projection: args.sink_search_projection,
        pii_output: args.pii_output,
        #[cfg(feature = "full")]
        pii_release: args.pii_release,
        #[cfg(feature = "full")]
        pii_encryption_keys: args.pii_encryption_keys,
        max_stream_bytes: Some(args.max_stream_bytes),
        tls: args.tls,
        auth: args.auth,
        metrics_listen: args.metrics_listen,
        http_listen: args.http_listen,
        #[cfg(feature = "workbench")]
        workbench: args.workbench,
        batching: args.batching,
        otlp: args.otlp,
        #[cfg(feature = "full")]
        profiles: args.profiles,
        reload: args.reload,
        ..Serve::default()
    };
    let server = match Server::start(args.listen, models, args.max_message_bytes, serve).await {
        Ok(s) => s,
        Err(e) => {
            eprintln!("turbo-kserve: {e}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!("turbo-kserve: listening on {}", server.local_addr());
    if let Some(m_addr) = server.metrics_addr() {
        eprintln!("turbo-kserve: metrics on {m_addr}");
    }
    if let Some(h_addr) = server.http_addr() {
        eprintln!("turbo-kserve: HTTP/JSON routes on {h_addr}");
    }
    #[cfg(feature = "workbench")]
    if let Some(w_addr) = server.workbench_addr() {
        eprintln!("turbo-kserve: workbench: open http://{}", turbo_kserve::workbench::open_at(w_addr));
        if workbench_token && !w_addr.ip().is_loopback() {
            eprintln!(
                "turbo-kserve: workbench: the token crosses the network in the clear (docs/demo.md, In the server)"
            );
        }
    }
    // A stop signal during load stops the server once the load returns:
    // the library has no way to stop a load part way.
    let stop = tokio::spawn(stop_signal());
    if let Err(e) = server.load().await {
        eprintln!("turbo-kserve: {e}");
        return ExitCode::FAILURE;
    }
    eprintln!("turbo-kserve: ready");
    let name = serve_until_stopped(&server, stop, hangups).await;
    // The listener closes, requests in flight finish, and new connections
    // are refused; then the process exits. A call still open after the
    // grace period is cut, so a stream nobody closes cannot hold the stop.
    eprintln!("turbo-kserve: stopping on {name}");
    server.drain();
    let stopped = server.stop_reporting(turbo_kserve::STOP_GRACE).await;
    if !stopped.clean {
        eprintln!("turbo-kserve: calls still open after {} s were cut", turbo_kserve::STOP_GRACE.as_secs());
    }
    // The sink leg's last word: a document a client was answered for and
    // no sink is known to hold is said here, not only counted (#2513).
    #[cfg(feature = "full")]
    if let Some(sink) = &stopped.sink {
        eprintln!("turbo-kserve: sink: {sink}");
        if sink.undelivered() > 0 {
            eprintln!("turbo-kserve: sink: {} documents are not known to have reached the sink", sink.undelivered());
        }
    }
    eprintln!("turbo-kserve: stopped");
    ExitCode::SUCCESS
}
