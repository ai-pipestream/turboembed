//! turbo-kserve-demo: a web page for trying a running turbo-kserve
//! (docs/demo.md).

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;

use turbo_kserve_demo::{Allow, Demo, Options, Tls, UpstreamTls, gate};

const USAGE: &str = "usage: turbo-kserve-demo [--listen ADDR:PORT] [--server http://HOST:PORT] [--allow METHOD]...
         [--token-file PATH] [--user NAME] [--cors-origin ORIGIN]... [--tls-cert PEM --tls-key PEM]
         [--manual-dir DIR]
  --listen       where the page is served (TURBO_DEMO_LISTEN; default 127.0.0.1:8080)
  --server       the turbo-kserve to call (TURBO_DEMO_SERVER; default http://127.0.0.1:8081)
  --allow        also forward a method that changes the server, named
                 /<package>.<Service>/<Method>; repeat for more (TURBO_DEMO_ALLOW,
                 comma-separated); the methods that only read are always forwarded
  --token-file   a file holding the bearer token every call must carry
                 (TURBO_DEMO_TOKEN_FILE, or the token itself in TURBO_DEMO_TOKEN);
                 required off loopback when a method that changes the server is allowed
  --user         who the page's licence acceptances and installs are for (TURBO_DEMO_USER);
                 without it the page's catalog calls name no user and change nothing
  --cors-origin  another origin whose pages may call, http(s)://HOST[:PORT]; repeat
                 for more (TURBO_DEMO_CORS_ORIGINS, comma-separated); none by default
  --tls-cert     serve HTTPS with this PEM certificate chain (TURBO_DEMO_TLS_CERT)
  --tls-key      and this PEM private key (TURBO_DEMO_TLS_KEY); both or neither
  --manual-dir   serve the lessons under /learn/ from this folder, read again on each
                 request, in place of the ones built in (TURBO_DEMO_MANUAL_DIR)
  --server-tls-ca    PEM CA for the https:// gRPC server (TURBO_DEMO_SERVER_TLS_CA)
  --server-tls-cert  PEM client certificate (TURBO_DEMO_SERVER_TLS_CERT)
  --server-tls-key   PEM client key (TURBO_DEMO_SERVER_TLS_KEY); both or neither
  --server-tls-name  expected server certificate name (TURBO_DEMO_SERVER_TLS_NAME)";

#[derive(Debug, PartialEq, Eq)]
struct Args {
    listen: SocketAddr,
    server: String,
    allow: Vec<String>,
    token_file: Option<PathBuf>,
    user: Option<String>,
    origins: Vec<String>,
    tls: Option<Tls>,
    upstream_tls: Option<UpstreamTls>,
    manual_dir: Option<PathBuf>,
}

fn add(list: &mut Vec<String>, v: &str) {
    let v = v.trim().to_string();
    if !v.is_empty() && !list.contains(&v) {
        list.push(v);
    }
}

fn parse(args: impl IntoIterator<Item = String>) -> Result<Args, String> {
    parse_with(args, |k| std::env::var(k).ok())
}

fn parse_with(args: impl IntoIterator<Item = String>, lookup: impl Fn(&str) -> Option<String>) -> Result<Args, String> {
    let env = |k: &str| lookup(k).map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
    let (mut listen, mut server, mut allow) = (None, None, Vec::new());
    let (mut token_file, mut origins, mut cert, mut key) = (None, Vec::new(), None, None);
    let (mut user, mut manual_dir) = (None, None);
    let (mut server_ca, mut server_cert, mut server_key, mut server_name) = (None, None, None, None);
    let mut args = args.into_iter();
    while let Some(a) = args.next() {
        let (flag, inline) = match a.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f.to_string(), Some(v.to_string())),
            _ => (a.clone(), None),
        };
        let mut value = || {
            let v = inline.clone().or_else(|| args.next()).ok_or_else(|| format!("{flag} needs a value"))?;
            let trimmed = v.trim();
            if trimmed.is_empty() {
                return Err(format!("{flag} needs a value"));
            }
            Ok(trimmed.to_string())
        };
        match flag.as_str() {
            "--listen" => listen = Some(value()?),
            "--server" => server = Some(value()?),
            "--allow" => add(&mut allow, &value()?),
            "--token-file" => token_file = Some(value()?),
            "--user" => user = Some(value()?),
            "--cors-origin" => add(&mut origins, &gate::origin(&value()?)?),
            "--manual-dir" => manual_dir = Some(value()?),
            "--tls-cert" => cert = Some(value()?),
            "--tls-key" => key = Some(value()?),
            "--server-tls-ca" => server_ca = Some(value()?),
            "--server-tls-cert" => server_cert = Some(value()?),
            "--server-tls-key" => server_key = Some(value()?),
            "--server-tls-name" => server_name = Some(value()?),
            "-h" | "--help" => {
                if inline.is_some() {
                    return Err(format!("{flag} takes no value"));
                }
                return Err(String::new());
            }
            _ => return Err(format!("unknown argument `{a}`")),
        }
    }
    let listen = listen.or_else(|| env("TURBO_DEMO_LISTEN")).unwrap_or_else(|| "127.0.0.1:8080".into());
    let listen = listen.parse().map_err(|e| format!("--listen {listen}: {e}"))?;
    let server = server.or_else(|| env("TURBO_DEMO_SERVER")).unwrap_or_else(|| "http://127.0.0.1:8081".into());
    if allow.is_empty()
        && let Some(v) = env("TURBO_DEMO_ALLOW")
    {
        v.split(',').for_each(|m| add(&mut allow, m));
    }
    Allow::with(&allow)?;
    if origins.is_empty()
        && let Some(v) = env("TURBO_DEMO_CORS_ORIGINS")
    {
        for o in v.split(',').filter(|o| !o.trim().is_empty()) {
            add(&mut origins, &gate::origin(o)?);
        }
    }
    let token_file = token_file.or_else(|| env("TURBO_DEMO_TOKEN_FILE")).map(PathBuf::from);
    let tls = match (cert.or_else(|| env("TURBO_DEMO_TLS_CERT")), key.or_else(|| env("TURBO_DEMO_TLS_KEY"))) {
        (Some(cert), Some(key)) => Some(Tls { cert: cert.into(), key: key.into() }),
        (None, None) => None,
        _ => return Err("--tls-cert and --tls-key go together".into()),
    };
    let user = user.or_else(|| env("TURBO_DEMO_USER"));
    if let Some(u) = &user {
        turbo_kserve_demo::user::check(u)?;
    }
    // Preserve explicit empty TLS settings so validation refuses them.
    let tls_env = |k: &str| lookup(k).map(|v| v.trim().to_string());
    let upstream_tls = UpstreamTls::from_parts(
        server_ca.or_else(|| tls_env("TURBO_DEMO_SERVER_TLS_CA")),
        server_cert.or_else(|| tls_env("TURBO_DEMO_SERVER_TLS_CERT")),
        server_key.or_else(|| tls_env("TURBO_DEMO_SERVER_TLS_KEY")),
        server_name.or_else(|| tls_env("TURBO_DEMO_SERVER_TLS_NAME")),
    )?;
    let manual_dir = manual_dir.or_else(|| env("TURBO_DEMO_MANUAL_DIR")).map(PathBuf::from);
    Ok(Args { listen, server, allow, token_file, user, origins, tls, upstream_tls, manual_dir })
}

/// The token from its file, else from TURBO_DEMO_TOKEN.
fn token(file: Option<&PathBuf>) -> Result<Option<String>, String> {
    match file {
        Some(f) => {
            let t = std::fs::read_to_string(f).map_err(|e| format!("--token-file {}: {e}", f.display()))?;
            Ok(Some(t.trim().to_string()))
        }
        None => Ok(std::env::var("TURBO_DEMO_TOKEN").ok().map(|t| t.trim().to_string()).filter(|t| !t.is_empty())),
    }
}

/// Waits for the first stop signal: SIGINT or, on Unix, SIGTERM as well.
async fn stop_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut term = match signal(SignalKind::terminate()) {
            Ok(s) => s,
            Err(_) => {
                let _ = tokio::signal::ctrl_c().await;
                return;
            }
        };
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = term.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    let args = match parse(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(e) if e.is_empty() => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            eprintln!("turbo-kserve-demo: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let allow = Allow::with(&args.allow).expect("checked by parse");
    let token = match token(args.token_file.as_ref()) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("turbo-kserve-demo: {e}");
            return ExitCode::from(2);
        }
    };
    let scheme = if args.tls.is_some() { "https" } else { "http" };
    if token.is_some() && args.tls.is_none() && !args.listen.ip().is_loopback() {
        eprintln!("turbo-kserve-demo: the token crosses the network in the clear; use --tls-cert and --tls-key");
    }
    let options = Options {
        limits: Default::default(),
        allow,
        token,
        origins: args.origins,
        tls: args.tls,
        user: args.user,
        upstream_tls: args.upstream_tls,
        manual_dir: args.manual_dir.clone(),
    };
    let demo = match Demo::start_with(args.listen, &args.server, options).await {
        Ok(d) => d,
        Err(e) => {
            let flag =
                if args.manual_dir.is_some() && e.starts_with("the manual folder") { "--manual-dir: " } else { "" };
            eprintln!("turbo-kserve-demo: {flag}{e}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!("turbo-kserve-demo: open {scheme}://{} (calling {})", demo.local_addr(), args.server);
    stop_signal().await;
    if !demo.stop_within(turbo_kserve_demo::STOP_GRACE).await {
        eprintln!("turbo-kserve-demo: calls still open after {} s were cut", turbo_kserve_demo::STOP_GRACE.as_secs());
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(args: &[&str]) -> Result<Args, String> {
        parse(args.iter().map(|s| (*s).to_string()))
    }

    #[test]
    fn parse_rejects_inline_help_empty_flag_values_and_unknown_methods_and_deduplicates_allow() {
        assert_eq!(run(&["--help"]), Err(String::new()));
        assert_eq!(run(&["-h"]), Err(String::new()));
        assert_eq!(run(&["--help=1"]), Err("--help takes no value".into()));
        assert_eq!(run(&["--listen="]), Err("--listen needs a value".into()));
        assert_eq!(run(&["--listen", "   "]), Err("--listen needs a value".into()));
        assert_eq!(run(&["--server="]), Err("--server needs a value".into()));
        assert_eq!(run(&["--server", ""]), Err("--server needs a value".into()));
        assert_eq!(run(&["--allow="]), Err("--allow needs a value".into()));
        assert_eq!(run(&["--allow", "  "]), Err("--allow needs a value".into()));
        assert!(run(&["--allow", "/turbo.result.v1.AnalysisService/AnalyzeStream"]).is_err());
        let parsed = run(&[
            "--listen=127.0.0.1:9000",
            "--server",
            " http://127.0.0.1:9001 ",
            "--allow",
            "/turbo.search.v1.TurboSearchService/SetCollection",
            "--allow=turbo.search.v1.TurboSearchService/DeleteCollection",
            "--allow",
            " /turbo.search.v1.TurboSearchService/SetCollection ",
        ])
        .unwrap();
        assert_eq!(parsed.listen, "127.0.0.1:9000".parse().unwrap());
        assert_eq!(parsed.server, "http://127.0.0.1:9001");
        assert_eq!(
            parsed.allow,
            vec![
                "/turbo.search.v1.TurboSearchService/SetCollection".to_string(),
                "turbo.search.v1.TurboSearchService/DeleteCollection".to_string()
            ]
        );
    }

    #[test]
    fn parse_takes_origins_a_token_file_and_tls_in_pairs() {
        let parsed = run(&[
            "--cors-origin",
            "https://App.Example",
            "--cors-origin=https://app.example",
            "--token-file",
            "token",
            "--tls-cert=cert.pem",
            "--tls-key",
            "key.pem",
        ])
        .unwrap();
        assert_eq!(parsed.origins, vec!["https://app.example".to_string()]);
        assert_eq!(parsed.token_file, Some(PathBuf::from("token")));
        assert_eq!(parsed.tls, Some(Tls { cert: "cert.pem".into(), key: "key.pem".into() }));
        assert!(run(&["--cors-origin", "*"]).is_err());
        assert!(run(&["--cors-origin", "https://app.example/page"]).is_err());
        assert_eq!(run(&["--tls-cert", "cert.pem"]), Err("--tls-cert and --tls-key go together".into()));
        assert!(token(Some(&PathBuf::from("no-such-token-file"))).is_err());
    }

    #[test]
    fn parse_takes_a_folder_of_lessons_from_the_flag_before_the_variable() {
        let env = |k: &str| (k == "TURBO_DEMO_MANUAL_DIR").then(|| " from-env ".to_string());
        assert_eq!(run(&[]).unwrap().manual_dir, None);
        assert_eq!(run(&["--manual-dir", "manual"]).unwrap().manual_dir, Some(PathBuf::from("manual")));
        assert_eq!(parse_with([], env).unwrap().manual_dir, Some(PathBuf::from("from-env")));
        let both = parse_with(["--manual-dir=lessons".to_string()], env).unwrap();
        assert_eq!(both.manual_dir, Some(PathBuf::from("lessons")));
        assert_eq!(run(&["--manual-dir="]), Err("--manual-dir needs a value".into()));
    }

    #[test]
    fn parse_takes_the_user_the_page_acts_for() {
        assert_eq!(run(&["--user", "alice"]).unwrap().user, Some("alice".into()));
        assert_eq!(run(&["--user=Ålice"]).unwrap().user, Some("Ålice".into()));
        assert!(run(&["--user", "a\u{7}b"]).is_err());
        assert!(run(&["--user", ""]).is_err());
    }
}

#[cfg(test)]
mod upstream_tests {
    use super::*;
    #[test]
    fn blank_upstream_tls_environment_is_rejected_unless_overridden() {
        for suffix in ["CA", "CERT", "KEY", "NAME"] {
            let name = format!("TURBO_DEMO_SERVER_TLS_{suffix}");
            for blank in ["", " ", "\t\n"] {
                assert_eq!(
                    parse_with([], |key| (key == name).then(|| blank.into())),
                    Err("upstream TLS values must not be empty".into()),
                    "{name}={blank:?}"
                );
            }
        }
        let parsed = parse_with(["--server-tls-ca=explicit.pem".into()], |key| {
            (key == "TURBO_DEMO_SERVER_TLS_CA").then(|| " ".into())
        })
        .unwrap();
        assert_eq!(parsed.upstream_tls.unwrap().ca, PathBuf::from("explicit.pem"));
    }

    #[test]
    fn tls_flags_override_environment_without_changing_page_tls() {
        let env = |k: &str| match k {
            "TURBO_DEMO_SERVER_TLS_CA" => Some("env-ca".into()),
            "TURBO_DEMO_SERVER_TLS_CERT" => Some("client.pem".into()),
            "TURBO_DEMO_SERVER_TLS_KEY" => Some("client.key".into()),
            "TURBO_DEMO_SERVER_TLS_NAME" => Some("localhost".into()),
            _ => None,
        };
        let args = parse_with(["--server-tls-ca=flag-ca".into()], env).unwrap();
        assert!(args.tls.is_none());
        let tls = args.upstream_tls.unwrap();
        assert_eq!(tls.ca, PathBuf::from("flag-ca"));
        assert_eq!(tls.identity.unwrap().key, PathBuf::from("client.key"));
        assert_eq!(tls.server_name.as_deref(), Some("localhost"));
        assert!(parse_with(["--server-tls-cert=only-cert".into()], |_| None).is_err());
    }
}
