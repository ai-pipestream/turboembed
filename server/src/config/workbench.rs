//! The workbench listener's flags and variables: `--workbench-listen`
//! and its options (docs/demo.md, In the server). Every build knows the
//! names. One without the `workbench` feature refuses each by name, so a
//! setting is never read and then ignored; the light build refuses them
//! first, as it does every full-only setting (lite.rs).

pub const ENV_WORKBENCH_LISTEN: &str = "TURBO_KSERVE_WORKBENCH_LISTEN";
/// `--workbench-allow` values separated by commas.
pub const ENV_WORKBENCH_ALLOW: &str = "TURBO_KSERVE_WORKBENCH_ALLOW";
pub const ENV_WORKBENCH_TOKEN_FILE: &str = "TURBO_KSERVE_WORKBENCH_TOKEN_FILE";
/// The token itself, read when no token file is named.
pub const ENV_WORKBENCH_TOKEN: &str = "TURBO_KSERVE_WORKBENCH_TOKEN";
pub const ENV_WORKBENCH_USER: &str = "TURBO_KSERVE_WORKBENCH_USER";
pub const ENV_WORKBENCH_MANUAL_DIR: &str = "TURBO_KSERVE_WORKBENCH_MANUAL_DIR";
pub const ENV_WORKBENCH_SERVER_TLS_CA: &str = "TURBO_KSERVE_WORKBENCH_SERVER_TLS_CA";
pub const ENV_WORKBENCH_SERVER_TLS_CERT: &str = "TURBO_KSERVE_WORKBENCH_SERVER_TLS_CERT";
pub const ENV_WORKBENCH_SERVER_TLS_KEY: &str = "TURBO_KSERVE_WORKBENCH_SERVER_TLS_KEY";
pub const ENV_WORKBENCH_SERVER_TLS_NAME: &str = "TURBO_KSERVE_WORKBENCH_SERVER_TLS_NAME";

/// The flags, the one that turns the listener on first.
pub(super) const FLAGS: [&str; 9] = [
    "--workbench-listen",
    "--workbench-allow",
    "--workbench-token-file",
    "--workbench-user",
    "--workbench-server-tls-ca",
    "--workbench-server-tls-cert",
    "--workbench-server-tls-key",
    "--workbench-server-tls-name",
    "--workbench-manual-dir",
];

#[cfg(feature = "workbench")]
pub(super) use on::WorkbenchFlags;

#[cfg(feature = "workbench")]
mod on {
    use std::path::PathBuf;

    use super::super::auth::read_token_file;
    use super::super::{once, refused};
    use super::*;
    use crate::tls::TlsConfig;
    use crate::workbench::{Allow, ClientIdentity, Token, UpstreamTls, Workbench};

    /// The `--workbench-*` flags as given, each once but `--workbench-allow`.
    #[derive(Default)]
    pub(in super::super) struct WorkbenchFlags {
        listen: Option<String>,
        allow: Vec<String>,
        token_file: Option<String>,
        user: Option<String>,
        ca: Option<String>,
        cert: Option<String>,
        key: Option<String>,
        name: Option<String>,
        manual_dir: Option<String>,
    }

    impl WorkbenchFlags {
        /// Takes `flag` when it is one of the workbench's.
        pub(in super::super) fn take(
            &mut self,
            flag: &str,
            mut value: impl FnMut() -> Result<String, String>,
        ) -> Result<bool, String> {
            let slot = match flag {
                "--workbench-listen" => &mut self.listen,
                "--workbench-allow" => {
                    let v = value()?;
                    if v.trim().is_empty() {
                        return Err("--workbench-allow needs a method, /<package>.<Service>/<Method>".into());
                    }
                    self.allow.push(v);
                    return Ok(true);
                }
                "--workbench-token-file" => &mut self.token_file,
                "--workbench-user" => &mut self.user,
                "--workbench-server-tls-ca" => &mut self.ca,
                "--workbench-server-tls-cert" => &mut self.cert,
                "--workbench-server-tls-key" => &mut self.key,
                "--workbench-server-tls-name" => &mut self.name,
                "--workbench-manual-dir" => &mut self.manual_dir,
                _ => return Ok(false),
            };
            let v = value()?;
            // White space only is no value, not the option left off.
            if v.trim().is_empty() {
                return Err(format!("{flag} needs a value"));
            }
            once(flag, v, slot)?;
            Ok(true)
        }

        /// The workbench the flags and, where a flag is absent, its
        /// variable ask for; `None` without `--workbench-listen`. An
        /// option given without it is refused, and so is a workbench that
        /// could not serve beside a gRPC listener with `tls`.
        pub(in super::super) fn resolve(
            self,
            env: &impl Fn(&str) -> Option<String>,
            tls: Option<&TlsConfig>,
        ) -> Result<Option<Workbench>, String> {
            // An empty variable is unset, as everywhere in the server; one
            // of white space only is refused, as a build without the
            // workbench refuses it.
            let or = |slot: Option<String>, k: &str| -> Result<Option<String>, String> {
                match (slot, env(k)) {
                    (Some(v), _) => Ok(Some(v)),
                    (None, Some(v)) if v.is_empty() => Ok(None),
                    (None, Some(v)) if v.trim().is_empty() => {
                        Err(format!("{k} is set to white space only: unset it or give a value"))
                    }
                    (None, v) => Ok(v),
                }
            };
            let listen = or(self.listen, ENV_WORKBENCH_LISTEN)?;
            let mut allow = self.allow;
            if allow.is_empty()
                && let Some(v) = or(None, ENV_WORKBENCH_ALLOW)?
            {
                allow.extend(v.split(',').map(str::trim).filter(|m| !m.is_empty()).map(String::from));
            }
            let token_file = or(self.token_file, ENV_WORKBENCH_TOKEN_FILE)?;
            let token = or(None, ENV_WORKBENCH_TOKEN)?;
            let user = or(self.user, ENV_WORKBENCH_USER)?;
            let (ca, cert) = (or(self.ca, ENV_WORKBENCH_SERVER_TLS_CA)?, or(self.cert, ENV_WORKBENCH_SERVER_TLS_CERT)?);
            let (key, name) =
                (or(self.key, ENV_WORKBENCH_SERVER_TLS_KEY)?, or(self.name, ENV_WORKBENCH_SERVER_TLS_NAME)?);
            let manual_dir = or(self.manual_dir, ENV_WORKBENCH_MANUAL_DIR)?;
            let Some(listen) = listen else {
                let given = [
                    !allow.is_empty(),
                    token_file.is_some() || token.is_some(),
                    user.is_some(),
                    ca.is_some(),
                    cert.is_some(),
                    key.is_some(),
                    name.is_some(),
                    manual_dir.is_some(),
                ];
                return match given.iter().position(|set| *set) {
                    Some(at) => Err(format!("{} needs --workbench-listen", FLAGS[at + 1])),
                    None => Ok(None),
                };
            };
            let listen = listen.parse().map_err(|_| refused("--workbench-listen", &listen, "ADDR:PORT"))?;
            let allow = Allow::with(&allow).map_err(|e| e.replacen("--allow", "--workbench-allow", 1))?;
            // Checked here, so a token the page could not send is refused
            // by where it came from.
            let token = match token_file {
                Some(file) => {
                    let token = read_token_file("--workbench-token-file", &file)?;
                    turbo_web::gate::check_token(&token).map_err(|e| format!("--workbench-token-file: {e}"))?;
                    Some(token)
                }
                None => token
                    .map(|t| {
                        let t = t.trim().to_owned();
                        turbo_web::gate::check_token(&t).map(|()| t).map_err(|e| format!("{ENV_WORKBENCH_TOKEN}: {e}"))
                    })
                    .transpose()?,
            };
            if let Some(u) = &user {
                turbo_web::user::check(u).map_err(|e| e.replacen("--user", "--workbench-user", 1))?;
            }
            let identity = match (cert, key) {
                (None, None) => None,
                (Some(cert), Some(key)) => Some(ClientIdentity { cert: PathBuf::from(cert), key: PathBuf::from(key) }),
                _ => return Err("--workbench-server-tls-cert and --workbench-server-tls-key go together".into()),
            };
            let server_tls = match ca {
                Some(ca) => Some(UpstreamTls { ca: PathBuf::from(ca), identity, server_name: name }),
                None if identity.is_some() => {
                    return Err("--workbench-server-tls-cert needs --workbench-server-tls-ca".into());
                }
                None if name.is_some() => {
                    return Err("--workbench-server-tls-name needs --workbench-server-tls-ca".into());
                }
                None => None,
            };
            let manual_dir = manual_dir.map(|dir| PathBuf::from(dir.trim()));
            if let Some(dir) = manual_dir.as_ref().filter(|dir| !turbo_web::learn::has_index(dir)) {
                let dir = dir.display();
                return Err(format!(
                    "--workbench-manual-dir {dir}: no SUMMARY.md there: name the folder the lessons are in"
                ));
            }
            let workbench = Workbench { listen, allow, token: token.map(Token), user, server_tls, manual_dir };
            workbench.check(tls)?;
            Ok(Some(workbench))
        }
    }
}

/// A build without the workbench: every flag and every set variable is
/// refused by name, and no value is read.
#[cfg(not(feature = "workbench"))]
#[derive(Default)]
pub(super) struct WorkbenchFlags {}

#[cfg(not(feature = "workbench"))]
impl WorkbenchFlags {
    fn absent(name: &str) -> String {
        format!("{name}: this turbo-kserve was built without the workbench feature, so it serves no workbench")
    }

    pub(super) fn take(&mut self, flag: &str, _: impl FnMut() -> Result<String, String>) -> Result<bool, String> {
        if FLAGS.contains(&flag) { Err(Self::absent(flag)) } else { Ok(false) }
    }

    pub(super) fn refuse_env(&self, env: &impl Fn(&str) -> Option<String>) -> Result<(), String> {
        let variables = [
            ENV_WORKBENCH_LISTEN,
            ENV_WORKBENCH_ALLOW,
            ENV_WORKBENCH_TOKEN_FILE,
            ENV_WORKBENCH_TOKEN,
            ENV_WORKBENCH_USER,
            ENV_WORKBENCH_SERVER_TLS_CA,
            ENV_WORKBENCH_SERVER_TLS_CERT,
            ENV_WORKBENCH_SERVER_TLS_KEY,
            ENV_WORKBENCH_SERVER_TLS_NAME,
            ENV_WORKBENCH_MANUAL_DIR,
        ];
        match variables.iter().find(|k| env(k).is_some_and(|v| !v.is_empty())) {
            Some(k) => Err(Self::absent(k)),
            None => Ok(()),
        }
    }
}

#[cfg(all(test, feature = "workbench"))]
mod tests {
    use super::super::Args;
    use super::*;
    use crate::workbench::{Token, Workbench};

    const BASE: &str = "--listen 127.0.0.1:0 --model bundle=/b/a,device=0,sessions=1";
    const CREATE: &str = "/turbo.search.v1.TurboSearchService/CreateIndex";
    const DELETE: &str = "/turbo.search.v1.TurboSearchService/DeleteIndex";

    fn parse(args: &str, env: &[(&str, &str)]) -> Result<Args, String> {
        let env = |k: &str| env.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string());
        Args::parse_with(format!("{BASE} {args}").split_whitespace().map(String::from), env)
    }

    fn workbench(args: &str, env: &[(&str, &str)]) -> Workbench {
        parse(args, env).unwrap().workbench.expect("a workbench")
    }

    #[test]
    fn the_workbench_is_off_until_the_flag_or_its_variable_names_it() {
        assert_eq!(parse("", &[]).unwrap().workbench, None);
        assert_eq!(parse("", &[(ENV_WORKBENCH_LISTEN, "")]).unwrap().workbench, None);
        let w = workbench("--workbench-listen 127.0.0.1:8080", &[]);
        assert_eq!(w, Workbench::new("127.0.0.1:8080".parse().unwrap()));
        assert!(!w.allow.writes() && w.token.is_none() && w.user.is_none() && w.server_tls.is_none());
        let w = workbench("", &[(ENV_WORKBENCH_LISTEN, "127.0.0.1:8081")]);
        assert_eq!(w.listen, "127.0.0.1:8081".parse().unwrap());
        // The flag replaces its variable.
        let w = workbench("--workbench-listen=127.0.0.1:8082", &[(ENV_WORKBENCH_LISTEN, "127.0.0.1:8081")]);
        assert_eq!(w.listen, "127.0.0.1:8082".parse().unwrap());
        let e = parse("--workbench-listen 127.0.0.1:1 --workbench-listen 127.0.0.1:2", &[]).unwrap_err();
        assert_eq!(e, "--workbench-listen needs a value and may be given once");
        let e = parse("--workbench-listen s3cret-pasted-here", &[]).unwrap_err();
        assert_eq!(e, "--workbench-listen: the value (18 bytes, not shown) is not ADDR:PORT");
    }

    #[test]
    fn allow_names_the_writes_forwarded_and_refuses_a_name_that_is_no_method() {
        let on = "--workbench-listen 127.0.0.1:0";
        let w = workbench(&format!("{on} --workbench-allow {CREATE} --workbench-allow={DELETE}"), &[]);
        assert_eq!(w.allow.forwarded_writes(), [CREATE, DELETE]);
        let both = format!("{CREATE}, {DELETE}");
        let w = workbench(on, &[(ENV_WORKBENCH_ALLOW, &both)]);
        assert_eq!(w.allow.forwarded_writes(), [CREATE, DELETE]);
        // Flags given, the variable is not read.
        let w = workbench(&format!("{on} --workbench-allow {CREATE}"), &[(ENV_WORKBENCH_ALLOW, DELETE)]);
        assert_eq!(w.allow.forwarded_writes(), [CREATE]);
        // A bidi method is no method a bridge forwards, and a typo is none at all.
        for bad in ["/turbo.result.v1.AnalysisService/AnalyzeStream", "/turbo.search.v1.TurboSearchService/CreateIndx"]
        {
            let e = parse(&format!("{on} --workbench-allow {bad}"), &[]).unwrap_err();
            assert!(e.starts_with(&format!("--workbench-allow {bad}: not a unary, server-streaming or upload")), "{e}");
        }
    }

    #[test]
    fn the_token_comes_from_its_file_or_its_variable_and_is_never_printed() {
        let on = "--workbench-listen 127.0.0.1:0";
        let file = std::env::temp_dir().join(format!("turbo-workbench-token-{}", std::process::id()));
        std::fs::write(&file, "from-the-file\n").unwrap();
        let path = file.to_str().unwrap();
        let w = workbench(&format!("{on} --workbench-token-file {path}"), &[(ENV_WORKBENCH_TOKEN, "from-env")]);
        assert_eq!(w.token, Some(Token("from-the-file".into())));
        let w = workbench(on, &[(ENV_WORKBENCH_TOKEN_FILE, path), (ENV_WORKBENCH_TOKEN, "from-env")]);
        assert_eq!(w.token, Some(Token("from-the-file".into())));
        let parsed = parse(on, &[(ENV_WORKBENCH_TOKEN, " from-env ")]).unwrap();
        assert_eq!(parsed.workbench.as_ref().unwrap().token, Some(Token("from-env".into())));
        assert!(!format!("{parsed:?}").contains("from-env"));
        std::fs::remove_file(&file).unwrap();
        let e = parse(&format!("{on} --workbench-token-file {path}"), &[]).unwrap_err();
        assert!(e.starts_with(&format!("--workbench-token-file {path}: ")), "{e}");
    }

    #[test]
    fn the_user_is_checked_as_the_demo_checks_it() {
        let w = workbench("--workbench-listen 127.0.0.1:0 --workbench-user alice", &[]);
        assert_eq!(w.user.as_deref(), Some("alice"));
        let w = workbench("--workbench-listen 127.0.0.1:0", &[(ENV_WORKBENCH_USER, "bob")]);
        assert_eq!(w.user.as_deref(), Some("bob"));
        let e = parse("--workbench-listen 127.0.0.1:0 --workbench-user a\u{7}b", &[]).unwrap_err();
        assert!(e.starts_with("--workbench-user ") && e.ends_with("not a user name"), "{e}");
    }

    /// White space only is no value: it is refused by the flag's or the
    /// variable's name, as every other build refuses it, and never read
    /// as the option being off.
    #[test]
    fn a_value_of_white_space_only_is_refused_by_name() {
        let args = |extra: &[&str]| {
            let all = BASE.split_whitespace().chain(extra.iter().copied()).map(String::from);
            Args::parse_with(all, |_: &str| None).unwrap_err()
        };
        assert_eq!(args(&["--workbench-listen", "  "]), "--workbench-listen needs a value");
        for flag in &FLAGS[1..] {
            let e = args(&["--workbench-listen", "127.0.0.1:0", flag, " \t"]);
            assert!(e.starts_with(&format!("{flag} needs a ")), "{e}");
        }
        for k in [ENV_WORKBENCH_LISTEN, ENV_WORKBENCH_ALLOW, ENV_WORKBENCH_TOKEN, ENV_WORKBENCH_USER] {
            let listen = if k == ENV_WORKBENCH_LISTEN { "" } else { "--workbench-listen 127.0.0.1:0" };
            let e = parse(listen, &[(k, "   ")]).unwrap_err();
            assert_eq!(e, format!("{k} is set to white space only: unset it or give a value"));
        }
    }

    /// A token the page could not send is refused where it was given.
    #[test]
    fn a_token_that_cannot_be_sent_names_where_it_came_from() {
        let on = "--workbench-listen 127.0.0.1:0";
        let e = parse(on, &[(ENV_WORKBENCH_TOKEN, "two words")]).unwrap_err();
        assert_eq!(e, format!("{ENV_WORKBENCH_TOKEN}: the token must be one or more visible ASCII characters"));
        let file = std::env::temp_dir().join(format!("turbo-workbench-bad-token-{}", std::process::id()));
        std::fs::write(&file, "two words\n").unwrap();
        let e = parse(&format!("{on} --workbench-token-file {}", file.display()), &[]).unwrap_err();
        std::fs::remove_file(&file).unwrap();
        assert_eq!(e, "--workbench-token-file: the token must be one or more visible ASCII characters");
    }

    #[test]
    fn a_folder_of_lessons_comes_from_the_flag_before_the_variable() {
        let on = "--workbench-listen 127.0.0.1:0";
        assert_eq!(workbench(on, &[]).manual_dir, None);
        // The repository's own lessons, and a folder that holds none.
        let manual = concat!(env!("CARGO_MANIFEST_DIR"), "/../manual");
        let empty = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
        let w = workbench(&format!("{on} --workbench-manual-dir {manual}"), &[(ENV_WORKBENCH_MANUAL_DIR, empty)]);
        assert_eq!(w.manual_dir, Some(std::path::PathBuf::from(manual)));
        let w = workbench(on, &[(ENV_WORKBENCH_MANUAL_DIR, &format!(" {manual} "))]);
        assert_eq!(w.manual_dir, Some(std::path::PathBuf::from(manual)));
        let e = parse(&format!("{on} --workbench-manual-dir {empty}"), &[]).unwrap_err();
        assert_eq!(
            e,
            format!("--workbench-manual-dir {empty}: no SUMMARY.md there: name the folder the lessons are in")
        );
        let e = parse("", &[(ENV_WORKBENCH_MANUAL_DIR, manual)]).unwrap_err();
        assert_eq!(e, "--workbench-manual-dir needs --workbench-listen");
    }

    /// A linked index would pass here and then fail every page.
    #[cfg(unix)]
    #[test]
    fn a_folder_whose_index_is_a_link_is_refused_at_start() {
        let root = std::env::temp_dir().join(format!("turbo-workbench-linked-index-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("lessons")).unwrap();
        let manual = concat!(env!("CARGO_MANIFEST_DIR"), "/../manual/SUMMARY.md");
        std::os::unix::fs::symlink(manual, root.join("lessons/SUMMARY.md")).unwrap();
        let dir = root.join("lessons");
        let e = parse(&format!("--workbench-listen 127.0.0.1:0 --workbench-manual-dir {}", dir.display()), &[]);
        std::fs::remove_dir_all(&root).unwrap();
        let e = e.unwrap_err();
        assert!(e.ends_with("no SUMMARY.md there: name the folder the lessons are in"), "{e}");
    }

    #[test]
    fn an_option_without_the_listener_is_refused_by_name() {
        for (flag, value) in [
            ("--workbench-allow", CREATE),
            ("--workbench-token-file", "/no/such/file"),
            ("--workbench-user", "alice"),
            ("--workbench-server-tls-ca", "ca.pem"),
            ("--workbench-server-tls-cert", "client.pem"),
            ("--workbench-server-tls-key", "client.key"),
            ("--workbench-server-tls-name", "localhost"),
            ("--workbench-manual-dir", concat!(env!("CARGO_MANIFEST_DIR"), "/../manual")),
        ] {
            assert_eq!(parse(&format!("{flag} {value}"), &[]).unwrap_err(), format!("{flag} needs --workbench-listen"));
        }
        let e = parse("", &[(ENV_WORKBENCH_USER, "alice")]).unwrap_err();
        assert_eq!(e, "--workbench-user needs --workbench-listen");
        let e = parse("", &[(ENV_WORKBENCH_TOKEN, "s3cret")]).unwrap_err();
        assert_eq!(e, "--workbench-token-file needs --workbench-listen");
    }

    #[test]
    fn off_loopback_a_write_is_refused_without_a_token() {
        let write = format!("--workbench-allow {CREATE}");
        let e = parse(&format!("--workbench-listen 0.0.0.0:8080 {write}"), &[]).unwrap_err();
        assert!(e.starts_with("--workbench-listen 0.0.0.0:8080: --workbench-allow forwards a method"), "{e}");
        assert!(e.ends_with("--workbench-token-file is required"), "{e}");
        // On loopback, with a token, or with the reads alone, it parses.
        parse(&format!("--workbench-listen 127.0.0.1:8080 {write}"), &[]).unwrap();
        parse(&format!("--workbench-listen [::1]:8080 {write}"), &[]).unwrap();
        parse(&format!("--workbench-listen 0.0.0.0:8080 {write}"), &[(ENV_WORKBENCH_TOKEN, "s3cret")]).unwrap();
        parse("--workbench-listen 0.0.0.0:8080", &[]).unwrap();
    }

    #[test]
    fn the_bridge_is_a_tls_client_exactly_when_the_grpc_listener_serves_tls() {
        let on = "--workbench-listen 127.0.0.1:0";
        let (tls, mutual) =
            ("--tls-cert c.pem --tls-key k.pem", "--tls-cert c.pem --tls-key k.pem --tls-client-ca ca.pem");
        let (ca, identity) = (
            "--workbench-server-tls-ca ca.pem",
            "--workbench-server-tls-cert cl.pem --workbench-server-tls-key cl.key",
        );
        let w = workbench(&format!("{on} {tls} {ca} --workbench-server-tls-name localhost"), &[]);
        let server_tls = w.server_tls.unwrap();
        assert_eq!((server_tls.ca.to_str(), server_tls.server_name.as_deref()), (Some("ca.pem"), Some("localhost")));
        assert_eq!(server_tls.identity, None);
        let w = workbench(&format!("{on} {mutual} {ca} {identity}"), &[]);
        assert_eq!(w.server_tls.unwrap().identity.unwrap().key.to_str(), Some("cl.key"));
        let e = parse(&format!("{on} {tls}"), &[]).unwrap_err();
        assert!(e.ends_with("so it needs --workbench-server-tls-ca"), "{e}");
        let e = parse(&format!("{on} {mutual} {ca}"), &[]).unwrap_err();
        assert!(e.ends_with("--workbench-server-tls-cert and --workbench-server-tls-key"), "{e}");
        let e = parse(&format!("{on} {ca}"), &[]).unwrap_err();
        assert!(e.starts_with("--workbench-server-tls-ca needs --tls-cert and --tls-key"), "{e}");
        let e = parse(&format!("{on} {tls} {ca} --workbench-server-tls-cert cl.pem"), &[]).unwrap_err();
        assert_eq!(e, "--workbench-server-tls-cert and --workbench-server-tls-key go together");
        let e = parse(&format!("{on} {tls} {identity}"), &[]).unwrap_err();
        assert_eq!(e, "--workbench-server-tls-cert needs --workbench-server-tls-ca");
        let e = parse(&format!("{on} {tls} --workbench-server-tls-name localhost"), &[]).unwrap_err();
        assert_eq!(e, "--workbench-server-tls-name needs --workbench-server-tls-ca");
    }
}

/// A full build without the `workbench` feature (the light build refuses
/// the same names first, by its own name: lite.rs).
#[cfg(all(test, feature = "full", not(feature = "workbench")))]
mod absent_tests {
    use super::super::Args;
    use super::*;

    const BASE: &str = "--listen 127.0.0.1:0 --model bundle=/b/a,device=0,sessions=1";

    fn parse(args: &str, env: &[(&str, &str)]) -> Result<Args, String> {
        let env = |k: &str| env.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string());
        Args::parse_with(format!("{BASE} {args}").split_whitespace().map(String::from), env)
    }

    #[test]
    fn a_build_without_the_workbench_refuses_its_flags_and_variables_by_name() {
        for flag in FLAGS {
            for given in [format!("{flag} s3cret-value"), format!("{flag}=s3cret-value")] {
                let e = parse(&given, &[]).unwrap_err();
                assert_eq!(
                    e,
                    format!(
                        "{flag}: this turbo-kserve was built without the workbench feature, so it serves no workbench"
                    )
                );
            }
        }
        for k in [
            ENV_WORKBENCH_LISTEN,
            ENV_WORKBENCH_ALLOW,
            ENV_WORKBENCH_TOKEN_FILE,
            ENV_WORKBENCH_TOKEN,
            ENV_WORKBENCH_USER,
            ENV_WORKBENCH_SERVER_TLS_CA,
            ENV_WORKBENCH_SERVER_TLS_CERT,
            ENV_WORKBENCH_SERVER_TLS_KEY,
            ENV_WORKBENCH_SERVER_TLS_NAME,
            ENV_WORKBENCH_MANUAL_DIR,
        ] {
            let e = parse("", &[(k, "s3cret-value")]).unwrap_err();
            assert!(e.starts_with(&format!("{k}: this turbo-kserve was built without the workbench feature")), "{e}");
            assert!(!e.contains("s3cret"), "{e}");
            parse("", &[(k, "")]).unwrap();
        }
        parse("", &[]).unwrap();
    }
}
