//! Command-line and environment parsing for `--catalog-*` and `--zoo` flags.

use super::{once, path_once, refused, switch_value};

use super::vars::{
    ENV_CATALOG_DATA, ENV_CATALOG_DIR, ENV_CATALOG_INDEX, ENV_CATALOG_PREFETCH, ENV_CATALOG_STORE, ENV_CATALOG_USER,
    ENV_ZOO,
};

pub(super) struct ResolvedCatalog {
    pub(super) dir: Option<String>,
    pub(super) index: Option<String>,
    pub(super) store: Option<String>,
    pub(super) data: Option<String>,
    pub(super) prefetch: bool,
    pub(super) user: Option<String>,
    pub(super) zoo: bool,
}

#[derive(Default)]
pub(super) struct CatalogFlags {
    dir: Option<String>,
    index: Option<String>,
    store: Option<String>,
    data: Option<String>,
    prefetch: Option<String>,
    user: Option<String>,
    zoo: Option<bool>,
}

fn check_user(source: &str, v: String) -> Result<String, String> {
    v.parse::<turbo_zoo::UserId>().map(|u| u.to_string()).map_err(|_| refused(source, &v, "a user name"))
}

impl CatalogFlags {
    pub(super) fn take(
        &mut self,
        flag: &str,
        inline: bool,
        mut value: impl FnMut() -> Result<String, String>,
    ) -> Result<bool, String> {
        match flag {
            "--catalog-dir" => {
                path_once(flag, value()?, &mut self.dir)?;
                Ok(true)
            }
            "--catalog-index" => {
                path_once(flag, value()?, &mut self.index)?;
                Ok(true)
            }
            "--catalog-store" => {
                once(flag, value()?, &mut self.store)?;
                Ok(true)
            }
            "--catalog-data" => {
                path_once(flag, value()?, &mut self.data)?;
                Ok(true)
            }
            "--catalog-prefetch" => {
                once(flag, value()?, &mut self.prefetch)?;
                Ok(true)
            }
            "--catalog-user" => {
                let raw = value()?;
                if raw.is_empty() || self.user.is_some() {
                    return Err("--catalog-user needs a value and may be given once".into());
                }
                self.user = Some(check_user(flag, raw)?);
                Ok(true)
            }
            "--zoo" => {
                if inline || self.zoo.replace(true).is_some() {
                    return Err("--zoo takes no value and may be given once".into());
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    pub(super) fn resolve(
        self,
        env: &impl Fn(&str) -> Option<String>,
        has_zoo_home: impl FnOnce() -> bool,
    ) -> Result<ResolvedCatalog, String> {
        let from_env = |slot: Option<String>, k: &str| slot.or_else(|| env(k).filter(|v| !v.is_empty()));
        let dir = from_env(self.dir, ENV_CATALOG_DIR);
        let index = from_env(self.index, ENV_CATALOG_INDEX);
        let store = from_env(self.store, ENV_CATALOG_STORE);
        let data = from_env(self.data, ENV_CATALOG_DATA);
        let zoo = match self.zoo {
            Some(on) => on,
            None => {
                env(ENV_ZOO).filter(|v| !v.is_empty()).map(|v| switch_value(ENV_ZOO, &v)).transpose()?.unwrap_or(false)
            }
        };
        let prefetch = match from_env(self.prefetch, ENV_CATALOG_PREFETCH) {
            None => false,
            Some(v) if v == "permissive" => true,
            Some(v) => return Err(refused("--catalog-prefetch", &v, "permissive, the one mode")),
        };
        let user = match self.user {
            Some(u) => Some(u),
            None => {
                env(ENV_CATALOG_USER).filter(|v| !v.is_empty()).map(|v| check_user(ENV_CATALOG_USER, v)).transpose()?
            }
        };
        let needs_dir = [
            ("--catalog-index", index.is_some()),
            ("--catalog-store", store.is_some()),
            ("--catalog-data", data.is_some()),
            ("--catalog-prefetch", prefetch),
            ("--zoo", zoo),
        ];
        if let Some((flag, _)) = needs_dir.iter().find(|(_, set)| *set && dir.is_none()) {
            return Err(format!("{flag} needs --catalog-dir"));
        }
        if user.is_some() && dir.is_none() && !has_zoo_home() {
            return Err("--catalog-user needs --catalog-dir or a zoo home".into());
        }
        if store.is_some() && data.is_some() {
            return Err("--catalog-store and --catalog-data are two stores; give one".into());
        }
        Ok(ResolvedCatalog { dir, index, store, data, prefetch, user, zoo })
    }
}

#[cfg(test)]
mod tests {
    use super::super::Args;
    use super::ENV_CATALOG_USER;

    #[test]
    fn catalog_user_needs_a_catalog_or_zoo_home() {
        let base = "--listen 127.0.0.1:0 --model bundle=/b/a,device=0,sessions=1";
        let parse = |s: &str| Args::parse_with(s.split_whitespace().map(String::from), |_| None);
        assert_eq!(parse(base).unwrap().catalog_user, None);
        assert_eq!(
            parse(&format!("{base} --catalog-dir /z --catalog-user alice")).unwrap().catalog_user.as_deref(),
            Some("alice")
        );
        assert_eq!(
            parse(&format!("{base} --catalog-user alice")).unwrap_err(),
            "--catalog-user needs --catalog-dir or a zoo home"
        );
        assert!(parse(&format!("{base} --catalog-dir /z --catalog-user=")).is_err());
        assert!(parse(&format!("{base} --catalog-dir /z --catalog-user a --catalog-user b")).is_err());

        let env = |k: &str| (k == ENV_CATALOG_USER).then(|| "bob".to_string());
        let with_dir = format!("{base} --catalog-dir /z");
        let parsed = Args::parse_with(with_dir.split_whitespace().map(String::from), env).unwrap();
        assert_eq!(parsed.catalog_user.as_deref(), Some("bob"));
        for home in ["TURBO_ZOO_HOME", "XDG_DATA_HOME", "HOME"] {
            let parse = |extra: &str, value: &str| {
                Args::parse_with(format!("{base} {extra}").split_whitespace().map(String::from), |k| {
                    if k == home { Some(value.to_owned()) } else { env(k) }
                })
            };
            assert!(parse("", "").is_err(), "{home}");
            assert_eq!(parse("", "/z").unwrap().catalog_user.as_deref(), Some("bob"));
            let explicit = parse("--catalog-user alice", "/z").unwrap();
            assert_eq!(explicit.catalog_user.as_deref(), Some("alice"));
            assert!(explicit.catalog_dir.is_none());
            assert!(parse("--catalog-user bad\x01user", "/z").is_err());
            assert_eq!(parse("--zoo", "/z").unwrap_err(), "--zoo needs --catalog-dir");
            assert_eq!(parse("--catalog-index index", "/z").unwrap_err(), "--catalog-index needs --catalog-dir");
        }
    }

    #[cfg(unix)]
    #[test]
    fn zoo_home_need_not_be_utf8() {
        use std::os::unix::ffi::OsStringExt;
        let args = ["--listen", "127.0.0.1:0", "--admin", "--catalog-user", "alice"];
        let parsed = Args::parse_os(args.map(String::from), |key| {
            (key == "TURBO_ZOO_HOME").then(|| std::ffi::OsString::from_vec(vec![0xff]))
        })
        .unwrap();
        assert_eq!(parsed.catalog_user.as_deref(), Some("alice"));
    }
}
