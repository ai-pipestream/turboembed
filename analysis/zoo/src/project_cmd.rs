//! `turbo-zoo init`, `add`, `lock` and `sync` CLI commands.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use turbo_zoo::project::{
    LockMode, Lockfile, Project, ProjectPaths, SyncOptions, add_to_project, init as init_project, resolve_lock,
    sync_lock,
};
use turbo_zoo::{
    Acceptances, Artifact, ArtifactRef, Blobs, Directory, File, Home, Index, LocalOnlyReason, Offline, Policy, Sources,
    Transport, Url, UserId,
};

pub const USAGE: &str = "\
usage: turbo-zoo init [--dir <dir> | --project <turbo-zoo.yaml>] [--lock <turbo-zoo.lock.json>]
       turbo-zoo [--index <zoo.json>] add <ref>... [--dir <dir> | --project <turbo-zoo.yaml>]
           [--lock <turbo-zoo.lock.json>] [--accept-terms] [--no-fetch] [--from <dir>]
       turbo-zoo [--index <zoo.json>] lock [--upgrade] [--dir <dir> | --project <turbo-zoo.yaml>]
           [--lock <turbo-zoo.lock.json>]
       turbo-zoo sync [--dir <dir> | --project <turbo-zoo.yaml>] [--lock <turbo-zoo.lock.json>]
           [--offline] [--frozen] [--shippable-only] [--accept-terms] [--from <dir>]";

#[derive(Default)]
struct PathFlags {
    dir: Option<PathBuf>,
    project: Option<PathBuf>,
    lock: Option<PathBuf>,
}

impl PathFlags {
    fn resolve(&self) -> Result<ProjectPaths, String> {
        if self.dir.is_some() && self.project.is_some() {
            return Err("cannot pass both `--dir` and `--project`".into());
        }
        let base = match (&self.dir, &self.project) {
            (Some(dir), None) => ProjectPaths::in_dir(dir),
            (None, Some(project)) => ProjectPaths::from_project_file(project),
            (None, None) => ProjectPaths::in_dir("."),
            (Some(_), Some(_)) => unreachable!(),
        };
        Ok(match &self.lock {
            Some(lock) => base.with_lock(lock),
            None => base,
        })
    }

    fn has_explicit_project_or_dir(&self) -> bool {
        self.dir.is_some() || self.project.is_some()
    }
}

fn set_once<T>(slot: &mut Option<T>, flag: &str, value: T) -> Result<(), String> {
    if slot.is_some() {
        return Err(format!("{flag} is given twice"));
    }
    *slot = Some(value);
    Ok(())
}

fn take_val<'a>(args: &'a [&'a str], at: &mut usize, flag: &str) -> Result<&'a str, String> {
    let Some(val) = args.get(*at + 1) else {
        return Err(format!("{flag} needs a value\n{USAGE}"));
    };
    *at += 2;
    Ok(val)
}

/// Local directory or content-addressed blob directory used with `--from <dir>`.
/// Passes returned bytes straight to `sync_lock` so any tampered file triggers
/// [`turbo_zoo::ZooError::Integrity`].
struct LocalFrom {
    directory: Directory,
    blobs: Blobs,
}

impl LocalFrom {
    fn new(root: PathBuf) -> Self {
        LocalFrom { directory: Directory::new(&root), blobs: Blobs::new(root) }
    }
}

impl Transport for LocalFrom {
    fn get(&self, url: &Url, size: u64) -> Result<Vec<u8>, String> {
        self.directory.get(url, size)
    }

    fn get_file(&self, artifact: &Artifact, file: &File) -> Result<Vec<u8>, String> {
        let blob_path = self.blobs.path(&file.sha256);
        match self.directory.get_file(artifact, file) {
            Ok(bytes) => Ok(bytes),
            Err(_) if blob_path.exists() => self.blobs.get_file(artifact, file),
            Err(dir_err) => Err(dir_err),
        }
    }
}

fn home_from_env() -> Result<Home, String> {
    Home::from_env().ok_or_else(|| "set TURBO_ZOO_HOME or HOME".to_owned())
}

fn record_missing_acceptances(home: &Home, user: &UserId, lock: &Lockfile) -> Result<(), String> {
    let accept_path = home.acceptances();
    let mut acc = Acceptances::load(&accept_path).map_err(|e| e.to_string())?;
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map_err(|e| e.to_string())?.as_secs();
    let mut changed = false;
    for entry in lock.entries() {
        let a = entry.to_artifact();
        for r in a.licences_to_accept(Policy::default()) {
            if !acc.has(user, &r) {
                println!("{}: read the text at {}", r.licence, r.text);
                if let Some(reason) = r.licence.local_only() {
                    let _: LocalOnlyReason = reason;
                    println!("{}", reason.terms());
                    println!("{}", reason.policy());
                }
                acc.accept_terms(user, &r, now).map_err(|e| e.to_string())?;
                println!("{user} accepts {}", r.licence);
                changed = true;
            }
        }
    }
    if changed {
        acc.save(&accept_path).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn load_optional_lock(path: &Path) -> Result<Option<Lockfile>, String> {
    if path.exists() { Lockfile::load(path).map(Some).map_err(|e| e.to_string()) } else { Ok(None) }
}

fn print_locked(lock: &Lockfile) {
    for head in lock.heads_without_encoder() {
        let names = head.trained_on.iter().map(|t| t.name.as_str()).collect::<Vec<_>>().join(", ");
        let names = if names.is_empty() { "none" } else { &names };
        eprintln!("warning: {}: no base encoder in the index (trained_on: {names})", head.id);
    }
    for e in lock.entries() {
        if e.dependency_of.is_empty() {
            println!("{}\t{}\t{} files", e.pinned_ref(), e.class, e.files.len());
        } else {
            let parents: Vec<&str> = e.dependency_of.iter().map(|id| id.as_str()).collect();
            println!("{}\t{}\t{} files\t(companion of {})", e.pinned_ref(), e.class, e.files.len(), parents.join(", "));
        }
    }
}

pub fn init(args: &[&str]) -> Result<(), String> {
    let mut paths = PathFlags::default();
    let mut at = 0usize;
    while at < args.len() {
        match args[at] {
            f @ "--dir" => set_once(&mut paths.dir, f, PathBuf::from(take_val(args, &mut at, f)?))?,
            f @ "--project" => set_once(&mut paths.project, f, PathBuf::from(take_val(args, &mut at, f)?))?,
            f @ "--lock" => set_once(&mut paths.lock, f, PathBuf::from(take_val(args, &mut at, f)?))?,
            flag => return Err(format!("{flag}: unknown option for `init`\n{USAGE}")),
        }
    }
    let resolved = paths.resolve()?;
    init_project(&resolved).map_err(|e| e.to_string())?;
    println!("created {}", resolved.project.display());
    println!("created {}", resolved.lock.display());
    Ok(())
}

pub fn add(index: &Index, args: &[&str]) -> Result<(), String> {
    let mut paths = PathFlags::default();
    let mut accept_terms = false;
    let mut no_fetch = false;
    let mut from_dir: Option<PathBuf> = None;
    let mut raw_refs: Vec<&str> = Vec::new();
    let mut at = 0usize;
    while at < args.len() {
        match args[at] {
            f @ "--dir" => set_once(&mut paths.dir, f, PathBuf::from(take_val(args, &mut at, f)?))?,
            f @ "--project" => set_once(&mut paths.project, f, PathBuf::from(take_val(args, &mut at, f)?))?,
            f @ "--lock" => set_once(&mut paths.lock, f, PathBuf::from(take_val(args, &mut at, f)?))?,
            f @ "--from" => set_once(&mut from_dir, f, PathBuf::from(take_val(args, &mut at, f)?))?,
            "--accept-terms" => {
                accept_terms = true;
                at += 1;
            }
            "--no-fetch" => {
                no_fetch = true;
                at += 1;
            }
            flag if flag.starts_with('-') => return Err(format!("{flag}: unknown option for `add`\n{USAGE}")),
            reference => {
                raw_refs.push(reference);
                at += 1;
            }
        }
    }
    if raw_refs.is_empty() {
        return Err(format!("`add` needs at least one artifact reference\n{USAGE}"));
    }
    let resolved = paths.resolve()?;
    let mut project = Project::load(&resolved.project).map_err(|e| e.to_string())?;
    let existing = load_optional_lock(&resolved.lock)?;
    let refs: Vec<ArtifactRef> = raw_refs
        .into_iter()
        .map(|s| s.parse::<ArtifactRef>().map_err(|e| format!("artifact reference: {e}")))
        .collect::<Result<_, _>>()?;
    let lock = add_to_project(&mut project, existing.as_ref(), index, &refs).map_err(|e| e.to_string())?;

    if !no_fetch {
        let home = home_from_env()?;
        let user = UserId::from_env()?;
        if accept_terms {
            record_missing_acceptances(&home, &user, &lock)?;
        }
        let accept_path = home.acceptances();
        let local_source = from_dir.map(LocalFrom::new);
        let https_source;
        let transport: &dyn Transport = match &local_source {
            Some(local) => local,
            None => {
                https_source = Sources::https();
                &https_source
            }
        };
        sync_lock(
            &lock,
            &home.artifacts(),
            &user,
            || Acceptances::load(&accept_path),
            transport,
            SyncOptions::default(),
        )
        .map_err(|e| e.to_string())?;
    } else if accept_terms {
        let home = home_from_env()?;
        let user = UserId::from_env()?;
        record_missing_acceptances(&home, &user, &lock)?;
    }

    project.save(&resolved.project).map_err(|e| e.to_string())?;
    lock.save(&resolved.lock).map_err(|e| e.to_string())?;
    print_locked(&lock);
    Ok(())
}

pub fn lock(index: &Index, args: &[&str]) -> Result<(), String> {
    let mut paths = PathFlags::default();
    let mut upgrade = false;
    let mut at = 0usize;
    while at < args.len() {
        match args[at] {
            f @ "--dir" => set_once(&mut paths.dir, f, PathBuf::from(take_val(args, &mut at, f)?))?,
            f @ "--project" => set_once(&mut paths.project, f, PathBuf::from(take_val(args, &mut at, f)?))?,
            f @ "--lock" => set_once(&mut paths.lock, f, PathBuf::from(take_val(args, &mut at, f)?))?,
            "--upgrade" => {
                upgrade = true;
                at += 1;
            }
            flag => return Err(format!("{flag}: unknown option for `lock`\n{USAGE}")),
        }
    }
    let resolved = paths.resolve()?;
    let project = Project::load(&resolved.project).map_err(|e| e.to_string())?;
    let existing = load_optional_lock(&resolved.lock)?;
    let mode = if upgrade { LockMode::Upgrade } else { LockMode::Preserve };
    let lock = resolve_lock(&project, existing.as_ref(), index, mode).map_err(|e| e.to_string())?;
    lock.save(&resolved.lock).map_err(|e| e.to_string())?;
    print_locked(&lock);
    Ok(())
}

pub fn sync(args: &[&str]) -> Result<(), String> {
    let mut paths = PathFlags::default();
    let mut offline = false;
    let mut frozen = false;
    let mut shippable_only = false;
    let mut accept_terms = false;
    let mut from_dir: Option<PathBuf> = None;
    let mut at = 0usize;
    while at < args.len() {
        match args[at] {
            f @ "--dir" => set_once(&mut paths.dir, f, PathBuf::from(take_val(args, &mut at, f)?))?,
            f @ "--project" => set_once(&mut paths.project, f, PathBuf::from(take_val(args, &mut at, f)?))?,
            f @ "--lock" => set_once(&mut paths.lock, f, PathBuf::from(take_val(args, &mut at, f)?))?,
            f @ "--from" => set_once(&mut from_dir, f, PathBuf::from(take_val(args, &mut at, f)?))?,
            "--offline" => {
                offline = true;
                at += 1;
            }
            "--frozen" => {
                frozen = true;
                at += 1;
            }
            "--shippable-only" => {
                shippable_only = true;
                at += 1;
            }
            "--accept-terms" => {
                accept_terms = true;
                at += 1;
            }
            flag => return Err(format!("{flag}: unknown option for `sync`\n{USAGE}")),
        }
    }
    if offline && from_dir.is_some() {
        return Err("cannot pass both `--offline` and `--from`".into());
    }
    let standalone_lock = paths.lock.is_some() && !paths.has_explicit_project_or_dir() && !frozen;
    let resolved = paths.resolve()?;
    let lock = Lockfile::load(&resolved.lock).map_err(|e| e.to_string())?;

    if !standalone_lock && (frozen || paths.has_explicit_project_or_dir() || resolved.project.exists()) {
        let project = Project::load(&resolved.project).map_err(|e| e.to_string())?;
        lock.check_matches_project(&project).map_err(|e| e.to_string())?;
    }

    let home = home_from_env()?;
    let user = match UserId::from_env() {
        Ok(u) => u,
        Err(_) if shippable_only => "zoo".parse().expect("valid fallback user"),
        Err(e) => return Err(e),
    };
    if accept_terms && !shippable_only {
        record_missing_acceptances(&home, &user, &lock)?;
    }

    let accept_path = home.acceptances();
    let local_source = from_dir.map(LocalFrom::new);
    let https_source;
    let transport: &dyn Transport = if offline {
        &Offline
    } else if let Some(local) = &local_source {
        local
    } else {
        https_source = Sources::https();
        &https_source
    };

    let synced = sync_lock(
        &lock,
        &home.artifacts(),
        &user,
        || Acceptances::load(&accept_path),
        transport,
        SyncOptions { policy: Policy::default(), shippable_only },
    )
    .map_err(|e| e.to_string())?;

    for item in &synced {
        for f in &item.files {
            println!("{}", f.display());
        }
    }
    Ok(())
}
