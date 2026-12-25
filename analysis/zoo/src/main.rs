//! `turbo-zoo`: list, search, accept licences for, and fetch the zoo's artifacts.

use std::path::Path;
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use turbo_zoo::{
    Acceptances, Artifact, Home, Index, Licence, LicenceClass, LocalOnlyReason, Policy, Requirement, Sha256, Sha512,
    Sources, UserId, Zoo, ZooError,
};

mod import_cmd;
mod project_cmd;
mod search_cmd;

const USAGE: &str = "usage: turbo-zoo [--index <zoo.json>] <command>
  list                 the artifacts the zoo may fetch, with class and licences
  search [<query>...] [options]
                       search ids, titles and descriptions with facet counts,
                       filters (--component, --language, --class, --task, --device),
                       paging (--limit, --offset), --all-revisions and --json
  show <ref>           one artifact or revision (<id>, <id>@<version>,
                       <id>@<version>-revision-<date>, <id>@<version>-no-revision)
  accept <licence> [<terms>] [--yes]
                       show the text of a licence (SPDX id, as `show` prints it), and
                       for local-only terms what they allow, and, with --yes after you
                       have read it, record that you accept it;
                       LicenseRef-RestrictedPublic also takes the host's terms address
  revoke <licence> [<terms>]
                       withdraw an acceptance
  accepted             the licences you have accepted
  fetch <ref>          fetch and verify an artifact or revision; prints its local files
  init [--dir <dir>]   create turbo-zoo.yaml and an empty turbo-zoo.lock.json
  add <ref>...         resolve, pin in turbo-zoo.yaml and turbo-zoo.lock.json, and fetch
  lock [--upgrade]     resolve turbo-zoo.yaml into turbo-zoo.lock.json (--upgrade moves
                       unpinned entries to the newest revision the index lists)
  sync [--lock <file>] restore and verify every file in turbo-zoo.lock.json from the
                       lock alone, refusing on any digest mismatch
  hash <file>...       size, SHA-256 and SHA-512 of files, for an index entry
  index                the index in its canonical form, to start an index file from
  import-bundle <bundle-dir> --id <id> --base <url> --license-terms <url> [...]
                       a sealed bundle directory as an index entry, every file
                       verified against its manifest; with --into <zoo.json>,
                       added to that index file (`turbo-zoo import-bundle` lists the flags)
  import-hf <owner/name> <commit> --id <id> --license <SPDX id> --license-terms <url> [...]
                       a Hugging Face model repository at a commit as an index entry,
                       every file fetched and held to the repository's own listing
  import-oci <registry>/<name>@sha256:<digest> --id <id> --license <SPDX id> --license-terms <url> [...]
                       an OCI artifact in a registry as an index entry, the manifest and
                       every layer held to its digest

The zoo keeps its cache and acceptance file in $TURBO_ZOO_HOME, else
$XDG_DATA_HOME/turbo-zoo, else ~/.local/share/turbo-zoo. The user is $USER
(or $USERNAME).";

fn main() -> ExitCode {
    match run(std::env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("turbo-zoo: {e}");
            ExitCode::FAILURE
        }
    }
}

/// The terms `accept` and `revoke` name: a licence with its own text, or
/// one without (LicenseRef-RestrictedPublic) and the terms address `show`
/// prints for it.
fn requirement(licence: Licence, terms: Option<&str>) -> Result<Requirement, String> {
    match (Requirement::of(licence), terms) {
        (Some(r), None) => Ok(r),
        (Some(_), Some(_)) => Err(format!("{licence} has its own text; give no terms address")),
        (None, Some(t)) => Ok(Requirement { licence, text: t.to_owned() }),
        (None, None) => Err(format!("{licence} needs the terms address `show` prints for the artifact")),
    }
}

/// The licence `accept` or `revoke` names, if it is one a user can accept.
fn acceptable(licence: &str, verb: &str) -> Result<Licence, String> {
    let licence: Licence = licence.parse()?;
    if let Some(reason) = licence.refusal() {
        return Err(format!("{licence}: refused ({reason}); the zoo fetches nothing under it"));
    }
    if licence.class() == LicenceClass::Permissive {
        return Err(format!("{licence} is {}: there is nothing to {verb}", LicenceClass::Permissive));
    }
    Ok(licence)
}

fn show_artifact(a: &Artifact) {
    println!("id: {}\nkind: {}\nformat: {}\nversion: {}", a.id, a.kind, a.format, a.version);
    if let Some(rev) = a.active_revision() {
        println!("revision: {} ({})", rev.date, rev.reason);
    } else if !a.revisions.is_empty() {
        println!("revision: none (original release)");
    }
    if let Some(title) = &a.title {
        println!("title: {title}");
    }
    if let Some(desc) = &a.description {
        println!("description: {desc}");
    }
    if let Some(c) = a.component {
        println!("component: {c}");
    }
    if let Some(l) = &a.language {
        println!("language: {l}");
    }
    if let Some(tier) = a.device_tier {
        println!("device_tier: {tier}");
    }
    println!("class: {}", a.class);
    if let Some(b) = &a.bundle {
        println!("type: {} of {} revision {} for {}", a.model_type, b.model, b.revision, b.task);
    }
    println!("license: {} ({})", a.license, a.license_terms);
    for t in &a.trained_on {
        println!("trained on: {} under {} ({})", t.name, t.license, t.license_terms);
    }
    if let Some(attr) = &a.attribution {
        println!("attribution: {attr}");
    }
    for r in a.licences_to_accept(Policy::default()) {
        println!("accept first: {} {}", r.licence, r.text);
    }
    if let Some(o) = &a.origin {
        println!("origin: {o} (every file's address lies under it; redirects are followed over HTTPS only)");
    }
    let mut reasons: Vec<LocalOnlyReason> = Vec::new();
    for reason in a.licences().filter_map(Licence::local_only) {
        if !reasons.contains(&reason) {
            println!("local only: {}", reason.terms());
            println!("local only: {}", reason.policy());
            reasons.push(reason);
        }
    }
    for rev in &a.revisions {
        println!("revision history: {} ({})", rev.date, rev.reason);
    }
    for f in &a.files {
        println!("file: {} {} bytes sha256 {} from {}", f.path, f.size, f.sha256, f.url);
        for u in &f.also {
            println!("file: {} also from {u}", f.path);
        }
    }
}

fn accept_cmd(accept_path: &Path, licence: &str, rest: &[&str]) -> Result<(), String> {
    let yes = rest.contains(&"--yes");
    let terms: Vec<&str> = rest.iter().copied().filter(|a| *a != "--yes").collect();
    if terms.len() > 1 {
        return Err(USAGE.into());
    }
    let r = requirement(acceptable(licence, "accept")?, terms.first().copied())?;
    println!("{}: read the text at {}", r.licence, r.text);
    if let Some(reason) = r.licence.local_only() {
        println!("{}", reason.terms());
        println!("{}", reason.policy());
    }
    if !yes {
        return Err(
            "nothing recorded: once you have read the text and accept it, run the same command again with --yes".into(),
        );
    }
    let user = UserId::from_env()?;
    let mut acc = Acceptances::load(accept_path).map_err(|e| e.to_string())?;
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map_err(|e| e.to_string())?.as_secs();
    acc.accept_terms(&user, &r, now).map_err(|e| e.to_string())?;
    acc.save(accept_path).map_err(|e| e.to_string())?;
    println!("{user} accepts {}", r.licence);
    Ok(())
}

fn revoke_cmd(accept_path: &Path, licence: &str, rest: &[&str]) -> Result<(), String> {
    let r = requirement(acceptable(licence, "revoke")?, rest.first().copied())?;
    let user = UserId::from_env()?;
    let mut acc = Acceptances::load(accept_path).map_err(|e| e.to_string())?;
    if acc.revoke(&user, &r) {
        acc.save(accept_path).map_err(|e| e.to_string())?;
        println!("{user} no longer accepts {r}");
    } else {
        println!("{user} had not accepted {r}");
    }
    Ok(())
}

fn run(mut args: Vec<String>) -> Result<(), String> {
    let import = match args.first().map(String::as_str) {
        Some("import-bundle") => Some(import_cmd::bundle_dir as fn(&[&str]) -> Result<(), String>),
        Some("import-hf") => Some(import_cmd::repo as fn(&[&str]) -> Result<(), String>),
        Some("import-oci") => Some(import_cmd::artifact as fn(&[&str]) -> Result<(), String>),
        _ => None,
    };
    if let Some(import) = import {
        return import(&args[1..].iter().map(String::as_str).collect::<Vec<_>>());
    }
    // The index's own text is kept: it holds the entries the zoo refuses
    // and does not list, which `index` prints with the rest.
    let mut text = turbo_zoo::index::BUILTIN.as_bytes().to_vec();
    let index = if args.first().map(String::as_str) == Some("--index") {
        if args.len() < 2 {
            return Err(USAGE.into());
        }
        let path = args.remove(1);
        args.remove(0);
        text = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
        Index::parse(&text).map_err(|e| e.to_string())?
    } else {
        Index::builtin()
    };
    let e = |e: ZooError| e.to_string();
    let home = || Home::from_env().ok_or_else(|| "set TURBO_ZOO_HOME or HOME".to_owned());
    match args.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["list"] => {
            for a in index.list() {
                let licences: Vec<String> = a.licences().map(|l| l.to_string()).collect();
                println!("{}\t{}\t{}", a.id, a.class, licences.join(" + "));
            }
            Ok(())
        }
        ["search", rest @ ..] => search_cmd::run(&index, rest),
        ["show", id] => {
            show_artifact(index.get(id).map_err(e)?);
            Ok(())
        }
        ["accept", licence, rest @ ..] => accept_cmd(&home()?.acceptances(), licence, rest),
        ["revoke", licence, rest @ ..] if rest.len() <= 1 => revoke_cmd(&home()?.acceptances(), licence, rest),
        ["accepted"] => {
            let accept_path = home()?.acceptances();
            let user = UserId::from_env()?;
            for a in Acceptances::load(&accept_path).map_err(e)?.iter().filter(|a| a.user == user) {
                println!("{}\t{}\t{}", a.license, a.accepted_at, a.license_text);
            }
            Ok(())
        }
        ["fetch", id] => {
            let home = home()?;
            let accept_path = home.acceptances();
            let user = UserId::from_env()?;
            let transport = Sources::https();
            let zoo = Zoo::new(index, home.artifacts(), Policy::default(), &transport);
            let fetched = zoo.fetch_with(id, &user, || Acceptances::load(&accept_path)).map_err(e)?;
            for f in &fetched.files {
                println!("{}", f.display());
            }
            Ok(())
        }
        ["init", rest @ ..] => project_cmd::init(rest),
        ["add", rest @ ..] => project_cmd::add(&index, rest),
        ["lock", rest @ ..] => project_cmd::lock(&index, rest),
        ["sync", rest @ ..] => project_cmd::sync(rest),
        ["index"] => {
            print!("{}", Index::to_canonical_json(&Index::written(&text).map_err(e)?));
            Ok(())
        }
        ["hash", files @ ..] if !files.is_empty() => {
            for f in files {
                let bytes = std::fs::read(f).map_err(|e| format!("{f}: {e}"))?;
                println!("{}\t{}\t{}\t{f}", bytes.len(), Sha256::of(&bytes), Sha512::of(&bytes));
            }
            Ok(())
        }
        _ => Err(USAGE.into()),
    }
}
