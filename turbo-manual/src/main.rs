//! `turbo-manual`: check the lessons, or write them as static pages.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use turbo_manual::{MANUAL_DIR, Manual, Options, check_dir, export};

mod record;

const USAGE: &str = "\
turbo-manual check [DIR] [--root ROOT]
    Check the manual in DIR (default: manual). Each problem is printed
    as FILE:LINE: what is wrong. ROOT is the repository the lessons link
    into and quote from (default: the folder that holds DIR).

turbo-manual record (--embeddings | --money | --values | --text) --server URL --server-commit SHA
turbo-manual record (--embeddings | --money | --values | --text) --check
    Record the selected CPU exercises or verify them offline.

turbo-manual export [--recorded-embeddings | --recorded] OUT [--base PREFIX] [--manual DIR] [--repository URL]
    Write one HTML page per lesson, the index and the images into OUT.
    PREFIX is the address the pages will be served under (default: /).
    Use --base ./ to open index.html directly after unzipping.
    DIR reads the lessons from a folder; without it the lessons built
    into this binary are written. URL is where links to files of the
    repository lead.
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("check") => check(&args[1..]),
        Some("record") => record::record(&args[1..]),
        Some("export") => write(&args[1..]),
        Some("--help" | "-h" | "help") => {
            print!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        _ => Err(Failure::Usage("give a command: check, record or export".into())),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(Failure::Problems(count)) => {
            eprintln!("{count} problem{} in the manual", if count == 1 { "" } else { "s" });
            ExitCode::from(1)
        }
        Err(Failure::Usage(why)) => {
            eprintln!("turbo-manual: {why}\n\n{USAGE}");
            ExitCode::from(2)
        }
    }
}

enum Failure {
    Problems(usize),
    Usage(String),
}

/// The positional arguments, and the value of each `--name VALUE` option
/// in `names`, in that order.
fn options(args: &[String], names: &[&str]) -> Result<(Vec<String>, Vec<Option<String>>), Failure> {
    let mut positional = Vec::new();
    let mut values = vec![None; names.len()];
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        match names.iter().position(|name| name == arg) {
            Some(index) if values[index].is_some() => {
                return Err(Failure::Usage(format!("{arg} is given twice")));
            }
            Some(index) => match args.next() {
                Some(value) => values[index] = Some(value.clone()),
                None => return Err(Failure::Usage(format!("{arg} needs a value"))),
            },
            None if arg.starts_with("--") => return Err(Failure::Usage(format!("{arg} is not an option here"))),
            None => positional.push(arg.clone()),
        }
    }
    Ok((positional, values))
}

fn check(args: &[String]) -> Result<(), Failure> {
    let (positional, values) = options(args, &["--root"])?;
    if positional.len() > 1 {
        return Err(Failure::Usage("check takes one folder".into()));
    }
    let dir = PathBuf::from(positional.first().map_or(MANUAL_DIR, String::as_str));
    let root = match &values[0] {
        Some(root) => PathBuf::from(root),
        None => match dir.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
            _ => PathBuf::from("."),
        },
    };
    report(&dir, check_dir(&root, &dir))
}

fn report(dir: &Path, problems: Vec<turbo_manual::Problem>) -> Result<(), Failure> {
    for problem in &problems {
        // The problem's file is a path under the manual folder: print it
        // from where the command was run.
        eprintln!("{}", dir.join(problem.to_string()).display());
    }
    if problems.is_empty() { Ok(()) } else { Err(Failure::Problems(problems.len())) }
}

fn write(args: &[String]) -> Result<(), Failure> {
    let kind = args.first().map(String::as_str).unwrap_or("");
    let recorded = matches!(kind, "--recorded-embeddings" | "--recorded");
    let args = if recorded { &args[1..] } else { args };
    let (positional, values) = options(args, &["--base", "--manual", "--repository"])?;
    let [out] = positional.as_slice() else {
        return Err(Failure::Usage("export takes the folder to write into".into()));
    };
    let mut options = Options { page_suffix: "/".into(), base: "/".into(), ..Options::default() };
    if let Some(base) = &values[0] {
        let web =
            ["http://", "https://"].iter().any(|scheme| base.strip_prefix(scheme).is_some_and(|host| !host.is_empty()));
        if base == "./" {
            options.page_suffix = "/index.html".into();
        } else if !base.starts_with('/') && !web {
            return Err(Failure::Usage(
                "--base is an address such as /turboembed/manual/ or https://example.com/manual/".into(),
            ));
        }
        options.base = if base.ends_with('/') { base.clone() } else { format!("{base}/") };
    }
    if let Some(repository) = &values[2] {
        options.repository = if repository.ends_with('/') { repository.clone() } else { format!("{repository}/") };
    }
    let dir = if recorded {
        if values[1].is_some()
            || (options.base != "./" && !options.base.starts_with('/'))
            || options.base.starts_with("//")
            || options.base.chars().any(char::is_control)
            || options.base.contains(['\\', '?', '#'])
        {
            return Err(Failure::Usage("recorded exercises need the source manual and a local base path".into()));
        }
        options.script = Some(format!("{}replay.js", options.base));
        Some(PathBuf::from(MANUAL_DIR))
    } else {
        values[1].as_ref().map(PathBuf::from)
    };
    let manual = match &dir {
        Some(dir) => Manual::from_dir(dir, &options),
        None => Manual::embedded(&options),
    };
    let manual = match manual {
        Ok(manual) => manual,
        Err(problems) => return report(dir.as_deref().unwrap_or(Path::new(MANUAL_DIR)), problems),
    };
    let extra = if recorded {
        let command = if options.base == "./" { "portable" } else { "export" };
        record::run(&manual, if kind == "--recorded" { kind } else { "--embeddings" }, &[command, out])?
    } else {
        0
    };
    match export(&manual, &options, Path::new(out)) {
        Ok(written) => {
            println!("wrote {} files into {out}", written.len() + extra);
            Ok(())
        }
        Err(e) => Err(Failure::Usage(format!("cannot write into {out}: {e}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    fn usage(result: Result<(), Failure>) -> String {
        match result {
            Err(Failure::Usage(why)) => why,
            _ => panic!("not refused as usage"),
        }
    }

    #[test]
    fn an_option_given_twice_is_refused() {
        let twice = options(&args(&["--root", "a", "--root", "b"]), &["--root"]).map(|_| ());
        assert_eq!(usage(twice), "--root is given twice");
    }

    #[test]
    fn recorded_pages_keep_their_assets_on_the_same_site() {
        for base in ["/\t/other/", "/\n/other/", "/\r/other/", "//other/", "/\\other/", "https://other/"] {
            let why = usage(write(&args(&["--recorded-embeddings", "unused", "--base", base])));
            assert!(why.contains("local base path"), "{base:?}: {why}");
        }
    }

    #[test]
    fn a_base_is_a_path_or_a_web_address() {
        for base in ["httpx", "https:/x", "manual"] {
            // Refused before anything is read or written.
            let out = std::env::temp_dir().join("turbo-manual-never-written");
            let why = usage(write(&args(&[out.to_str().unwrap(), "--base", base])));
            assert!(!out.exists());
            assert_eq!(
                why, "--base is an address such as /turboembed/manual/ or https://example.com/manual/",
                "{base}"
            );
        }
    }
}
