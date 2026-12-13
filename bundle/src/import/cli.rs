//! `turbo-bundle import [flags] DIR OUT`: the flags, each taking one
//! value, before the two paths.

use std::path::Path;

use super::Options;
use crate::Result;

pub const USAGE: &str = "turbo-bundle import [--id ID] [--revision R] [--license SPDX] [--source URL --commit HEX] \
                         [--pooling cls|mean|last] [--normalize l2|none] [--max-seq N] [--max-batch N] \
                         [--prefix-query TEXT] [--prefix-document TEXT] [--mask-token TOKEN] <checkpoint-dir> \
                         <bundle-dir>";

/// Parse `args` (after `import`) and import.
pub fn run(args: &[&str]) -> Result<()> {
    let (opts, dir, out) = parse(args)?;
    super::import(Path::new(dir), Path::new(out), &opts)
}

/// The options and the two paths `args` give.
pub fn parse<'a>(args: &[&'a str]) -> Result<(Options, &'a str, &'a str)> {
    let mut o = Options::default();
    let mut paths = Vec::new();
    let mut commit = None;
    let mut seen = Vec::new();
    let mut it = args.iter();
    while let Some(&a) = it.next() {
        if !a.starts_with("--") {
            paths.push(a);
            continue;
        }
        if seen.contains(&a) {
            return Err(format!("import: {a} is given twice"));
        }
        seen.push(a);
        let v = it.next().copied().ok_or_else(|| format!("import: {a} needs a value\nusage: {USAGE}"))?;
        let number =
            |v: &str| v.parse::<u32>().ok().filter(|&n| n > 0).ok_or_else(|| format!("{a} {v:?}: a positive number"));
        let slot = match a {
            "--id" => &mut o.id,
            "--revision" => &mut o.revision,
            "--license" => &mut o.license,
            "--pooling" => &mut o.pooling,
            "--normalize" => &mut o.normalize,
            "--prefix-query" => &mut o.prefix_query,
            "--prefix-document" => &mut o.prefix_document,
            "--mask-token" => &mut o.mask_token,
            "--source" => {
                o.source = Some((v.to_owned(), String::new()));
                continue;
            }
            "--commit" => {
                commit = Some(v.to_owned());
                continue;
            }
            "--max-seq" => {
                o.max_seq = Some(number(v)?);
                continue;
            }
            "--max-batch" => {
                o.max_batch = Some(number(v)?);
                continue;
            }
            _ => return Err(format!("import: unknown flag {a}\nusage: {USAGE}")),
        };
        *slot = Some(v.to_owned());
    }
    match (&mut o.source, commit) {
        (None, None) => {}
        (Some((repo, c)), Some(commit)) => {
            if !repo.starts_with("https://") || repo.len() <= "https://".len() {
                return Err(format!("--source {repo:?} is not an https:// address"));
            }
            if commit.len() != 40 || !commit.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()) {
                return Err(format!("--commit {commit:?} is not a 40-hex commit"));
            }
            *c = commit;
        }
        _ => return Err("--source and --commit are given together".into()),
    }
    match paths.as_slice() {
        [dir, out] => Ok((o, dir, out)),
        _ => Err(format!("usage: {USAGE}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_take_one_value_and_the_two_paths_follow() {
        let (o, dir, out) =
            parse(&["--pooling", "mean", "--max-seq", "128", "--prefix-query", "query: ", "ckpt", "out"]).unwrap();
        assert_eq!((dir, out), ("ckpt", "out"));
        assert_eq!(
            (o.pooling.as_deref(), o.max_seq, o.prefix_query.as_deref()),
            (Some("mean"), Some(128), Some("query: "))
        );
        for bad in [
            &["ckpt"][..],
            &["--pooling"],
            &["--bogus", "x", "a", "b"],
            &["--max-seq", "0", "a", "b"],
            &["--source", "https://example.org/m", "a", "b"],
            &["--source", "http://x", "--commit", &"a".repeat(40), "a", "b"],
            &["--source", "https://x/m", "--commit", "ABC", "a", "b"],
            &["--pooling", "mean", "--pooling", "cls", "a", "b"],
        ] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
        let c = "0123456789abcdef0123456789abcdef01234567";
        let (o, ..) = parse(&["--source", "https://example.org/m", "--commit", c, "a", "b"]).unwrap();
        assert_eq!(o.source, Some(("https://example.org/m".to_owned(), c.to_owned())));
    }
}
