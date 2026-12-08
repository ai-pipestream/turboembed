//! Noise findings over corpora, to measure false positives of the noise
//! scorer: for each file, the units (sentences or words) with a finding,
//! the findings, and how many of them are outside ASCII, then the totals.
//!
//! ```text
//! cargo run --release -p turbo-normalize --example noise_corpus -- [--findings DIR] FILE...
//! ```
//!
//! A `.conllu` file is read as sentences (its `# text =` lines, else the
//! word forms joined by spaces); any other file as one word per line (the
//! first tab-separated field). With `--findings DIR`, each file's findings
//! go to `DIR/<file name>.findings`, one per line (severity, score, text),
//! so two revisions can be compared with `diff`. Two inputs with one file
//! name (`a/words.txt`, `b/words.txt`, also `a/Words.txt`) are refused
//! before any is read, as their findings would go to one file. Use an
//! empty output directory for each run. If an output path already exists,
//! the command stops at that path and preserves reports already written;
//! a report whose write fails is removed. Errors go to standard error
//! with exit status 2.
//!
//! The measurement in docs/normalizers.md ("Noise scoring") used the test
//! files of 43 Universal Dependencies treebanks, from the
//! `UniversalDependencies/UD_<Treebank>` repositories on GitHub (branch
//! `master`, December 2026), which are not in this repository and carry
//! their own licences: ar_padt be_hse bg_btb cs_fictree cu_proiel cy_ccg
//! de_gsd el_gdt en_ewt es_ancora fa_seraji fi_tdt fr_gsd ga_idt
//! grc_perseus he_htb hi_hdtb hr_set hu_szeged hy_armtdp is_modern ja_gsd
//! ka_glc kk_ktb ko_gsd lt_alksnis lv_lvtb mk_mtb mt_mudt pl_pdb pt_bosque
//! ro_rrt ru_gsd sk_snk sl_ssj sr_set ta_ttb th_pud tr_imst ug_udt uk_iu
//! vi_vtb zh_gsd (each `<code>-ud-test.conllu`), and the word lists under
//! `analysis/stem/tests/inputs/` and `analysis/stopword/data/`.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs::File;
use std::io::Write as _;
use std::path::Path;

use turbo_normalize::NoiseScorer;
use turbo_unicode::normalize::{Form, normalize};

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let findings_dir = match args.iter().position(|a| a == "--findings") {
        Some(at) if at + 1 < args.len() => {
            let dir = args.remove(at + 1);
            args.remove(at);
            Some(dir)
        }
        Some(_) => fail("--findings needs a directory"),
        None => None,
    };
    let names = if findings_dir.is_some() {
        findings_names(&args).unwrap_or_else(|e| fail(e))
    } else {
        args.iter().map(|path| file_name(path)).collect()
    };
    let scorer = NoiseScorer::new();
    let mut totals = [0usize; 4];
    println!("file\tunits\tflagged_units\tfindings\tnon_ascii_findings");
    for (path, name) in args.iter().zip(&names) {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| fail(format!("{path}: {e}")));
        let units = if path.ends_with(".conllu") { sentences(&text) } else { words(&text) };
        let mut counts = [units.len(), 0, 0, 0];
        let mut dump = String::new();
        for unit in &units {
            let found = scorer.score(unit, &[]).expect("no exclusions");
            counts[1] += usize::from(!found.is_empty());
            for finding in &found {
                let core = &unit[finding.span.range()];
                counts[2] += 1;
                counts[3] += usize::from(!core.is_ascii());
                writeln!(dump, "{}\t{:.3}\t{core}", finding.severity.name(), finding.score).expect("string write");
            }
        }
        if let Some(dir) = &findings_dir {
            let out = Path::new(dir).join(format!("{name}.findings"));
            write_new(&out, |file| file.write_all(dump.as_bytes()))
                .unwrap_or_else(|e| fail(format!("{}: {e}", out.display())));
        }
        println!("{name}\t{}\t{}\t{}\t{}", counts[0], counts[1], counts[2], counts[3]);
        for (total, count) in totals.iter_mut().zip(counts) {
            *total += count;
        }
    }
    println!("total\t{}\t{}\t{}\t{}", totals[0], totals[1], totals[2], totals[3]);
}

/// Creates a new file at `out` and fills it with `write`, failing if a
/// file is there, so a report from an earlier run or another input is
/// never truncated. When `write` fails, the file it began is removed, so a
/// retry writes the whole report.
fn write_new(out: &Path, write: impl FnOnce(&mut File) -> std::io::Result<()>) -> std::io::Result<()> {
    let mut file = File::create_new(out)?;
    let written = write(&mut file);
    drop(file);
    if written.is_err() {
        let _ = std::fs::remove_file(out);
    }
    written
}

/// Reports a usage or file error and exits with status 2.
fn fail(message: impl std::fmt::Display) -> ! {
    eprintln!("noise_corpus: {message}");
    std::process::exit(2)
}

/// The file name of `path`, or `path` itself when it has none.
fn file_name(path: &str) -> String {
    Path::new(path).file_name().map_or_else(|| path.to_string(), |n| n.to_string_lossy().into_owned())
}

/// The file name of each input, which names its findings file, or an
/// error naming two inputs that share one. Names that differ only in case
/// or in their Unicode normal form count as one, as a case-insensitive or
/// normalizing file system (the macOS and Windows defaults) stores them.
fn findings_names(paths: &[String]) -> Result<Vec<String>, String> {
    let mut first = HashMap::new();
    paths
        .iter()
        .map(|path| {
            let name = file_name(path);
            let mut key = String::new();
            normalize(Form::Nfc, &name.to_lowercase(), &mut key);
            match first.insert(key, path) {
                Some(earlier) => Err(format!("{earlier} and {path} would both write {name}.findings")),
                None => Ok(name),
            }
        })
        .collect()
}

/// The sentences of a CoNLL-U file: the `# text =` line of each block,
/// else its word forms (multiword token and empty node lines skipped)
/// joined by spaces.
fn sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for block in text.split("\n\n") {
        let mut sentence = None;
        let mut forms = Vec::new();
        for line in block.lines() {
            if let Some(text) = line.strip_prefix("# text = ") {
                sentence = Some(text.to_string());
            } else if !line.starts_with('#') {
                let mut columns = line.split('\t');
                let id = columns.next().unwrap_or("");
                if let Some(form) = columns.next().filter(|_| !id.contains(['-', '.'])) {
                    forms.push(form);
                }
            }
        }
        if let Some(sentence) = sentence.or_else(|| (!forms.is_empty()).then(|| forms.join(" "))) {
            out.push(sentence);
        }
    }
    out
}

/// The words of a word list: the first tab-separated field of each
/// non-empty line, trimmed.
fn words(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|line| line.split('\t').next())
        .map(str::trim)
        .filter(|word| !word.is_empty())
        .map(str::to_string)
        .collect()
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;

    use super::{findings_names, write_new};

    #[test]
    fn inputs_sharing_a_file_name_are_refused() {
        let paths = ["a/words.txt", "b/words.txt"].map(String::from);
        assert_eq!(
            findings_names(&paths),
            Err("a/words.txt and b/words.txt would both write words.txt.findings".into())
        );
        // Case-insensitive file systems (the macOS and Windows defaults)
        // take these for one file, and macOS also the NFC and NFD forms.
        for (first, second) in [("a/Words.txt", "b/words.txt"), ("a/\u{E9}.txt", "b/e\u{301}.txt")] {
            let paths = [first, second].map(String::from);
            assert!(findings_names(&paths).is_err(), "{first} {second}");
        }
        let paths = ["a/words.txt", "a/other.txt", "words"].map(String::from);
        assert_eq!(findings_names(&paths), Ok(vec!["words.txt".into(), "other.txt".into(), "words".into()]));
    }

    #[test]
    fn a_findings_file_is_never_overwritten() {
        let dir = std::env::temp_dir().join(format!("noise-corpus-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("words.txt.findings");
        write_new(&out, |file| file.write_all(b"Damaged\t0.500\tbcdfg\n")).unwrap();
        let again = write_new(&out, |file| file.write_all(b""));
        let kept = std::fs::read_to_string(&out).unwrap();
        std::fs::remove_file(&out).unwrap();
        std::fs::remove_dir(&dir).unwrap();
        assert_eq!(again.unwrap_err().kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(kept, "Damaged\t0.500\tbcdfg\n");
    }

    /// A write that fails part way (a full disk, a file size limit) takes
    /// its partial report away, so a retry writes the whole report.
    #[test]
    fn a_failed_write_leaves_no_partial_report() {
        let dir = std::env::temp_dir().join(format!("noise-corpus-partial-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("words.txt.findings");
        let failed = write_new(&out, |file| {
            file.write_all(b"Damaged\t0.5")?;
            Err(std::io::Error::other("file too large"))
        });
        let left = out.exists();
        let retried = write_new(&out, |file| file.write_all(b"Damaged\t0.500\tbcdfg\n"));
        let kept = std::fs::read_to_string(&out).unwrap_or_default();
        let _ = std::fs::remove_file(&out);
        std::fs::remove_dir(&dir).unwrap();
        assert!(failed.is_err());
        assert!(!left, "the partial report is still there");
        retried.unwrap();
        assert_eq!(kept, "Damaged\t0.500\tbcdfg\n");
    }
}
