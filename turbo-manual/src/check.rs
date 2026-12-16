//! Every check of the manual against the repository it sits in.
//!
//! [`Manual::load`] already checks what the manual's own files can
//! answer. This adds the two checks that need the rest of the tree: a
//! link to a file of the repository must lead to a file that exists,
//! and a code excerpt must still be the text of the item it quotes.

use std::path::Path;

use crate::excerpt;
use crate::links::{MANUAL_DIR, Options, Target};
use crate::manual::Manual;
use crate::problem::{Fault, Problem};
use crate::scan::Lang;

/// Checks the manual of the repository at `root`. The result is empty
/// when the manual is sound. File names in it are paths under the
/// manual folder.
pub fn check_tree(root: &Path) -> Vec<Problem> {
    check_dir(root, &root.join(MANUAL_DIR))
}

/// Checks the manual in `dir` against the repository at `root`.
pub fn check_dir(root: &Path, dir: &Path) -> Vec<Problem> {
    let manual = match Manual::from_dir(dir, &Options::default()) {
        Ok(manual) => manual,
        Err(problems) => return problems,
    };
    let mut problems = Vec::new();
    for lesson in &manual.lessons {
        let mut report = |line: u32, message: String| problems.push(Fault::new(line, message).in_file(&lesson.path));
        for (line, target) in &lesson.targets {
            if let Target::Repository(path) = target
                && !root.join(path).exists()
            {
                report(*line, format!("`{path}` does not exist in the repository"));
            }
        }
        for quote in &lesson.excerpts {
            let Some(lang) = Lang::of(&quote.source) else {
                report(quote.line, format!("`{}`: an excerpt quotes a `.rs` or a `.proto` file", quote.source));
                continue;
            };
            let source = match std::fs::read_to_string(root.join(&quote.source)) {
                Ok(source) => source,
                // A missing file is already reported with the links above.
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => {
                    report(quote.line, format!("`{}` cannot be read: {e}", quote.source));
                    continue;
                }
            };
            if let Err(why) = excerpt::verify(&source, lang, &quote.item, &quote.text) {
                report(quote.line, format!("`{}`: {why}", quote.source));
            }
        }
    }
    problems.sort();
    problems
}
