//! The workbench's sample texts, for the examples whose block names one
//! with `sample`.

use std::path::{Path, PathBuf};

use crate::Settings;

/// Where the sample texts are, from this crate's folder: the workbench's
/// own, which the lesson page offers.
pub const SAMPLES: &str = "../../demo/static/samples/texts";

/// The sample text that `--sample` names: its file name and what is in it.
pub fn sample(settings: &Settings) -> Result<(String, String), String> {
    let folder = samples();
    let names = names(&folder)?;
    let Some(name) = settings.one("sample") else {
        return Err(format!("the block has no sample: give --sample and one of {}", names.join(", ")));
    };
    if name.contains(['/', '\\']) || name.contains("..") {
        return Err(format!(
            "--sample `{name}` is not a sample's name: give the file name alone, one of {}",
            names.join(", ")
        ));
    }
    if !names.iter().any(|n| n == name) {
        return Err(format!("--sample `{name}` is not one of the sample texts: they are {}", names.join(", ")));
    }
    let text = std::fs::read_to_string(folder.join(name)).map_err(|why| format!("cannot read {name}: {why}"))?;
    // A browser drops a byte order mark when it reads a text, so the page
    // never sends one. This program sends what the page sends.
    let text = text.strip_prefix('\u{feff}').map_or(text.clone(), str::to_owned);
    Ok((name.to_owned(), text))
}

/// The folder of the sample texts, from this crate's own folder, so an
/// example finds them from any directory of the checkout.
pub fn samples() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(SAMPLES)
}

/// The sample texts' file names, in order.
fn names(folder: &Path) -> Result<Vec<String>, String> {
    let entries = std::fs::read_dir(folder).map_err(|why| format!("cannot read the sample texts: {why}"))?;
    let mut names: Vec<String> = entries
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    names.sort_unstable();
    Ok(names)
}
