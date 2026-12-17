//! Writes the manual as a folder of static pages.
//!
//! ```text
//! OUT/index.html                    the index
//! OUT/manual.css
//! OUT/start/first-call/index.html   one folder per lesson
//! OUT/figures/...                   the images
//! ```
//!
//! Any host that serves files can serve the folder under the address
//! given as the base.

use std::path::{Path, PathBuf};

use crate::links::Options;
use crate::manual::Manual;
use crate::page;

/// Writes `manual` into `out` and returns the files written, in order.
/// `options.page_suffix` should be `/`: each lesson is a folder with an
/// `index.html`, so its address needs no file ending.
pub fn export(manual: &Manual, options: &Options, out: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut written = Vec::new();
    let mut put = |name: &str, bytes: &[u8]| -> std::io::Result<()> {
        // Manual is public and callers may edit a slug or a figure path
        // after validation. Check the final name before joining it to out.
        if name.contains(['\\', ':']) || name.split('/').any(|part| matches!(part, "" | "." | "..")) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("invalid export path: {name}")));
        }
        let path = out.join(name);
        std::fs::create_dir_all(path.parent().unwrap())?;
        std::fs::write(&path, bytes)?;
        written.push(path);
        Ok(())
    };
    put("index.html", page::index_page(manual, options).as_bytes())?;
    put(page::STYLE_NAME, page::STYLE.as_bytes())?;
    for lesson in &manual.lessons {
        put(&format!("{}/index.html", lesson.slug), page::lesson_page(manual, lesson, options).as_bytes())?;
    }
    for (path, bytes) in &manual.figures {
        put(path, bytes)?;
    }
    Ok(written)
}
