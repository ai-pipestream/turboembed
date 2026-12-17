//! `SUMMARY.md`: the ordered index of the manual.
//!
//! The file follows mdBook's convention, so mdBook can build the folder
//! as a plain book. A `# Heading` starts a part. Under it, each list item
//! is one lesson, as a link to its file. An item with an empty link,
//! `- [Title]()`, is a lesson that is planned and not written yet.
//!
//! ```text
//! # Summary
//!
//! # Getting started
//!
//! - [Your first call](start/first-call.md)
//! - [Views and offsets]()
//! ```

use crate::problem::Fault;

/// A titled group of lessons.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Part {
    pub title: String,
    pub entries: Vec<Entry>,
}

/// One line of the index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub title: String,
    /// The lesson's file under the manual folder, such as
    /// `start/first-call.md`. `None` for a lesson not written yet.
    pub path: Option<String>,
    pub(crate) line: u32,
}

pub(crate) fn parse(text: &str) -> Result<Vec<Part>, Vec<Fault>> {
    let mut parts: Vec<Part> = Vec::new();
    let mut faults = Vec::new();
    for (index, raw) in text.lines().enumerate() {
        let number = index as u32 + 1;
        let line = raw.trim_end();
        if line.is_empty() || (parts.is_empty() && line == "# Summary") {
            continue;
        }
        if let Some(title) = line.strip_prefix("# ") {
            parts.push(Part { title: title.trim().to_owned(), entries: Vec::new() });
            continue;
        }
        match entry(line, number) {
            Ok(entry) => match parts.last_mut() {
                Some(part) => part.entries.push(entry),
                None => {
                    faults.push(Fault::new(number, "a lesson before the first part: start the part with `# Title`"))
                }
            },
            Err(why) => faults.push(Fault::new(number, why)),
        }
    }
    let mut seen = std::collections::BTreeSet::new();
    for entry in parts.iter().flat_map(|part| &part.entries) {
        if let Some(path) = &entry.path
            && !seen.insert(path.as_str())
        {
            faults.push(Fault::new(entry.line, format!("`{path}` is listed twice")));
        }
    }
    if faults.is_empty() && parts.iter().all(|part| part.entries.is_empty()) {
        faults.push(Fault::new(1, "the index lists no lesson: add `# Part title` and `- [Lesson title](path.md)`"));
    }
    if faults.is_empty() { Ok(parts) } else { Err(faults) }
}

fn entry(line: &str, number: u32) -> Result<Entry, String> {
    let shape = || format!("a line here is `# Part title` or `- [Lesson title](path.md)`, and this one is `{line}`");
    let rest = line.strip_prefix("- [").ok_or_else(shape)?;
    let (title, rest) = rest.split_once("](").ok_or_else(shape)?;
    let path = rest.strip_suffix(')').ok_or_else(shape)?;
    if title.trim().is_empty() {
        return Err("a lesson with no title".into());
    }
    if path.is_empty() {
        return Ok(Entry { title: title.to_owned(), path: None, line: number });
    }
    if path == crate::manual::SUMMARY || path == crate::manual::BLOCKS {
        return Err(format!("`{path}` is not a lesson file: the index and the block registry are not lessons"));
    }
    // The slug becomes both a URL and a directory. For example, removing
    // the extension from `...md` leaves a parent directory.
    let slug = crate::links::slug(path);
    let plain = slug.split('/').all(|part| {
        !part.is_empty()
            && part != "."
            && part != ".."
            && !part.eq_ignore_ascii_case("index.html")
            && part.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
    });
    if slug.split('/').next().is_some_and(|part| part.eq_ignore_ascii_case(crate::page::STYLE_NAME)) {
        return Err(format!(
            "Choose a different file name for `{path}`. The manual uses `manual.css` for its stylesheet."
        ));
    }
    if !plain || !path.ends_with(".md") {
        return Err(format!("`{path}` is not a lesson file: give its path under the manual folder, ending in `.md`"));
    }
    Ok(Entry { title: title.to_owned(), path: Some(path.to_owned()), line: number })
}
