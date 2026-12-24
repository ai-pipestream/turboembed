//! The whole manual: the index, the lessons, the block registry and the
//! images, read from the copy built into the library or from a folder.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::Path;

use crate::lesson::{self, Lesson};
use crate::links::{Options, Target};
use crate::live::{BlockKind, Registry};
use crate::problem::{Fault, Problem};
use crate::summary::{self, Part};

include!(concat!(env!("OUT_DIR"), "/embedded.rs"));

/// The files of a manual folder: each path, with forward slashes, and
/// the file's bytes.
pub type Files = BTreeMap<String, Vec<u8>>;

pub const SUMMARY: &str = "SUMMARY.md";
pub const BLOCKS: &str = "blocks.md";

/// The manual, rendered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manual {
    /// The parts of `SUMMARY.md`, in order, each with its lessons.
    pub parts: Vec<Part>,
    /// The lessons, in `SUMMARY.md` order.
    pub lessons: Vec<Lesson>,
    pub registry: Registry,
    /// The images under `figures/`, by path under the manual folder.
    pub figures: BTreeMap<String, Vec<u8>>,
    /// The recorded answers under `recorded/`, by path.
    pub recorded: BTreeMap<String, Vec<u8>>,
}

/// The manual this library was built with.
pub fn embedded_files() -> Files {
    FILES.iter().map(|(path, bytes)| ((*path).to_owned(), bytes.to_vec())).collect()
}

/// Whether `dir` holds a manual's index of its own: a plain file, not
/// a link, which [`files_in`] would refuse on every read.
pub fn has_index(dir: &Path) -> bool {
    std::fs::symlink_metadata(dir.join(SUMMARY)).is_ok_and(|meta| meta.is_file())
}

/// The files under `dir`, for an author who is editing lessons.
pub fn files_in(dir: &Path) -> std::io::Result<Files> {
    fn walk(root: &Path, dir: &Path, files: &mut Files) -> std::io::Result<()> {
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            let relative = path.strip_prefix(root).unwrap();
            let name = relative.to_string_lossy().replace('\\', "/");
            let refuse = |said: String| Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, said));
            // Two names spelled the same once made lossy would collide.
            if relative.to_str().is_none() {
                return refuse(format!("`{name}`: a file name in a manual is UTF-8"));
            }
            // The entry's own type: a link is not followed to ask.
            let kind = entry.file_type()?;
            if kind.is_symlink() {
                return refuse(format!("`{name}` is a symbolic link, and a manual holds its own files"));
            }
            if kind.is_dir() {
                walk(root, &path, files)?;
            } else if kind.is_file() {
                files.insert(name, std::fs::read(&path)?);
            } else {
                // A pipe or a device would never finish reading.
                return refuse(format!("`{name}` is not a plain file or folder, and a manual holds its own files"));
            }
        }
        Ok(())
    }
    let mut files = Files::new();
    walk(dir, dir, &mut files)?;
    Ok(files)
}

impl Manual {
    /// Renders the manual built into the library.
    pub fn embedded(options: &Options) -> Result<Manual, Vec<Problem>> {
        Manual::load(&embedded_files(), options)
    }

    /// Renders the manual in `dir`.
    pub fn from_dir(dir: &Path, options: &Options) -> Result<Manual, Vec<Problem>> {
        let files = files_in(dir).map_err(|e| {
            vec![Problem { file: dir.display().to_string(), line: 0, message: format!("cannot be read: {e}") }]
        })?;
        Manual::load(&files, options)
    }

    /// Renders a manual from its files and checks everything that can be
    /// checked without the rest of the repository: the index against the
    /// files, every lesson's Markdown, its header, its live blocks, and
    /// its links to other lessons and to images. Every problem found is
    /// returned, sorted by file and line.
    pub fn load(files: &Files, options: &Options) -> Result<Manual, Vec<Problem>> {
        let mut problems: Vec<Problem> = Vec::new();
        let mut sorted = Sorted::default();
        for (path, bytes) in files {
            sorted.place(path, bytes, &mut problems);
        }
        let parts = match sorted.texts.get(SUMMARY) {
            Some(text) => summary::parse(text).unwrap_or_else(|faults| attach(faults, SUMMARY, &mut problems)),
            None => {
                problems.push(whole(SUMMARY, "is missing: it lists the parts and their lessons, in order"));
                Vec::new()
            }
        };
        let mut registry = match sorted.texts.get(BLOCKS) {
            Some(text) => Registry::parse(text).unwrap_or_else(|faults| attach(faults, BLOCKS, &mut problems)),
            None => Registry::default(),
        };
        // Each program goes to the run block it is named after.
        for (name, (path, text)) in &sorted.examples {
            match registry.blocks.iter_mut().find(|block| block.kind == BlockKind::Run && block.name == *name) {
                // A checkout with Windows line endings shows the same
                // program, and a lone carriage return ends a line, as in a lesson.
                Some(block) => block.example = Some(text.replace("\r\n", "\n").replace('\r', "\n")),
                None => problems
                    .push(whole(path, &format!("is the example of no block: `manual/blocks.md` has no `run {name}`"))),
            }
        }
        let mut lessons = Vec::new();
        // The lessons that are listed and present and did not render. Each
        // has its own problems, so a link to one is not a problem as well.
        let mut faulty: Vec<&str> = Vec::new();
        let entries = parts.iter().flat_map(|part| &part.entries);
        for entry in entries.clone() {
            let Some(path) = &entry.path else { continue };
            let Some(text) = sorted.texts.get(path.as_str()) else {
                problems.push(
                    Fault::new(entry.line, format!("`{path}` is listed and there is no such file")).in_file(SUMMARY),
                );
                continue;
            };
            match lesson::render(path, text, &registry, options) {
                Ok(lesson) => {
                    if lesson.title != entry.title {
                        let message = format!(
                            "the index calls this lesson `{}` and its own title is `{}`",
                            entry.title, lesson.title
                        );
                        problems.push(Fault::new(entry.line, message).in_file(SUMMARY));
                    }
                    lessons.push(lesson);
                }
                Err(faults) => {
                    faulty.push(path);
                    attach::<()>(faults, path, &mut problems)
                }
            }
        }
        for path in sorted.texts.keys().filter(|path| **path != SUMMARY && **path != BLOCKS) {
            if !entries.clone().any(|entry| entry.path.as_deref() == Some(path)) {
                problems.push(whole(path, "is not listed in SUMMARY.md, so no reader would find it"));
            }
        }
        for lesson in &lessons {
            for (line, target) in &lesson.targets {
                let missing = match target {
                    Target::Lesson(path, fragment) => match (lessons.iter().find(|l| l.path == *path), fragment) {
                        (None, _) if faulty.contains(&path.as_str()) => None,
                        (None, _) => Some(format!("`{path}` is not a lesson of the manual")),
                        (Some(other), Some(id)) if !other.headings.iter().any(|h| h.id == *id) => {
                            Some(format!("`#{id}` is no heading of `{path}`"))
                        }
                        _ => None,
                    },
                    Target::Figure(path) if !sorted.figures.contains_key(path) => {
                        Some(format!("there is no image `{path}` in the manual"))
                    }
                    _ => None,
                };
                if let Some(message) = missing {
                    problems.push(Fault::new(*line, message).in_file(&lesson.path));
                }
            }
        }
        if !problems.is_empty() {
            problems.sort();
            return Err(problems);
        }
        Ok(Manual { parts, lessons, registry, figures: sorted.figures, recorded: sorted.recorded })
    }

    /// The lesson at an address such as `start/first-call`.
    pub fn lesson(&self, slug: &str) -> Option<&Lesson> {
        self.lessons.iter().find(|lesson| lesson.slug == slug)
    }
}

/// The files of a manual folder by what they are.
#[derive(Default)]
struct Sorted<'a> {
    /// The Markdown files, with every line ending a plain line feed.
    texts: BTreeMap<&'a str, Cow<'a, str>>,
    figures: BTreeMap<String, Vec<u8>>,
    recorded: BTreeMap<String, Vec<u8>>,
    /// The run blocks as Rust programs, by block name, each with its path.
    examples: BTreeMap<&'a str, (&'a str, &'a str)>,
}

/// Where the run blocks' Rust programs sit: `examples/NAME.rs`.
pub const EXAMPLES: &str = "examples/";

const IMAGES: [&str; 5] = [".svg", ".png", ".jpg", ".jpeg", ".webp"];

impl<'a> Sorted<'a> {
    fn place(&mut self, path: &'a str, bytes: &'a [u8], problems: &mut Vec<Problem>) {
        // Only a plain path stays inside the folder an export writes.
        let plain = !path.contains('\\') && path.split('/').all(|part| !part.is_empty() && part != "." && part != "..");
        if !plain {
            problems.push(whole(path, "is not a plain path under the manual folder"));
        } else if path.starts_with("figures/") {
            if IMAGES.iter().any(|ending| path.ends_with(ending)) {
                self.figures.insert(path.to_owned(), bytes.to_vec());
            } else {
                problems.push(whole(path, "is not an image: `figures/` holds .svg, .png, .jpg, .jpeg and .webp files"));
            }
        } else if path.starts_with("recorded/") {
            self.recorded.insert(path.to_owned(), bytes.to_vec());
        } else if let Some(file) = path.strip_prefix(EXAMPLES) {
            match (file.strip_suffix(".rs").filter(|name| !name.contains('/')), std::str::from_utf8(bytes)) {
                (Some(name), Ok(text)) => drop(self.examples.insert(name, (path, text))),
                (Some(_), Err(_)) => problems.push(whole(path, "is not UTF-8 text")),
                (None, _) => problems.push(whole(
                    path,
                    "is not an example: `examples/` holds one `.rs` file per run block, named as the block is",
                )),
            }
        } else if path.ends_with(".md") {
            match std::str::from_utf8(bytes) {
                // A checkout with Windows line endings reads as the same
                // lesson, and a lone carriage return ends a line too.
                Ok(text) if text.contains('\r') => {
                    drop(self.texts.insert(path, text.replace("\r\n", "\n").replace('\r', "\n").into()))
                }
                Ok(text) => drop(self.texts.insert(path, text.into())),
                Err(_) => problems.push(whole(path, "is not UTF-8 text")),
            }
        } else {
            let message = "is not a file the manual reads: lessons are `.md`, images go in `figures/`, recorded answers in `recorded/`, the run blocks' programs in `examples/`";
            problems.push(whole(path, message));
        }
    }
}

fn whole(file: &str, message: &str) -> Problem {
    Problem { file: file.to_owned(), line: 0, message: message.to_owned() }
}

/// Moves `faults` into `problems` under `file`, and gives the empty
/// value the caller carries on with.
fn attach<T: Default>(faults: Vec<Fault>, file: &str, problems: &mut Vec<Problem>) -> T {
    problems.extend(faults.into_iter().map(|fault| fault.in_file(file)));
    T::default()
}
