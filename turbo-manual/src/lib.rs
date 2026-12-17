//! The interactive manual: Markdown lessons rendered to HTML.
//!
//! The lessons live under `manual/` at the root of the repository, one
//! Markdown file each, listed in order in `manual/SUMMARY.md`. This
//! crate reads them, renders each one with the workspace's own Markdown
//! parser, and checks what a reader would otherwise find broken: the
//! header, the links, the live blocks and the code excerpts.
//!
//! ```
//! use turbo_manual::{Manual, Options};
//!
//! let manual = Manual::embedded(&Options::default()).expect("the lessons built into the library are sound");
//! let lesson = manual.lesson("start/first-call").unwrap();
//! assert!(lesson.html.starts_with("<h1"));
//! ```
//!
//! Three things make a lesson more than a page of prose:
//!
//! - A **header** gives its title, a summary, how long it takes and what
//!   it needs from the server ([`Need`]).
//! - A **live block** is a fenced block the page turns into a Run button
//!   or an interactive figure ([`LiveBlock`]). Every block and setting is
//!   named in `manual/blocks.md` ([`Registry`]).
//! - A **code excerpt** quotes an item of the repository's source, and
//!   [`check_tree`] holds the quote to the file ([`Excerpt`]).
//!
//! The renderer accepts a fixed subset of Markdown and refuses the rest
//! with a file and a line ([`Problem`]), so a lesson never renders wrong
//! in silence. `docs/manual.md` describes the format for authors.

mod block;
mod check;
mod code;
mod destination;
mod emphasis;
mod excerpt;
mod export;
mod github;
mod header;
mod inline;
mod lesson;
mod links;
mod live;
mod manual;
mod page;
mod problem;
mod scan;
mod summary;

#[cfg(test)]
mod tests;

pub use block::{Excerpt, Heading};
pub use check::{check_dir, check_tree};
pub use export::export;
pub use header::{Need, NeedKind};
pub use lesson::Lesson;
pub use links::{MANUAL_DIR, Options};
pub use live::{BlockKind, BlockSpec, COMMON_SETTINGS, EXAMPLES_PACKAGE, LiveBlock, Registry, Setting};
pub use manual::{BLOCKS, EXAMPLES, Files, Manual, SUMMARY, embedded_files, files_in, has_index};
pub use page::{STYLE, STYLE_NAME, index_page, lesson_page, missing_page, problems_page};
pub use problem::Problem;
pub use summary::{Entry, Part};
