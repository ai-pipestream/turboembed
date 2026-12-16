//! Where a link or image destination in a lesson leads.
//!
//! A lesson links the way any Markdown file in the repository does: with
//! a path relative to its own file. That keeps every link working on
//! GitHub. For the page, a link to another lesson becomes that lesson's
//! address, and a link to any other file becomes a link to the
//! repository.

/// How pages address each other and the repository.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Options {
    /// The address of the manual's index, with its closing slash:
    /// `/learn/` in the workbench, `/turboembed/manual/` on a website.
    pub base: String,
    /// What follows a lesson's address: nothing for a server that routes
    /// `/learn/start/first-call`, `/` for a folder of static files.
    pub page_suffix: String,
    /// Where files of the repository are shown, with its closing slash.
    pub repository: String,
    /// The address of the workbench the pages are served beside, when
    /// there is one: the bar at the top of each page then links it.
    pub workbench: Option<String>,
    /// The address of the script that brings a lesson's live blocks to
    /// life, when the pages are served beside one: each lesson page
    /// loads it as a module. The page reads the same without it.
    pub script: Option<String>,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            base: "/learn/".into(),
            page_suffix: String::new(),
            repository: "https://github.com/ai-pipestream/turboembed/blob/main/".into(),
            workbench: None,
            script: None,
        }
    }
}

/// The folder the lessons live in, from the root of the repository.
pub const MANUAL_DIR: &str = "manual";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Target {
    /// Another site.
    Outside,
    /// A heading of the same lesson, by id.
    Here(String),
    /// A lesson, by its path under the manual folder, and a heading id.
    Lesson(String, Option<String>),
    /// An image under `figures/`, by its path under the manual folder.
    Figure(String),
    /// Any other file or folder, by its path from the repository's root.
    Repository(String),
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Resolved {
    pub href: String,
    pub target: Target,
}

/// The lesson address of a lesson file: `start/first-call.md` is
/// `start/first-call`.
pub(crate) fn slug(path: &str) -> &str {
    path.strip_suffix(".md").unwrap_or(path)
}

pub(crate) fn lesson_href(options: &Options, path: &str) -> String {
    format!("{}{}{}", options.base, slug(path), options.page_suffix)
}

/// Resolves `destination`, written in the lesson at `lesson` (a path
/// under the manual folder). `image` is set for an image's source.
pub(crate) fn resolve(options: &Options, lesson: &str, destination: &str, image: bool) -> Result<Resolved, String> {
    if image {
        let path = relative(lesson, destination).ok().and_then(|path| path.strip_prefix("manual/").map(str::to_owned));
        return match path {
            Some(path) if path.starts_with("figures/") => {
                Ok(Resolved { href: format!("{}{path}", options.base), target: Target::Figure(path) })
            }
            _ => Err(format!(
                "the image `{destination}` is not under `{MANUAL_DIR}/figures/`: a lesson shows only images that ship with it"
            )),
        };
    }
    if let Some(id) = destination.strip_prefix('#') {
        return Ok(Resolved { href: destination.to_owned(), target: Target::Here(id.to_owned()) });
    }
    if let Some(address) = ["http://", "https://", "mailto:"].iter().find_map(|scheme| destination.strip_prefix(scheme))
    {
        if address.is_empty() || address.starts_with(['/', '?', '#']) {
            return Err(format!("`{destination}` names no address"));
        }
        return Ok(Resolved { href: destination.to_owned(), target: Target::Outside });
    }
    let (path, fragment) = match destination.split_once('#') {
        Some((path, fragment)) => (path, Some(fragment)),
        None => (destination, None),
    };
    let path = relative(lesson, path)?;
    let anchor = fragment.map(|f| format!("#{f}")).unwrap_or_default();
    match path.strip_prefix("manual/") {
        Some(inside) if inside.ends_with(".md") && inside != "SUMMARY.md" && inside != "blocks.md" => Ok(Resolved {
            href: format!("{}{anchor}", lesson_href(options, inside)),
            target: Target::Lesson(inside.to_owned(), fragment.map(str::to_owned)),
        }),
        Some(inside) if inside.starts_with("figures/") => {
            Ok(Resolved { href: format!("{}{inside}", options.base), target: Target::Figure(inside.to_owned()) })
        }
        _ => Ok(Resolved { href: format!("{}{path}{anchor}", options.repository), target: Target::Repository(path) }),
    }
}

/// `path`, written in the lesson at `lesson`, as a path from the
/// repository's root.
fn relative(lesson: &str, path: &str) -> Result<String, String> {
    if path.is_empty() {
        return Err("a link with no destination".into());
    }
    let scheme = path.split(['/', '?', '#']).next().unwrap_or("");
    if scheme.contains(':') {
        return Err(format!("`{path}` is not a link a lesson may carry: use http, https, mailto or a relative path"));
    }
    if path.starts_with('/') || path.contains('\\') {
        return Err(format!("`{path}`: write the path relative to the lesson's own file, as GitHub follows it"));
    }
    let mut parts: Vec<&str> = vec![MANUAL_DIR];
    parts.extend(lesson.split('/'));
    parts.pop();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                if parts.pop().is_none() {
                    return Err(format!("`{path}` leaves the repository"));
                }
            }
            part => parts.push(part),
        }
    }
    Ok(parts.join("/"))
}
