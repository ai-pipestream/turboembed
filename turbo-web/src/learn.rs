//! The Learn area: the manual's lessons as pages under `/learn/`
//! (docs/manual.md, docs/demo.md).
//!
//! The pages are rendered on the server by `turbo-manual` and read with
//! no script: the index, one page per lesson, the lessons' images and
//! one stylesheet, each a static GET like the page's own files. Nothing
//! here is JSON and nothing lists lessons for a script to draw. A lesson
//! page also loads the workbench's script, which turns its live blocks
//! into Run buttons and figures over the same Connect bridge the tabs
//! use; with the script off, each block shows its fallback.
//!
//! The lessons are the ones the binary was built with, rendered once
//! when the listener starts. With a manual folder named, they are read
//! from disk and rendered again for each request instead, so an author
//! saves a file and reloads the page.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use turbo_manual::{Manual, Options, STYLE, STYLE_NAME, SUMMARY};

/// Where the index is served; every lesson and image is under it.
pub const BASE: &str = "/learn/";

/// Whether `dir` can be served as a folder of lessons: its index is a
/// file of its own (a link would be refused on every page).
pub use turbo_manual::has_index;

const HTML: &str = "text/html; charset=utf-8";

/// What a page under `/learn/` may load and run: this listener's own
/// script, stylesheet and images, and calls to this listener. A script
/// written into a page, by a lesson or by a fault in the rendering, does
/// not run, and no other site can frame the page or be sent a form. The
/// figures colour their marks with `style` attributes, so those stay
/// allowed.
const PAGE_POLICY: &str = "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self'; \
                           connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

/// How the pages address each other, the stylesheet, the workbench they
/// are served beside, and its script, which brings a lesson's live
/// blocks to life (demo/web/src/learn).
fn options() -> Options {
    Options {
        base: BASE.into(),
        page_suffix: String::new(),
        workbench: Some("/".into()),
        script: Some("/app.js".into()),
        ..Options::default()
    }
}

/// Where the lessons come from.
pub(crate) enum Learn {
    /// The lessons built into the binary, rendered at start.
    Built(Pages),
    /// A folder of lessons, rendered again for each request.
    Dir(PathBuf),
}

/// A manual as the bytes each address answers with.
pub(crate) struct Pages {
    index: String,
    /// Each lesson's page, by its address under the base.
    lessons: BTreeMap<String, String>,
    /// Each image, by its path under the manual folder.
    figures: BTreeMap<String, Vec<u8>>,
    missing: String,
}

impl Learn {
    /// The lessons in `dir`, or without one the lessons built in. A
    /// folder that is not a manual is refused here, at start; a lesson in
    /// it that does not render is reported on the page, on each request.
    pub(crate) fn start(dir: Option<&Path>) -> Result<Learn, String> {
        match dir {
            Some(dir) if turbo_manual::has_index(dir) => Ok(Learn::Dir(dir.to_owned())),
            Some(dir) => Err(format!(
                "the manual folder {} has no {SUMMARY}: name the folder the lessons are in, `manual` in the repository",
                dir.display()
            )),
            None => {
                let manual = Manual::embedded(&options()).map_err(|problems| {
                    let first = problems.first().map(ToString::to_string).unwrap_or_default();
                    format!("the manual built into this binary does not render: {first}")
                })?;
                Ok(Learn::Built(Pages::of(&manual)))
            }
        }
    }

    /// The answer to a GET of `BASE` followed by `rest`.
    pub(crate) async fn answer(&self, rest: &str) -> Response {
        // The stylesheet is the same for every manual, a broken one too.
        if rest == STYLE_NAME {
            return page(StatusCode::OK, "text/css; charset=utf-8", STYLE.as_bytes().to_vec());
        }
        match self {
            Learn::Built(pages) => pages.answer(rest),
            Learn::Dir(dir) => {
                let (dir, rest) = (dir.clone(), rest.to_owned());
                let read = move || match Manual::from_dir(&dir, &options()) {
                    Ok(manual) => Pages::of(&manual).answer(&rest),
                    Err(problems) => {
                        let body = turbo_manual::problems_page(&problems, &options());
                        page(StatusCode::INTERNAL_SERVER_ERROR, HTML, body.into_bytes())
                    }
                };
                tokio::task::spawn_blocking(read)
                    .await
                    .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
            }
        }
    }
}

impl Pages {
    fn of(manual: &Manual) -> Pages {
        let options = options();
        let lessons = manual
            .lessons
            .iter()
            .map(|lesson| (lesson.slug.clone(), turbo_manual::lesson_page(manual, lesson, &options)));
        Pages {
            index: turbo_manual::index_page(manual, &options),
            lessons: lessons.collect(),
            figures: manual.figures.clone(),
            missing: turbo_manual::missing_page(&options),
        }
    }

    fn answer(&self, rest: &str) -> Response {
        if rest.is_empty() {
            return page(StatusCode::OK, HTML, self.index.clone().into_bytes());
        }
        if let Some(lesson) = self.lessons.get(rest) {
            return page(StatusCode::OK, HTML, lesson.clone().into_bytes());
        }
        match self.figures.get(rest) {
            Some(image) => page(StatusCode::OK, image_type(rest), image.clone()),
            None => page(StatusCode::NOT_FOUND, HTML, self.missing.clone().into_bytes()),
        }
    }
}

/// The content type of an image the manual carries: `turbo-manual`
/// refuses every other kind of file under `figures/`.
fn image_type(path: &str) -> &'static str {
    match path.rsplit_once('.').map(|(_, kind)| kind) {
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("webp") => "image/webp",
        _ => "image/jpeg",
    }
}

/// An answer that is checked again on each load and never read as
/// another type than the one it names. A page runs this listener's
/// script only. An image is shown as an image only: opened by itself,
/// an SVG runs no script.
fn page(status: StatusCode, kind: &'static str, body: Vec<u8>) -> Response {
    let mut answer = (status, body).into_response();
    let headers = answer.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(kind));
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    headers.insert(header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff"));
    let policy = match kind {
        HTML => Some(PAGE_POLICY),
        _ if kind.starts_with("image/") => Some("default-src 'none'; style-src 'unsafe-inline'; sandbox"),
        _ => None,
    };
    if let Some(policy) = policy {
        headers.insert(header::CONTENT_SECURITY_POLICY, HeaderValue::from_static(policy));
    }
    answer
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lessons_built_in_render_and_every_address_has_its_type() {
        let Ok(Learn::Built(pages)) = Learn::start(None) else { panic!("the manual built in renders") };
        let kind = |rest: &str| {
            let answer = pages.answer(rest);
            (answer.status().as_u16(), answer.headers()[header::CONTENT_TYPE].to_str().unwrap().to_owned())
        };
        assert_eq!(kind(""), (200, HTML.to_owned()));
        assert_eq!(kind("start/first-call"), (200, HTML.to_owned()));
        for no in ["start", "start/", "start/first-call/", "start/first-call.md", "SUMMARY.md", "blocks.md", "../x"] {
            assert_eq!(kind(no), (404, HTML.to_owned()), "{no}");
        }
        assert!(pages.index.contains("<a class=\"manual-workbench\" href=\"/\">Workbench</a>"));
        assert!(pages.index.contains("<a href=\"/learn/start/first-call\">Your first call</a>"));
        assert_eq!(image_type("figures/a.b.svg"), "image/svg+xml");
        assert_eq!(image_type("figures/a.png"), "image/png");
        assert_eq!(image_type("figures/a.webp"), "image/webp");
        assert_eq!((image_type("figures/a.jpg"), image_type("figures/a.jpeg")), ("image/jpeg", "image/jpeg"));
    }

    #[test]
    fn a_folder_that_is_no_manual_is_refused_at_start() {
        let dir = std::env::temp_dir().join(format!("turbo-web-learn-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let Err(said) = Learn::start(Some(&dir)) else { panic!("refused") };
        assert!(said.contains("has no SUMMARY.md") && said.contains(dir.to_str().unwrap()), "{said}");
        std::fs::write(dir.join(SUMMARY), "# Summary\n").unwrap();
        assert!(matches!(Learn::start(Some(&dir)), Ok(Learn::Dir(_))));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
