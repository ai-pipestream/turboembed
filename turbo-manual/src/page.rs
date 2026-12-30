//! The page around a lesson: the index beside it, its needs, and the
//! links to the lessons before and after.
//!
//! The pages are plain HTML and read with no script. A page's script, in
//! the workbench, finds each `figure.turbo-block` and brings it to life.

use crate::lesson::Lesson;
use crate::links::{Options, lesson_href};
use crate::manual::Manual;
use crate::problem::{Problem, escape, escaped};

/// The stylesheet the pages link, served beside them as `manual.css`.
pub const STYLE: &str = include_str!("../assets/manual.css");

/// The name the stylesheet is served under, beside the index.
pub const STYLE_NAME: &str = "manual.css";

const NAME: &str = "TurboEmbed manual";

fn open(title: &str, options: &Options, out: &mut String) {
    out.push_str("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n");
    out.push_str("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>");
    escape(title, out);
    out.push_str("</title>\n<link rel=\"stylesheet\" href=\"");
    escape(&options.base, out);
    out.push_str(STYLE_NAME);
    out.push_str("\">\n</head>\n<body class=\"manual\">\n<header class=\"manual-top\"><a href=\"");
    escape(&options.base, out);
    if options.page_suffix == "/index.html" {
        out.push_str("index.html");
    }
    out.push_str("\">");
    out.push_str(NAME);
    out.push_str("</a>");
    if let Some(workbench) = &options.workbench {
        out.push_str(" <a class=\"manual-workbench\" href=\"");
        escape(workbench, out);
        out.push_str("\">Workbench</a>");
    }
    out.push_str("</header>\n");
}

/// The index as a list: each part, and under it its lessons in order.
/// `current` is the lesson being read. `summaries` adds each lesson's
/// summary and time, as the index page shows them.
fn index(manual: &Manual, options: &Options, current: Option<&Lesson>, summaries: bool, out: &mut String) {
    for part in &manual.parts {
        out.push_str("<h2>");
        escape(&part.title, out);
        out.push_str("</h2>\n<ol>\n");
        for entry in &part.entries {
            let lesson = entry.path.as_ref().and_then(|path| manual.lessons.iter().find(|l| l.path == *path));
            let Some(lesson) = lesson else {
                out.push_str("<li class=\"planned\">");
                escape(&entry.title, out);
                out.push_str(" <span class=\"planned-note\">(not written yet)</span></li>\n");
                continue;
            };
            let here = current.is_some_and(|c| c.path == lesson.path);
            out.push_str("<li><a href=\"");
            escape(&lesson_href(options, &lesson.path), out);
            out.push_str(if here { "\" aria-current=\"page\">" } else { "\">" });
            escape(&lesson.title, out);
            out.push_str("</a>");
            if summaries {
                if !lesson.time.is_empty() {
                    out.push_str(" <span class=\"lesson-time\">");
                    escape(&lesson.time, out);
                    out.push_str("</span>");
                }
                if !lesson.summary.is_empty() {
                    out.push_str("\n<p>");
                    escape(&lesson.summary, out);
                    out.push_str("</p>");
                }
            }
            out.push_str("</li>\n");
        }
        out.push_str("</ol>\n");
    }
}

/// The index page: every part and lesson of the manual, in order.
pub fn index_page(manual: &Manual, options: &Options) -> String {
    let mut out = String::new();
    open(NAME, options, &mut out);
    out.push_str("<main class=\"manual-index\">\n<h1>");
    out.push_str(NAME);
    out.push_str("</h1>\n");
    index(manual, options, None, true, &mut out);
    out.push_str("</main>\n</body>\n</html>\n");
    out
}

/// What stands under a lesson's title: its summary, how long it takes,
/// and what it needs from the server. Each need carries its kind and
/// name as attributes, for the page's script to compare with what the
/// server serves.
fn about(lesson: &Lesson) -> String {
    let mut out = String::new();
    if !lesson.summary.is_empty() {
        out.push_str(&format!("<p class=\"lesson-summary\">{}</p>\n", escaped(&lesson.summary)));
    }
    if lesson.time.is_empty() && lesson.needs.is_empty() {
        return out;
    }
    out.push_str("<ul class=\"lesson-about\">\n");
    if !lesson.time.is_empty() {
        out.push_str(&format!("<li class=\"lesson-time\">{}</li>\n", escaped(&lesson.time)));
    }
    for need in &lesson.needs {
        out.push_str(&format!(
            "<li class=\"lesson-need\" data-need-kind=\"{}\" data-need-name=\"{}\">Needs {} <code>{}</code></li>\n",
            need.kind.name(),
            escaped(&need.name),
            need.kind.name(),
            escaped(&need.name)
        ));
    }
    out.push_str("</ul>\n");
    out
}

/// The page of one lesson.
pub fn lesson_page(manual: &Manual, lesson: &Lesson, options: &Options) -> String {
    let mut out = String::new();
    let portable = options.base == "./";
    let options = &options.for_lesson(&lesson.path);
    open(&format!("{} - {NAME}", lesson.title), options, &mut out);
    out.push_str("<div class=\"manual-layout\">\n<nav class=\"manual-nav\" aria-label=\"Lessons\">\n");
    index(manual, options, Some(lesson), false, &mut out);
    out.push_str("</nav>\n<main>\n<article class=\"lesson\">\n");
    // The summary and the needs go under the title, which opens the body.
    match lesson.html.split_once("</h1>\n") {
        Some((title, rest)) => {
            out.push_str(title);
            out.push_str("</h1>\n");
            out.push_str(&about(lesson));
            out.push_str(rest);
        }
        None => out.push_str(&lesson.html),
    }
    out.push_str("</article>\n<nav class=\"lesson-turn\" aria-label=\"Previous and next lesson\">\n");
    let at = manual.lessons.iter().position(|l| l.path == lesson.path);
    let turn = |other: Option<&Lesson>, class: &str, label: &str, out: &mut String| {
        if let Some(other) = other {
            out.push_str(&format!("<a class=\"{class}\" href=\""));
            escape(&lesson_href(options, &other.path), out);
            out.push_str(&format!("\"><span>{label}</span> "));
            escape(&other.title, out);
            out.push_str("</a>\n");
        }
    };
    turn(at.and_then(|at| at.checked_sub(1)).map(|at| &manual.lessons[at]), "previous", "Previous:", &mut out);
    turn(at.and_then(|at| manual.lessons.get(at + 1)), "next", "Next:", &mut out);
    out.push_str("</nav>\n</main>\n</div>\n");
    if let Some(script) = &options.script {
        if portable {
            out.push_str("<script data-lesson=\"");
            escape(&lesson.slug, &mut out);
            out.push_str("\" src=\"");
        } else {
            out.push_str("<script type=\"module\" src=\"");
        }
        escape(script, &mut out);
        out.push_str("\"></script>\n");
    }
    out.push_str("</body>\n</html>\n");
    out
}

/// The page for an address under the manual that is no lesson.
pub fn missing_page(options: &Options) -> String {
    let mut out = String::new();
    open(&format!("No such lesson - {NAME}"), options, &mut out);
    out.push_str("<main class=\"manual-index\">\n<h1>No such lesson</h1>\n<p>Nothing in the manual has this address. ");
    out.push_str("The <a href=\"");
    escape(&options.base, &mut out);
    out.push_str("\">index</a> lists every lesson.</p>\n</main>\n</body>\n</html>\n");
    out
}

/// The page an author sees in place of a manual that does not render:
/// every problem with its file and line, as `turbo-manual check` prints
/// them.
pub fn problems_page(problems: &[Problem], options: &Options) -> String {
    let mut out = String::new();
    open(&format!("The manual does not render - {NAME}"), options, &mut out);
    out.push_str("<main class=\"manual-index\">\n<h1>The manual does not render</h1>\n");
    out.push_str("<p>Fix what is listed and load the page again.</p>\n<ul class=\"manual-problems\">\n");
    for problem in problems {
        out.push_str("<li><code>");
        escape(&problem.to_string(), &mut out);
        out.push_str("</code></li>\n");
    }
    out.push_str("</ul>\n</main>\n</body>\n</html>\n");
    out
}
