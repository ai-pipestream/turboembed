//! Tests of the renderer and its checks, by subject.

mod blocks;
mod excerpts;
mod inlines;
mod lessons;
mod manuals;

use crate::lesson::{self, Lesson};
use crate::links::Options;
use crate::live::Registry;
use crate::problem::Fault;

/// The registry the tests render against: one run block, one figure.
pub(crate) fn registry() -> Registry {
    Registry::parse(
        "| Block | Settings | What the reader gets |\n|---|---|---|\n\
         | `run embed` | `model`, `text+` | Embeds each text. |\n\
         | `figure chunk-cuts` | `text`, `max-tokens` | The cuts. |\n",
    )
    .unwrap()
}

const HEADER: &str = "---\ntitle: T\n---\n";

/// Renders `body` as the lesson `part/lesson.md`, under a three-line
/// header whose title is `T`. Line numbers count the header.
pub(crate) fn lesson(body: &str) -> Result<Lesson, Vec<Fault>> {
    lesson::render("part/lesson.md", &format!("{HEADER}{body}"), &registry(), &Options::default())
}

/// The HTML of `body` after its `# T` heading.
pub(crate) fn html(body: &str) -> String {
    let lesson = lesson(&format!("# T\n\n{body}")).unwrap_or_else(|faults| panic!("{body:?} is refused: {faults:?}"));
    lesson.html.strip_prefix("<h1 id=\"t\">T</h1>\n").unwrap().to_owned()
}

/// The one refusal of `body`, written after the header and a `# T`
/// heading: its line in the file and its message. `body` starts on line 6.
pub(crate) fn refusal(body: &str) -> (u32, String) {
    match lesson(&format!("# T\n\n{body}")) {
        Ok(lesson) => panic!("{body:?} is accepted: {}", lesson.html),
        Err(faults) => {
            assert_eq!(faults.len(), 1, "{faults:?}");
            (faults[0].line, faults[0].message.clone())
        }
    }
}

/// Asserts that `body` is refused at `line` with a message that holds
/// `words`.
pub(crate) fn refused(body: &str, line: u32, words: &str) {
    let (at, message) = refusal(body);
    assert!(message.contains(words), "{body:?}: the refusal is {message:?}, without {words:?}");
    assert_eq!(at, line, "{body:?}: {message}");
}
