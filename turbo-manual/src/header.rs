//! The header of a lesson: a `---` block of `key: value` lines.
//!
//! ```text
//! ---
//! title: Your first call
//! summary: Start the server and embed two sentences.
//! time: 10 min
//! needs: task embed
//! ---
//! ```
//!
//! GitHub shows the block as a small table above the lesson, reading it
//! as YAML. The values are therefore held to what YAML reads as plain
//! text, so the table GitHub shows is the header this module reads.

use crate::problem::Fault;

/// What a lesson needs from the server before its buttons can work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Need {
    pub kind: NeedKind,
    /// The profile, task, step or method named, as the server spells it.
    pub name: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeedKind {
    /// A named analysis profile, such as `default-v1`.
    Profile,
    /// A task some served bundle answers, such as `embed`.
    Task,
    /// An analysis step, such as `turbo:chunker`.
    Step,
    /// A method that changes the server, which the listener must forward.
    Write,
}

impl NeedKind {
    pub fn name(self) -> &'static str {
        match self {
            NeedKind::Profile => "profile",
            NeedKind::Task => "task",
            NeedKind::Step => "step",
            NeedKind::Write => "write",
        }
    }

    fn from_name(name: &str) -> Option<NeedKind> {
        [NeedKind::Profile, NeedKind::Task, NeedKind::Step, NeedKind::Write].into_iter().find(|k| k.name() == name)
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Header {
    pub title: String,
    pub summary: String,
    pub time: String,
    pub needs: Vec<Need>,
    /// Where the lesson's Markdown starts, as a byte offset of the file.
    pub body: usize,
    /// How many lines the header takes, the two `---` lines included.
    pub lines: u32,
}

const KEYS: [&str; 4] = ["title", "summary", "time", "needs"];

/// Reads the header at the top of `text`. Every fault found is returned,
/// each with its line.
pub(crate) fn parse(text: &str) -> Result<Header, Vec<Fault>> {
    let mut faults = Vec::new();
    let mut header = Header::default();
    let mut seen = [false; KEYS.len()];
    let mut lines = text.split_inclusive('\n');
    if lines.next().map(str::trim_end) != Some("---") {
        return Err(vec![Fault::new(1, "a lesson starts with its header: a line of `---`, then `title: ...`")]);
    }
    let mut offset = text.find('\n').map_or(text.len(), |at| at + 1);
    let mut number = 1u32;
    let mut closed = false;
    for raw in lines {
        number += 1;
        offset += raw.len();
        let line = raw.trim_end();
        if line == "---" {
            closed = true;
            break;
        }
        let Some((key, value)) = line.split_once(':') else {
            faults.push(Fault::new(number, format!("a header line is `key: value`, and this one is `{line}`")));
            continue;
        };
        let value = value.trim();
        let Some(index) = KEYS.iter().position(|k| *k == key) else {
            faults.push(Fault::new(number, format!("`{key}` is not a header key: the keys are {}", KEYS.join(", "))));
            continue;
        };
        if std::mem::replace(&mut seen[index], true) {
            faults.push(Fault::new(number, format!("`{key}` is given twice")));
            continue;
        }
        if let Err(why) = plain_yaml(value) {
            faults.push(Fault::new(number, format!("the value of `{key}` {why}")));
            continue;
        }
        match key {
            "title" => header.title = value.to_owned(),
            "summary" => header.summary = value.to_owned(),
            "time" => header.time = value.to_owned(),
            _ => match needs(value) {
                Ok(list) => header.needs = list,
                Err(why) => faults.push(Fault::new(number, why)),
            },
        }
    }
    if !closed {
        faults.push(Fault::new(number, "the header is never closed: end it with a line of `---`"));
    } else if !seen[0] {
        faults.push(Fault::new(1, "the header has no `title`"));
    }
    if !faults.is_empty() {
        return Err(faults);
    }
    header.body = offset;
    header.lines = number;
    Ok(header)
}

/// Whether YAML reads `value` as the same plain text this module does.
fn plain_yaml(value: &str) -> Result<(), String> {
    if value.is_empty() {
        return Err("is empty".into());
    }
    if value.contains(": ") || value.ends_with(':') || value.contains(" #") {
        return Err("holds `: ` or ` #`, which YAML reads as structure: reword it".into());
    }
    if value.starts_with(['"', '\'', '[', ']', '{', '}', '>', '|', '*', '&', '!', '%', '@', '`', '#', '-', '?', ',']) {
        return Err(format!("starts with `{}`, which YAML reads as structure: reword it", &value[..1]));
    }
    Ok(())
}

/// `needs` is a list of `kind name` pairs separated by commas, such as
/// `profile default-v1, task embed`.
fn needs(value: &str) -> Result<Vec<Need>, String> {
    let mut out = Vec::new();
    for part in value.split(',') {
        let mut words = part.split_whitespace();
        let (Some(kind), Some(name), None) = (words.next(), words.next(), words.next()) else {
            return Err(format!(
                "`needs` is a list of `kind name` pairs separated by commas, and `{}` is not one",
                part.trim()
            ));
        };
        let Some(kind) = NeedKind::from_name(kind) else {
            return Err(format!("`{kind}` is not a kind of need: the kinds are profile, task, step and write"));
        };
        if !name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | ':' | '/')) {
            return Err(format!("`{name}` is not a name a server gives a {}", kind.name()));
        }
        let need = Need { kind, name: name.to_owned() };
        if out.contains(&need) {
            return Err(format!("`{} {name}` is listed twice", kind.name()));
        }
        out.push(need);
    }
    Ok(out)
}
