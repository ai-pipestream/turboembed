//! The `x-turbo-priority` text in CHANGELOG.md and docs/grpc.md, checked
//! against the server (#2433). The lane each handler under server/src
//! takes for a call without the header is read from the code: a
//! `Priority::from_metadata(..)?.unwrap_or(Priority::X)` default or a
//! `check_rpc_headers(.., Priority::X)` call. Then:
//!
//! - the CHANGELOG paragraph names every such RPC among the calls that use
//!   the queue, puts each in exactly one default lane, the right one, names
//!   no RPC that no handler defaults, and never says "always queue";
//! - the docs/grpc.md list of routed calls is those RPCs plus the ones that
//!   read the header with no default (`ModelInfer`), and its "When the
//!   header is absent" sentence puts each RPC in its one lane;
//! - both texts keep the phrases that carry the `ModelInfer` and
//!   `AnalyzeStream` claims the lane lists cannot.
//!
//! A header read in any other shape, no server source, or no handler found
//! is an error rather than a pass, so a handler written another way cannot
//! go unseen.

use std::collections::{BTreeMap, BTreeSet};

/// Header reads that are not a defaulting handler but are known: ModelInfer
/// reads the header with no default (its queue is opt-in), and
/// `check_rpc_headers` is the search service's helper, whose callers pass
/// the default.
const NO_DEFAULT: [(&str, &str); 1] = [("model_infer", "ModelInfer")];
const HELPERS: [&str; 1] = ["check_rpc_headers"];

/// Phrases carrying claims the lane lists cannot check. Losing one is the
/// regression #2855 and #2879 fixed.
const CHANGELOG_PHRASES: [&str; 4] = [
    "never waits",
    "either priority lane has waiters",
    "document-graph batches take no session",
    "MAX_INTERACTIVE_BURST",
];
const GRPC_PHRASES: [&str; 4] =
    ["does not queue", "either priority lane has waiters", "document-graph batches take no", "MAX_INTERACTIVE_BURST"];

/// What the server's source says: the default lane of each RPC, and the
/// RPCs that read the header with no default.
#[derive(Debug, Default)]
pub struct Handlers {
    pub lanes: BTreeMap<String, &'static str>,
    pub opt_in: BTreeSet<String>,
}

/// The tree's test modules, which may read the header any way they like. A
/// name that merely contains "test" (latest.rs, attest.rs) is scanned.
pub fn is_test_file(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path);
    let stem = name.strip_suffix(".rs").unwrap_or(name);
    stem == "tests"
        || stem == "testing"
        || stem.ends_with("_tests")
        || stem.ends_with("_test")
        || path.split('/').rev().skip(1).any(|dir| dir == "tests")
}

fn camel(snake: &str) -> String {
    snake
        .split('_')
        .map(|w| {
            let mut c = w.chars();
            c.next().map(|f| f.to_ascii_uppercase().to_string() + c.as_str()).unwrap_or_default()
        })
        .collect()
}

fn ident_start(s: &str) -> &str {
    let end = s.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).unwrap_or(s.len());
    &s[..end]
}

/// The name of the last `fn` declared before `pos`.
fn enclosing_fn(text: &str, pos: usize) -> Option<&str> {
    let head = &text[..pos];
    let mut at = head.len();
    while let Some(i) = head[..at].rfind("fn ") {
        let boundary = i == 0 || !(head.as_bytes()[i - 1].is_ascii_alphanumeric() || head.as_bytes()[i - 1] == b'_');
        let name = ident_start(&head[i + 3..]);
        if boundary && !name.is_empty() {
            return Some(name);
        }
        at = i;
    }
    None
}

/// The lane a statement starting at `pos` defaults to, read with the
/// whitespace taken out: `..)?.unwrap_or(Priority::X)` for a header read,
/// or the last `Priority::X` argument for a `check_rpc_headers` call.
fn default_lane(text: &str, pos: usize, helper_call: bool) -> Option<&'static str> {
    let end = text[pos..].find(';').map_or(text.len(), |e| pos + e);
    let compact: String = text[pos..end].chars().filter(|c| !c.is_whitespace()).collect();
    let tail = if helper_call {
        compact.rfind("Priority::").map(|i| &compact[i..])?
    } else {
        let i = compact.find(")?.unwrap_or(")?;
        let rest = &compact[i + ")?.unwrap_or(".len()..];
        rest.strip_prefix("crate::priority::").unwrap_or(rest)
    };
    match ident_start(tail.strip_prefix("Priority::")?) {
        "Interactive" => Some("interactive"),
        "Bulk" => Some("bulk"),
        _ => None,
    }
}

fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Calls that hand a request a model session. In an opt-in handler each one
/// must be `take_or_acquire_async(v, ..)` with the plain read `v`.
const ACQUIRE: [&str; 4] = ["take_or_acquire_async", "acquire_async", "acquire_blocking", "try_take_bulk"];

/// Where `word` stands alone in `text`, not inside a longer name.
fn standalone<'a>(text: &'a str, word: &'a str) -> impl Iterator<Item = usize> + 'a {
    text.match_indices(word).map(|(i, _)| i).filter(move |&i| {
        !text[..i].bytes().next_back().is_some_and(is_ident)
            && !text[i + word.len()..].bytes().next().is_some_and(is_ident)
    })
}

/// The one shape a no-default read may take: `let v = Priority::from_metadata(req.metadata())?;`,
/// then every session acquisition in the rest of the handler is
/// `take_or_acquire_async(v, ..)`, and `v` is used nowhere else. Anything that
/// could give a headerless call a lane on some path (`.or(..)`, a rebinding,
/// an assignment, a method call on `v`, a second acquisition with a fixed
/// lane) is not this shape.
fn plain_opt_in_read(text: &str, pos: usize) -> bool {
    let start = text[..pos].rfind([';', '{', '}']).map_or(0, |i| i + 1);
    let Some(end) = text[pos..].find(';').map(|e| pos + e) else { return false };
    let compact: String = text[start..end].chars().filter(|c| !c.is_whitespace()).collect();
    let Some(rest) = compact.strip_prefix("let") else { return false };
    let var = ident_start(rest);
    let read = rest[var.len()..].strip_prefix('=').unwrap_or("");
    let read = read.strip_prefix("crate::priority::").unwrap_or(read);
    if var.is_empty() || read != "Priority::from_metadata(req.metadata())?" {
        return false;
    }
    let body = &text[end + 1..];
    let body = &body[..body.find("fn ").unwrap_or(body.len())];
    let forward = format!("take_or_acquire_async({var},");
    let forwards = |i: usize| {
        let next: String = body[i..].chars().filter(|c| !c.is_whitespace()).take(forward.len()).collect();
        next == forward
    };
    let calls: Vec<usize> = ACQUIRE.iter().flat_map(|a| standalone(body, a)).collect();
    !calls.is_empty()
        && calls.into_iter().all(forwards)
        && standalone(body, var).all(|u| body[..u].trim_end().ends_with("take_or_acquire_async("))
}

/// Reads the handlers out of `files` (path, text). An error for no source,
/// no defaulting handler, or a header read of unknown shape.
pub fn discover(files: &[(String, String)]) -> Result<Handlers, String> {
    if files.is_empty() {
        return Err("no Rust source under server/src".into());
    }
    let mut found = Handlers::default();
    let mut unknown = Vec::new();
    for (path, text) in files {
        if is_test_file(path) || path.ends_with("/priority.rs") {
            continue;
        }
        let mut sites: Vec<(usize, bool)> =
            text.match_indices("Priority::from_metadata(").map(|(i, _)| (i, false)).collect();
        for (i, _) in text.match_indices("check_rpc_headers(") {
            if !text[..i].ends_with("fn ") {
                sites.push((i, true));
            }
        }
        for (pos, helper_call) in sites {
            let line = text[..pos].matches('\n').count() + 1;
            let name = enclosing_fn(text, pos).unwrap_or("");
            match (default_lane(text, pos, helper_call), name) {
                (Some(lane), "") => unknown.push(format!("{path}:{line} defaults to {lane} outside any fn")),
                (Some(lane), name) => {
                    let name = if name == "start_progressive" { "analyze_document_progressive" } else { name };
                    found.lanes.insert(camel(name), lane);
                }
                (None, name) if !helper_call && HELPERS.contains(&name) => {}
                (None, name) => match NO_DEFAULT.iter().find(|(f, _)| *f == name) {
                    Some((_, rpc)) if !helper_call && plain_opt_in_read(text, pos) => {
                        found.opt_in.insert((*rpc).to_owned());
                    }
                    _ => unknown.push(format!("{path}:{line} in fn {name}")),
                },
            }
        }
    }
    if !unknown.is_empty() {
        return Err(format!("cannot classify these x-turbo-priority reads: {}", unknown.join(", ")));
    }
    if found.lanes.is_empty() {
        return Err("no handler under server/src defaults a missing x-turbo-priority header".into());
    }
    Ok(found)
}

fn flat(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The backticked identifiers in `fragment`.
fn names(fragment: &str) -> BTreeSet<String> {
    fragment
        .split('`')
        .skip(1)
        .step_by(2)
        .filter(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))
        .filter(|s| *s != "interactive" && *s != "bulk")
        .map(str::to_owned)
        .collect()
}

fn between<'a>(text: &'a str, start: &str, end: &str) -> Option<&'a str> {
    let from = text.find(start)? + start.len();
    Some(&text[from..from + text[from..].find(end)?])
}

/// `text` up to the end of its first sentence: a full stop before a space
/// or the end, so `(#2614).` closes it and `v0.1.0` does not.
fn sentence(text: &str) -> &str {
    let mut at = 0;
    while let Some(i) = text[at..].find('.') {
        let end = at + i;
        if text[end + 1..].is_empty() || text[end + 1..].starts_with(' ') {
            return &text[..end];
        }
        at = end + 1;
    }
    text
}

fn check_lanes(place: &str, lists: [(&str, BTreeSet<String>); 2], h: &Handlers, problems: &mut Vec<String>) {
    for (_, list) in &lists {
        for rpc in list.iter().filter(|r| !h.lanes.contains_key(*r)) {
            problems.push(format!("{place}: {rpc} is in a lane but no handler defaults a missing header for it"));
        }
    }
    for (rpc, lane) in &h.lanes {
        let hits: Vec<&str> = lists.iter().filter(|(_, l)| l.contains(rpc)).map(|(n, _)| *n).collect();
        if hits != [*lane] {
            problems.push(format!("{place}: {rpc} is in {hits:?}, its default lane is {lane}"));
        }
    }
}

fn require(place: &str, text: &str, phrases: &[&str], problems: &mut Vec<String>) {
    for p in phrases.iter().filter(|p| !text.contains(**p)) {
        problems.push(format!("{place}: the x-turbo-priority text no longer says {p:?}"));
    }
}

/// Checks the two texts against the handlers. `Err` is unusable input; the
/// `Ok` list holds every mismatch, empty when the texts match the code.
pub fn check(files: &[(String, String)], changelog: &str, grpc: Option<&str>) -> Result<Vec<String>, String> {
    let h = discover(files)?;
    let grpc = grpc.ok_or("docs/grpc.md is missing")?;
    let start = changelog.find("- Per-call `x-turbo-priority`").ok_or("CHANGELOG has no x-turbo-priority paragraph")?;
    let rest = &changelog[start..];
    let end = [rest[1..].find("\n- ").map(|i| i + 1), rest.find("\n\n")].into_iter().flatten().min();
    let para = flat(&rest[..end.unwrap_or(rest.len())]);
    let mut problems = Vec::new();

    let users = para.find("use the queue whenever").map_or("", |i| {
        let head = &para[..i];
        &head[head.rfind(". ").map_or(0, |j| j + 2)..]
    });
    let users = names(users);
    for rpc in users.iter().filter(|r| !h.lanes.contains_key(*r)) {
        problems.push(format!("CHANGELOG: {rpc} is named among the calls that use the queue but defaults nothing"));
    }
    for rpc in h.lanes.keys().filter(|r| !users.contains(*r)) {
        problems.push(format!("CHANGELOG: {rpc} is not named among the calls that use the queue"));
    }
    let interactive = names(between(&para, "`interactive` for ", ", `bulk` for").unwrap_or(""));
    let bulk = names(para.find("`bulk` for ").map_or("", |i| sentence(&para[i + "`bulk` for ".len()..])));
    check_lanes("CHANGELOG", [("interactive", interactive), ("bulk", bulk)], &h, &mut problems);
    if para.contains("always queue") {
        problems.push("CHANGELOG: says \"always queue\"; a call queues only when it needs a model session".into());
    }
    require("CHANGELOG", &para, &CHANGELOG_PHRASES, &mut problems);

    let doc = flat(grpc);
    match between(&doc, "metadata (`interactive` or `bulk`) routes ", " through a bounded") {
        None => problems.push("docs/grpc.md: no list of the calls x-turbo-priority routes".into()),
        Some(list) => {
            let got = names(list);
            let want: BTreeSet<String> = h.lanes.keys().cloned().chain(h.opt_in.iter().cloned()).collect();
            for rpc in want.difference(&got) {
                problems.push(format!("docs/grpc.md: {rpc} is not in the list of routed calls"));
            }
            for rpc in got.difference(&want) {
                problems.push(format!("docs/grpc.md: {rpc} is in the list of routed calls but reads no header"));
            }
        }
    }
    let absent = grpc.find("When the header is absent,").map_or("", |i| {
        let rest = &grpc[i..];
        &rest[..rest.find("\n\n").unwrap_or(rest.len())]
    });
    let absent = flat(absent);
    require("docs/grpc.md", &absent, &GRPC_PHRASES, &mut problems);
    match (
        between(&absent, "When the header is absent, ", " queue as `interactive`"),
        absent
            .find("queue as `interactive`, and ")
            .map(|i| sentence(&absent[i + "queue as `interactive`, and ".len()..])),
    ) {
        (Some(i), Some(b)) if b.contains("queue as `bulk`") => {
            check_lanes("docs/grpc.md", [("interactive", names(i)), ("bulk", names(b))], &h, &mut problems)
        }
        _ => problems.push("docs/grpc.md: no \"When the header is absent\" sentence".into()),
    }
    Ok(problems)
}

/// The committed server sources, as (path, text).
pub fn server_sources(root: &std::path::Path) -> Vec<(String, String)> {
    let out = std::process::Command::new("git")
        .current_dir(root)
        .args(["ls-files", "-z", "--", "server/src/*.rs"])
        .output()
        .expect("git lists the server sources");
    assert!(out.status.success(), "git could not list server/src");
    String::from_utf8(out.stdout)
        .expect("UTF-8 paths")
        .split('\0')
        .filter(|p| !p.is_empty())
        .map(|p| (p.to_owned(), std::fs::read_to_string(root.join(p)).unwrap_or_else(|e| panic!("{p}: {e}"))))
        .collect()
}

#[test]
fn the_priority_text_matches_the_handlers() {
    let root = crate::common::workspace();
    let files = server_sources(&root);
    let changelog = std::fs::read_to_string(root.join("CHANGELOG.md")).expect("CHANGELOG.md");
    let grpc = std::fs::read_to_string(root.join("docs/grpc.md")).ok();
    let h = discover(&files).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(h.lanes.len(), 7, "handlers found: {:?}", h.lanes);
    assert_eq!(h.opt_in, BTreeSet::from(["ModelInfer".to_owned()]));
    let problems = check(&files, &changelog, grpc.as_deref()).unwrap_or_else(|e| panic!("{e}"));
    assert!(problems.is_empty(), "the x-turbo-priority text has drifted from the code:\n  {}", problems.join("\n  "));
}

#[cfg(test)]
#[path = "priority_text_tests.rs"]
mod tests;
