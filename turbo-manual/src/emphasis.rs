//! Pairs the `*` and `_` runs of one stretch of inline content.
//!
//! CommonMark pairs delimiter runs with a stack and a list of rules for
//! the cases where runs overlap, differ in length or could both open and
//! close. Those cases are where two renderers disagree and where a
//! reader of the source cannot tell what was meant. This module accepts
//! only the unambiguous form: a run is closed by the next run of the same
//! character and the same length, with any emphasis opened in between
//! already closed. On that form the result is CommonMark's. Everything
//! else is refused with a way to write it.

use crate::inline::{Node, Refused};

/// A run of one to three `*` or `_`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Delim {
    pub ch: u8,
    pub len: usize,
    /// The run may open emphasis (it is left-flanking).
    pub open: bool,
    /// The run may close emphasis (it is right-flanking).
    pub close: bool,
    /// Byte offset of the run, for a refusal.
    pub at: usize,
}

pub(crate) enum Item {
    Node(Node),
    Delim(Delim),
}

pub(crate) fn resolve(items: Vec<Item>) -> Result<Vec<Node>, Refused> {
    // Each open run, with the nodes that came before it at its level.
    let mut open: Vec<(Delim, Vec<Node>)> = Vec::new();
    let mut current: Vec<Node> = Vec::new();
    for item in items {
        let run = match item {
            Item::Node(node) => {
                current.push(node);
                continue;
            }
            Item::Delim(run) => run,
        };
        if run.len > 3 {
            return Err(Refused::new(run.at, "a run of more than three emphasis markers"));
        }
        let closes_top = run.close && open.last().is_some_and(|(top, _)| top.ch == run.ch && top.len == run.len);
        let same_open = open.iter().any(|(other, _)| other.ch == run.ch);
        if closes_top {
            let (_, before) = open.pop().unwrap();
            let kids = std::mem::replace(&mut current, before);
            current.push(match run.len {
                1 => Node::Em(kids),
                2 => Node::Strong(kids),
                _ => Node::Em(vec![Node::Strong(kids)]),
            });
        } else if run.close && same_open {
            return Err(Refused::new(
                run.at,
                "emphasis markers that overlap or differ in length: close each run with the same markers it opened with, innermost first, and nest with the other marker, as in `**bold and _both_**`",
            ));
        } else if run.open {
            open.push((run, std::mem::take(&mut current)));
        } else {
            current.push(Node::Text(marker(run)));
        }
    }
    if let Some((run, _)) = open.first() {
        let literal = if run.ch == b'*' { "\\*" } else { "\\_" };
        return Err(Refused::new(
            run.at,
            format!("emphasis that is never closed: close it, or write `{literal}` for a literal marker"),
        ));
    }
    Ok(current)
}

fn marker(run: Delim) -> String {
    (run.ch as char).to_string().repeat(run.len)
}
