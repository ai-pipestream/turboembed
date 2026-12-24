//! What a card's text says is there, as against what it says is absent,
//! planned or only aimed at.
//!
//! The rules are word lists, not a reading of the language. They err on the
//! side of no points: a clause that denies anything a score part is about
//! is no evidence for any part.

use super::text::{find_hardware_device, is_metric_token, normalize_words, split_clauses};

/// Words that put what a clause names in the future or in doubt.
const UNDONE: [&str; 17] = [
    "planned",
    "plan",
    "todo",
    "tbd",
    "pending",
    "upcoming",
    "soon",
    "unmeasured",
    "untested",
    "unreleased",
    "unpublished",
    "unverified",
    "unknown",
    "nonexistent",
    "hypothetical",
    "withdrawn",
    "retracted",
];

/// Words that deny one of [`is_action`] within four words after them.
/// `isn't` reads as `isn` and `t`.
const DENIES: [&str; 25] = [
    "no", "not", "never", "none", "nor", "neither", "nothing", "nobody", "without", "cannot", "yet", "will", "isn",
    "wasn", "aren", "weren", "hasn", "haven", "hadn", "didn", "doesn", "don", "won", "couldn", "ain",
];

/// Words that say a file is no longer there.
const GONE: [&str; 7] = ["removed", "deleted", "missing", "absent", "unavailable", "dropped", "lost"];

/// Words that make a number an aim, a guess or a limit.
const AIMS: [&str; 25] = [
    "aim",
    "aims",
    "goal",
    "goals",
    "hope",
    "hopes",
    "want",
    "wanted",
    "should",
    "must",
    "could",
    "might",
    "would",
    "guess",
    "estimate",
    "estimated",
    "estimates",
    "projected",
    "expected",
    "budget",
    "forecast",
    "simulated",
    "timeout",
    "timeouts",
    "deadline",
];

/// First words of a clause about what was said before it.
const SAID_BEFORE: [&str; 16] = [
    "this", "that", "it", "these", "those", "they", "both", "none", "nothing", "not", "never", "all", "planned",
    "todo", "tbd", "pending",
];

/// Whether `word` names something a card can have done or have: a run, a
/// record, a release.
fn is_action(word: &str) -> bool {
    const WORDS: [&str; 20] = [
        "run", "runs", "ran", "cut", "made", "done", "written", "show", "follow", "exist", "exists", "existing",
        "present", "included", "tested", "result", "results", "json", "p50", "p99",
    ];
    const STEMS: [&str; 21] = [
        "measur",
        "record",
        "ship",
        "publish",
        "link",
        "availab",
        "benchmark",
        "releas",
        "provid",
        "attach",
        "receipt",
        "evaluat",
        "revis",
        "version",
        "execut",
        "report",
        "reproduc",
        "confirm",
        "verif",
        "complet",
        "hardware",
    ];
    WORDS.contains(&word) || STEMS.iter().any(|stem| word.starts_with(stem))
}

/// Whether `text`, a clause or a table cell, says that something is absent
/// or still to come: `planned`, `not yet run`, `no receipt`, `will be
/// measured`, `receipt: none`. Text that is struck out is absent too.
pub(super) fn is_denied(text: &str) -> bool {
    let read = normalize_words(&as_read(text));
    let words: Vec<&str> = read.split(' ').collect();
    let pair = |first: &str, then: &str| words.windows(2).any(|w| w == [first, then]);
    let denies = |i: usize| DENIES.contains(&words[i]) || words[i] == "be" && i > 0 && words[i - 1] == "to";
    text.contains("~~")
        || words.iter().any(|w| UNDONE.contains(w))
        || (0..words.len()).any(|i| denies(i) && words[i + 1..].iter().take(4).any(|w| is_action(w)))
        || words.len() > 1 && words.last() == Some(&"none")
        || pair("yet", "to")
        || pair("n", "a")
        // `source is unconfirmed` is the caveat, which has a rule of its own.
        || words.contains(&"unconfirmed") && !words.contains(&"source")
}

/// Whether a card's heading sets its section aside: `## Planned hardware`,
/// `## Roadmap`.
pub(super) fn is_plan_heading(title: &str) -> bool {
    let words = normalize_words(&as_read(title));
    is_denied(title)
        || words.split(' ').any(|w| w == "roadmap")
        || matches!(words.as_str(), "future work" | "next steps")
}

/// Whether `clause` says that the file it names went away.
pub(super) fn is_gone(clause: &str) -> bool {
    let read = normalize_words(&as_read(clause));
    read.contains("no longer") || read.split(' ').any(|w| GONE.contains(&w))
}

/// Whether `note` says that a revision changed nothing.
pub(super) fn is_no_change(note: &str) -> bool {
    let read = normalize_words(&as_read(note));
    let words: Vec<&str> = read.split(' ').collect();
    matches!(words[0], "none" | "nothing" | "no")
        || words.windows(2).any(|w| matches!(w[0], "no" | "nothing" | "not") && w[1].starts_with("chang"))
}

/// Whether the numbers in `clause` are an aim, a guess or a limit: `estimated 5 ms`,
/// `Target: under 5 ms`. A target is also what a model is compiled for
/// (`the CPU target runs at 5 ms`).
pub(super) fn is_aim(clause: &str) -> bool {
    let read = normalize_words(&as_read(clause));
    let words: Vec<&str> = read.split(' ').collect();
    let of_a_number = |i: usize| {
        let next = words.get(i + 1).copied().unwrap_or_default();
        i == 0
            || next.is_empty() && matches!(words[i - 1], "a" | "our" | "the")
            || words[i + 1..].iter().take(2).any(|w| is_metric_token(w))
            || matches!(
                next,
                "latency" | "throughput" | "speed" | "time" | "is" | "of" | "under" | "below" | "p50" | "p99"
            )
    };
    words.iter().enumerate().any(|(i, w)| AIMS.contains(w) || matches!(*w, "target" | "targets") && of_a_number(i))
}

/// The clauses of `text` that say something is there. A clause that denies
/// something is left out. One that only points back (`It is not yet run.`)
/// takes the clauses before it along.
pub(super) fn stated_clauses(text: &str) -> Vec<&str> {
    let mut kept = Vec::new();
    for clause in split_clauses(text) {
        if !is_denied(clause) {
            kept.push(clause);
        } else if points_back(clause) {
            kept.clear();
        }
    }
    kept
}

/// Whether `clause` is about the text before it: it opens with a word like
/// `this`, and names no other set, device or file.
fn points_back(clause: &str) -> bool {
    let read = as_read(clause).to_ascii_lowercase();
    let first = normalize_words(&read);
    SAID_BEFORE.contains(&first.split(' ').next().unwrap_or_default())
        && !first.split(' ').any(|w| w == "other")
        && find_hardware_device(&read).is_none()
        && !read.contains("gpu")
        && !read.contains(".json")
}

/// `text` as a reader sees it: without comments, tags, link targets and the
/// marks of emphasis and code, and with its character references read. A
/// comment that never closes is text.
pub(super) fn as_read(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        let plain = (Some(c), c.len_utf8());
        let (read, len) = match c {
            '<' => hidden_len(rest).map_or(plain, |len| (None, len)),
            ']' => link_target_len(rest).map_or(plain, |len| (None, len)),
            '&' => character_reference(rest).unwrap_or(plain),
            '_' if in_a_word(&out, rest) => plain,
            '*' | '_' | '~' | '`' | '\\' | '\u{ad}' | '\u{200b}'..='\u{200d}' | '\u{2060}' | '\u{feff}' => {
                (None, c.len_utf8())
            }
            _ => plain,
        };
        out.extend(read);
        rest = &rest[len..];
    }
    out
}

/// Whether the underscore that `rest` starts with joins the word before it to
/// more of the word, as in `span_f1`.
fn in_a_word(before: &str, rest: &str) -> bool {
    before.ends_with(char::is_alphanumeric) && rest[1..].starts_with(char::is_alphanumeric)
}

/// The length of the comment or tag that `s`, a `<`, opens with.
fn hidden_len(s: &str) -> Option<usize> {
    if let Some(comment) = s.strip_prefix("<!--") {
        return comment.find("-->").map(|end| end + 7);
    }
    let is_tag = s[1..].starts_with(|c: char| c.is_ascii_alphabetic() || c == '/');
    is_tag.then(|| s.find('>')).flatten().map(|end| end + 1)
}

/// The length of the `](target)` or `][name]` that `s`, a `]`, opens with.
fn link_target_len(s: &str) -> Option<usize> {
    let close = match s.as_bytes().get(1)? {
        b'(' => ')',
        b'[' => ']',
        _ => return None,
    };
    s[2..].find(close).map(|end| end + 3)
}

/// The character that the reference `s` opens with stands for (`&nbsp;`,
/// `&#110;`, `&#x6e;`), and its length.
fn character_reference(s: &str) -> Option<(Option<char>, usize)> {
    let (name, _) = s[1..].split_once(';')?;
    let code = match name.strip_prefix('#') {
        Some(number) => match number.strip_prefix(['x', 'X']) {
            Some(hex) => u32::from_str_radix(hex, 16).ok()?,
            None => number.parse().ok()?,
        },
        None if name == "nbsp" => u32::from(' '),
        None => return None,
    };
    Some((Some(char::from_u32(code)?), name.len() + 2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_reads_without_its_marks() {
        for (text, want) in [
            ("does **not** _enumerate_", "does not enumerate"),
            ("_a span_f1_ of __0.9__", "a span_f1 of 0.9"),
            ("does <!-- x\n --> not", "does  not"),
            ("a <!-- open", "a <!-- open"),
            ("un<b>con</b>firmed, 3 < 5", "unconfirmed, 3 < 5"),
            ("[does not](https://e.org/a_b) list [it][ref] [x]", "[does not list [it [x]"),
            ("a&nbsp;b &#110;&#x6F;t &amp; c", "a b not &amp; c"),
            ("source\\ is ~~un~~con\u{ad}firmed \u{2019}", "source is unconfirmed \u{2019}"),
        ] {
            assert_eq!(as_read(text), want, "{text}");
        }
    }

    #[test]
    fn a_denial_needs_something_it_denies() {
        for denied in [
            "p50 5 ms on CPU (planned)",
            "The gate.json file is not shipped",
            "It has **not** yet been run",
            "It hasn't been measured",
            "It hasn\u{2019}t been measured",
            "to be measured on CUDA",
            "will be released with v2",
            "no evaluation receipt",
            "Receipt: none",
            "Without gate.json",
            "p50 on CPU: N/A",
            "Runs have yet to show it",
            "p50 5 ms: to be confirmed",
            "~~p50 5 ms on CPU~~",
        ] {
            assert!(is_denied(denied), "{denied}");
        }
        for stated in [
            "p50 1.8 ms on CPU, not counting tokenization",
            "1200 rows/s on CUDA with no batching",
            "1200 rows/s on CUDA with no loss of accuracy",
            "span_f1 0.91 with no fine-tuning on the test set",
            "2026-05-01: fixed the tokenizer to be lossless",
            "none",
            "no",
            "Knot tests: annotated",
        ] {
            assert!(!is_denied(stated), "{stated}");
        }
    }

    #[test]
    fn a_clause_that_points_back_takes_the_text_before_it_along() {
        for (text, want) in [
            ("p50 5 ms on CPU. This is not yet run.", vec![]),
            ("p50 5 ms on CPU; not measured. p50 6 ms on CUDA", vec!["p50 6 ms on CUDA"]),
            ("p50 5 ms on CPU. This was not run on Metal.", vec!["p50 5 ms on CPU"]),
            ("span_f1 0.91; not tested on other sets", vec!["span_f1 0.91"]),
            ("p50 5 ms on CPU. No GPU run was recorded.", vec!["p50 5 ms on CPU"]),
        ] {
            assert_eq!(stated_clauses(text), want, "{text}");
        }
    }

    #[test]
    fn an_aim_is_told_from_a_compiled_target() {
        for aim in [
            "Target: under 5 ms on CPU",
            "The target latency on CPU, 5 ms",
            "5 ms on CPU is our target",
            "CoNLL-2003 target span_f1 0.91",
            "Estimated 5 ms on CPU",
            "It should run in 5 ms on CPU",
            "a CPU timeout of 5 ms",
        ] {
            assert!(is_aim(aim), "{aim}");
        }
        for run in ["The CPU target runs at 5 ms", "Compiled target artifact: model.hef at 1450 rows/s on Hailo-8"] {
            assert!(!is_aim(run), "{run}");
        }
    }
}
