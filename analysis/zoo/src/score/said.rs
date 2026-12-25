//! What a card's text says is there, as against what it says is absent,
//! planned or only aimed at.
//!
//! The rules are word lists, not a reading of the language. They err on the
//! side of no points: a clause that denies anything a score part is about
//! is no evidence for any part.

use super::measure::{find_hardware_device, find_hardware_measurement};
use super::text::{is_metric_number, is_metric_token, normalize_words, split_clauses};
use super::visible::{as_read, comments, link_titles};
use super::words::{AIMS, DENIES, GONE, LABELS, SAID_BEFORE, UNDONE, UNDONE_PAIRS, is_action};

/// The parts of `read` between commas, colons, brackets and dashes.
fn parts(read: &str) -> impl Iterator<Item = &str> {
    read.split(|c: char| ",:;()[]!?|\u{2013}\u{2014}".contains(c))
}

/// The parts of `text`, in words. `pending-token` is one word, and says
/// nothing of what is pending.
fn phrases(text: &str) -> Vec<String> {
    parts(&as_read(text)).map(words_of).filter(|phrase| !phrase.is_empty()).collect()
}

fn words_of(part: &str) -> String {
    let word = |word: &str| match word.split_once('-') {
        Some((first, rest)) if rest.starts_with(char::is_alphabetic) && UNDONE.contains(&&*first.to_lowercase()) => {
            normalize_words(&word.replace('-', ""))
        }
        _ => normalize_words(word),
    };
    part.split_whitespace().map(word).filter(|word| !word.is_empty()).collect::<Vec<_>>().join(" ")
}

/// Whether `text`, a clause or a table cell, says that something is absent
/// or still to come: `planned`, `not yet run`, `no receipt`, `will be
/// measured`, `receipt: none`. Text that is struck out is absent too, and so
/// is what the title of a link denies.
pub(super) fn is_denied(text: &str) -> bool {
    let phrases = phrases(text);
    let words = phrases.iter().map(|phrase| phrase.split(' ').count()).sum::<usize>();
    let denied: Vec<&String> =
        phrases.iter().enumerate().filter(|&(i, phrase)| is_denied_phrase(phrase, i > 0)).map(|(_, p)| p).collect();
    text.contains("~~")
        || !denied.is_empty() && !are_about_other_devices(&denied, text)
        || words > 1 && phrases.last().is_some_and(|last| last.split(' ').next_back() == Some("none"))
        || link_titles(text).into_iter().any(is_denied)
        || comments(text).any(is_denied)
}

/// Whether each of `denied` denies a run on a device other than one that
/// `text` gives a number for: `5 ms on CPU, not measured on CUDA`.
fn are_about_other_devices(denied: &[&String], text: &str) -> bool {
    let read = as_read(text).to_ascii_lowercase();
    let mut runs: Vec<&str> = parts(&read)
        .filter(|part| find_hardware_measurement(part).is_some())
        .filter_map(find_hardware_device)
        .collect();
    runs.sort_unstable();
    runs.dedup();
    denied.iter().all(|phrase| {
        find_hardware_measurement(phrase).is_none()
            && find_hardware_device(phrase).is_some_and(|device| runs.iter().any(|run| *run != device))
    })
}

/// `follows` tells whether `phrase` has another before it in its clause.
fn is_denied_phrase(phrase: &str, follows: bool) -> bool {
    let words: Vec<&str> = phrase.split(' ').collect();
    // `up from 0.89 in the unreleased v1` is about what came before.
    if follows && matches!(words.as_slice(), ["up" | "down", "from", ..] | ["compared" | "versus" | "vs", ..]) {
        return false;
    }
    let has_there = words.contains(&"there");
    let before = |i: usize| i.checked_sub(1).map(|i| words[i]).unwrap_or_default();
    let undone = |i: usize| match words[i] {
        // `0 failed` and `no test failed` say that all is well.
        "failed" | "skipped" => {
            !words[..i].iter().any(|w| matches!(*w, "0" | "no" | "none" | "zero" | "never" | "not"))
        }
        "planned" | "scheduled" => before(i) != "as",
        word if LABELS.contains(&word) => {
            i == 0
                || i + 1 == words.len()
                || words.len() <= 3
                || matches!(words.get(i + 1), Some(&("number" | "numbers" | "value" | "values" | "figure" | "figures")))
        }
        word => UNDONE.contains(&word),
    };
    let denies = |i: usize| {
        let word = words[i];
        if !DENIES.contains(&word) && !(word == "be" && before(i) == "to") {
            return false;
        }
        // `not a hardware limit` is about no record, and `no run was
        // slower than` is about all of them.
        let is_said = |w: &&str| is_action(w) && !(word == "not" && w.starts_with("hardware"));
        let compares = matches!(word, "no" | "none")
            && !has_there
            && words[i + 1..].iter().take(5).any(|w| matches!(*w, "than" | "exceeded" | "exceeds" | "above" | "over"));
        // `without a GPU present` and `with no GPU present` are about the run.
        let is_setup = word == "without" || word == "no" && before(i) == "with";
        let is_said = |w: &&str| is_said(w) && !(is_setup && *w == "present");
        let own = words[i + 1..].iter().take_while(|w| word != "without" || !matches!(**w, "we" | "it" | "the"));
        !compares && own.take(4).any(is_said)
    };
    (0..words.len()).any(|i| undone(i) || denies(i))
        || words.windows(2).any(|w| UNDONE_PAIRS.iter().any(|pair| pair == w))
        || matches!(words.as_slice(), ["example" | "examples" | "future"])
        || words.last() == Some(&"coming")
        || matches!(words.as_slice(), [.., "not", "yet" | "out"] | [.., "in", "progress"])
        // `source is unconfirmed` is the caveat, which has a rule of its own.
        || words.contains(&"unconfirmed") && !words.contains(&"source")
}

/// Whether `text` says that something is absent or still to come and names
/// nothing it says so of: `Planned, not yet run.`, `This is not shipped:`.
pub(super) fn is_status(text: &str) -> bool {
    const PLAIN: [&str; 45] = [
        "this",
        "that",
        "it",
        "these",
        "those",
        "they",
        "all",
        "both",
        "the",
        "following",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "has",
        "have",
        "had",
        "to",
        "will",
        "still",
        "currently",
        "only",
        "and",
        "or",
        "but",
        "so",
        "far",
        "numbers",
        "number",
        "status",
        "below",
        "above",
        "in",
        "of",
        "s",
        "t",
        "yet",
        "as",
        "now",
        "any",
        "a",
        "an",
    ];
    let phrases = phrases(text);
    let mut words = phrases.iter().flat_map(|phrase| phrase.split(' ')).filter(|word| !word.is_empty());
    let known = |word: &str| {
        // The number of a list item is no word of it.
        let word = if word.len() <= 2 && word.bytes().all(|b| b.is_ascii_digit()) { "a" } else { word };
        PLAIN.contains(&word)
            || UNDONE.contains(&word)
            || LABELS.contains(&word)
            || DENIES.contains(&word)
            || GONE.contains(&word)
            || UNDONE_PAIRS.iter().any(|pair| pair.contains(&word))
            || is_action(word) && !matches!(word, "json" | "p50" | "p99")
    };
    (is_denied(text) || !phrases.is_empty() && is_gone(text)) && words.all(known)
}

/// Whether `clause` says of a whole kind of evidence that there is none
/// (`Hardware: none`, `No hardware records`), rather than of one item. It
/// names the evidence and nothing else: `No special hardware needed` and
/// `No hardware limits` say that nothing is wanting.
pub(super) fn is_none_at_all(clause: &str) -> bool {
    const PLAIN: [&str; 19] = [
        "no", "none", "n", "a", "is", "are", "was", "were", "yet", "so", "far", "at", "all", "of", "number", "numbers",
        "figures", "data", "evidence",
    ];
    // The other names a heading has for a kind of evidence.
    const KINDS: [&str; 5] = ["device", "latency", "throughput", "metric", "eval"];
    let read = normalize_words(&as_read(clause));
    let read = ["there is ", "there are "].iter().find_map(|start| read.strip_prefix(start)).unwrap_or(&read);
    let words: Vec<&str> = read.split(' ').collect();
    let names_evidence =
        |word: &&str| PLAIN.contains(word) || is_action(word) || KINDS.iter().any(|kind| word.starts_with(kind));
    words.len() <= 5
        && words.iter().all(names_evidence)
        && is_denied(clause)
        && (read.starts_with("no ") || read.ends_with(" none") || read.ends_with(" n a"))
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
    let words: Vec<&str> = read.split(' ').collect();
    // `replaces the lost receipt` is about one that is there.
    let replaced = |i: usize| words[..i].iter().rev().take(3).any(|w| w.starts_with("replac"));
    read.contains("no longer")
        || read.contains("left out")
        || (0..words.len()).any(|i| GONE.contains(&words[i]) && !replaced(i))
}

/// Whether `note` says that a revision changed nothing.
pub(super) fn is_no_change(note: &str) -> bool {
    let changes =
        |word: &str| ["chang", "alter", "differ", "new", "updat", "modif"].iter().any(|stem| word.starts_with(stem));
    let denies = |phrase: &str| {
        let words: Vec<&str> = phrase.split(' ').collect();
        let no = |i: usize| matches!(words[i], "no" | "nothing" | "not");
        let is_version = |w: &str| w.strip_prefix('v').is_some_and(|n| n.starts_with(|c: char| c.is_ascii_digit()));
        (0..words.len()).any(|i| {
            no(i) && words[i + 1..].iter().take(3).any(|w| changes(w))
                || words[i] == "no" && words.get(i + 1).is_some_and(|w| is_version(w))
        })
    };
    let same = |phrase: &str| matches!(phrase.split(' ').next(), Some("unchanged" | "identical" | "same"));
    let names_revision = |phrase: &str| phrase.split(' ').all(|w| w.contains(|c: char| c.is_ascii_digit()));
    let phrases = phrases(note);
    let mut said = phrases.iter().filter(|phrase| !names_revision(phrase)).peekable();
    phrases.first().is_none_or(|first| matches!(first.split(' ').next(), Some("none" | "nothing" | "no")))
        || phrases.iter().any(|phrase| denies(phrase))
        || said.peek().is_some() && said.all(|phrase| same(phrase))
}

/// Whether the numbers in `clause` are an aim, a guess or a limit: `estimated 5 ms`,
/// `Target: under 5 ms`. A target is also what a model is compiled for
/// (`the CPU target runs at 5 ms`). Behind a measured number, an aim that
/// has a number of its own (`5 ms, down from an estimated 8 ms`) or none at
/// all (`5 ms, which should do`) takes nothing from it.
pub(super) fn is_aim(clause: &str) -> bool {
    let read = as_read(clause).to_ascii_lowercase();
    let runs = read.split(|c: char| !c.is_ascii_alphanumeric()).filter(|word| !word.is_empty());
    let at = |word: &str| word.as_ptr() as usize - read.as_ptr() as usize;
    let words: Vec<&str> = runs.collect();
    let of_a_number = |i: usize| {
        let next = words.get(i + 1).copied().unwrap_or_default();
        i == 0
            || matches!(words[i - 1], "we" | "are" | "were")
            || next.is_empty() && matches!(words[i - 1], "a" | "our" | "the")
            || words[i + 1..].iter().take(2).any(|w| is_metric_token(w))
            || matches!(
                next,
                "latency" | "throughput" | "speed" | "time" | "is" | "of" | "under" | "below" | "p50" | "p99"
            )
    };
    let measured =
        |text: &str| find_hardware_measurement(text).is_some() || text.split_whitespace().any(is_metric_number);
    let is_number = |word: &&str| word.starts_with(|c: char| c.is_ascii_digit()) && word.len() != 4;
    let aside = |i: usize| {
        // Only the words close by, so that a long text is read once.
        let from = at(words[i.saturating_sub(16)]);
        let before = &read[from..at(words[i])];
        let rest = &words[i + 1..];
        let is_modal = matches!(words[i], "should" | "must" | "could" | "might" | "would");
        let phrase = before.rfind([',', '(', ':']).unwrap_or(0);
        i > 0 && words[i - 1] == "as"
            || measured(before) && rest.iter().take(3).any(is_number)
            || measured(&before[..phrase]) && before[phrase..].split(' ').any(|word| is_number(&word))
            || is_modal
                && measured(&before[..phrase])
                && rest.first().is_some_and(|next| *next != "be")
                && !rest.iter().take(16).any(|w| is_action(w) || is_number(w))
    };
    let needed = matches!(words.as_slice(), [.., "is" | "are", "needed" | "required"]);
    let is_aim = |i: usize| {
        AIMS.contains(&words[i])
            || matches!(words[i], "target" | "targets" | "targeting" | "targeted") && of_a_number(i)
    };
    needed || (0..words.len()).any(|i| is_aim(i) && !aside(i))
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
/// `this`, names no other set, device or file, and does not go on to say
/// where or how something was not done (`It was not evaluated on OntoNotes.`).
fn points_back(clause: &str) -> bool {
    let read = as_read(clause).to_ascii_lowercase();
    let first = normalize_words(&read);
    SAID_BEFORE.contains(&first.split(' ').next().unwrap_or_default())
        && !first.split(' ').any(|w| w == "other")
        && !names_a_setting(&first)
        && find_hardware_device(&read).is_none()
        && !read.contains("gpu")
        && !read.contains(".json")
}

/// Whether `words` go on with a setting: `on noisy text`, `with batching`,
/// `after the release`. `In this release` is none, and what is still to be
/// done `after the release` is not done.
fn names_a_setting(words: &str) -> bool {
    const HERE: [&str; 10] =
        ["release", "bundle", "repo", "repository", "practice", "card", "artifact", "version", "now", "model"];
    let words: Vec<&str> = words.split(' ').collect();
    let to_come = words.iter().any(|w| matches!(*w, "will" | "yet" | "be" | "planned" | "pending" | "scheduled"));
    words.iter().enumerate().any(|(i, word)| {
        let next = &words[i + 1..];
        match *word {
            "elsewhere" => true,
            "after" | "before" => !to_come && !next.is_empty(),
            "on" | "with" | "for" | "in" => {
                !next.is_empty() && !next.iter().take(3).any(|w| HERE.contains(w)) && !(to_come && *word == "in")
            }
            _ => false,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
