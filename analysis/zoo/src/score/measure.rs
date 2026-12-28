//! The devices a card names, and the numbers it gives for them.

use super::text::{contains_token_phrase, has_iso_date};

pub(super) fn find_hardware_device(lower: &str) -> Option<&'static str> {
    const DEVICES: &[(&str, &str)] = &[
        ("rtx ", "NVIDIA RTX GPU"),
        ("cuda", "CUDA"),
        ("levelzero", "Level Zero"),
        ("level zero", "Level Zero"),
        ("metal", "Metal"),
        ("hailo-10h", "Hailo-10H"),
        ("hailo10h", "Hailo-10H"),
        ("hailo-8l", "Hailo-8L"),
        ("hailo8l", "Hailo-8L"),
        ("hailo-8", "Hailo-8"),
        ("hailo8", "Hailo-8"),
        ("hailo", "Hailo"),
        ("ai boost", "Intel NPU"),
        ("npu", "NPU"),
        ("openvino", "OpenVINO NPU"),
        ("apple m", "Apple Silicon"),
        ("xeon", "Intel Xeon CPU"),
        ("epyc", "AMD EPYC CPU"),
        ("aarch64", "aarch64 CPU"),
        ("x86_64", "x86_64 CPU"),
        ("cpu", "CPU"),
    ];
    for &(needle, label) in DEVICES {
        let hit = if needle.ends_with(' ') { lower.contains(needle) } else { contains_token_phrase(lower, needle) };
        if hit {
            return Some(label);
        }
    }
    None
}

/// The units and names of a measured number, each with its label.
const UNITS: &[(&str, &str)] = &[
    ("rows_per_second", "rows/s"),
    ("rows/s", "rows/s"),
    ("words_per_s", "words/s"),
    ("words/s", "words/s"),
    ("tokens/s", "tokens/s"),
    ("tok/s", "tokens/s"),
    ("docs/s", "docs/s"),
    ("samples/s", "samples/s"),
    ("sentences/s", "sentences/s"),
    ("qps", "qps"),
    ("p50_ms", "p50 latency"),
    ("p99_ms", "p99 latency"),
    ("mean_ms", "mean latency"),
    ("p50", "p50 latency"),
    ("p99", "p99 latency"),
    ("min_cosine", "device conformance cosine"),
    ("max_abs_diff", "device conformance max_abs_diff"),
];

/// What `lower` gives a measured number of. The number has to stand with its
/// unit: before it (`5 ms`, `5ms`, `1,200 rows/s`), or behind its name
/// (`p50: 1.8`, `p50_ms=1.8`). Any other number is one of something else, as
/// in `the p50 on a Xeon Gold 6338 is in section 4`.
pub(super) fn find_hardware_measurement(lower: &str) -> Option<&'static str> {
    let words = measure_words(lower);
    let named = UNITS.iter().find(|&&(unit, _)| {
        words.iter().enumerate().any(|(i, word)| {
            names_unit(word, unit) && (number_before(&words, i, unit) || number_behind(&words, i))
                || attached_unit(word).is_some_and(|attached| names_unit(attached, unit))
        })
    });
    named.map(|&(_, label)| label).or_else(|| {
        let is_ms = |word: &str| word == "ms" || word.starts_with("ms/");
        let timed = |(i, word): (usize, &&str)| {
            is_ms(word) && number_before(&words, i, "ms") || attached_unit(word).is_some_and(is_ms)
        };
        words.iter().enumerate().any(timed).then_some("latency ms")
    })
}

/// The unit that `lower`, a table's column header or caption, gives for the
/// numbers in the table: `p50`, `rows/s`, `CPU ms a pass`.
pub(super) fn find_hardware_unit(lower: &str) -> Option<&'static str> {
    let words = measure_words(lower);
    let named = UNITS.iter().find(|&&(unit, _)| words.iter().any(|word| names_unit(word, unit)));
    named.map(|&(_, label)| label).or_else(|| words.contains(&"ms").then_some("latency ms"))
}

/// Whether `cell` of a table opens with a number that can be a measured one.
pub(super) fn opens_with_quantity(cell: &str) -> bool {
    measure_words(cell).first().is_some_and(|word| is_quantity(word))
}

/// The words of `lower`, and between them the marks that part a number from
/// a unit: `,`, `;`, `:`, `(`, `[` and `|`.
fn measure_words(lower: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for piece in lower.split(|c: char| c.is_whitespace() || "`*=\"'~<>)]".contains(c)) {
        for part in piece.split_inclusive([';', ':', '(', '[', '|']) {
            let (word, mark) = match part.char_indices().next_back() {
                Some((at, ';' | ':' | '(' | '[' | '|')) => part.split_at(at),
                _ => (part, ""),
            };
            let bare = word.trim_end_matches([',', '.', '!', '?']);
            let comma = if bare.len() < word.len() { &word[bare.len()..=bare.len()] } else { "" };
            out.extend([bare, comma, mark].into_iter().filter(|part| !part.is_empty()));
        }
    }
    out
}

fn names_unit(word: &str, unit: &str) -> bool {
    contains_token_phrase(word, unit)
        || unit.ends_with("/s")
            && ["ec", "econd"].iter().any(|end| contains_token_phrase(word, &format!("{unit}{end}")))
}

/// Whether `word` is a number that can be a measured one: `1.8`, `1,200`,
/// `3.1e-5`, `1.8/3.2`, `12k`. A date is none.
fn is_quantity(word: &str) -> bool {
    let word = word.strip_suffix(['k', 'm', 'x']).unwrap_or(word);
    word.starts_with(|c: char| c.is_ascii_digit())
        && word.ends_with(|c: char| c.is_ascii_digit())
        && word.bytes().all(|b| b.is_ascii_digit() || b".,/e+-".contains(&b))
        && !has_iso_date(word)
}

/// The unit written on to a number, as `ms` in `5ms`.
fn attached_unit(word: &str) -> Option<&str> {
    let unit = word.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.' || c == ',');
    (unit.len() < word.len() && unit.starts_with(|c: char| c.is_ascii_alphabetic())).then_some(unit)
}

/// Whether the word before the unit at `i` is its number. A name such as
/// `p50` has its number behind it, so one before it counts only where the
/// text starts: in `the RTX 4080 p50` it is another thing's.
fn number_before(words: &[&str], i: usize, unit: &str) -> bool {
    let is_name = !(unit == "ms" || unit == "qps" || unit.contains("/s") || unit.contains("_per_"));
    let mut at = i;
    while at > 0 && matches!(words[at - 1], "|" | "million" | "thousand" | "k") {
        at -= 1;
    }
    at > 0 && is_quantity(words[at - 1]) && (!is_name || at == 1)
}

/// Whether a number stands right behind the name of a unit at `i`.
fn number_behind(words: &[&str], i: usize) -> bool {
    let between = |word: &&&str| matches!(**word, ":" | "|" | "(" | "is" | "was" | "of" | "latency");
    words[i + 1..]
        .iter()
        .find(|word| !between(word))
        .is_some_and(|word| is_quantity(word) || attached_unit(word).is_some_and(|unit| unit == "ms"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_measurement_needs_a_number_and_a_whole_unit() {
        for measured in [
            "p50 1.8 ms on cpu",
            "1,200 rows/s",
            "62818 docs/sec",
            "9 tokens/second",
            "p50_ms=1.8",
            "\"min_cosine\": 0.99",
            "max_abs_diff 3.1e-5",
            "5ms",
        ] {
            assert!(find_hardware_measurement(measured).is_some(), "{measured}");
        }
        for named in [
            "the p50 on cpu is in the paper",
            "p99 on an rtx 4080",
            "p50 on x86_64, 2026-05-01",
            "see docs/setup.md for the 4 cpu options",
            "8 msgs of ms marco on cpu",
        ] {
            assert_eq!(find_hardware_measurement(named), None, "{named}");
        }
    }
}
