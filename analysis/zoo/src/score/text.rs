//! Zero-regex text scanners for metric clauses, digests, links, and hardware
//! units.

use super::said::{as_read, is_aim, stated_clauses};

/// Quantitative evaluation metric paired with a named benchmark, corpus, or split.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetricFinding {
    pub head: Option<String>,
    pub eval_name: String,
    pub split: Option<String>,
    pub metric: String,
    pub value: String,
    pub baseline: Option<String>,
}

impl MetricFinding {
    /// Short human-readable summary for score explanations.
    pub fn summary(&self) -> String {
        let mut out = String::new();
        if let Some(head) = &self.head {
            out.push_str(head);
            out.push(' ');
        }
        if let Some(split) = &self.split
            && !self.eval_name.eq_ignore_ascii_case(split)
            && !self.eval_name.to_ascii_lowercase().starts_with(&format!("{} ", split.to_ascii_lowercase()))
        {
            out.push_str(split);
            out.push(' ');
        }
        out.push_str(&self.metric);
        out.push(' ');
        out.push_str(&self.value);
        if let Some(base) = &self.baseline {
            out.push_str(" vs baseline ");
            out.push_str(base);
        }
        out.push_str(" on ");
        out.push_str(&self.eval_name);
        out
    }
}

pub(super) fn normalize_words(s: &str) -> String {
    let mut out = String::new();
    for word in s.split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| !w.is_empty()) {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&word.to_ascii_lowercase());
    }
    out
}

/// Parses `turbo-train-head assemble` attribution segments of the form
/// `... (<head>): <split> <metric> <score> (baseline <base>, <corpus_id>)`.
pub fn parse_assembled_attribution_metrics(text: &str) -> Vec<MetricFinding> {
    let mut out = Vec::new();
    for segment in text.split('|') {
        let Some((left, right)) = segment.rsplit_once("): ") else {
            continue;
        };
        let head = left.rsplit_once('(').map(|(_, h)| h.trim()).filter(|h| is_identifier_token(h));
        let tokens: Vec<&str> = right.split_whitespace().collect();
        if tokens.len() < 3 {
            continue;
        }
        let (split, metric, val) = (tokens[0], tokens[1], tokens[2]);
        if !is_split_token(split) || !is_metric_token(metric) || !is_metric_number(val) {
            continue;
        }
        let mut baseline = None;
        let mut eval_name = split.to_owned();
        if let Some(paren_start) = right.find("(baseline ") {
            let tail = &right[paren_start + "(baseline ".len()..];
            if let Some(paren_end) = tail.find(')') {
                let inside = &tail[..paren_end];
                if let Some((base_raw, corpus_raw)) = inside.split_once(',') {
                    let base = base_raw.trim();
                    let corpus = corpus_raw.trim();
                    if is_metric_number(base) {
                        baseline = Some(base.to_owned());
                    }
                    if !corpus.is_empty() {
                        eval_name = corpus.to_owned();
                    }
                }
            }
        }
        out.push(MetricFinding {
            head: head.map(str::to_owned),
            eval_name,
            split: Some(split.to_owned()),
            metric: metric.to_owned(),
            value: val.to_owned(),
            baseline,
        });
    }
    out
}

/// Scans prose for a recognized metric token followed by a valid numeric value
/// and checks whether an evaluation dataset, benchmark, or held-out split is named.
pub(super) fn scan_prose_metric(text: &str, known_datasets: &[&str]) -> (Option<MetricFinding>, bool) {
    let assembled = parse_assembled_attribution_metrics(text);
    if let Some(first) = assembled.into_iter().next() {
        return (Some(first), false);
    }
    let eval_hint = find_named_eval(text, known_datasets);
    let mut unpaired = false;
    for clause in stated_clauses(text).into_iter().filter(|clause| !is_aim(clause)) {
        let words: Vec<&str> = clause
            .split(|c: char| c.is_whitespace() || matches!(c, ',' | '(' | ')' | '[' | ']' | '|'))
            .filter(|w| !w.is_empty())
            .collect();
        for (i, raw_word) in words.iter().enumerate() {
            let word = raw_word.trim_matches([':', '=', '`', '*', '"', '\'']);
            if !is_metric_token(word) || has_denial_before(&words[..i]) {
                continue;
            }
            let Some(value) = find_following_value(raw_word, &words[i + 1..]) else {
                continue;
            };
            let local_eval = find_named_eval(clause, known_datasets).or_else(|| eval_hint.clone());
            if let Some(eval_name) = local_eval {
                return (
                    Some(MetricFinding {
                        head: None,
                        eval_name,
                        split: None,
                        metric: word.to_owned(),
                        value,
                        baseline: None,
                    }),
                    false,
                );
            }
            unpaired = true;
        }
    }
    (None, unpaired)
}

pub(super) fn split_clauses(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let boundary =
            b == b'\n' || b == b';' || (b == b'.' && bytes.get(i + 1).is_none_or(|next| next.is_ascii_whitespace()));
        if boundary {
            let piece = text[start..i].trim();
            if !piece.is_empty() {
                out.push(piece);
            }
            start = i + 1;
        }
    }
    if start < text.len() {
        let tail = text[start..].trim();
        if !tail.is_empty() {
            out.push(tail);
        }
    }
    out
}

fn find_following_value(current_raw: &str, rest: &[&str]) -> Option<String> {
    if let Some((_, rhs)) = current_raw.split_once(['=', ':']) {
        let clean = clean_number_token(rhs);
        if is_metric_number(clean) {
            return Some(clean.to_owned());
        }
    }
    for (idx, &tok) in rest.iter().take(4).enumerate() {
        let stripped = tok.trim_matches(['`', '*', '"', '\'']);
        if idx < 3 && matches!(stripped.to_ascii_lowercase().as_str(), "is" | "of" | "at" | "=" | ":" | "score") {
            continue;
        }
        let clean = clean_number_token(stripped);
        if is_metric_number(clean) {
            return Some(clean.to_owned());
        }
        break;
    }
    None
}

fn has_denial_before(prefix: &[&str]) -> bool {
    let start = prefix.len().saturating_sub(4);
    prefix[start..].iter().any(|w| {
        let lower = w.trim_matches(|c: char| !c.is_ascii_alphabetic()).to_ascii_lowercase();
        matches!(lower.as_str(), "no" | "not" | "without" | "none" | "missing")
    })
}

pub(super) fn find_named_eval(text: &str, known_datasets: &[&str]) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    for &ds in known_datasets {
        let trimmed = ds.trim();
        if !trimmed.is_empty() && lower.contains(&trimmed.to_ascii_lowercase()) {
            return Some(trimmed.to_owned());
        }
    }
    const BENCHMARKS: &[(&str, &str)] = &[
        ("beir", "BEIR"),
        ("mteb", "MTEB"),
        ("ms marco", "MS MARCO"),
        ("msmarco", "MS MARCO"),
        ("squad 2.0", "SQuAD 2.0"),
        ("squad", "SQuAD"),
        ("wnut-17", "WNUT-17"),
        ("wnut17", "WNUT-17"),
        ("wnut 2017", "WNUT-17"),
        ("litbank", "LitBank"),
        ("masc 3.0.0", "MASC 3.0.0"),
        ("masc-pos", "masc-pos"),
        ("nemotron-pii", "Nemotron-PII"),
        ("ud_english-ewt", "UD_English-EWT"),
        ("english web treebank", "UD_English-EWT"),
        ("ancora", "UD AnCora"),
        ("goemotions", "GoEmotions"),
        ("civil comments", "Civil Comments"),
        ("snli", "SNLI"),
        ("multinli", "MultiNLI"),
        ("multi_nli", "MultiNLI"),
        ("redocred", "Re-DocRED"),
        ("re-docred", "Re-DocRED"),
        ("conll-2003", "CoNLL-2003"),
        ("ontonotes", "OntoNotes"),
        ("tatoeba", "Tatoeba"),
        ("flores", "FLORES"),
        ("scifact", "SciFact"),
        ("fiqa", "FiQA"),
        ("nfcorpus", "NFCorpus"),
        ("trec-covid", "TREC-COVID"),
        ("held-out", "held-out split"),
        ("test split", "test split"),
        ("dev split", "dev split"),
        ("validation split", "validation split"),
    ];
    for &(needle, canonical) in BENCHMARKS {
        if contains_token_phrase(&lower, needle) {
            return Some(canonical.to_owned());
        }
    }
    None
}

pub(super) fn contains_token_phrase(haystack_lower: &str, needle_lower: &str) -> bool {
    let bytes = haystack_lower.as_bytes();
    for (at, _) in haystack_lower.match_indices(needle_lower) {
        let before_ok = at == 0 || !bytes[at - 1].is_ascii_alphanumeric();
        let end = at + needle_lower.len();
        let after_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if before_ok && after_ok {
            return true;
        }
    }
    false
}

/// The metric names a card can name, as docs/zoo.md lists them.
const METRICS: [&str; 31] = [
    "accuracy",
    "acc",
    "f1",
    "f1-score",
    "f_measure",
    "span_f1",
    "entity_f1",
    "token_f1",
    "conll_f1",
    "macro_f1",
    "micro_f1",
    "las",
    "uas",
    "ndcg",
    "mrr",
    "map",
    "recall",
    "precision",
    "average_precision",
    "spearman",
    "pearson",
    "roc_auc",
    "auroc",
    "pr_auc",
    "brier",
    "exact_match",
    "gate_score",
    "wer",
    "cer",
    "bleu",
    "rouge_l",
];
/// The metric names that take a cutoff, as in `ndcg@10`.
const METRICS_AT_K: [&str; 9] = ["ndcg", "mrr", "recall", "precision", "map", "hit", "hits", "p", "r"];

pub(super) fn is_metric_token(raw: &str) -> bool {
    let base = raw.trim_matches(|c: char| matches!(c, '`' | '*' | ':' | '=' | '(' | ')'));
    let lower = base.to_ascii_lowercase();
    match lower.split_once('@') {
        Some((stem, k)) => !k.is_empty() && k.bytes().all(|b| b.is_ascii_digit()) && METRICS_AT_K.contains(&stem),
        None => METRICS.contains(&lower.as_str()),
    }
}

pub(super) fn is_metric_number(raw: &str) -> bool {
    let clean = clean_number_token(raw);
    if clean.is_empty() {
        return false;
    }
    let (num_part, is_pct) = match clean.strip_suffix('%') {
        Some(n) => (n, true),
        None => (clean, false),
    };
    if !is_pct && !num_part.contains('.') {
        return false;
    }
    if num_part.bytes().filter(|&b| b == b'.').count() > 1 {
        return false;
    }
    let Ok(val) = num_part.parse::<f64>() else {
        return false;
    };
    val.is_finite() && (0.0..=100.0).contains(&val)
}

pub(super) fn clean_number_token(raw: &str) -> &str {
    raw.trim_matches(|c: char| matches!(c, '`' | '*' | ',' | ';' | ')' | '(' | '[' | ']' | '"' | '\''))
        .trim_end_matches('.')
}

fn is_split_token(s: &str) -> bool {
    matches!(s.to_ascii_lowercase().as_str(), "test" | "dev" | "val" | "validation" | "held-out" | "held_out" | "eval")
}

fn is_identifier_token(s: &str) -> bool {
    !s.is_empty() && s.len() <= 64 && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

/// Checks whether `text` contains a 40-hex git commit, a 64-hex SHA-256 digest,
/// or a commit/sha256 label followed by at least 8 lowercase hex characters.
pub(super) fn contains_pinned_digest(text: &str) -> bool {
    let words: Vec<&str> = text.split(|c: char| !c.is_ascii_hexdigit()).filter(|w| !w.is_empty()).collect();
    if words.iter().any(|w| matches!(w.len(), 40 | 64) && w.bytes().all(|b| !b.is_ascii_uppercase())) {
        return true;
    }
    let lower = text.to_ascii_lowercase();
    for marker in ["sha256:", "sha256 ", "sha-256 ", "commit ", "commit:"] {
        for (at, _) in lower.match_indices(marker) {
            let tail = lower[at + marker.len()..].trim_start_matches(['`', ' ', '"', '\'']);
            let hex_len = tail.bytes().take_while(|b| b.is_ascii_hexdigit()).count();
            if hex_len >= 8 {
                return true;
            }
        }
    }
    false
}

/// The code spans, link targets, and URLs and JSON or tensor files written
/// out in `line`. Each is a part of `line`.
pub(super) fn extract_paths_and_urls(line: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for piece in line.split('`').skip(1).step_by(2) {
        if !piece.trim().is_empty() {
            out.push(piece.trim());
        }
    }
    let mut rest = line;
    while let Some(at) = rest.find("](") {
        let after = &rest[at + 2..];
        let Some(end) = after.find([')', ' ', '\t']) else {
            break;
        };
        let target = after[..end].trim_matches(['<', '>']);
        if !target.is_empty() {
            out.push(target);
        }
        rest = &after[end..];
    }
    for word in line.split_whitespace() {
        let clean = word.trim_matches(['(', ')', '[', ']', '<', '>', '"', '\'', ',', ';']);
        if clean.starts_with("https://") || clean.ends_with(".json") || clean.ends_with(".safetensors") {
            out.push(clean);
        }
    }
    out
}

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

pub(super) fn find_hardware_measurement(lower: &str) -> Option<&'static str> {
    if !has_quantity(lower) {
        return None;
    }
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
    let has_unit = |unit: &str| {
        contains_token_phrase(lower, unit)
            || unit.ends_with("/s")
                && ["ec", "econd"].iter().any(|end| contains_token_phrase(lower, &format!("{unit}{end}")))
    };
    let named = UNITS.iter().find(|&&(unit, _)| has_unit(unit)).map(|&(_, label)| label);
    named.or_else(|| has_milliseconds(lower).then_some("latency ms"))
}

/// Whether `lower` gives a number that can be a measured one: `1.8`,
/// `5ms`, `3.1e-5`. A date, a word that holds digits (`p50`, `x86_64`) and
/// the number of a product or a version (`rtx 4080`, `version 2`) are none.
fn has_quantity(lower: &str) -> bool {
    const NUMBERED: [&str; 14] = [
        "rtx", "gtx", "tesla", "ryzen", "xeon", "epyc", "ultra", "core", "arc", "nano", "version", "release",
        "revision", "table",
    ];
    let words = lower.split(|c: char| c.is_whitespace() || "|()[]`*=:;\"'".contains(c));
    let mut before = "";
    for word in words.map(|w| w.trim_matches(|c: char| !c.is_ascii_alphanumeric())).filter(|w| !w.is_empty()) {
        let rest = word.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.' || c == ',');
        let counts = rest.len() < word.len()
            && (rest.bytes().all(|b| b.is_ascii_alphabetic() || b == b'/') || word.parse::<f64>().is_ok());
        if counts && !NUMBERED.contains(&before) {
            return true;
        }
        before = word;
    }
    false
}

/// Whether `lower` gives a time in milliseconds: `ms` as a word after a
/// number (`12 ms`, `3.5ms`). `MS MARCO` and `8 msgs` name no time.
fn has_milliseconds(lower: &str) -> bool {
    let bytes = lower.as_bytes();
    lower.match_indices("ms").any(|(at, _)| {
        let number = lower[..at].strip_suffix(' ').unwrap_or(&lower[..at]);
        number.ends_with(|c: char| c.is_ascii_digit()) && !bytes.get(at + 2).is_some_and(u8::is_ascii_alphanumeric)
    })
}

/// Whether `text` says its training or source data is not fully known. A
/// phrase counts as a reader sees it: across a line break, in a quote, and
/// with marks of emphasis, a comment or a link inside it. Text in a comment
/// counts too.
pub(super) fn has_incomplete_data_caveat(text: &str) -> bool {
    const CAVEATS: [&str; 3] = ["does not enumerate", "source is unconfirmed", "states no source"];
    let quote_mark = |c: char| c == '>' || c.is_whitespace();
    let notes_one = |text: &str| {
        let words = text.lines().flat_map(|line| line.trim_start_matches(quote_mark).split_whitespace());
        let line = words.collect::<Vec<_>>().join(" ").to_ascii_lowercase();
        CAVEATS.iter().any(|caveat| line.contains(caveat))
    };
    notes_one(text) || notes_one(&as_read(text))
}

/// Whether `text` names a version by its number: `v1.2`, `version 2`.
pub(super) fn names_version(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    let words: Vec<&str> =
        lower.split(|c: char| !c.is_ascii_alphanumeric() && c != '.').filter(|w| !w.is_empty()).collect();
    let numbered = |w: &str| w.starts_with(|c: char| c.is_ascii_digit());
    words.iter().any(|w| w.strip_prefix('v').is_some_and(numbered))
        || words.windows(2).any(|w| matches!(w[0], "version" | "revision" | "release" | "rev") && numbered(w[1]))
}

pub(super) fn has_iso_date(s: &str) -> bool {
    s.as_bytes().windows(10).any(|w| {
        w[4] == b'-'
            && w[7] == b'-'
            && w[0..4].iter().all(u8::is_ascii_digit)
            && w[5..7].iter().all(u8::is_ascii_digit)
            && w[8..10].iter().all(u8::is_ascii_digit)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The names in backticks in the brackets after `before` in docs/zoo.md.
    fn documented(before: &str) -> Vec<&'static str> {
        let docs = include_str!("../../../../docs/zoo.md");
        let (_, list) = docs.split_once(before).unwrap();
        list.split(')').next().unwrap().split('`').skip(1).step_by(2).collect()
    }

    #[test]
    fn the_docs_list_every_metric_name_and_unit_the_code_reads() {
        let at_k: Vec<String> = METRICS_AT_K.iter().map(|stem| format!("{stem}@k")).collect();
        let metrics: Vec<&str> = METRICS.iter().copied().chain(at_k.iter().map(String::as_str)).collect();
        assert_eq!(documented("quantitative evaluation metric ("), metrics);
        for name in metrics {
            assert!(is_metric_token(&name.replace("@k", "@10")), "{name}");
        }
        for before in ["paired with latency (", "`mean_ms`), throughput (", "`qps`), device conformance ("] {
            for unit in documented(before) {
                assert!(find_hardware_measurement(&format!("5 {unit}")).is_some(), "{unit}");
            }
        }
    }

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
