//! Zero-regex text scanners for metric clauses, digests, links, hardware
//! units, and stripping rendered score sections.

use super::{SCORE_MARKER_END, SCORE_MARKER_START};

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

/// Removes any rendered `Card Quality Score` marker block or heading section
/// from `markdown` so re-scoring a rendered Hugging Face card is idempotent.
pub fn strip_rendered_score_section(markdown: &str) -> String {
    let without_markers = strip_marker_blocks(markdown);
    let mut out = String::with_capacity(without_markers.len());
    let mut fence: Option<(u8, usize)> = None;
    let mut skipping_level: Option<usize> = None;

    for line in without_markers.split_inclusive('\n') {
        let trimmed = line.trim_end_matches(['\r', '\n']);
        update_fence(&mut fence, trimmed);
        if fence.is_none()
            && let Some((level, title)) = parse_atx_heading(trimmed)
        {
            if is_score_heading(title) {
                skipping_level = Some(level);
                continue;
            }
            if let Some(active) = skipping_level
                && level <= active
            {
                skipping_level = None;
            }
        }
        if skipping_level.is_none() {
            out.push_str(line);
        }
    }
    out
}

fn strip_marker_blocks(markdown: &str) -> String {
    let mut out = String::with_capacity(markdown.len());
    let mut rest = markdown;
    while let Some(start) = rest.find(SCORE_MARKER_START) {
        out.push_str(&rest[..start]);
        let after_start = &rest[start + SCORE_MARKER_START.len()..];
        match after_start.find(SCORE_MARKER_END) {
            Some(end) => {
                rest = &after_start[end + SCORE_MARKER_END.len()..];
                if let Some(stripped) = rest.strip_prefix("\r\n") {
                    rest = stripped;
                } else if let Some(stripped) = rest.strip_prefix('\n') {
                    rest = stripped;
                }
            }
            None => return out,
        }
    }
    out.push_str(rest);
    out
}

pub(super) fn update_fence(fence: &mut Option<(u8, usize)>, line: &str) {
    let trimmed = line.trim_start_matches(' ');
    if line.len() - trimmed.len() > 3 {
        return;
    }
    let bytes = trimmed.as_bytes();
    let Some(&ch @ (b'`' | b'~')) = bytes.first() else {
        return;
    };
    let count = bytes.iter().take_while(|&&b| b == ch).count();
    if count < 3 {
        return;
    }
    match *fence {
        None => *fence = Some((ch, count)),
        Some((open_ch, open_count)) if open_ch == ch && count >= open_count && trimmed[count..].trim().is_empty() => {
            *fence = None;
        }
        Some(_) => {}
    }
}

pub(super) fn parse_atx_heading(line: &str) -> Option<(usize, &str)> {
    let trimmed = line.trim_start_matches(' ');
    if line.len() - trimmed.len() > 3 {
        return None;
    }
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let rest = &trimmed[hashes..];
    if !rest.is_empty() && !rest.starts_with([' ', '\t']) {
        return None;
    }
    let title = rest.trim().trim_end_matches('#').trim();
    Some((hashes, title))
}

fn is_score_heading(title: &str) -> bool {
    let norm = normalize_words(title);
    matches!(norm.as_str(), "card quality score" | "zoo card quality score" | "quality score")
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
    for clause in split_clauses(text) {
        let words: Vec<&str> = clause
            .split(|c: char| c.is_whitespace() || matches!(c, ',' | '(' | ')' | '[' | ']' | '|'))
            .filter(|w| !w.is_empty())
            .collect();
        for (i, raw_word) in words.iter().enumerate() {
            let word = raw_word.trim_matches([':', '=', '`', '*', '"', '\'']);
            if !is_metric_token(word) || has_negation_before(&words[..i]) {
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

fn split_clauses(text: &str) -> Vec<&str> {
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

fn has_negation_before(prefix: &[&str]) -> bool {
    let start = prefix.len().saturating_sub(4);
    prefix[start..].iter().any(|w| {
        let lower = w.trim_matches(|c: char| !c.is_ascii_alphabetic()).to_ascii_lowercase();
        matches!(lower.as_str(), "no" | "not" | "without" | "none" | "missing" | "unmeasured" | "tbd" | "todo")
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

pub(super) fn is_metric_token(raw: &str) -> bool {
    let base = raw.trim_matches(|c: char| matches!(c, '`' | '*' | ':' | '=' | '(' | ')'));
    let lower = base.to_ascii_lowercase();
    if let Some((stem, k)) = lower.split_once('@') {
        return !k.is_empty()
            && k.bytes().all(|b| b.is_ascii_digit())
            && matches!(stem, "ndcg" | "mrr" | "recall" | "precision" | "map" | "hit" | "hits" | "p" | "r");
    }
    matches!(
        lower.as_str(),
        "f1" | "span_f1"
            | "conll_f1"
            | "macro_f1"
            | "micro_f1"
            | "entity_f1"
            | "token_f1"
            | "f1-score"
            | "accuracy"
            | "acc"
            | "las"
            | "uas"
            | "ndcg"
            | "mrr"
            | "map"
            | "recall"
            | "precision"
            | "spearman"
            | "pearson"
            | "roc_auc"
            | "auroc"
            | "pr_auc"
            | "average_precision"
            | "brier"
            | "exact_match"
            | "wer"
            | "cer"
            | "bleu"
            | "rouge_l"
    )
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
