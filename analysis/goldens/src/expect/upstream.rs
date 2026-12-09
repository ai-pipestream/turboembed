//! Differences from the checked in OpenNLP goldens that are intended and
//! wait on OpenNLP (#2479).
//!
//! The port fixes a few OpenNLP behaviours that are open bugs upstream,
//! and the same fixes are being taken to OpenNLP. OpenNLP stays the
//! reference: once a fix is merged and released there, the goldens are
//! made again from it and the two agree. Until then the goldens on disk
//! hold the old output. A check that meets one of these differences
//! waives it by naming its entry here, so the difference neither fails a
//! test nor reads as a divergence to look into.
//!
//! An entry models nothing of OpenNLP. It names the pull request that
//! made the port differ, the checked in goldens that hold the old output
//! and the checks that waive it; `tests/upstream.rs` keeps those names
//! true. To compare exactly again once the fix is released: make the
//! goldens again, delete the entry, and the checks it names stop
//! compiling until their waiver is gone. The steps per entry are on the
//! tracking issue.

/// The issue that tracks every entry until its upstream fix is released.
pub const TRACKING_ISSUE: u32 = 2479;

/// One intended difference from the checked in goldens.
#[derive(Debug, PartialEq, Eq)]
pub struct IntendedDivergence {
    /// The name the waivers print.
    pub id: &'static str,
    /// The pull request that made the port differ.
    pub fix: u32,
    /// What the port does and what the goldens hold instead.
    pub what: &'static str,
    /// The checked in goldens that hold the old output, under the data
    /// directory. Empty when no checked in golden reaches the difference.
    pub goldens: &'static [&'static str],
    /// Where the difference is waived: a file under the repository root
    /// and the function in it that names this entry. Empty when nothing
    /// in the tree compares with those goldens.
    pub waived_by: &'static [(&'static str, &'static str)],
}

impl IntendedDivergence {
    /// What a waiver says of the difference it lets through, so a report
    /// names the entry, its fix and the tracking issue.
    pub fn tag(&self) -> String {
        format!("intended divergence {} (#{}, waits on OpenNLP, #{TRACKING_ISSUE})", self.id, self.fix)
    }
}

/// With `keepNewLines` every line break is a token of its own.
pub const KEEP_EVERY_LINE_BREAK: IntendedDivergence = IntendedDivergence {
    id: "keep-every-line-break",
    fix: 2466,
    what: "with keepNewLines the whitespace and simple tokenizers give every line break (LF, VT, FF, CR, NEL, \
           LS, PS) a token of its own; the goldens have a token for CR and LF only",
    goldens: &[
        "tokenize/simple+keep-new-lines/edge/line-separators.golden",
        "tokenize/whitespace+keep-new-lines/edge/line-separators.golden",
    ],
    waived_by: &[
        ("analysis/fuzz/src/runs/intended.rs", "simple_tags"),
        ("analysis/fuzz/src/runs/tokens_lines.rs", "whitespace_outcome"),
        ("analysis/tokenize/tests/golden.rs", "simple_newlines_unicode"),
        ("analysis/tokenize/tests/golden.rs", "whitespace_newlines"),
    ],
};

/// The simple tokenizer with `keepNewLines` gives a line break its own
/// span wherever it stands.
pub const SIMPLE_KEEP_NEW_LINES: IntendedDivergence = IntendedDivergence {
    id: "simple-keep-new-lines",
    fix: 289,
    what: "the simple tokenizer with keepNewLines gives a CR or LF its own span after blank space and before \
           the first token; the goldens have a one-unit span on the blank space instead, or an \
           IllegalArgumentException",
    goldens: &[
        "tokenize/simple+keep-new-lines/edge/leading-trailing.golden",
        "tokenize/simple+keep-new-lines/edge/whitespace-only.golden",
    ],
    waived_by: &[
        ("analysis/fuzz/src/runs/intended.rs", "simple_tags"),
        ("analysis/fuzz/src/runs/tokens.rs", "check"),
        ("analysis/tokenize/tests/golden.rs", "simple_newlines_unicode"),
    ],
};

/// After an abbreviation jump the maxent tokenizer decides one character
/// into the new token.
pub const ABBREVIATION_JUMP: IntendedDivergence = IntendedDivergence {
    id: "abbreviation-jump",
    fix: 2477,
    what: "after an abbreviation jump the maxent tokenizer takes its next decision one character into the new \
           token, so the remainder comes out once; no span of the tokenizer-abbreviations goldens overlaps \
           another, so none holds a split after a jump, and the run is retired",
    goldens: &[],
    waived_by: &[],
};

/// GIS probabilities stay finite for extreme weights.
pub const GIS_FINITE: IntendedDivergence = IntendedDivergence {
    id: "gis-finite",
    fix: 2463,
    what: "GIS evaluation shifts the sums by their largest before exponentiating, so sums past about 709 in \
           magnitude give finite probabilities; no checked in golden has such sums",
    goldens: &[],
    waived_by: &[],
};

/// `StepSizeDecrease` is a fraction in [0, 1).
pub const STEP_SIZE_DECREASE: IntendedDivergence = IntendedDivergence {
    id: "step-size-decrease",
    fix: 2464,
    what: "the perceptron trainer refuses a StepSizeDecrease outside [0, 1); the training goldens set 0.0 or \
           0.05, which both sides take",
    goldens: &[],
    waived_by: &[],
};

/// `UseSkippedAveraging` sums only its chosen iterations.
pub const SKIPPED_AVERAGING: IntendedDivergence = IntendedDivergence {
    id: "skipped-averaging",
    fix: 2465,
    what: "UseSkippedAveraging sums only iterations 1 to 19 and the perfect squares after them; the one \
           training run with it stops by iteration 6, before the sums differ",
    goldens: &[],
    waived_by: &[],
};

/// `BilouCodec::decode` ends an open span on `start`, `unit`, `other`
/// and at the end.
pub const BILOU_DECODE: IntendedDivergence = IntendedDivergence {
    id: "bilou-decode",
    fix: 2462,
    what: "BilouCodec::decode ends a span still open at a start, unit or other outcome and at the end of the \
           outcomes; the golden drops or replaces such a span in its invalid sequences, and nothing in the \
           tree compares with it",
    goldens: &["codec/bilou/codec/bilou.golden"],
    waived_by: &[],
};

/// Every entry, in the order of the tracking issue.
pub const ALL: [&IntendedDivergence; 7] = [
    &ABBREVIATION_JUMP,
    &KEEP_EVERY_LINE_BREAK,
    &GIS_FINITE,
    &STEP_SIZE_DECREASE,
    &SKIPPED_AVERAGING,
    &BILOU_DECODE,
    &SIMPLE_KEEP_NEW_LINES,
];

/// The ids of the inputs of `run` (`<annotator>/<run>/<set>`) whose
/// goldens `entries` name, sorted and without repeats: the inputs where a
/// test of that run compares with its own expectation, not the golden.
pub fn inputs(run: &str, entries: &[&IntendedDivergence]) -> Vec<&'static str> {
    let mut ids: Vec<&'static str> = entries
        .iter()
        .flat_map(|e| e.goldens)
        .filter_map(|g| g.strip_prefix(run)?.strip_prefix('/')?.strip_suffix(".golden"))
        .filter(|id| !id.contains('/'))
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}
