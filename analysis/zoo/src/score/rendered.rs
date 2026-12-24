//! The parts of a rendered card that a later scoring reads back: the block
//! markers around text copied from the index, and the lines that name
//! evidence from the bundle's own files.

use std::fmt;

use crate::index::MANIFEST;
use crate::index::RelPath;

/// Start marker around card text copied from the index entry.
pub(super) const INDEX_MARKER_START: &str = "<!-- turbo-zoo:index:start -->";
/// End marker around card text copied from the index entry.
pub(super) const INDEX_MARKER_END: &str = "<!-- turbo-zoo:index:end -->";

const REFERENCE_PREFIX: &str = "- Pinned manifest parity reference: ";
const PROVENANCE_PREFIX: &str = "- Manifest head provenance receipt: ";
const GATE_PREFIX: &str = "- Verified evaluation gate receipt: ";
const BACKENDS_PREFIX: &str = "- Declared manifest hardware backends: ";

/// The backend names a bundle manifest gives its artifacts.
const BACKENDS: [&str; 6] = ["cpu", "cuda", "metal", "levelzero", "npu", "hailo"];

/// A line of a rendered card that names evidence read from a verified file
/// of the bundle. [`fmt::Display`] writes it and [`EvidenceLine::parse`]
/// reads back only what it writes, so prose that starts the same way is
/// read as prose.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum EvidenceLine {
    /// The parity reference `manifest.json` names, and its digest there.
    ManifestReference { path: String, sha256: Option<String> },
    /// A head's training provenance in `manifest.json`.
    ManifestProvenance { corpus_sha256: String, commit: String },
    /// The gate in `gate.json` or `card.json`, with its reference's digest.
    GateReceipt { file: String, reference_sha256: String },
    /// The backends the artifacts in `manifest.json` name.
    ManifestBackends(Vec<String>),
}

impl fmt::Display for EvidenceLine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ManifestReference { path, sha256: Some(sha) } => {
                write!(f, "{REFERENCE_PREFIX}`{path}` (sha256 `{sha}`)")
            }
            Self::ManifestReference { path, sha256: None } => write!(f, "{REFERENCE_PREFIX}`{path}`"),
            Self::ManifestProvenance { corpus_sha256, commit } => {
                write!(f, "{PROVENANCE_PREFIX}`{MANIFEST}` (corpus sha256 `{corpus_sha256}`) at commit `{commit}`")
            }
            Self::GateReceipt { file, reference_sha256 } => {
                write!(f, "{GATE_PREFIX}`{file}` (reference sha256 `{reference_sha256}`)")
            }
            Self::ManifestBackends(names) => write!(f, "{BACKENDS_PREFIX}`{}`", names.join(", ")),
        }
    }
}

impl EvidenceLine {
    pub(super) fn parse(line: &str) -> Option<EvidenceLine> {
        let line = line.trim();
        let found = if let Some(rest) = line.strip_prefix(REFERENCE_PREFIX) {
            let (path, rest) = code_span(rest)?;
            let sha256 = match rest.strip_prefix(" (sha256 ") {
                Some(rest) => Some(code_span(rest)?.0.to_owned()),
                None => None,
            };
            Self::ManifestReference { path: path.to_owned(), sha256 }
        } else if let Some(rest) = line.strip_prefix(PROVENANCE_PREFIX) {
            let (_, rest) = code_span(rest)?;
            let (corpus, rest) = code_span(rest.strip_prefix(" (corpus sha256 ")?)?;
            let (commit, _) = code_span(rest.strip_prefix(") at commit ")?)?;
            Self::ManifestProvenance { corpus_sha256: corpus.to_owned(), commit: commit.to_owned() }
        } else if let Some(rest) = line.strip_prefix(GATE_PREFIX) {
            let (file, rest) = code_span(rest)?;
            let (sha, _) = code_span(rest.strip_prefix(" (reference sha256 ")?)?;
            Self::GateReceipt { file: file.to_owned(), reference_sha256: sha.to_owned() }
        } else {
            let (names, _) = code_span(line.strip_prefix(BACKENDS_PREFIX)?)?;
            Self::ManifestBackends(names.split(", ").map(str::to_owned).collect())
        };
        (found.is_valid() && found.to_string() == line).then_some(found)
    }

    fn is_valid(&self) -> bool {
        match self {
            Self::ManifestReference { path, sha256 } => {
                is_reference_path(path) && sha256.as_deref().is_none_or(is_hex64)
            }
            Self::ManifestProvenance { corpus_sha256, commit } => is_hex64(corpus_sha256) && is_commit(commit),
            Self::GateReceipt { file, reference_sha256 } => {
                matches!(file.as_str(), "gate.json" | "card.json") && is_hex64(reference_sha256)
            }
            Self::ManifestBackends(names) => names.iter().all(|n| is_backend_name(n)),
        }
    }
}

/// The text of the code span `s` opens with, and what follows it.
fn code_span(s: &str) -> Option<(&str, &str)> {
    s.strip_prefix('`')?.split_once('`')
}

/// Whether `s` is a file path a bundle manifest can name as its reference.
pub(super) fn is_reference_path(s: &str) -> bool {
    !s.contains(['`', '\n', '\r']) && s.parse::<RelPath>().is_ok()
}

pub(super) fn is_backend_name(s: &str) -> bool {
    BACKENDS.contains(&s)
}

/// Whether `s` is a git commit, full or shortened.
pub(super) fn is_commit(s: &str) -> bool {
    (7..=64).contains(&s.len()) && is_lower_hex(s)
}

pub(super) fn is_hex64(s: &str) -> bool {
    s.len() == 64 && is_lower_hex(s)
}

fn is_lower_hex(s: &str) -> bool {
    s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Text of the index entry as one line of a card: its line breaks become
/// spaces, and it can hold no HTML comment, so it cannot end the block it
/// is written in.
pub(super) fn index_text(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ").replace("<!--", "&lt;!--")
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHA: &str = "76fac774d60210b9279a47ebcb565e12e2b353897f560afa4806e43771e8a3b6";

    #[test]
    fn evidence_lines_read_back_as_written() {
        for line in [
            EvidenceLine::ManifestReference { path: "reference/r.safetensors".into(), sha256: Some(SHA.into()) },
            EvidenceLine::ManifestReference { path: "reference/r.safetensors".into(), sha256: None },
            EvidenceLine::ManifestProvenance { corpus_sha256: SHA.into(), commit: "a3f73995".into() },
            EvidenceLine::GateReceipt { file: "gate.json".into(), reference_sha256: SHA.into() },
            EvidenceLine::ManifestBackends(vec!["cuda".into(), "cpu".into()]),
        ] {
            assert_eq!(EvidenceLine::parse(&line.to_string()), Some(line));
        }
    }

    #[test]
    fn prose_behind_an_evidence_prefix_is_no_evidence() {
        for line in [
            "- Pinned manifest parity reference: no evaluation receipt".to_owned(),
            "- Pinned manifest parity reference: `../up.safetensors`".to_owned(),
            "- Pinned manifest parity reference: `r.safetensors` (sha256 `deadbeef`)".to_owned(),
            format!("- Pinned manifest parity reference: `r.safetensors` (sha256 `{SHA}`) is missing"),
            "- Manifest head provenance receipt: no receipt commit deadbeef".to_owned(),
            format!("- Manifest head provenance receipt: `manifest.json` (corpus sha256 `{SHA}`) at commit `none`"),
            format!("- Verified evaluation gate receipt: `other.json` (reference sha256 `{SHA}`)"),
            "- Declared manifest hardware backends: no hardware".to_owned(),
            "- Declared manifest hardware backends: `no hardware`".to_owned(),
            "- Declared manifest hardware backends: ``".to_owned(),
        ] {
            assert_eq!(EvidenceLine::parse(&line), None, "{line}");
        }
    }

    #[test]
    fn index_text_stays_on_one_line_and_holds_no_comment() {
        assert_eq!(
            index_text("a\n\nb <!-- turbo-zoo:index:end --> < 5 ms"),
            "a b &lt;!-- turbo-zoo:index:end --> < 5 ms"
        );
    }
}
