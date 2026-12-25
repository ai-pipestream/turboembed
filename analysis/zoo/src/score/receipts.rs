//! Links to evaluation receipts in a card's text, and the digests that pin
//! them.

use super::markdown::ParsedCard;
use super::said::is_gone;
use super::text::{contains_pinned_digest, extract_paths_and_urls};

/// An evaluation receipt a card links.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ReceiptLink {
    pub target: String,
    /// Whether a digest or commit stands with the link.
    pub pinned: bool,
}

/// Reads the receipts that `text`, a clause or a table row, links.
pub(super) fn scan_receipt_references(text: &str, card: &mut ParsedCard) {
    if is_gone(text) {
        return;
    }
    for (file, about) in files_and_their_text(text) {
        if !is_eval_receipt_target(file) {
            continue;
        }
        let pinned = contains_pinned_digest(about);
        match card.receipt_links.iter_mut().find(|link| link.target == file) {
            Some(link) => link.pinned |= pinned,
            None => card.receipt_links.push(ReceiptLink { target: file.to_owned(), pinned }),
        }
    }
}

/// The files `text` names, in order, each with the text about it: what
/// stands from its name to the next file's. What stands before the first
/// name is about the first file.
fn files_and_their_text(text: &str) -> Vec<(&str, &str)> {
    let start = |part: &str| part.as_ptr() as usize - text.as_ptr() as usize;
    let mut files: Vec<&str> = extract_paths_and_urls(text).into_iter().filter(|part| names_a_file(part)).collect();
    files.sort_by_key(|file| (start(file), std::cmp::Reverse(file.len())));
    files.dedup_by(|file, before| start(file) < start(before) + before.len());
    let from = |i: usize| if i == 0 { 0 } else { start(files[i]) };
    (0..files.len())
        .map(|i| (files[i], &text[from(i)..files.get(i + 1).map_or(text.len(), |next| start(next))]))
        .collect()
}

/// Whether `part`, a path or link, ends in a file name with an extension.
fn names_a_file(part: &str) -> bool {
    let path = part.split(['?', '#']).next().unwrap_or(part);
    let name = path.rsplit('/').next().unwrap_or(path);
    !part.contains("](")
        && !part.contains(char::is_whitespace)
        && name.rsplit_once('.').is_some_and(|(_, extension)| {
            extension.starts_with(|c: char| c.is_ascii_alphabetic())
                && extension.bytes().all(|b| b.is_ascii_alphanumeric())
        })
}

fn is_eval_receipt_target(token: &str) -> bool {
    let path = token.split(['?', '#']).next().unwrap_or(token);
    let lower = path.to_ascii_lowercase();
    if ["receipt.json", "gate.json", "card.json", "summary.json", "reference.safetensors"]
        .iter()
        .any(|name| lower.ends_with(name))
    {
        return true;
    }
    (lower.contains("records/") && lower.ends_with(".json") && !lower.contains("benchmarks/records/"))
        || (lower.starts_with("https://")
            && lower.ends_with(".json")
            && ["/records/", "receipt", "gate", "eval"].iter().any(|part| lower.contains(part)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_digest_belongs_to_the_file_it_stands_with() {
        for (text, pinned) in [
            ("`a/gate.json` at commit `deadbeef12`", true),
            ("commit deadbeef12 of a/gate.json", true),
            ("[gate](a/gate.json) (sha256 `deadbeef12`)", true),
            ("| a/gate.json | commit deadbeef12 |", true),
            ("a/gate.json, model.safetensors (sha256 deadbeef12)", false),
            ("model.safetensors (sha256 deadbeef12), a/gate.json", false),
            ("`a/gate.json`", false),
            ("`score --out b/gate.json` writes a/gate.json", false),
        ] {
            let mut card = ParsedCard::default();
            scan_receipt_references(text, &mut card);
            assert_eq!(card.receipt_links, [ReceiptLink { target: "a/gate.json".into(), pinned }], "{text}");
        }
    }
}
