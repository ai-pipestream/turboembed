//! The documents the streams of `turbo-bench sessions` send: the same on
//! every machine, cut from a text the repository holds.

use std::path::Path;

use turbo::bundle::sha256_hex;

use super::Workload;
use crate::Result;

/// The text the documents are cut from, under the repository.
const SOURCE: &str = "demo/static/samples/texts/alice_in_wonderland.txt";

/// The lines that open and close the book inside the file.
const BOOK: [&str; 2] = ["*** START OF", "*** END OF"];

/// A document is whole paragraphs, in order, up to the first that takes
/// it to this many bytes: long enough for several GLiNER windows.
const DOCUMENT_BYTES: usize = 6000;

/// The documents of `text`: the book between its opening and closing
/// lines, cut at blank lines into paragraphs, and whole paragraphs joined
/// in order until a document has `DOCUMENT_BYTES` bytes. A last piece
/// shorter than that is left out, so every document is long.
fn cut(text: &str) -> Vec<String> {
    let text = text.replace("\r\n", "\n");
    let body = text.find(BOOK[0]).and_then(|at| text[at..].find('\n').map(|line| &text[at + line + 1..]));
    let body = body.map_or(text.as_str(), |b| b.find(BOOK[1]).map_or(b, |end| &b[..end]));
    let mut out = Vec::new();
    let mut document = String::new();
    for paragraph in body.split("\n\n").map(str::trim).filter(|p| !p.is_empty()) {
        if !document.is_empty() {
            document.push_str("\n\n");
        }
        document.push_str(paragraph);
        if document.len() >= DOCUMENT_BYTES {
            out.push(std::mem::take(&mut document));
        }
    }
    out
}

/// The documents the streams send, from the repository at `top`: the
/// same on every machine. With them, what a record says of them.
pub fn documents(top: &Path) -> Result<(Vec<String>, Workload)> {
    let path = top.join(SOURCE);
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let documents = cut(&text);
    if documents.is_empty() {
        return Err(format!("{}: no document of {DOCUMENT_BYTES} bytes", path.display()));
    }
    let workload = Workload {
        source: format!(
            "{SOURCE} between its opening and closing lines: whole paragraphs in order, a document ending with \
             the paragraph that takes it to {DOCUMENT_BYTES} bytes"
        ),
        documents: documents.len() as u64,
        bytes: documents.iter().map(|d| d.len() as u64).sum(),
        sha256: sha256_hex(documents.join("\u{c}").as_bytes()),
    };
    Ok((documents, workload))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn documents_are_whole_paragraphs_of_the_book_and_each_is_long() {
        let paragraph = "word ".repeat(400);
        let text = format!(
            "header\r\n\r\n*** START OF THE BOOK ***\r\n\r\n{paragraph}\r\n\r\n{paragraph}\r\n\r\n{paragraph}\r\n\r\n\
             {paragraph}\r\n\r\nshort tail\r\n\r\n*** END OF THE BOOK ***\r\n\r\nlicence"
        );
        let cut = cut(&text);
        // 2,000 bytes a paragraph: three reach 6,000, the fourth and the
        // tail are a short last piece, left out.
        assert_eq!(cut.len(), 1);
        assert_eq!(cut[0], [paragraph.trim(); 3].join("\n\n"));
        assert!(!cut[0].contains("header") && !cut[0].contains("licence") && !cut[0].contains("START OF"));
        // A text with no opening line is cut whole.
        assert_eq!(super::cut(&[paragraph.as_str(); 3].join("\n\n")).len(), 1);
    }

    #[test]
    fn the_committed_sample_gives_documents() {
        let top = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let (documents, workload) = documents(&top).unwrap();
        assert!(documents.len() >= 16, "{} documents", documents.len());
        assert!(documents.iter().all(|d| d.len() >= DOCUMENT_BYTES && !d.contains("Project Gutenberg")));
        assert_eq!(workload.documents, documents.len() as u64);
        assert_eq!(workload.bytes, documents.iter().map(|d| d.len() as u64).sum::<u64>());
    }
}
