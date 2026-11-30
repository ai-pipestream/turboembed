//! The rows of a `# turbo-vocabulary 1` artifact, as `LearnVocabulary`
//! writes it (docs/grpc-vocabulary.md): the format line, `#` metadata
//! lines, the column line, then one row of seven tab separated fields per
//! term or n-gram. Anything else is refused with its line number, so a
//! damaged artifact never loads as a smaller vocabulary.

/// The first line of every artifact.
const FORMAT_LINE: &str = "# turbo-vocabulary 1";

/// The column line that ends the metadata.
const COLUMNS: &str = "term\tkind\ttf\tdf\tidf\tpmi\tseed";

/// Fields per row, one per column.
const FIELDS: usize = 7;

/// What a row counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// One word.
    Term,
    /// Two or more words joined by single spaces.
    Ngram,
}

/// The fields of a row the spellchecker uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Row<'a> {
    pub(crate) term: &'a str,
    pub(crate) kind: Kind,
    /// The corpus count; 0 for a seed the corpus never has.
    pub(crate) tf: u64,
}

/// Every row of `text`, in file order.
pub(crate) fn rows(text: &str) -> Result<Vec<Row<'_>>, String> {
    // `lines` takes LF and CRLF ends; a CR anywhere else is refused.
    let mut lines = text.lines().enumerate().map(|(i, l)| (i + 1, l));
    if let Some((n, _)) = text.lines().enumerate().find(|(_, l)| l.contains('\r')) {
        return Err(format!("line {}: a carriage return that does not end the line", n + 1));
    }
    match lines.next() {
        Some((_, FORMAT_LINE)) => {}
        _ => return Err(format!("line 1: expected {FORMAT_LINE:?}")),
    }
    // Metadata until the column line; after it a `#` starts a term.
    loop {
        match lines.next() {
            Some((_, COLUMNS)) => break,
            Some((_, l)) if l.starts_with('#') => {}
            Some((n, _)) => return Err(format!("line {n}: expected a `#` line or the column line {COLUMNS:?}")),
            None => return Err(format!("no column line {COLUMNS:?}")),
        }
    }
    let mut out = Vec::new();
    for (n, line) in lines {
        if line.is_empty() {
            continue;
        }
        out.push(row(line).map_err(|e| format!("line {n}: {e}"))?);
    }
    Ok(out)
}

fn row(line: &str) -> Result<Row<'_>, String> {
    let fields: Vec<&str> = line.split('\t').collect();
    if fields.len() != FIELDS {
        return Err(format!("{} fields, expected {FIELDS}", fields.len()));
    }
    let term = fields[0];
    let kind = match fields[1] {
        "term" => Kind::Term,
        "ngram" => Kind::Ngram,
        other => return Err(format!("kind {other:?}, expected \"term\" or \"ngram\"")),
    };
    let words = term.split(' ');
    let shaped = match kind {
        Kind::Term => is_word(term),
        Kind::Ngram => words.clone().count() >= 2 && words.into_iter().all(is_word),
    };
    if !shaped {
        let want = if kind == Kind::Term { "one word" } else { "two or more words joined by single spaces" };
        return Err(format!("{:?} {} is not {want}", term, fields[1]));
    }
    let tf = fields[2]
        .parse::<u64>()
        .ok()
        .filter(|_| fields[2].bytes().all(|b| b.is_ascii_digit()))
        .ok_or_else(|| format!("tf {:?} is not a whole number", fields[2]))?;
    Ok(Row { term, kind, tf })
}

/// A non-empty word with no white space in it.
fn is_word(w: &str) -> bool {
    !w.is_empty() && !w.chars().any(char::is_whitespace)
}

#[cfg(test)]
#[path = "vocabulary_tests.rs"]
mod tests;
