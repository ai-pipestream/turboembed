//! The rows of a `# turbo-vocabulary 1` artifact, as `LearnVocabulary`
//! writes it (docs/grpc-vocabulary.md): the format line, `#` metadata
//! lines, the column line, then one row of seven tab separated fields per
//! term or n-gram. Anything else is refused with its line number, so a
//! damaged artifact never loads as a smaller vocabulary. Every reader of
//! the artifact (the spellchecker, the pipeline binding, training) reads
//! it through [`rows`], so they accept and refuse the same files.

/// The first line of every artifact.
const FORMAT_LINE: &str = "# turbo-vocabulary 1";

/// The column line that ends the metadata.
const COLUMNS: &str = "term\tkind\ttf\tdf\tidf\tpmi\tseed";

/// Fields per row, one per column.
const FIELDS: usize = 7;

/// What a row counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// One word as the tokenizer cut it.
    Term,
    /// Words joined by spaces.
    Ngram,
}

/// The fields of a row the spellchecker uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row<'a> {
    /// The term or the n-gram's words, as written.
    pub term: &'a str,
    /// What the row counts.
    pub kind: Kind,
    /// The corpus count; 0 for a seed the corpus never has.
    pub tf: u64,
}

/// Every row of `text`, in file order, or the first line that breaks the
/// format, named by its number.
///
/// # Errors
///
/// The text is not a `# turbo-vocabulary 1` artifact as the learner writes
/// it: no format line first, no column line, a row without seven fields,
/// an unknown kind, a term of white space alone, a one-word n-gram, a `tf`
/// that is not a whole number, or a stray carriage return.
pub fn rows(text: &str) -> Result<Vec<Row<'_>>, String> {
    // `lines` takes LF and CRLF ends; a CR anywhere else is refused.
    let mut lines = text.lines().enumerate().map(|(i, l)| {
        let n = i + 1;
        if l.contains('\r') {
            Err(format!("line {n}: a carriage return that does not end the line"))
        } else {
            Ok((n, l))
        }
    });
    match lines.next().transpose()? {
        Some((_, FORMAT_LINE)) => {}
        _ => return Err(format!("line 1: expected {FORMAT_LINE:?}")),
    }
    // Metadata until the column line; after it a `#` starts a term.
    loop {
        match lines.next().transpose()? {
            Some((_, COLUMNS)) => break,
            Some((_, l)) if l.starts_with('#') => {}
            Some((n, _)) => return Err(format!("line {n}: expected a `#` line or the column line {COLUMNS:?}")),
            None => return Err(format!("no column line {COLUMNS:?}")),
        }
    }
    let mut out = Vec::new();
    for line in lines {
        let (n, line) = line?;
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
    // Words are the pieces between spaces. A word may hold other white
    // space the tokenizer keeps inside it (U+202F in `10 000`), but each
    // must hold something else too; an n-gram needs two or more.
    let mut words = term.split(' ').filter(|w| !w.is_empty()).peekable();
    if words.peek().is_none() || words.clone().any(|w| w.chars().all(char::is_whitespace)) {
        return Err(format!("{term:?} {} has a piece that is no word", fields[1]));
    }
    if kind == Kind::Ngram && words.count() < 2 {
        return Err(format!("{term:?} ngram is not two or more words"));
    }
    let tf = fields[2]
        .parse::<u64>()
        .ok()
        .filter(|_| fields[2].bytes().all(|b| b.is_ascii_digit()))
        .ok_or_else(|| format!("tf {:?} is not a whole number", fields[2]))?;
    Ok(Row { term, kind, tf })
}

#[cfg(test)]
#[path = "vocabulary_tests.rs"]
mod tests;
