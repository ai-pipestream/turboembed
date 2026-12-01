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
    /// The term or the n-gram's words, without white space at its ends
    /// (a learner before #2752 could leave U+202F after a word); white
    /// space inside it stays, as in `10 000`.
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
    let mut out = Vec::new();
    each(text, |r| out.push(r))?;
    Ok(out)
}

/// Hands every row of `text` to `f`, in file order, for a reader that
/// keeps only some of each row and need not hold them all first. A row
/// after the first broken line never reaches `f`; the rows before it do.
///
/// # Errors
///
/// As [`rows`].
pub fn each<'a>(text: &'a str, mut f: impl FnMut(Row<'a>)) -> Result<(), String> {
    let bytes = text.as_bytes();
    let mut lines = Lines { text, n: 0, head: Head::Format };
    // One pass over the bytes. Most are none of space, tab, LF and CR,
    // which are all at or below a space, so one compare passes them.
    let (mut start, mut cuts) = (0, Cuts::NONE);
    for (i, &b) in bytes.iter().enumerate() {
        if b > b' ' {
            continue;
        }
        match b {
            // The LF of a CRLF already read.
            b'\n' if i < start => {}
            // A space in the first field, where a term's words part.
            b' ' if cuts.count == 0 => {
                cuts.spaces += 1;
                cuts.plain &= bytes.get(i + 1).is_some_and(|b| visible(*b));
            }
            b'\t' => {
                if let Some(t) = cuts.tabs.get_mut(cuts.count) {
                    *t = i;
                }
                cuts.count += 1;
            }
            b'\n' | b'\r' => {
                let crlf = b == b'\r';
                if crlf && bytes.get(i + 1) != Some(&b'\n') {
                    return Err(format!("line {}: a carriage return that does not end the line", lines.n + 1));
                }
                lines.take(start, i, cuts, &mut f)?;
                (start, cuts) = (i + 1 + usize::from(crlf), Cuts::NONE);
            }
            _ => {}
        }
    }
    if start < bytes.len() {
        lines.take(start, bytes.len(), cuts, &mut f)?;
    }
    match lines.head {
        Head::Rows => Ok(()),
        Head::Format => Err(format!("line 1: expected {FORMAT_LINE:?}")),
        Head::Metadata => Err(format!("no column line {COLUMNS:?}")),
    }
}

/// Where a line's fields part, found as its bytes are read: the first
/// tabs, how many tabs, the spaces in the first field, and whether each
/// of those spaces comes before a visible ASCII character.
#[derive(Clone, Copy)]
struct Cuts {
    tabs: [usize; 3],
    count: usize,
    spaces: usize,
    plain: bool,
}

impl Cuts {
    const NONE: Cuts = Cuts { tabs: [0; 3], count: 0, spaces: 0, plain: true };
}

/// A visible ASCII character: no space, no control.
fn visible(b: u8) -> bool {
    b > b' ' && b < 0x7f
}

/// Which line an artifact's reader looks for next.
enum Head {
    /// The format line, first.
    Format,
    /// A `#` line or the column line.
    Metadata,
    /// Rows, after the column line; a `#` here starts a term.
    Rows,
}

/// The lines read so far: `n` is the number of the last.
struct Lines<'a> {
    text: &'a str,
    n: usize,
    head: Head,
}

impl<'a> Lines<'a> {
    /// Reads the line from `start` to `end`, cut at `cuts`.
    fn take(&mut self, start: usize, end: usize, mut cuts: Cuts, f: &mut impl FnMut(Row<'a>)) -> Result<(), String> {
        self.n += 1;
        let (n, line) = (self.n, &self.text[start..end]);
        match self.head {
            Head::Rows if line.is_empty() => {}
            Head::Rows => {
                for (k, t) in cuts.tabs.iter_mut().enumerate() {
                    *t = if k < cuts.count { *t - start } else { line.len() };
                }
                f(row(line, cuts).map_err(|e| format!("line {n}: {e}"))?);
            }
            Head::Format if line == FORMAT_LINE => self.head = Head::Metadata,
            Head::Format => return Err(format!("line 1: expected {FORMAT_LINE:?}")),
            Head::Metadata if line == COLUMNS => self.head = Head::Rows,
            Head::Metadata if line.starts_with('#') => {}
            Head::Metadata => return Err(format!("line {n}: expected a `#` line or the column line {COLUMNS:?}")),
        }
        Ok(())
    }
}

fn row(line: &str, cuts: Cuts) -> Result<Row<'_>, String> {
    // The fields are read straight from the line: a vocabulary has a row
    // per term, so no row allocates.
    let Cuts { tabs, count, spaces, plain } = cuts;
    if count + 1 != FIELDS {
        return Err(format!("{} fields, expected {FIELDS}", count + 1));
    }
    let (term, kind_field, tf) = (&line[..tabs[0]], &line[tabs[0] + 1..tabs[1]], &line[tabs[1] + 1..tabs[2]]);
    let kind = match kind_field {
        "term" => Kind::Term,
        "ngram" => Kind::Ngram,
        other => return Err(format!("kind {other:?}, expected \"term\" or \"ngram\"")),
    };
    // A term that starts with a visible ASCII character, each of whose
    // spaces does too, holds a word more than it has spaces.
    let plain = plain && term.bytes().next().is_some_and(visible);
    let count = if plain { Some(spaces + 1) } else { words(term) };
    let Some(count) = count else {
        return Err(format!("{term:?} {kind_field} has a piece that is no word"));
    };
    if kind == Kind::Ngram && count < 2 {
        return Err(format!("{term:?} ngram is not two or more words"));
    }
    let tf = whole(tf).ok_or_else(|| format!("tf {tf:?} is not a whole number"))?;
    Ok(Row { term: term.trim(), kind, tf })
}

/// How many words `term` holds, or `None` when it holds none or a piece
/// that is no word. Words are the pieces between spaces. A word may hold
/// other white space the tokenizer keeps inside it (U+202F in `10 000`),
/// but each must hold something else too.
fn words(term: &str) -> Option<usize> {
    // Most pieces start with a visible ASCII character and so are words:
    // one pass counts them, and only a term with another piece is read
    // piece by piece.
    let (mut count, mut gap, mut other) = (0, true, false);
    for &b in term.as_bytes() {
        let space = b == b' ';
        if gap && !space {
            count += 1;
            other |= b <= b' ' || b >= 0x7f;
        }
        gap = space;
    }
    if other {
        let is_word = |piece: &str| !piece.chars().all(char::is_whitespace);
        let mut pieces = term.split(' ').filter(|p| !p.is_empty());
        if !pieces.all(is_word) {
            return None;
        }
    }
    (count > 0).then_some(count)
}

/// `field` as a whole number of ASCII digits that fits a `u64`, with no
/// sign or white space.
fn whole(field: &str) -> Option<u64> {
    if field.is_empty() {
        return None;
    }
    field.bytes().try_fold(0u64, |n, b| {
        let d = b.checked_sub(b'0').filter(|d| *d < 10)?;
        n.checked_mul(10)?.checked_add(u64::from(d))
    })
}

#[cfg(test)]
#[path = "vocabulary_tests.rs"]
mod tests;
