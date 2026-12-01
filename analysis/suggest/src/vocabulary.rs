//! The rows of a `# turbo-vocabulary 1` artifact. The format line is followed
//! by `#` metadata lines, the column line, and seven tab-separated fields
//! per term or n-gram. All consumers validate rows through [`each`],
//! directly or through [`rows`]. Bindings also require at least one row.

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
    /// The term or n-gram with Unicode whitespace trimmed from both ends.
    /// Internal whitespace is preserved.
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
    let mut at = At { start: 0, cuts: Cuts::NONE };
    // Space, tab, LF and CR are all at or below a space, and most bytes
    // are above it, so eight bytes at a time are tested for one and only
    // the bytes found are read.
    let mut words = bytes.chunks_exact(8);
    for (w, word) in words.by_ref().enumerate() {
        let mut word_bytes = [0; 8];
        word_bytes.copy_from_slice(word);
        let mut low = low_bytes(u64::from_le_bytes(word_bytes));
        while low != 0 {
            at.byte(bytes, w * 8 + (low.trailing_zeros() / 8) as usize, &mut lines, &mut f)?;
            low &= low - 1;
        }
    }
    for i in bytes.len() - words.remainder().len()..bytes.len() {
        if bytes[i] <= b' ' {
            at.byte(bytes, i, &mut lines, &mut f)?;
        }
    }
    if at.start < bytes.len() {
        lines.take(at.start, bytes.len(), at.cuts, &mut f)?;
    }
    match lines.head {
        Head::Rows => Ok(()),
        Head::Format => Err(format!("line 1: expected {FORMAT_LINE:?}")),
        Head::Metadata => Err(format!("no column line {COLUMNS:?}")),
    }
}

/// The high bit of each byte of `word` that is at or below a space, and no
/// other bit. Each byte is tested on its own, so no carry crosses bytes.
fn low_bytes(word: u64) -> u64 {
    const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    const HIGH: u64 = 0x8080_8080_8080_8080;
    // A byte below 0x80 gains its high bit when 0x5f is added exactly when
    // it is above a space (0x21 + 0x5f = 0x80); a byte at 0x80 or above
    // has it already.
    !(((word & LOW) + (LOW - 0x2020_2020_2020_2020)) | word) & HIGH
}

/// The start of the line being read and its cuts so far.
struct At {
    start: usize,
    cuts: Cuts,
}

impl At {
    /// Reads byte `i`, one at or below a space.
    #[inline(always)]
    fn byte<'a>(
        &mut self,
        bytes: &[u8],
        i: usize,
        lines: &mut Lines<'a>,
        f: &mut impl FnMut(Row<'a>),
    ) -> Result<(), String> {
        let cuts = &mut self.cuts;
        match bytes[i] {
            // The LF of a CRLF already read.
            b'\n' if i < self.start => {}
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
            b @ (b'\n' | b'\r') => {
                let crlf = b == b'\r';
                if crlf && bytes.get(i + 1) != Some(&b'\n') {
                    return Err(format!("line {}: a carriage return that does not end the line", lines.n + 1));
                }
                lines.take(self.start, i, *cuts, f)?;
                (self.start, self.cuts) = (i + 1 + usize::from(crlf), Cuts::NONE);
            }
            _ => {}
        }
        Ok(())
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
    // The tabs are ASCII, so the fields after the term are compared as
    // bytes, and cut as text only for a message.
    let (term, bytes) = (&line[..tabs[0]], line.as_bytes());
    let field = |k: usize| &line[tabs[k] + 1..tabs[k + 1]];
    let kind = match &bytes[tabs[0] + 1..tabs[1]] {
        b"term" => Kind::Term,
        b"ngram" => Kind::Ngram,
        _ => return Err(format!("kind {:?}, expected \"term\" or \"ngram\"", field(0))),
    };
    // A term that starts with a visible ASCII character, each of whose
    // spaces does too, holds a word more than it has spaces.
    let plain = plain && term.bytes().next().is_some_and(visible);
    // White space at either end is rare: a term that starts on a visible
    // ASCII character has none to trim there, and none at its end if it
    // ends on one too.
    let trimmed = match term.bytes().next_back() {
        Some(b) if plain && visible(b) => term,
        _ if plain => term.trim_end(),
        _ => term.trim(),
    };
    let count = if plain { Some(spaces + 1) } else { words(trimmed) };
    let Some(count) = count else {
        return Err(format!("{term:?} {} has a piece that is no word", field(0)));
    };
    if kind == Kind::Ngram && count < 2 {
        return Err(format!("{term:?} ngram is not two or more words"));
    }
    let tf = whole(&bytes[tabs[1] + 1..tabs[2]]).ok_or_else(|| format!("tf {:?} is not a whole number", field(1)))?;
    Ok(Row { term: trimmed, kind, tf })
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
#[inline]
fn whole(field: &[u8]) -> Option<u64> {
    let digit = |b: u8| Some(b.wrapping_sub(b'0')).filter(|d| *d < 10).map(u64::from);
    if field.is_empty() {
        return None;
    }
    if field.len() > 19 {
        return field.iter().try_fold(0u64, |n, &b| n.checked_mul(10)?.checked_add(digit(b)?));
    }
    // Nineteen digits always fit a u64: no step can overflow.
    let mut n = 0;
    for &b in field {
        n = n * 10 + digit(b)?;
    }
    Some(n)
}

#[cfg(test)]
#[path = "vocabulary_tests.rs"]
mod tests;
