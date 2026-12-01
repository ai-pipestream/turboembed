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
    let mut lines = Lines { text, n: 0, head: Head::Format, start: 0, cuts: Cuts::NONE };
    // One pass over the bytes. Most are none of space, tab, LF and CR,
    // which are all at or below a space: a block of 64 is tested for
    // such bytes at once, and only those are looked at one by one.
    let (blocks, rest) = bytes.as_chunks::<64>();
    for (k, block) in blocks.iter().enumerate() {
        let mut low = at_or_below_space(block);
        while low != 0 {
            let j = low.trailing_zeros() as usize;
            low &= low - 1;
            if block[j] == b'\t' {
                lines.cuts.tab(k * 64 + j);
            } else {
                lines.mark(k * 64 + j, &mut f)?;
            }
        }
    }
    let done = bytes.len() - rest.len();
    for (j, _) in rest.iter().enumerate().filter(|(_, b)| **b <= b' ') {
        lines.mark(done + j, &mut f)?;
    }
    if lines.start < bytes.len() {
        lines.take(bytes.len(), &mut f)?;
    }
    match lines.head {
        Head::Rows => Ok(()),
        Head::Format => Err(format!("line 1: expected {FORMAT_LINE:?}")),
        Head::Metadata => Err(format!("no column line {COLUMNS:?}")),
    }
}

/// One bit for each byte of `block`, in order from the lowest, set where
/// the byte is at or below a space.
fn at_or_below_space(block: &[u8; 64]) -> u64 {
    const TOPS: u64 = 0x8080_8080_8080_8080;
    let mut bits = 0;
    for (k, word) in block.as_chunks::<8>().0.iter().enumerate() {
        let word = u64::from_le_bytes(*word);
        // With its top bit set a byte is 0x80 or more, so taking 0x21
        // from each borrows from no neighbour, and the top bit stays
        // where the other seven bits were 0x21 or more.
        let low = !(word | TOPS).wrapping_sub(0x2121_2121_2121_2121) & !word & TOPS;
        // The product moves the eight top bits, now at the bottom of
        // their bytes, side by side into the highest byte.
        bits |= ((low >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56) << (8 * k);
    }
    bits
}

/// Where a line's fields part, found as its bytes are read: the first
/// tabs (the last place takes every tab after them), how many tabs, the
/// spaces in the first field, and whether each of those spaces comes
/// before the start of a word.
#[derive(Clone, Copy)]
struct Cuts {
    tabs: [usize; 4],
    count: usize,
    spaces: usize,
    plain: bool,
}

impl Cuts {
    const NONE: Cuts = Cuts { tabs: [0; 4], count: 0, spaces: 0, plain: true };

    /// Notes a tab at `i`.
    fn tab(&mut self, i: usize) {
        self.tabs[self.count.min(3)] = i;
        self.count += 1;
    }
}

/// A visible ASCII character: no space, no control.
fn visible(b: u8) -> bool {
    b > b' ' && b < 0x7f
}

/// Whether a word starts at `i`, where a character starts or the text
/// ends: with a visible ASCII character, or with one beyond ASCII that
/// is no white space. An ASCII control starts none here, so a piece
/// that begins with one is read character by character.
fn starts_word(text: &str, i: usize) -> bool {
    match text.as_bytes().get(i) {
        Some(b) if b.is_ascii() => visible(*b),
        Some(_) => text[i..].chars().next().is_some_and(|c| !c.is_whitespace()),
        None => false,
    }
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

/// The lines read so far: `n` is the number of the last, `start` is
/// where the next begins and `cuts` what was found in it so far.
struct Lines<'a> {
    text: &'a str,
    n: usize,
    head: Head,
    start: usize,
    cuts: Cuts,
}

impl<'a> Lines<'a> {
    /// Notes the byte at `i`, which is at or below a space.
    fn mark(&mut self, i: usize, f: &mut impl FnMut(Row<'a>)) -> Result<(), String> {
        let bytes = self.text.as_bytes();
        let b = bytes[i];
        if b == b'\n' || b == b'\r' {
            // The LF of a CRLF already read.
            if i < self.start {
                return Ok(());
            }
            let crlf = b == b'\r';
            if crlf && bytes.get(i + 1) != Some(&b'\n') {
                return Err(format!("line {}: a carriage return that does not end the line", self.n + 1));
            }
            self.take(i, f)?;
            (self.start, self.cuts) = (i + 1 + usize::from(crlf), Cuts::NONE);
        } else if b == b'\t' {
            self.cuts.tab(i);
        } else if b == b' ' && self.cuts.count == 0 {
            // A space in the first field, where a term's words part.
            self.cuts.spaces += 1;
            self.cuts.plain &= starts_word(self.text, i + 1);
        }
        Ok(())
    }

    /// Reads the line that ends before `end`.
    fn take(&mut self, end: usize, f: &mut impl FnMut(Row<'a>)) -> Result<(), String> {
        self.n += 1;
        let (n, line) = (self.n, &self.text[self.start..end]);
        match self.head {
            Head::Rows if line.is_empty() => {}
            Head::Rows => f(row(self.text, self.start, self.cuts).map_err(|e| format!("line {n}: {e}"))?),
            Head::Format if line == FORMAT_LINE => self.head = Head::Metadata,
            Head::Format => return Err(format!("line 1: expected {FORMAT_LINE:?}")),
            Head::Metadata if line == COLUMNS => self.head = Head::Rows,
            Head::Metadata if line.starts_with('#') => {}
            Head::Metadata => return Err(format!("line {n}: expected a `#` line or the column line {COLUMNS:?}")),
        }
        Ok(())
    }
}

/// The row of `text` that starts at `start` and is cut at `cuts`.
fn row(text: &str, start: usize, cuts: Cuts) -> Result<Row<'_>, String> {
    // The fields are read straight from the text: a vocabulary has a row
    // per term, so no row allocates.
    let Cuts { tabs, count, spaces, plain } = cuts;
    if count + 1 != FIELDS {
        return Err(format!("{} fields, expected {FIELDS}", count + 1));
    }
    let (term, kind_field, tf) = (&text[start..tabs[0]], &text[tabs[0] + 1..tabs[1]], &text[tabs[1] + 1..tabs[2]]);
    let kind = match kind_field {
        "term" => Kind::Term,
        "ngram" => Kind::Ngram,
        other => return Err(format!("kind {other:?}, expected \"term\" or \"ngram\"")),
    };
    // A term that starts with the start of a word, each of whose spaces
    // comes before one too, holds a word more than it has spaces.
    let plain = plain && starts_word(text, start);
    // No white space ends such a term when its last byte is a visible
    // ASCII character.
    let ends = plain && term.bytes().next_back().is_some_and(visible);
    let trimmed = if ends { term } else { term.trim() };
    let count = if plain { Some(spaces + 1) } else { words(trimmed) };
    let Some(count) = count else {
        return Err(format!("{term:?} {kind_field} has a piece that is no word"));
    };
    if kind == Kind::Ngram && count < 2 {
        return Err(format!("{term:?} ngram is not two or more words"));
    }
    let tf = whole(tf).ok_or_else(|| format!("tf {tf:?} is not a whole number"))?;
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

#[cfg(test)]
#[path = "vocabulary_block_tests.rs"]
mod block_tests;
