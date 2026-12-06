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
pub fn each<'a>(text: &'a str, f: impl FnMut(Row<'a>)) -> Result<(), String> {
    #[cfg(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    return scan(text, f, low_in_block, 1);
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    scan(text, f, low_in_word, 8)
}

/// Reads `text` for [`each`], `N` bytes at a time. Space, tab, LF and CR
/// are all at or below a space, and most bytes are above it, so `low`
/// marks such bytes in `N` at once, with a bit every `apart` bits for
/// each byte it finds, and only the bytes found are read.
#[inline(always)]
fn scan<'a, const N: usize>(
    text: &'a str,
    mut f: impl FnMut(Row<'a>),
    low: impl Fn(&[u8; N]) -> u64,
    apart: u32,
) -> Result<(), String> {
    let bytes = text.as_bytes();
    let mut lines = Lines { text, n: 0, head: Head::Format };
    let mut at = At { start: 0, cuts: Cuts::NONE };
    let (blocks, rest) = bytes.as_chunks::<N>();
    for (k, block) in blocks.iter().enumerate() {
        let mut found = low(block);
        while found != 0 {
            at.byte(bytes, k * N + (found.trailing_zeros() / apart) as usize, &mut lines, &mut f)?;
            found &= found - 1;
        }
    }
    for i in bytes.len() - rest.len()..bytes.len() {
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

/// One bit for each byte of `block`, the lowest for the first, set where
/// the byte is at or below a space. A block of 64 leaves one loop over
/// the bytes found where eight words leave eight, each ending at a count
/// nothing foretells.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
fn low_in_block(block: &[u8; 64]) -> u64 {
    use std::arch::x86_64::{__m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_min_epu8, _mm_movemask_epi8, _mm_set1_epi8};
    let mut bits = 0;
    for (k, part) in block.as_chunks::<16>().0.iter().enumerate() {
        // SAFETY: SSE2 is enabled for this target, and the unaligned load
        // reads the 16 bytes of `part` and no other.
        let low = unsafe {
            let bytes = _mm_loadu_si128(part.as_ptr().cast::<__m128i>());
            // An unsigned byte is at or below a space when the smaller of
            // the two is the byte itself.
            _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_min_epu8(bytes, _mm_set1_epi8(b' ' as i8)), bytes))
        };
        bits |= u64::from(low as u32) << (16 * k);
    }
    bits
}

/// [`low_in_block`] for NEON, which has no instruction that gathers a bit
/// from each byte: each byte found keeps the bit of its place among eight,
/// and three sums of neighbours bring eight such bits into each byte.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
fn low_in_block(block: &[u8; 64]) -> u64 {
    use std::arch::aarch64::{
        vandq_u8, vcleq_u8, vdupq_n_u8, vgetq_lane_u64, vld1q_u8, vpaddq_u8, vreinterpretq_u64_u8,
    };
    const PLACES: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let (parts, _) = block.as_chunks::<16>();
    // SAFETY: NEON is enabled for this target, and each load reads the 16
    // bytes of one array and no other.
    unsafe {
        let (places, space) = (vld1q_u8(PLACES.as_ptr()), vdupq_n_u8(b' '));
        let low = |part: &[u8; 16]| vandq_u8(vcleq_u8(vld1q_u8(part.as_ptr()), space), places);
        let fours = vpaddq_u8(vpaddq_u8(low(&parts[0]), low(&parts[1])), vpaddq_u8(low(&parts[2]), low(&parts[3])));
        vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(fours, fours)), 0)
    }
}

/// The high bit of each byte of `word` that is at or below a space, and no
/// other bit: the scan of a target with no block test. Each byte is tested
/// on its own, so no carry crosses bytes.
#[cfg(any(
    test,
    not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))
))]
#[inline(always)]
fn low_in_word(word: &[u8; 8]) -> u64 {
    const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    const HIGH: u64 = 0x8080_8080_8080_8080;
    let word = u64::from_le_bytes(*word);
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
                cuts.plain &= match bytes[i + 1..] {
                    [b, ..] if b.is_ascii() => visible(b),
                    [lead, next, ..] => !white_start(lead, next),
                    _ => false,
                };
            }
            b'\t' => {
                if let Some(t) = cuts.tabs.get_mut(cuts.count) {
                    *t = i - self.start;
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
/// tabs (as offsets in the line), how many tabs, the spaces in the first field, and whether each
/// of those spaces comes before a visible ASCII character or one beyond
/// ASCII that its first two bytes tell from white space.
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

/// Whether a word starts at `i`, where a character starts or the text
/// ends: with a visible ASCII character, or with one beyond ASCII that
/// is no white space. An ASCII control starts none here, so a piece
/// that begins with one is read character by character.
#[inline(always)]
fn starts_word(text: &str, i: usize) -> bool {
    match text.as_bytes()[i..] {
        [b, ..] if b.is_ascii() => visible(b),
        // Most characters beyond ASCII are told from white space by
        // their first two bytes, and only the others are decoded.
        [lead, next, ..] => !white_start(lead, next) || beyond_ascii_word(text, i),
        _ => false,
    }
}

/// Whether a character beyond ASCII whose UTF-8 form starts with these
/// two bytes may be white space: U+0085, U+00A0, U+1680, U+2000 to
/// U+200A, U+2028, U+2029, U+202F, U+205F and U+3000 all do.
fn white_start(lead: u8, next: u8) -> bool {
    matches!((lead, next), (0xc2, 0x85 | 0xa0) | (0xe1, 0x9a) | (0xe2, 0x80 | 0x81) | (0xe3, 0x80))
}

/// Whether a character beyond ASCII whose UTF-8 form ends with these two
/// bytes may be white space, for the same characters.
fn white_end(before: u8, last: u8) -> bool {
    matches!(
        (before, last),
        (0xc2, 0x85 | 0xa0) | (0x9a, 0x80) | (0x80, 0x80..=0x8a | 0xa8 | 0xa9 | 0xaf) | (0x81, 0x9f)
    )
}

/// Whether the character at `i`, one beyond ASCII, is no white space.
/// Kept out of line: the loop over a file's bytes never asks it, and
/// neither does a term whose characters two bytes tell from white space.
#[inline(never)]
fn beyond_ascii_word(text: &str, i: usize) -> bool {
    text[i..].chars().next().is_some_and(|c| !c.is_whitespace())
}

/// Whether each space of `term` comes before the start of a word. Out of
/// line as well: only a term the loop over the bytes did not pass is
/// asked.
#[inline(never)]
fn pieces_start_words(term: &str) -> bool {
    let spaces = term.bytes().enumerate().filter(|(_, b)| *b == b' ');
    spaces.into_iter().all(|(at, _)| starts_word(term, at + 1))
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
    fn take(&mut self, start: usize, end: usize, cuts: Cuts, f: &mut impl FnMut(Row<'a>)) -> Result<(), String> {
        self.n += 1;
        let (n, line) = (self.n, &self.text[start..end]);
        match self.head {
            Head::Rows if line.is_empty() => {}
            Head::Rows => {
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
    // A term that starts with the start of a word, each of whose spaces
    // comes before one too, holds a word more than it has spaces. The
    // loop over the file's bytes passes a space before a visible ASCII
    // character, or before one beyond ASCII that two bytes tell from
    // white space, so a term it did not pass is asked again here, where
    // such a character is decoded.
    let plain = (plain || pieces_start_words(term)) && starts_word(term, 0);
    // White space at either end is rare: such a term has none to trim at
    // its start, and none at its end if it ends on a visible ASCII
    // character or on one beyond ASCII whose last two bytes end no white
    // space.
    let trimmed = match bytes[..tabs[0]] {
        [.., b] if plain && visible(b) => term,
        [.., before, last] if plain && !last.is_ascii() && !white_end(before, last) => term,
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
    // Nineteen digits always fit a u64: no step can overflow. The digits
    // are checked together after the loop rather than one by one.
    let (mut n, mut bad) = (0u64, false);
    for &b in field {
        let d = b.wrapping_sub(b'0');
        bad |= d > 9;
        n = n.wrapping_mul(10).wrapping_add(u64::from(d));
    }
    (!bad).then_some(n)
}

#[cfg(test)]
#[path = "vocabulary_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "vocabulary_place_tests.rs"]
mod place_tests;

#[cfg(test)]
#[path = "vocabulary_scan_tests.rs"]
mod scan_tests;
