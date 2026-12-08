//! Character classes and [lowercase] as CPython 3.12 computes them, for
//! stages that must tokenize text exactly as a Python reference does.
//!
//! CPython 3.12 carries Unicode 15.0 and this crate's tables are newer.
//! Every letter, number and mark on which the two disagree was unassigned
//! in Unicode 15.0, so each class here is this crate's general category
//! less the code points assigned since, which the two lists below hold.
//! The classes are read from a two-stage table like the crate's others,
//! built from the general category table and the lists when the crate is
//! compiled. The test checks the table against both for every scalar, and
//! the splitters that use the classes pin every scalar's answer to a
//! fingerprint computed with CPython 3.12's `re` and `unicodedata`, so a
//! table update that moves a class fails them.
//!
//! Python's whitespace, [`crate::whitespace::is_python_space`], is the
//! same in both versions.

mod lower;

pub use lower::lowercase;

use std::ops::RangeInclusive;

use crate::category::{ALL, GeneralCategory::*};
use crate::tables::category;

/// Python's `\w` for `str` patterns: a character `str.isalnum` accepts, or
/// `_`.
#[inline]
pub fn is_word(c: char) -> bool {
    classes(c) & WORD != 0
}

/// Python's `\w`, or a character whose `unicodedata.category` starts with
/// `M`: a mark.
#[inline]
pub fn is_word_or_mark(c: char) -> bool {
    classes(c) != 0
}

/// `\w`: a letter, a number or `_`.
const WORD: u8 = 1;
/// A mark.
const MARK: u8 = 2;

/// The class bits of `c`: [`WORD`], [`MARK`] or neither.
#[inline]
fn classes(c: char) -> u8 {
    let cp = c as usize;
    TABLE.blocks[TABLE.index[cp >> 8] as usize][cp & 0xff]
}

/// The 256-code-point blocks of the code space.
const PAGES: usize = 0x1100;

/// A two-stage table of class bits that stores up to `N` blocks.
struct Table<const N: usize> {
    /// The stored block of each 256-code-point block of the code space.
    index: [u16; PAGES],
    /// The stored blocks: the class bits of 256 code points each.
    blocks: [[u8; 256]; N],
    /// The blocks the whole table needs.
    len: usize,
}

/// The table is built twice: once storing nothing, to count its blocks.
const LEN: usize = build::<0>().len;

static TABLE: Table<LEN> = build();

/// The table: for each block of the code space, the class of each code
/// point's general category, with the code points Unicode 15.0 leaves
/// unassigned in no class. Blocks whose general categories share a stored
/// block share one here, unless they hold such a code point; a block with
/// no class anywhere is stored block 0.
const fn build<const N: usize>() -> Table<N> {
    let mut of_category = [0; ALL.len()];
    let mut i = 0;
    while i < ALL.len() {
        of_category[i] = match ALL[i] {
            Lu | Ll | Lt | Lm | Lo | Nd | Nl | No => WORD,
            Mn | Mc | Me => MARK,
            _ => 0,
        };
        i += 1;
    }
    let mut built = Table { index: [0; PAGES], blocks: [[0; 256]; N], len: 1 };
    // The stored block of each general category block already converted.
    let mut shared = [None; category::BLOCKS.len() / 256];
    // The first block holds `_`, and a block with a newer code point is its own.
    let mut own = [false; PAGES];
    own[0] = true;
    mark(&mut own, &LETTERS_AND_NUMBERS_AFTER_15);
    mark(&mut own, &MARKS_AFTER_15);
    let mut page = 0;
    while page < PAGES {
        let from = category::INDEX[page] as usize;
        let first = (page as u32) << 8;
        if let (false, Some(stored)) = (own[page], shared[from]) {
            built.index[page] = stored;
            page += 1;
            continue;
        }
        let mut block = [0; 256];
        let mut i = 0;
        while i < 256 {
            block[i] = of_category[category::BLOCKS[(from << 8) | i] as usize];
            i += 1;
        }
        if page == 0 {
            block[b'_' as usize] = WORD;
        }
        clear(&mut block, &LETTERS_AND_NUMBERS_AFTER_15, first);
        clear(&mut block, &MARKS_AFTER_15, first);
        let mut stored = 0;
        if has_class(&block) {
            stored = built.len as u16;
            if built.len < N {
                built.blocks[built.len] = block;
            }
            built.len += 1;
        }
        built.index[page] = stored;
        if !own[page] {
            shared[from] = Some(stored);
        }
        page += 1;
    }
    built
}

/// Marks the blocks of the code space that `ranges` reach into.
const fn mark(blocks: &mut [bool; PAGES], ranges: &[RangeInclusive<u32>]) {
    let mut i = 0;
    while i < ranges.len() {
        let mut page = (*ranges[i].start() >> 8) as usize;
        while page <= (*ranges[i].end() >> 8) as usize {
            blocks[page] = true;
            page += 1;
        }
        i += 1;
    }
}

/// Takes the code points of `ranges` out of every class in the block that
/// starts at `first`.
const fn clear(block: &mut [u8; 256], ranges: &[RangeInclusive<u32>], first: u32) {
    let mut i = 0;
    while i < ranges.len() {
        let mut cp = if *ranges[i].start() > first { *ranges[i].start() } else { first };
        while cp <= *ranges[i].end() && cp <= first + 0xff {
            block[(cp - first) as usize] = 0;
            cp += 1;
        }
        i += 1;
    }
}

const fn has_class(block: &[u8; 256]) -> bool {
    let mut i = 0;
    while i < 256 {
        if block[i] != 0 {
            return true;
        }
        i += 1;
    }
    false
}

/// The letters and numbers of this crate's data that Unicode 15.0 leaves
/// unassigned.
const LETTERS_AND_NUMBERS_AFTER_15: [RangeInclusive<u32>; 76] = [
    0x558..=0x558,
    0x58b..=0x58c,
    0x88f..=0x88f,
    0xc5c..=0xc5c,
    0xcdc..=0xcdc,
    0x1c89..=0x1c8a,
    0x208f..=0x208f,
    0x209d..=0x209f,
    0xa7cb..=0xa7cf,
    0xa7d2..=0xa7d2,
    0xa7d4..=0xa7d4,
    0xa7da..=0xa7dd,
    0xa7e2..=0xa7e2,
    0xa7f1..=0xa7f1,
    0xab6c..=0xab6d,
    0x105c0..=0x105f3,
    0x107bb..=0x107bf,
    0x10940..=0x10959,
    0x10d40..=0x10d65,
    0x10d6f..=0x10d85,
    0x10ec2..=0x10ec7,
    0x10ed9..=0x10eee,
    0x11380..=0x11389,
    0x1138b..=0x1138b,
    0x1138e..=0x1138e,
    0x11390..=0x113b5,
    0x113b7..=0x113b7,
    0x113d1..=0x113d1,
    0x113d3..=0x113d3,
    0x116d0..=0x116e3,
    0x11b0a..=0x11b0a,
    0x11bc0..=0x11be0,
    0x11bf0..=0x11bf9,
    0x11db0..=0x11ddb,
    0x11de0..=0x11de9,
    0x11df1..=0x11df1,
    0x1246f..=0x1246f,
    0x12475..=0x1247f,
    0x12550..=0x12686,
    0x13460..=0x143fa,
    0x16100..=0x1611d,
    0x16130..=0x16139,
    0x16d40..=0x16d6c,
    0x16d70..=0x16d79,
    0x16ea0..=0x16eb8,
    0x16ebb..=0x16ed3,
    0x16ff2..=0x16ff6,
    0x187f8..=0x187ff,
    0x18cd6..=0x18cda,
    0x18cff..=0x18cff,
    0x18d09..=0x18d20,
    0x18d80..=0x18df2,
    0x18e00..=0x19191,
    0x191a0..=0x191d2,
    0x1b123..=0x1b128,
    0x1b168..=0x1b168,
    0x1ccf0..=0x1ccf9,
    0x1d6a6..=0x1d6a6,
    0x1df1f..=0x1df24,
    0x1df2b..=0x1df81,
    0x1df90..=0x1df96,
    0x1dfcd..=0x1dfff,
    0x1e5d0..=0x1e5ed,
    0x1e5f0..=0x1e5fa,
    0x1e6c0..=0x1e6de,
    0x1e6e0..=0x1e6e2,
    0x1e6e4..=0x1e6e5,
    0x1e6e7..=0x1e6ed,
    0x1e6f0..=0x1e6f4,
    0x1e6fe..=0x1e6ff,
    0x2b73a..=0x2b73f,
    0x2b81e..=0x2b81e,
    0x2cea2..=0x2cead,
    0x2ebf0..=0x2ee5d,
    0x323b0..=0x33479,
    0x3d000..=0x3fc3f,
];

/// The marks of this crate's data that Unicode 15.0 leaves unassigned.
const MARKS_AFTER_15: [RangeInclusive<u32>; 28] = [
    0x5c8..=0x5c9,
    0x897..=0x897,
    0xb53..=0xb54,
    0x1acf..=0x1af0,
    0x10d69..=0x10d6d,
    0x10ecb..=0x10ecf,
    0x10ef0..=0x10efc,
    0x113b8..=0x113c0,
    0x113c2..=0x113c2,
    0x113c5..=0x113c5,
    0x113c7..=0x113ca,
    0x113cc..=0x113d0,
    0x113d2..=0x113d2,
    0x113e1..=0x113e2,
    0x11b60..=0x11b67,
    0x11df0..=0x11df0,
    0x11f5a..=0x11f5a,
    0x1611e..=0x1612f,
    0x1d127..=0x1d128,
    0x1d250..=0x1d252,
    0x1d25b..=0x1d25c,
    0x1d25f..=0x1d25f,
    0x1d280..=0x1d281,
    0x1e5ee..=0x1e5ef,
    0x1e6e3..=0x1e6e3,
    0x1e6e6..=0x1e6e6,
    0x1e6ee..=0x1e6ef,
    0x1e6f5..=0x1e6f5,
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::category::{GeneralCategory, general_category};

    fn listed(ranges: &[RangeInclusive<u32>], c: char) -> bool {
        ranges.iter().any(|range| range.contains(&(c as u32)))
    }

    /// The table against the general category and the two lists, for
    /// every scalar, and the size of each class in CPython 3.12.3
    /// (Unicode 15.0): the scalars `re` matches with `\w`, and those whose
    /// `unicodedata.category` starts with `M`. The splitters that use the
    /// classes pin every scalar's answer to CPython's by fingerprint.
    #[test]
    fn every_scalar_has_its_class() {
        let (mut words, mut marks) = (0, 0);
        for c in (0..=0x10ffff).filter_map(char::from_u32) {
            let category = general_category(c);
            let word = (category.is_letter() || category.is_number()) && !listed(&LETTERS_AND_NUMBERS_AFTER_15, c);
            let mark = category.is_mark() && !listed(&MARKS_AFTER_15, c);
            assert_eq!(is_word(c), word || c == '_', "{c:?}");
            assert_eq!(is_word_or_mark(c), word || mark || c == '_', "{c:?}");
            words += usize::from(is_word(c));
            marks += usize::from(is_word_or_mark(c) && !is_word(c));
        }
        assert_eq!((words, marks), (137_936, 2_450));
    }

    /// Every listed code point is a letter, number or mark of this crate's
    /// data: 22,484 and 130 of them.
    #[test]
    fn the_lists_hold_only_newer_letters_numbers_and_marks() {
        let count = |ranges: &[RangeInclusive<u32>], class: fn(GeneralCategory) -> bool| {
            let all = ranges.iter().flat_map(|range| range.clone()).filter_map(char::from_u32);
            all.map(|c| assert!(class(general_category(c)), "{c:?}")).count()
        };
        assert_eq!(count(&LETTERS_AND_NUMBERS_AFTER_15, |g| g.is_letter() || g.is_number()), 22_484);
        assert_eq!(count(&MARKS_AFTER_15, GeneralCategory::is_mark), 130);
    }

    #[test]
    fn code_points_assigned_after_unicode_15_are_in_no_class() {
        // U+1C89 is a letter and U+0897 a mark since Unicode 16.0.
        assert!(general_category('\u{1c89}').is_letter() && !is_word('\u{1c89}') && !is_word_or_mark('\u{1c89}'));
        assert!(general_category('\u{897}').is_mark() && !is_word_or_mark('\u{897}'));
        // In both classes: a letter, a digit and a letter number of Unicode 15.0, and `_`.
        for c in ['é', '٣', 'Ⅷ', '_'] {
            assert!(is_word(c) && is_word_or_mark(c), "{c:?}");
        }
        // A mark of Unicode 15.0 is in the second class only.
        assert!(!is_word('\u{301}') && is_word_or_mark('\u{301}'));
        // Joiners and punctuation are in neither.
        for c in ['\u{200d}', '-', '\u{203f}', '🧬'] {
            assert!(!is_word(c) && !is_word_or_mark(c), "{c:?}");
        }
    }
}
