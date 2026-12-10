//! The two-byte tests that tell most characters from white space at a
//! term's start, after its spaces and at its end, for the reader in
//! `vocabulary.rs`. Each is two loads and no branch: a vocabulary whose
//! terms start with an ASCII letter in one row and an accented one in the
//! next has no order a branch on which it is could learn.

/// Whether a character whose UTF-8 form starts with these two bytes may
/// be white space. An ASCII character above a space is none whatever
/// follows it, and one at or below a space may be, so `next` need not be
/// a byte of the character when `lead` is ASCII. Beyond ASCII the answer
/// is yes for U+0085, U+00A0, U+1680, U+2000 to U+200A, U+2028, U+2029,
/// U+202F, U+205F and U+3000, and for the other characters that start
/// with the same two bytes.
#[inline(always)]
pub(super) fn white_start(lead: u8, next: u8) -> bool {
    WHITE_START.holds(lead, next)
}

/// Whether a character whose UTF-8 form ends with these two bytes may be
/// white space, for the same characters. `before` need not be a byte of
/// the character when `last` is ASCII.
#[inline(always)]
pub(super) fn white_end(before: u8, last: u8) -> bool {
    WHITE_END.holds(before, last)
}

static WHITE_START: Pairs =
    Pairs::new(&[(0xc2, &[0x85, 0xa0]), (0xe1, &[0x9a]), (0xe2, &[0x80, 0x81]), (0xe3, &[0x80])], Ascii::First);

static WHITE_END: Pairs = Pairs::new(
    &[
        (0xc2, &[0x85, 0xa0]),
        (0x9a, &[0x80]),
        (0x80, &[0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0xa8, 0xa9, 0xaf]),
        (0x81, &[0x9f]),
    ],
    Ascii::Second,
);

/// Which byte of a pair is the character itself when it is ASCII.
#[derive(Clone, Copy)]
enum Ascii {
    First,
    Second,
}

/// A set of byte pairs. Each first byte listed has a bit of its own, set
/// for it and for the second bytes it pairs with, so a pair is in the set
/// when its two bytes share a bit.
struct Pairs {
    first: [u8; 256],
    second: [u8; 256],
}

impl Pairs {
    /// The bit of a byte at or below a space, where all the ASCII white
    /// space is. The other byte of the pair has it whatever it is.
    const LOW: u8 = 0x80;

    /// The pairs of each first byte in `groups` with the second bytes
    /// beside it, at most seven groups, and every pair whose `ascii` byte
    /// is at or below a space.
    const fn new(groups: &[(u8, &[u8])], ascii: Ascii) -> Pairs {
        assert!(groups.len() < 8);
        let (mut first, mut second) = ([0u8; 256], [0u8; 256]);
        let mut g = 0;
        while g < groups.len() {
            let (byte, seconds) = groups[g];
            first[byte as usize] |= 1 << g;
            let mut k = 0;
            while k < seconds.len() {
                second[seconds[k] as usize] |= 1 << g;
                k += 1;
            }
            g += 1;
        }
        let mut b = 0;
        while b < 256 {
            let low = if b <= b' ' as usize { Pairs::LOW } else { 0 };
            match ascii {
                Ascii::First => (first[b], second[b]) = (first[b] | low, second[b] | Pairs::LOW),
                Ascii::Second => (first[b], second[b]) = (first[b] | Pairs::LOW, second[b] | low),
            }
            b += 1;
        }
        Pairs { first, second }
    }

    #[inline(always)]
    fn holds(&self, first: u8, second: u8) -> bool {
        self.first[first as usize] & self.second[second as usize] != 0
    }
}
