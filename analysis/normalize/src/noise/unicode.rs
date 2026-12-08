//! The structural signals of a core with a character outside ASCII,
//! which OpenNLP leaves unscored. They are OpenNLP's signals read in
//! units (`letters`): letters, vowels and consonants are those of Latin,
//! Greek and Cyrillic, and repeats count ASCII characters and those
//! letters. Two signals exist only here: a run of Cyrillic letters with
//! Latin or Greek letters inside it (or the reverse), and frequent case
//! changes. A core with a letter of another script is not examined, and
//! no such core is binary-ish (base64 is ASCII).

use turbo_normalize_layers::NoiseSeverity;
use turbo_unicode::casemap;

use super::Dictionary;
use super::letters::{Alphabet, Case, Class, Unit, each_unit, shared};
use super::token::{
    CONSONANT_RUN_SIGNAL, INTERLEAVE_MIN_LENGTH, INTERLEAVE_SIGNAL, LOW_VOWEL_MIN_LETTERS, LOW_VOWEL_RATIO,
    MIN_CORE_LENGTH, REPEAT_RUN_SIGNAL, VOWELLESS_MIN_LETTERS, misspelled, verdict,
};

/// Case changes between neighbouring letters, one of them outside ASCII,
/// that raise a signal when at least half the core's cased letters
/// change case. A change between two ASCII letters is not counted (a
/// chemical formula such as `α-CuInSe₂`), as ASCII cores keep OpenNLP's
/// rules, where case counts only towards binary-ish.
const CASE_FLIP_SIGNAL: u32 = 5;
/// Changes between Cyrillic and Latin or Greek within one run of letters
/// that raise a signal: two put letters of one script inside a word of
/// the other (`Мoсква`), while one is a prefix or a suffix (`Uвх`, a
/// voltage in Russian notation). The letters both scripts write (`i`,
/// `ï`, `j`, see `letters::shared`) change nothing.
const SCRIPT_SWITCH_SIGNAL: u32 = 2;

/// Scores a core that is not ASCII; the counterpart of `token::score`.
pub(super) fn score(
    core: &str,
    dictionary: Option<&dyn Dictionary>,
    lower: &mut String,
) -> Option<(NoiseSeverity, f64)> {
    let tally = Tally::of(core)?;
    if let Some(d) = dictionary {
        lower.clear();
        casemap::lowercase(core, lower);
        if d.contains(lower) {
            return None;
        }
    }
    verdict(tally.signals()).or_else(|| dictionary.and_then(|d| misspelled(lower, d)))
}

/// The counts behind the signals, kept in one pass.
#[derive(Default)]
struct Tally {
    units: usize,
    letters: u32,
    vowels: u32,
    consonant_run: u32,
    max_consonant_run: u32,
    repeat_run: u32,
    max_repeat_run: u32,
    /// The last unit a repeat can continue: its lowercase character, and
    /// its marks in `last_marks`.
    last: Option<char>,
    last_marks: String,
    interleave: u32,
    last_digit: bool,
    last_letter: bool,
    cased: u32,
    case_flips: u32,
    /// The case of the last unit, and whether it is outside ASCII.
    last_case: Option<(Case, bool)>,
    /// The alphabet of the last letter in the current run of letters.
    alphabet: Option<Alphabet>,
    switches: u32,
    mixed: bool,
}

impl Tally {
    /// The counts of `core`, or `None` when it has fewer than three units
    /// or a letter of a script outside Latin, Greek, Cyrillic and Common.
    fn of(core: &str) -> Option<Tally> {
        let mut tally = Tally::default();
        let examined = each_unit(core, |unit| {
            let examine = unit.class != Class::Foreign;
            if examine {
                tally.add(unit);
            }
            examine
        });
        (examined && tally.units >= MIN_CORE_LENGTH).then_some(tally)
    }

    fn add(&mut self, unit: Unit<'_>) {
        self.units += 1;
        let letter = matches!(unit.class, Class::Vowel(_) | Class::Consonant(_));
        let digit = unit.class == Class::Digit;
        match unit.class {
            Class::Vowel(_) => {
                self.letters += 1;
                self.vowels += 1;
                self.consonant_run = 0;
            }
            Class::Consonant(_) => {
                self.letters += 1;
                self.consonant_run += 1;
                self.max_consonant_run = self.max_consonant_run.max(self.consonant_run);
            }
            _ => self.consonant_run = 0,
        }
        if (letter && self.last_digit) || (digit && self.last_letter) {
            self.interleave += 1;
        }
        self.last_digit = digit;
        self.last_letter = letter;
        let non_ascii = unit.non_ascii();
        if let Some(case) = unit.case {
            self.cased += 1;
            let flip =
                self.last_case.is_some_and(|(last, last_non_ascii)| last != case && (non_ascii || last_non_ascii));
            self.case_flips += u32::from(flip);
        }
        self.last_case = unit.case.map(|case| (case, non_ascii));
        match unit.class {
            Class::Vowel(_) | Class::Consonant(_) if shared(unit.c) => {}
            Class::Vowel(a) | Class::Consonant(a) => {
                let cyrillic = |b: Alphabet| b == Alphabet::Cyrillic;
                if self.alphabet.is_some_and(|b| b != a && (cyrillic(a) || cyrillic(b))) {
                    self.switches += 1;
                    self.mixed |= self.switches >= SCRIPT_SWITCH_SIGNAL;
                }
                self.alphabet = Some(a);
            }
            Class::Neutral => {}
            _ => {
                self.alphabet = None;
                self.switches = 0;
            }
        }
        // Any ASCII character repeats, as in OpenNLP. Outside ASCII only
        // letters do: a run of rating stars, tatweels or non-ASCII digits
        // is ordinary text.
        let repeats = unit.c.is_ascii() || letter;
        let same = repeats && self.last == Some(unit.lower) && self.last_marks == unit.marks;
        self.repeat_run = if same { self.repeat_run + 1 } else { 1 };
        self.max_repeat_run = self.max_repeat_run.max(self.repeat_run);
        self.last = repeats.then_some(unit.lower);
        if repeats && !same {
            self.last_marks.clear();
            self.last_marks.push_str(unit.marks);
        }
    }

    /// OpenNLP's five signals, then a Cyrillic word with Latin or Greek
    /// letters inside it, then frequent case changes.
    fn signals(&self) -> u32 {
        let low_vowels = self.letters >= LOW_VOWEL_MIN_LETTERS
            && self.vowels > 0
            && f64::from(self.vowels) / f64::from(self.letters) <= LOW_VOWEL_RATIO;
        let case_changes = self.case_flips >= CASE_FLIP_SIGNAL && 2 * self.case_flips >= self.cased;
        u32::from(self.letters >= VOWELLESS_MIN_LETTERS && self.vowels == 0)
            + u32::from(low_vowels)
            + u32::from(self.max_consonant_run >= CONSONANT_RUN_SIGNAL)
            + u32::from(self.max_repeat_run >= REPEAT_RUN_SIGNAL)
            + u32::from(self.units >= INTERLEAVE_MIN_LENGTH && self.interleave >= INTERLEAVE_SIGNAL)
            + u32::from(self.mixed)
            + u32::from(case_changes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On an ASCII core the unit tally raises OpenNLP's signals exactly as
    /// the byte rules do, so the two paths are one rule set.
    #[test]
    fn the_tally_agrees_with_the_ascii_rules() {
        const ALPHABET: &[u8] = b"aeiouybcdfgklmnrstvwxzBCDFAEIOU0123456789.-_'+/=#xxxxx";
        let mut state = 0x0123_4567_89AB_CDEFu64;
        let mut next = |n: usize| {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            (state.wrapping_mul(0x2545_F491_4F6C_DD1D) % n as u64) as usize
        };
        for _ in 0..200_000 {
            let len = 3 + next(14);
            let core: String = (0..len).map(|_| char::from(ALPHABET[next(ALPHABET.len())])).collect();
            let ascii = super::super::token::structural(core.as_bytes());
            let tally = Tally::of(&core).and_then(|t| verdict(t.signals()));
            assert_eq!(tally, ascii, "{core}");
        }
    }
}
