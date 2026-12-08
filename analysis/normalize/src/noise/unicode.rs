//! The structural signals of a core with a character outside ASCII,
//! which OpenNLP leaves unscored. They are OpenNLP's signals read in
//! units (`letters`): letters, vowels and consonants are those of Latin,
//! Greek and Cyrillic, and repeats count ASCII characters but digits and
//! those letters. Two signals exist only here: a run of Cyrillic letters with
//! Latin or Greek letters inside it (or the reverse), and frequent case
//! changes. A core with a letter of another script is not examined. No
//! core here is binary-ish: base64 is ASCII, and a core whose NFC is
//! ASCII takes the byte rules (`token::score`).

use turbo_normalize_layers::NoiseSeverity;
use turbo_unicode::casemap;
use turbo_unicode::normalize::{Form, is_normalized, normalize};
use turbo_unicode::props::{case_ignorable, cased};

use super::Dictionary;
use super::letters::{Alphabet, Case, Class, Unit, each_unit, is_w, shared};
use super::token::{
    CONSONANT_RUN_SIGNAL, INTERLEAVE_MIN_LENGTH, INTERLEAVE_SIGNAL, LOW_VOWEL_MIN_LETTERS, LOW_VOWEL_RATIO, LetterRun,
    MIN_CORE_LENGTH, REPEAT_RUN_SIGNAL, VOWELLESS_MIN_LETTERS, misspelled, score_ascii, verdict,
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
    if !tally.non_ascii {
        // Every unit composed to ASCII (U+212A KELVIN SIGN is `K`): the
        // byte rules score the NFC, the binary-ish test included.
        let mut composed = String::new();
        normalize(Form::Nfc, core, &mut composed);
        return score_ascii(&composed, dictionary, lower);
    }
    if let Some(d) = dictionary {
        composed_lowercase(core, lower);
        if d.contains(lower) {
            return None;
        }
    }
    verdict(tally.signals()).or_else(|| dictionary.and_then(|d| misspelled(lower, d)))
}

/// Writes to `lower` the form of `core` the dictionary is asked about:
/// the simple lowercase of its NFC, in `dictionary_form`. One key for
/// every canonically equivalent spelling (`čtvrt` or `c` + U+030C).
fn composed_lowercase(core: &str, lower: &mut String) {
    lower.clear();
    if is_normalized(Form::Nfc, core) {
        casemap::lowercase(core, lower);
    } else {
        let mut composed = String::new();
        normalize(Form::Nfc, core, &mut composed);
        casemap::lowercase(&composed, lower);
    }
    if needs_dictionary_form(lower) {
        let mut form = String::new();
        dictionary_form(lower, &mut form);
        *lower = form;
    }
}

/// Whether the lowercase `text` differs from its `dictionary_form`: it
/// is not NFC, or it holds a sigma.
pub(super) fn needs_dictionary_form(text: &str) -> bool {
    text.contains(['\u{3C3}', '\u{3C2}']) || !is_normalized(Form::Nfc, text)
}

/// Writes to `out` the form of the lowercase `text` that dictionaries
/// hold: NFC (a lowercased `J` + U+030C is `ǰ`), with each sigma in the
/// form Unicode's Final_Sigma context calls for: final `ς` after a cased
/// letter and before none, case-ignorable characters (marks, apostrophes)
/// skipped both ways, `σ` elsewhere. The form is set on the spelling that
/// is looked up, so an OCR repair that puts a letter after a sigma, or
/// takes one away, changes it.
pub(super) fn dictionary_form(text: &str, out: &mut String) {
    out.clear();
    normalize(Form::Nfc, text, out);
    if !out.contains(['\u{3C3}', '\u{3C2}']) {
        return;
    }
    let composed = std::mem::take(out);
    let mut after_cased = false;
    for (at, c) in composed.char_indices() {
        let sigma = matches!(c, '\u{3C3}' | '\u{3C2}');
        let final_sigma = sigma && after_cased && !cased_follows(&composed[at + c.len_utf8()..]);
        out.push(if final_sigma {
            '\u{3C2}'
        } else if sigma {
            '\u{3C3}'
        } else {
            c
        });
        if !case_ignorable(c) {
            after_cased = cased(c);
        }
    }
}

/// Whether the first character of `text` that is not case-ignorable is
/// cased.
fn cased_follows(text: &str) -> bool {
    text.chars().find(|&c| !case_ignorable(c)).is_some_and(cased)
}

/// The counts behind the signals, kept in one pass.
#[derive(Default)]
struct Tally {
    units: usize,
    /// Whether a unit is outside ASCII after composition.
    non_ascii: bool,
    letters: u32,
    vowels: u32,
    /// The current run of letters, for the vowel signals.
    run: LetterRun,
    /// Whether a finished run raised each vowel signal.
    run_vowelless: bool,
    run_low_vowels: bool,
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
        let (v, l) = tally.run.finish();
        tally.run_vowelless |= v;
        tally.run_low_vowels |= l;
        (examined && tally.units >= MIN_CORE_LENGTH).then_some(tally)
    }

    fn add(&mut self, unit: Unit<'_>) {
        self.units += 1;
        let non_ascii = unit.non_ascii();
        self.non_ascii |= non_ascii;
        let letter = matches!(unit.class, Class::Vowel(_) | Class::Consonant(_));
        let digit = unit.class == Class::Digit;
        match unit.class {
            Class::Vowel(_) => {
                self.letters += 1;
                self.vowels += 1;
                self.run.add(true, false, unit.case == Some(Case::Upper), unit.case == Some(Case::Lower));
                self.consonant_run = 0;
            }
            Class::Consonant(_) => {
                self.letters += 1;
                self.run.add(false, is_w(unit.lower), unit.case == Some(Case::Upper), unit.case == Some(Case::Lower));
                self.consonant_run += 1;
                self.max_consonant_run = self.max_consonant_run.max(self.consonant_run);
            }
            _ => {
                let (v, l) = self.run.finish();
                self.run_vowelless |= v;
                self.run_low_vowels |= l;
                self.consonant_run = 0;
            }
        }
        if (letter && self.last_digit) || (digit && self.last_letter) {
            self.interleave += 1;
        }
        self.last_digit = digit;
        self.last_letter = letter;
        match unit.class {
            // Case is read on the letters of the three alphabets only. A
            // letter of no alphabet (a modifier or mathematical letter)
            // neither counts nor breaks the changes.
            Class::Vowel(_) | Class::Consonant(_) => {
                if let Some(case) = unit.case {
                    self.cased += 1;
                    let flip = self
                        .last_case
                        .is_some_and(|(last, last_non_ascii)| last != case && (non_ascii || last_non_ascii));
                    self.case_flips += u32::from(flip);
                }
                self.last_case = unit.case.map(|case| (case, non_ascii));
            }
            Class::Neutral => {}
            _ => self.last_case = None,
        }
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
        // Any ASCII character but a digit repeats. Outside ASCII only
        // letters do: a run of rating stars, tatweels, non-ASCII digits or
        // keycap emoji (a digit with marks) is ordinary text, and a run
        // of zeros in a number is too.
        let repeats = (!non_ascii || letter) && unit.class != Class::Digit;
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
        let vowelless = self.letters >= VOWELLESS_MIN_LETTERS && self.vowels == 0 && self.run_vowelless;
        let low_vowels = self.letters >= LOW_VOWEL_MIN_LETTERS
            && self.vowels > 0
            && f64::from(self.vowels) / f64::from(self.letters) <= LOW_VOWEL_RATIO
            && self.run_low_vowels;
        let case_changes = self.case_flips >= CASE_FLIP_SIGNAL && 2 * self.case_flips >= self.cased;
        u32::from(vowelless)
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

    /// The dictionary key of a capitalised spelling has the sigma forms
    /// that the standard library's full lowercase mapping gives, which
    /// applies Unicode's Final_Sigma context: apostrophes (U+2019 and the
    /// modifier letter U+02BC), marks and the ypogegrammeni are skipped,
    /// digits and hyphens end a word.
    #[test]
    fn sigma_forms_follow_the_final_sigma_context() {
        const ALPHABET: &[char] = &[
            '\u{391}', '\u{39F}', '\u{3A3}', '\u{3A3}', '\u{3A3}', '\u{3A4}', '\u{388}', 'A', 'K', '\u{2019}', '\'',
            '\u{2BC}', '\u{B7}', '\u{301}', '\u{345}', '1', '-', '.',
        ];
        let mut state = 0x0F1E_2D3C_4B5A_6978u64;
        let mut next = |n: usize| {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            (state.wrapping_mul(0x2545_F491_4F6C_DD1D) % n as u64) as usize
        };
        let (mut key, mut expected) = (String::new(), String::new());
        for _ in 0..100_000 {
            let len = 1 + next(8);
            let core: String = (0..len).map(|_| ALPHABET[next(ALPHABET.len())]).collect();
            composed_lowercase(&core, &mut key);
            expected.clear();
            normalize(Form::Nfc, &core.to_lowercase(), &mut expected);
            assert_eq!(key, expected, "{core:?}");
        }
        for (core, want) in [
            ("\u{39F}\u{3A3}\u{2019}\u{391}", "\u{3BF}\u{3C3}\u{2019}\u{3B1}"),
            ("\u{39F}\u{3A3}\u{2019}", "\u{3BF}\u{3C2}\u{2019}"),
            ("\u{3A3}\u{3A4}\u{3A1}\u{39A}\u{3A3}", "\u{3C3}\u{3C4}\u{3C1}\u{3BA}\u{3C2}"),
            ("\u{39F}\u{3A3}1", "\u{3BF}\u{3C2}1"),
            ("\u{39F}\u{3A3}\u{2BC}", "\u{3BF}\u{3C2}\u{2BC}"),
            ("\u{39F}\u{3A3}\u{2BC}\u{391}", "\u{3BF}\u{3C3}\u{2BC}\u{3B1}"),
        ] {
            composed_lowercase(core, &mut key);
            assert_eq!(key, want, "{core:?}");
        }
    }
}
