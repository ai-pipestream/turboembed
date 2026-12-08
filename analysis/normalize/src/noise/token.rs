//! The per-token rules of OpenNLP's `StructuralNoiseScorer`: surrounding
//! punctuation, the encoded-binary test, the structural signals and the
//! OCR confusion repair. The constants are OpenNLP's. An ASCII core takes
//! OpenNLP's rules here, byte by byte; a core with any other character
//! takes the same signals read in Unicode letters (`unicode`).

use turbo_normalize_layers::NoiseSeverity;
use turbo_unicode::category::{GeneralCategory, general_category};

use super::Dictionary;
use super::unicode;

/// Cores shorter than this are not examined.
pub(super) const MIN_CORE_LENGTH: usize = 3;
/// The shortest core that can be binary-ish.
const BINARYISH_MIN_LENGTH: usize = 24;
/// The core length at which the binary-ish score reaches 1.
const BINARYISH_SATURATION_LENGTH: f64 = 48.0;
/// Adjacent case changes that make a letters-only core binary-ish.
const BINARYISH_MIN_CASE_FLIPS: u32 = 12;
/// Adjacent case changes that make a core with digits binary-ish.
const BINARYISH_MIN_ALNUM_CASE_FLIPS: u32 = 8;
/// Consecutive consonants that raise a signal.
pub(super) const CONSONANT_RUN_SIGNAL: u32 = 7;
/// Consecutive equal characters that raise a signal.
pub(super) const REPEAT_RUN_SIGNAL: u32 = 4;
/// The largest share of vowels among letters that raises a signal.
pub(super) const LOW_VOWEL_RATIO: f64 = 0.10;
/// Letters a vowelless core needs to raise a signal.
pub(super) const VOWELLESS_MIN_LETTERS: u32 = 5;
/// Letters a core needs for the vowel share test.
pub(super) const LOW_VOWEL_MIN_LETTERS: u32 = 8;
/// The most letters an acronym-shaped run can have and still be left
/// alone by the vowel signals: an optional lowercase prefix and at
/// least three capitals after it (`HTTPS`, `cHTML`, `ccTLD`).
pub(super) const ACRONYM_MAX_LETTERS: u32 = 6;
/// Capitals an acronym-shaped run needs.
pub(super) const ACRONYM_MIN_CAPITALS: u32 = 3;
/// Letter-digit transitions that raise a signal.
pub(super) const INTERLEAVE_SIGNAL: u32 = 4;
/// Core length needed for the transition test.
pub(super) const INTERLEAVE_MIN_LENGTH: usize = 8;
/// Signals that make gibberish.
const GIBBERISH_MIN_SIGNALS: u32 = 2;
/// Signals at which the gibberish score reaches 1.
const GIBBERISH_SATURATION_SIGNALS: f64 = 4.0;
/// The score of a single-signal finding.
const DAMAGED_SCORE: f64 = 0.5;
/// The score of a core one confusion away from a dictionary word.
const MISSPELLED_SCORE: f64 = 0.9;

/// OCR substitutions tried when repairing a core, as (found, meant).
const CONFUSIONS: [(&str, &str); 10] = [
    ("rn", "m"),
    ("m", "rn"),
    ("vv", "w"),
    ("w", "vv"),
    ("cl", "d"),
    ("1", "l"),
    ("l", "1"),
    ("0", "o"),
    ("o", "0"),
    ("5", "s"),
];

/// Whether `c` is punctuation that surrounds words. In ASCII these are
/// the sentence marks, quotes and brackets, not the base64 characters
/// `+`, `/` and `=`; outside ASCII every character of general category
/// Ps, Pe, Pi, Pf or Po (curly quotes, guillemets, CJK brackets, the
/// ellipsis).
pub(crate) fn is_surrounding_punctuation(c: char) -> bool {
    if c.is_ascii() {
        return matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}');
    }
    use GeneralCategory::*;
    matches!(general_category(c), Ps | Pe | Pi | Pf | Po)
}

/// The byte range of `token` left after surrounding punctuation is
/// trimmed from both ends; empty when the token is all punctuation.
pub(crate) fn core(token: &str) -> (usize, usize) {
    let trimmed_start = token.trim_start_matches(is_surrounding_punctuation);
    let from = token.len() - trimmed_start.len();
    let to = from + trimmed_start.trim_end_matches(is_surrounding_punctuation).len();
    (from, to)
}

/// Scores one core. `lower` is a reusable buffer for the lowercase form
/// the dictionary is asked about.
pub(crate) fn score(
    core: &str,
    dictionary: Option<&dyn Dictionary>,
    lower: &mut String,
) -> Option<(NoiseSeverity, f64)> {
    if core.is_ascii() { score_ascii(core, dictionary, lower) } else { unicode::score(core, dictionary, lower) }
}

/// Scores an ASCII core.
pub(super) fn score_ascii(
    core: &str,
    dictionary: Option<&dyn Dictionary>,
    lower: &mut String,
) -> Option<(NoiseSeverity, f64)> {
    if core.len() < MIN_CORE_LENGTH {
        return None;
    }
    if let Some(d) = dictionary {
        lower.clear();
        lower.extend(core.chars().map(|c| c.to_ascii_lowercase()));
        if d.contains(lower) {
            return None;
        }
    }
    binaryish(core.as_bytes())
        .or_else(|| structural(core.as_bytes()))
        .or_else(|| dictionary.and_then(|d| misspelled(lower, d)))
}

/// Long cores in the base64 alphabet with a `+`, `/` or `=`, or with
/// frequent changes between upper and lower case.
fn binaryish(core: &[u8]) -> Option<(NoiseSeverity, f64)> {
    if core.len() < BINARYISH_MIN_LENGTH {
        return None;
    }
    let mut digit = false;
    let mut symbol = false;
    let mut case_flips = 0;
    let mut last_upper = false;
    let mut last_letter = false;
    for &c in core {
        let upper = c.is_ascii_uppercase();
        let lower = c.is_ascii_lowercase();
        if c.is_ascii_digit() {
            digit = true;
        } else if matches!(c, b'+' | b'/' | b'=') {
            symbol = true;
        } else if !upper && !lower {
            return None;
        }
        if (upper || lower) && last_letter && upper != last_upper {
            case_flips += 1;
        }
        last_letter = upper || lower;
        last_upper = upper;
    }
    let binary =
        symbol || case_flips >= BINARYISH_MIN_CASE_FLIPS || (digit && case_flips >= BINARYISH_MIN_ALNUM_CASE_FLIPS);
    binary.then(|| (NoiseSeverity::Binaryish, (core.len() as f64 / BINARYISH_SATURATION_LENGTH).min(1.0)))
}

/// One run of letters for the vowel signals. The signals are still
/// raised on the whole core as OpenNLP raises them, but a signal stands
/// only when one run of letters raises it too, so the parts of a dotted
/// or hyphenated abbreviation are judged one by one (`млн.лв`,
/// `SMS/MMS`) and no verdict is added to a core OpenNLP left clean. A
/// run with no vowel counts its `w` letters as vowels instead, as Welsh
/// writes them (`rhwng`, `sgwrs`); `w` stays a consonant in a run that
/// has a vowel, and for the consonant-run signal. An acronym-shaped run
/// (an optional lowercase prefix, then at least three capitals and no
/// lowercase after them, at most six letters: `HTTPS`, `cHTML`) raises
/// no vowel signal; its other signals still count.
#[derive(Default)]
pub(super) struct LetterRun {
    letters: u32,
    vowels: u32,
    ws: u32,
    capitals: u32,
    seen_capital: bool,
    lowercase_after_capital: bool,
}

impl LetterRun {
    pub(super) fn add(&mut self, vowel: bool, w: bool, capital: bool, lowercase: bool) {
        self.letters += 1;
        self.vowels += u32::from(vowel);
        self.ws += u32::from(w);
        if capital {
            self.capitals += 1;
            self.seen_capital = true;
        }
        if lowercase && self.seen_capital {
            self.lowercase_after_capital = true;
        }
    }

    /// Ends the run: whether it raises the vowelless and the low-vowel
    /// signal. The run is empty afterwards.
    pub(super) fn finish(&mut self) -> (bool, bool) {
        let run = std::mem::take(self);
        if run.letters == 0 {
            return (false, false);
        }
        let acronym =
            run.letters <= ACRONYM_MAX_LETTERS && run.capitals >= ACRONYM_MIN_CAPITALS && !run.lowercase_after_capital;
        if acronym {
            return (false, false);
        }
        let vowels = if run.vowels == 0 { run.ws } else { run.vowels };
        (
            run.letters >= VOWELLESS_MIN_LETTERS && vowels == 0,
            run.letters >= LOW_VOWEL_MIN_LETTERS
                && vowels > 0
                && f64::from(vowels) / f64::from(run.letters) <= LOW_VOWEL_RATIO,
        )
    }
}

/// Counts the structural signals of an ASCII core, read in lowercase: no
/// vowels in five or more letters, a vowel share of at most a tenth in
/// eight or more letters (both standing only when one letter run
/// raises them too, see `LetterRun`), seven consonants in a
/// row, four equal characters in a row (digits do not count: `10000` is
/// a number), four letter-digit transitions in eight or more
/// characters.
pub(super) fn structural(core: &[u8]) -> Option<(NoiseSeverity, f64)> {
    let mut run = LetterRun::default();
    let (mut run_vowelless, mut run_low_vowels) = (false, false);
    let (mut letters, mut vowels) = (0u32, 0u32);
    let mut consonant_run = 0;
    let mut max_consonant_run = 0;
    let mut repeat_run = 1;
    let mut max_repeat_run = 1;
    let mut interleave = 0;
    let mut last_digit = false;
    let mut last_letter = false;
    let mut last = 0u8;
    for &raw in core {
        let c = raw.to_ascii_lowercase();
        let letter = c.is_ascii_lowercase();
        let digit = c.is_ascii_digit();
        if letter {
            let vowel = matches!(c, b'a' | b'e' | b'i' | b'o' | b'u' | b'y');
            letters += 1;
            vowels += u32::from(vowel);
            run.add(vowel, c == b'w', raw.is_ascii_uppercase(), raw.is_ascii_lowercase());
            if vowel {
                consonant_run = 0;
            } else {
                consonant_run += 1;
                max_consonant_run = max_consonant_run.max(consonant_run);
            }
        } else {
            let (v, l) = run.finish();
            run_vowelless |= v;
            run_low_vowels |= l;
            consonant_run = 0;
        }
        if (letter && last_digit) || (digit && last_letter) {
            interleave += 1;
        }
        if digit {
            repeat_run = 1;
        } else {
            repeat_run = if c == last { repeat_run + 1 } else { 1 };
            max_repeat_run = max_repeat_run.max(repeat_run);
        }
        last = c;
        last_digit = digit;
        last_letter = letter;
    }
    let (v, l) = run.finish();
    run_vowelless |= v;
    run_low_vowels |= l;
    let vowelless = letters >= VOWELLESS_MIN_LETTERS && vowels == 0 && run_vowelless;
    let low_vowels = letters >= LOW_VOWEL_MIN_LETTERS
        && vowels > 0
        && f64::from(vowels) / f64::from(letters) <= LOW_VOWEL_RATIO
        && run_low_vowels;
    let signals = u32::from(vowelless)
        + u32::from(low_vowels)
        + u32::from(max_consonant_run >= CONSONANT_RUN_SIGNAL)
        + u32::from(max_repeat_run >= REPEAT_RUN_SIGNAL)
        + u32::from(core.len() >= INTERLEAVE_MIN_LENGTH && interleave >= INTERLEAVE_SIGNAL);
    verdict(signals)
}

/// Gibberish from two signals on, damage from one.
pub(super) fn verdict(signals: u32) -> Option<(NoiseSeverity, f64)> {
    if signals >= GIBBERISH_MIN_SIGNALS {
        Some((NoiseSeverity::Gibberish, (f64::from(signals) / GIBBERISH_SATURATION_SIGNALS).min(1.0)))
    } else if signals > 0 {
        Some((NoiseSeverity::Damaged, DAMAGED_SCORE))
    } else {
        None
    }
}

/// Whether one OCR substitution at one place turns the lowercase core
/// into a dictionary word. Substitutions are tried in table order, each
/// at every place it matches from the left.
pub(super) fn misspelled(lower: &str, dictionary: &dyn Dictionary) -> Option<(NoiseSeverity, f64)> {
    let non_ascii = !lower.is_ascii();
    let mut candidate = String::with_capacity(lower.len() + 1);
    let mut composed = String::new();
    for (from, to) in CONFUSIONS {
        let mut search = 0;
        while let Some(found) = lower[search..].find(from) {
            let at = search + found;
            candidate.clear();
            candidate.push_str(&lower[..at]);
            candidate.push_str(to);
            candidate.push_str(&lower[at + from.len()..]);
            let key = if non_ascii && unicode::needs_dictionary_form(&candidate) {
                unicode::dictionary_form(&candidate, &mut composed);
                &composed
            } else {
                &candidate
            };
            if dictionary.contains(key) {
                return Some((NoiseSeverity::Misspelled, MISSPELLED_SCORE));
            }
            search = at + 1;
        }
    }
    None
}
