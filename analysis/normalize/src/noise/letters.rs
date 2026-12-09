//! What the structural signals know about a character: a vowel or a
//! consonant of an alphabet that writes its vowels as letters (Latin,
//! Greek, Cyrillic), a letter that carries no such knowledge, a digit, or
//! anything else, with its case. A core is read in units: one character
//! and the combining marks after it, each read in its composed form
//! (NFC), so every canonically equivalent spelling of a unit, `é` or `e`
//! + U+0301, `ẹ́` with its marks in either order, is the same unit.

use turbo_unicode::casemap;
use turbo_unicode::category::{GeneralCategory, general_category};
use turbo_unicode::normalize::{
    Form, QuickCheck, canonical_decomposition, compatibility_decomposition, normalize, quick_check,
};
use turbo_unicode::script::{Script, script};

/// The alphabets whose vowels are letters, so the vowel signals apply.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Alphabet {
    Latin,
    Greek,
    Cyrillic,
}

/// What one unit is to the signals.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Class {
    Vowel(Alphabet),
    Consonant(Alphabet),
    /// A letter of the Common script (the modifier apostrophe U+02BC, the
    /// prolonged sound mark U+30FC, the tatweel U+0640, mathematical
    /// letters) other than the micro sign: it neither raises nor breaks a
    /// letter signal of its own, and carries no case here.
    Neutral,
    /// A letter of any other script (Han, kana, Hangul, Thai, Arabic,
    /// Hebrew, the Indic scripts, Armenian, Georgian and the rest): most
    /// write vowels as marks, imply them or write syllables, and some need
    /// no spaces; Armenian and Georgian write vowels as letters, though
    /// Georgian opens with long consonant clusters and neither has vowel
    /// tables or a measurement here. A core holding one raises no signal.
    Foreign,
    /// A decimal digit (`Nd`) of any script.
    Digit,
    /// Punctuation, symbols, format characters, and a combining mark with
    /// no character before it.
    Other,
}

/// A unit's case, from its general category: `Lu` and `Lt` are upper,
/// `Ll` lower, anything else has none.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Case {
    Upper,
    Lower,
}

/// One character with the combining marks (`Mn`, `Mc`, `Me`) after it,
/// in its composed form: `c` is the first character of the unit's NFC
/// and `marks` the rest, the marks that compose with nothing, in
/// canonical order.
#[derive(Copy, Clone, Debug)]
pub(super) struct Unit<'a> {
    pub c: char,
    /// The simple lowercase mapping of `c`.
    pub lower: char,
    pub marks: &'a str,
    pub class: Class,
    pub case: Option<Case>,
}

impl Unit<'_> {
    /// Whether the unit is outside ASCII: a non-ASCII character, or an
    /// ASCII one with a mark that composes with nothing.
    pub fn non_ascii(&self) -> bool {
        !self.c.is_ascii() || !self.marks.is_empty()
    }
}

/// Calls `f` with each unit of `core` in turn until it returns `false`,
/// and returns whether it saw them all. A unit lives for one call, as
/// the marks of a unit whose spelling is not NFC are in a buffer reused
/// for the next.
pub(super) fn each_unit(core: &str, mut f: impl FnMut(Unit<'_>) -> bool) -> bool {
    // Each character with its general category, `None` for ASCII.
    let mut chars = core.char_indices().map(|(at, c)| (at, c, (!c.is_ascii()).then(|| general_category(c)))).peekable();
    let mut composed = String::new();
    while let Some((at, c, category)) = chars.next() {
        let start = at + c.len_utf8();
        let mut end = start;
        while let Some(&(mark_at, mark, Some(mark_category))) = chars.peek() {
            if !mark_category.is_mark() {
                break;
            }
            end = mark_at + mark.len_utf8();
            chars.next();
        }
        // A lone character is its own NFC unless its quick check is No.
        let unit = match category {
            None if start == end => ascii(c, ""),
            Some(category) if start == end && quick_check(Form::Nfc, c) != QuickCheck::No => classify(c, category, ""),
            _ => read_composed(&core[at..end], &mut composed),
        };
        if !f(unit) {
            return false;
        }
    }
    true
}

/// The unit `text` (a character and its marks) read in NFC, which
/// `composed` holds afterwards.
fn read_composed<'a>(text: &str, composed: &'a mut String) -> Unit<'a> {
    composed.clear();
    normalize(Form::Nfc, text, composed);
    let composed: &'a str = composed;
    let mut chars = composed.chars();
    let c = chars.next().expect("NFC of a character is not empty");
    let marks = chars.as_str();
    if c.is_ascii() { ascii(c, marks) } else { classify(c, general_category(c), marks) }
}

#[inline]
fn ascii(c: char, marks: &str) -> Unit<'_> {
    let (class, case) = match c {
        'a' | 'e' | 'i' | 'o' | 'u' | 'y' => (Class::Vowel(Alphabet::Latin), Some(Case::Lower)),
        'A' | 'E' | 'I' | 'O' | 'U' | 'Y' => (Class::Vowel(Alphabet::Latin), Some(Case::Upper)),
        'a'..='z' => (Class::Consonant(Alphabet::Latin), Some(Case::Lower)),
        'A'..='Z' => (Class::Consonant(Alphabet::Latin), Some(Case::Upper)),
        '0'..='9' => (Class::Digit, None),
        _ => (Class::Other, None),
    };
    Unit { c, lower: c.to_ascii_lowercase(), marks, class, case }
}

fn classify(c: char, category: GeneralCategory, marks: &str) -> Unit<'_> {
    use GeneralCategory::*;
    // The micro sign, the one letter of Latin-1 of no script, is read as
    // the Greek mu its compatibility decomposition is: in UTF-8 Cyrillic
    // read as Windows-1251 it is the trail byte of `е`.
    let c = if c == '\u{B5}' { '\u{3BC}' } else { c };
    let case = match category {
        Lu | Lt => Some(Case::Upper),
        Ll => Some(Case::Lower),
        _ => None,
    };
    let lower = if case == Some(Case::Upper) { casemap::lower(c) } else { c };
    let class = match category {
        Nd => Class::Digit,
        Lu | Ll | Lt | Lm | Lo => class_of_letter(c, lower),
        _ => Class::Other,
    };
    Unit { c, lower, marks, class, case }
}

/// The class of a non-ASCII letter, by its script; `lower` is its
/// lowercase mapping.
fn class_of_letter(letter: char, lower: char) -> Class {
    let alphabet = match script(letter) {
        Script::Latin => Alphabet::Latin,
        Script::Greek => Alphabet::Greek,
        Script::Cyrillic => Alphabet::Cyrillic,
        Script::Common | Script::Inherited => return Class::Neutral,
        _ => return Class::Foreign,
    };
    if vowel(alphabet, lower) { Class::Vowel(alphabet) } else { Class::Consonant(alphabet) }
}

/// Whether the lowercase letter `c` is a vowel of `alphabet`: listed, or
/// decomposing to a listed vowel.
///
/// Latin: ASCII `aeiouy` and the vowels with no decomposition (`æ`, `ø`,
/// `œ`, dotless `ı`, the schwas, the IPA vowels some orthographies use,
/// the Latin small-capital vowels, and small capital turned E). Greek:
/// `α ε η ι ο υ ω`. Cyrillic: Russian `а е и о у ы э ю я`, Ukrainian and
/// Belarusian `і є`, the Turkic and Mongolian `ә ө ү ұ`, Ossetian `ӕ`, the
/// yers `ъ ь` (a vowel in Bulgarian and Old Church Slavonic, a sign between
/// consonants in Russian), and the Old Church Slavonic vowels (yat, the
/// yuses, izhitsa, omega, uk, yery and their iotated forms); `й` and `ў`
/// decompose to a vowel and a breve but are consonants.
fn vowel(alphabet: Alphabet, c: char) -> bool {
    match alphabet {
        Alphabet::Latin => match c {
            'a' | 'e' | 'i' | 'o' | 'u' | 'y' => true,
            '\u{E6}' | '\u{F8}' | '\u{153}' | '\u{131}' | '\u{259}' | '\u{1DD}' | '\u{25B}' | '\u{254}' | '\u{268}'
            | '\u{289}' | '\u{28A}' | '\u{26A}' | '\u{28C}' | '\u{251}' | '\u{252}' | '\u{250}' | '\u{26F}'
            | '\u{275}' | '\u{28F}' | '\u{258}' | '\u{25A}' | '\u{25C}' | '\u{25D}' | '\u{25E}' | '\u{264}'
            | '\u{276}' | '\u{1D00}' | '\u{1D01}' | '\u{1D07}' | '\u{1D0F}' | '\u{1D10}' | '\u{1D15}' | '\u{1D1C}'
            | '\u{1D7B}' | '\u{1D7F}' | '\u{1D8F}' | '\u{2C7B}' => true,
            'b'..='z' => false,
            _ => decomposes_to_vowel(alphabet, c),
        },
        Alphabet::Greek => match c {
            '\u{3B1}' | '\u{3B5}' | '\u{3B7}' | '\u{3B9}' | '\u{3BF}' | '\u{3C5}' | '\u{3C9}' => true,
            '\u{3B1}'..='\u{3C9}' => false,
            _ => decomposes_to_vowel(alphabet, c),
        },
        Alphabet::Cyrillic => match c {
            '\u{439}' | '\u{45E}' => false,
            '\u{430}' | '\u{435}' | '\u{438}' | '\u{43E}' | '\u{443}' | '\u{44A}' | '\u{44B}' | '\u{44C}'
            | '\u{44D}' | '\u{44E}' | '\u{44F}' | '\u{456}' | '\u{454}' | '\u{4D9}' | '\u{4E9}' | '\u{4AF}'
            | '\u{4B1}' | '\u{4D5}' | '\u{463}' | '\u{465}' | '\u{467}' | '\u{469}' | '\u{46B}' | '\u{46D}'
            | '\u{475}' | '\u{461}' | '\u{47B}' | '\u{47D}' | '\u{47F}' | '\u{479}' | '\u{A64B}' | '\u{A64F}'
            | '\u{A651}' | '\u{A657}' | '\u{A659}' | '\u{A65B}' | '\u{A65D}' => true,
            '\u{430}'..='\u{44F}' => false,
            _ => decomposes_to_vowel(alphabet, c),
        },
    }
}

/// Whether `c` decomposes to a vowel of `alphabet`: canonically to a
/// vowel and marks, else by compatibility (fullwidth letters, ligatures
/// such as `ﬁ`) to letters of which one is a vowel.
fn decomposes_to_vowel(alphabet: Alphabet, c: char) -> bool {
    if let Some(parts) = canonical_decomposition(c) {
        return vowel(alphabet, casemap::lower(parts[0]));
    }
    compatibility_decomposition(c).is_some_and(|parts| parts.iter().any(|&p| vowel(alphabet, casemap::lower(p))))
}

/// Whether the lowercase letter `c` is a Latin `w`, with or without
/// marks (`ŵ`, `ẅ`) or in a compatibility form (fullwidth `ｗ`): the
/// vowel Welsh writes where other Latin orthographies write a
/// consonant.
pub(super) fn is_w(c: char) -> bool {
    let mut base = c;
    while let Some(parts) = canonical_decomposition(base) {
        base = parts[0];
    }
    base == 'w' || compatibility_decomposition(base).is_some_and(|parts| casemap::lower(parts[0]) == 'w')
}

/// Whether `c` is a letter that Cyrillic orthographies share with Latin:
/// Ukrainian and Belarusian `і` and Serbian and Macedonian `ј` with their
/// capitals, the Latin `i j` that are often typed for them, and any of
/// these with marks (`ї`, `ï`, a stressed `í`). It does not change the
/// script of a run of letters.
pub(super) fn shared(c: char) -> bool {
    let mut base = c;
    while let Some(parts) = canonical_decomposition(base) {
        base = parts[0];
    }
    matches!(base, 'i' | 'I' | 'j' | 'J' | '\u{456}' | '\u{406}' | '\u{458}' | '\u{408}')
}
