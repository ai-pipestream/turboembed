//! What the structural signals know about a character: a vowel or a
//! consonant of an alphabet that writes its vowels as letters (Latin,
//! Greek, Cyrillic), a letter that carries no such knowledge, a digit, or
//! anything else, with its case. A core is read in units: one character
//! and the combining marks after it, so a decomposed `e` + U+0301 reads
//! as the one letter `é` does.

use turbo_unicode::casemap;
use turbo_unicode::category::{GeneralCategory, general_category};
use turbo_unicode::normalize::{canonical_decomposition, compatibility_decomposition, compose};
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
    /// prolonged sound mark U+30FC, the tatweel U+0640, the micro sign,
    /// mathematical letters): it neither raises nor breaks a letter
    /// signal of its own.
    Neutral,
    /// A letter of any other script (Han, kana, Hangul, Thai, Arabic,
    /// Hebrew, the Indic scripts, Armenian, Georgian and the rest), where
    /// vowels are marks, implied or written in syllables, and words need
    /// no spaces between them: a core holding one raises no signal.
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

/// One character with the combining marks (`Mn`, `Mc`, `Me`) after it.
#[derive(Copy, Clone, Debug)]
pub(super) struct Unit<'a> {
    pub c: char,
    /// The simple lowercase mapping of `c`.
    pub lower: char,
    pub marks: &'a str,
    pub class: Class,
    pub case: Option<Case>,
}

/// Splits `core` into units.
pub(super) fn units(core: &str) -> impl Iterator<Item = Unit<'_>> {
    // Each character with its general category, `None` for ASCII.
    let mut chars = core.char_indices().map(|(at, c)| (at, c, (!c.is_ascii()).then(|| general_category(c)))).peekable();
    std::iter::from_fn(move || {
        let (at, c, category) = chars.next()?;
        let start = at + c.len_utf8();
        let mut end = start;
        while let Some(&(mark_at, mark, Some(mark_category))) = chars.peek() {
            if !mark_category.is_mark() {
                break;
            }
            end = mark_at + mark.len_utf8();
            chars.next();
        }
        let marks = &core[start..end];
        Some(match category {
            None => ascii(c, marks),
            Some(category) => classify(c, category, marks),
        })
    })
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
    let case = match category {
        Lu | Lt => Some(Case::Upper),
        Ll => Some(Case::Lower),
        _ => None,
    };
    let lower = if case == Some(Case::Upper) { casemap::lower(c) } else { c };
    let class = match category {
        Nd => Class::Digit,
        // Read a letter with its first mark composed, so a decomposed `й`
        // (`и` and a breve) is the consonant the composed one is.
        Lu | Ll | Lt | Lm | Lo => match marks.chars().next().and_then(|m| compose(c, m)) {
            Some(letter) => class_of_letter(letter, casemap::lower(letter)),
            None => class_of_letter(c, lower),
        },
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
/// `œ`, dotless `ı`, the schwas and the IPA vowels some orthographies
/// use). Greek: `α ε η ι ο υ ω`. Cyrillic: Russian `а е и о у ы э ю я`,
/// Ukrainian and Belarusian `і є`, the Turkic and Mongolian `ә ө ү ұ`,
/// Ossetian `ӕ`, the yers `ъ ь` (a vowel in Bulgarian and Old Church
/// Slavonic, a sign between consonants in Russian), and the Old Church
/// Slavonic vowels (yat, the yuses, izhitsa, omega, uk, yery and their
/// iotated forms); `й` and `ў` decompose to a vowel and a breve but are
/// consonants.
fn vowel(alphabet: Alphabet, c: char) -> bool {
    match alphabet {
        Alphabet::Latin => match c {
            'a' | 'e' | 'i' | 'o' | 'u' | 'y' => true,
            '\u{E6}' | '\u{F8}' | '\u{153}' | '\u{131}' | '\u{259}' | '\u{1DD}' | '\u{25B}' | '\u{254}' | '\u{268}'
            | '\u{289}' | '\u{28A}' | '\u{26A}' | '\u{28C}' | '\u{251}' | '\u{252}' | '\u{250}' | '\u{26F}'
            | '\u{275}' | '\u{28F}' => true,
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

/// Whether `c` is a letter that Cyrillic orthographies share with Latin:
/// Ukrainian and Belarusian `і ї` and Serbian and Macedonian `ј` with
/// their capitals, and the Latin `i ï j` that are often typed for them.
/// It does not change the script of a run of letters.
pub(super) fn shared(c: char) -> bool {
    matches!(
        c,
        'i' | 'I'
            | 'j'
            | 'J'
            | '\u{EF}'
            | '\u{CF}'
            | '\u{456}'
            | '\u{406}'
            | '\u{457}'
            | '\u{407}'
            | '\u{458}'
            | '\u{408}'
    )
}
