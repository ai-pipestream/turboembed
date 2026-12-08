//! Canonical equivalence (#3338): every canonically equivalent spelling
//! of a core, composed, decomposed or with its marks in another order,
//! gets one verdict, with and without a dictionary, and findings span the
//! text as written.

use turbo_unicode::normalize::{Form, normalize};

use super::scripts::{CLEAN_WORDS, alone, nfd};
use super::*;

/// A combining mark belongs to the letter before it, so a decomposed
/// word gets the verdict of the composed one.
#[test]
fn decomposed_and_composed_words_score_alike() {
    let noise = [
        "\u{155}\u{163}\u{161}\u{17E}\u{10D}\u{10F}\u{148}\u{13E}",
        "\u{10D}\u{161}\u{17E}\u{148}\u{159}",
        "\u{E4}\u{C4}\u{E4}\u{C4}",
        "\u{C0}b\u{C0}b\u{C0}b",
        "\u{439}\u{43A}\u{45E}\u{43D}\u{432}",
    ];
    for word in CLEAN_WORDS.iter().chain(&noise) {
        let decomposed = nfd(word);
        assert_eq!(alone(&decomposed), alone(word), "{word} as {decomposed:?}");
    }
}

/// A unit is read in its composed form, so every canonically equivalent
/// spelling of a word gets one verdict: composed, decomposed, and with
/// its marks in either order.
#[test]
fn canonically_equivalent_spellings_get_one_verdict() {
    type Verdict = Option<(NoiseSeverity, f64)>;
    let cases: [(&[&str], Verdict); 4] = [
        // Latin i with an acute inside a Ukrainian word is the shared
        // letter i, composed or not.
        (&["\u{43C}\u{ED}\u{441}\u{442}\u{43E}", "\u{43C}i\u{301}\u{441}\u{442}\u{43E}"], None),
        // The dotted capital I lowercases to i, composed or not, so this is
        // a run of four as `IIIi` is.
        (&["\u{130}\u{130}\u{130}i", "I\u{307}I\u{307}I\u{307}i"], Some((Damaged, 0.5))),
        // A dot below and an acute in either order are one letter.
        (
            &[
                "e\u{323}\u{301}e\u{301}\u{323}e\u{323}\u{301}e\u{301}\u{323}",
                "\u{1EB9}\u{301}\u{1EB9}\u{301}\u{1EB9}\u{301}\u{1EB9}\u{301}",
                "\u{E9}\u{323}\u{E9}\u{323}\u{E9}\u{323}\u{E9}\u{323}",
            ],
            Some((Damaged, 0.5)),
        ),
        // A breve after a dot below still makes `й`, a consonant: no vowel
        // in five letters.
        (
            &[
                "\u{439}\u{323}\u{43A}\u{45E}\u{43D}\u{432}",
                "\u{438}\u{323}\u{306}\u{43A}\u{45E}\u{43D}\u{432}",
                "\u{438}\u{306}\u{323}\u{43A}\u{443}\u{306}\u{43D}\u{432}",
            ],
            Some((Damaged, 0.5)),
        ),
    ];
    for (spellings, expected) in cases {
        for spelling in spellings {
            assert_eq!(alone(spelling), expected, "{spelling:?}");
        }
    }
}

/// A core whose NFC is ASCII (U+212A KELVIN SIGN is `K`) takes the byte
/// rules, the binary-ish test included, and the dictionary is asked about
/// the lowercase of the NFC; findings span the text as written.
#[test]
fn canonical_spellings_take_the_same_rules_and_dictionary() {
    let kelvin = "\u{212A}aKaKaKaKaKaKaKaKaKaKaKa";
    assert_eq!(score(&format!("K{}", &kelvin[3..])), [f(0, 24, Binaryish, 0.5)]);
    assert_eq!(score(&format!("ok {kelvin} ok")), [f(3, 29, Binaryish, 0.5)]);
    let scorer = words(&[
        "\u{10D}tvrt",
        "clich\u{E9}",
        "r\u{E9}el",
        "\u{155}\u{163}\u{161}\u{17E}\u{10D}",
        "\u{3C3}\u{3C4}\u{3C1}\u{3BA}\u{3C2}",
    ]);
    let cases: [(&[&str], Option<NoiseSeverity>); 6] = [
        (&["\u{10D}tvrt", "c\u{30C}tvrt", "\u{10C}TVRT", "C\u{30C}TVRT"], None),
        (&["c1ich\u{E9}", "c1iche\u{301}", "C1ICHE\u{301}"], Some(Misspelled)),
        (&["r\u{E9}e1", "re\u{301}e1", "RE\u{301}E1"], Some(Misspelled)),
        (&["\u{10D}tvrtx", "c\u{30C}tvrtx"], Some(Damaged)),
        (&["\u{155}\u{163}\u{161}\u{17E}\u{10D}", "r\u{301}t\u{327}s\u{30C}z\u{30C}c\u{30C}"], None),
        // A capital sigma that ends a word lowercases to the final `ς`.
        (&["\u{3C3}\u{3C4}\u{3C1}\u{3BA}\u{3C2}", "\u{3A3}\u{3A4}\u{3A1}\u{39A}\u{3A3}"], None),
    ];
    for (spellings, expected) in cases {
        for spelling in spellings {
            let found = scorer.score(spelling, &[]).unwrap();
            assert_eq!(found.first().map(|f| f.severity), expected, "{spelling:?}");
            assert!(found.iter().all(|f| text_of(spelling, f) == *spelling), "{spelling:?}");
        }
    }
}

/// An OCR repair can make a letter that composes with the mark after
/// it (`1` + U+0301 repaired to `l` + U+0301 is `ĺ`): the candidate is
/// asked about in NFC, and the finding spans the text as written.
#[test]
fn dictionary_repair_composes_the_candidate() {
    let scorer = words(&["a\u{13A}a"]);
    let input = "a1\u{301}a";
    assert_eq!(scorer.score(input, &[]).unwrap(), [f(0, input.len(), Misspelled, 0.9)]);
}

/// A sigma takes its form from its place in the spelling that is looked
/// up, after an OCR repair too: `ΑΣ1` repairs to `ασl` (a letter follows,
/// so medial), `ΟΣl` to `ος1` (nothing follows, so final).
#[test]
fn a_repair_puts_the_sigma_in_its_place() {
    let scorer = words(&["\u{3B1}\u{3C3}l", "\u{3BF}\u{3C2}1", "\u{3BF}\u{3C3}\u{2019}\u{3B1}l"]);
    let cases = [
        ("\u{391}\u{3A3}l", None),
        ("\u{3B1}\u{3C3}1", Some(Misspelled)),
        ("\u{391}\u{3A3}1", Some(Misspelled)),
        ("\u{3B1}\u{3C2}1", Some(Misspelled)),
        ("\u{39F}\u{3A3}1", None),
        ("\u{39F}\u{3A3}l", Some(Misspelled)),
        ("\u{3BF}\u{3C3}l", Some(Misspelled)),
        // An apostrophe is case-ignorable: a letter after it keeps the
        // sigma medial, as Unicode's Final_Sigma has it.
        ("\u{3BF}\u{3C3}\u{2019}\u{3B1}1", Some(Misspelled)),
        ("\u{39F}\u{3A3}\u{2019}\u{391}1", Some(Misspelled)),
    ];
    for (text, expected) in cases {
        let found = scorer.score(text, &[]).unwrap();
        assert_eq!(found.first().map(|f| f.severity), expected, "{text}");
        assert!(found.iter().all(|f| text_of(text, f) == text), "{text}");
    }
}

/// Random words of Latin, Greek and Cyrillic letters, composed and bare,
/// with marks that compose with some of them and not others: the word,
/// its NFC and its NFD get one verdict, without a dictionary and with one
/// that holds a third of the words.
#[test]
fn random_spellings_score_as_their_normal_forms() {
    const LETTERS: &[char] = &[
        'a', 'e', 'i', 'o', 'u', 'b', 'c', 'n', 's', 'I', 'E', 'S', '\u{E9}', '\u{C9}', '\u{ED}', '\u{EF}', '\u{130}',
        '\u{131}', '\u{1EB9}', '\u{10D}', '\u{3B1}', '\u{3B9}', '\u{3BA}', '\u{3AC}', '\u{430}', '\u{438}', '\u{439}',
        '\u{456}', '\u{457}', '\u{43A}', '\u{41A}', '\u{423}', '\u{45E}', '\u{3A3}', '\u{3C3}', '\u{3C2}', '\u{B5}',
        '\u{39C}', '\u{212A}', '1', '0', 'r', 'l', 'm',
    ];
    const MARKS: &[char] = &['\u{301}', '\u{306}', '\u{307}', '\u{308}', '\u{323}', '\u{331}', '\u{342}'];
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = |n: usize| {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        (state.wrapping_mul(0x2545_F491_4F6C_DD1D) % n as u64) as usize
    };
    let spellings: Vec<[String; 3]> = (0..20_000)
        .map(|_| {
            let mut word = String::new();
            for _ in 0..3 + next(8) {
                word.push(LETTERS[next(LETTERS.len())]);
                for _ in 0..[0, 0, 0, 1, 1, 2][next(6)] {
                    word.push(MARKS[next(MARKS.len())]);
                }
            }
            let mut composed = String::new();
            normalize(Form::Nfc, &word, &mut composed);
            let decomposed = nfd(&word);
            [word, composed, decomposed]
        })
        .collect();
    // A dictionary of every third word, lowercased by the standard
    // library (full mapping, final sigma) and composed.
    let dictionary: Vec<String> = spellings
        .iter()
        .step_by(3)
        .map(|[word, ..]| {
            let mut entry = String::new();
            normalize(Form::Nfc, &word.to_lowercase(), &mut entry);
            entry
        })
        .collect();
    let with_dictionary = NoiseScorer::with_dictionary(dictionary.into_iter().collect::<HashSet<String>>());
    let verdict = |scorer: &NoiseScorer, text: &str| -> Vec<(NoiseSeverity, u64)> {
        let found = scorer.score(text, &[]).unwrap();
        found.iter().map(|f| (f.severity, f.score.to_bits())).collect()
    };
    for [word, composed, decomposed] in &spellings {
        let plain = alone(word);
        assert_eq!(alone(composed), plain, "{word:?} as {composed:?}");
        assert_eq!(alone(decomposed), plain, "{word:?} as {decomposed:?}");
        let found = verdict(&with_dictionary, word);
        assert_eq!(verdict(&with_dictionary, composed), found, "{word:?} as {composed:?} with a dictionary");
        assert_eq!(verdict(&with_dictionary, decomposed), found, "{word:?} as {decomposed:?} with a dictionary");
    }
}
