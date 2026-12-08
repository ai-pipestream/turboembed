//! Noise outside ASCII (#3338): the signals read accented Latin, Greek
//! and Cyrillic letters, a Cyrillic word with Latin or Greek letters
//! inside it and frequent case changes among non-ASCII letters raise
//! signals of their own, and a core with a letter of a script whose
//! vowels are not letters is never examined. OpenNLP scores ASCII cores
//! only (docs/normalizers.md, "Noise scoring").

use turbo_unicode::normalize::{Form, normalize};

use super::*;

/// The single finding of `token` scored alone, as (severity, score).
fn alone(token: &str) -> Option<(NoiseSeverity, f64)> {
    let found = score(token);
    assert!(found.len() <= 1, "{token}: {found:?}");
    found.first().map(|f| {
        assert_eq!(text_of(token, f), token, "the finding is the whole token");
        (f.severity, f.score)
    })
}

fn nfd(text: &str) -> String {
    let mut out = String::new();
    normalize(Form::Nfd, text, &mut out);
    out
}

// ---------------------------------------------------------------------------
// Noise found

#[test]
fn accented_latin_noise_is_found() {
    let cases: [(&str, Option<(NoiseSeverity, f64)>); 6] = [
        // Eight consonants: no vowel and a consonant run.
        ("\u{155}\u{163}\u{161}\u{17E}\u{10D}\u{10F}\u{148}\u{13E}", Some((Gibberish, 0.5))),
        // The OpenNLP thresholds hold with accented consonants.
        ("\u{10D}\u{161}\u{17E}\u{148}\u{159}", Some((Damaged, 0.5))),
        ("\u{10D}\u{161}\u{17E}\u{148}", None),
        // Accented vowels are vowels, so these are clean.
        ("\u{10D}\u{161}\u{E1}\u{17E}\u{148}\u{159}", None),
        ("bcdfg\u{E9}", None),
        // Repeats compare lowercase letters with their marks.
        ("\u{E4}\u{C4}\u{E4}\u{C4}", Some((Damaged, 0.5))),
    ];
    for (token, expected) in cases {
        assert_eq!(alone(token), expected, "{token}");
    }
}

#[test]
fn cyrillic_noise_is_found() {
    let cases: [(&str, Option<(NoiseSeverity, f64)>); 6] = [
        ("\u{436}\u{445}\u{43A}\u{432}\u{431}\u{43D}\u{43C}\u{441}\u{434}\u{444}\u{433}", Some((Gibberish, 0.5))),
        // No vowel, eight consonants and eight equal letters in a row.
        ("\u{416}\u{416}\u{416}\u{416}\u{416}\u{416}\u{416}\u{416}", Some((Gibberish, 0.75))),
        // Six letter-digit transitions in nine characters.
        ("\u{43A}0\u{43C}\u{43F}1\u{44E}\u{442}3\u{440}", Some((Damaged, 0.5))),
        ("\u{432}\u{437}\u{431}\u{437}\u{434}", Some((Damaged, 0.5))),
        ("\u{432}\u{437}\u{431}\u{437}", None),
        // `й` and `ў` are consonants although they decompose to vowels.
        ("\u{439}\u{43A}\u{45E}\u{43D}\u{432}", Some((Damaged, 0.5))),
    ];
    for (token, expected) in cases {
        assert_eq!(alone(token), expected, "{token}");
    }
}

#[test]
fn greek_noise_is_found() {
    let cases: [(&str, Option<(NoiseSeverity, f64)>); 5] = [
        ("\u{3BE}\u{3C8}\u{3B6}\u{3C7}\u{3C6}\u{3B8}\u{3BA}\u{3BB}\u{3BC}", Some((Gibberish, 0.5))),
        // No vowel, and four sigmas in a row in lowercase (final sigma
        // is another letter).
        ("\u{3C3}\u{3A3}\u{3C3}\u{3A3}\u{3C2}", Some((Gibberish, 0.5))),
        ("\u{3C3}\u{3A3}\u{3C3}\u{3C2}\u{3B1}", None),
        // Tonos and polytonic forms decompose to vowels.
        ("\u{3C3}\u{3C4}\u{3C1}\u{1F00}\u{3BC}\u{3B2}", None),
        ("\u{3C0}\u{3C4}\u{3C1}\u{3AC}\u{3C3}\u{3BA}", None),
    ];
    for (token, expected) in cases {
        assert_eq!(alone(token), expected, "{token}");
    }
}

#[test]
fn latin_or_greek_letters_inside_a_cyrillic_word_are_damage() {
    let damaged = [
        // Latin o and a in Москва, Latin c in Спасылка, Cyrillic а in
        // Totalitas, Greek ο in море.
        "\u{41C}o\u{441}\u{43A}\u{432}a",
        "\u{41C}o\u{441}\u{43A}\u{432}\u{430}",
        "\u{421}\u{43F}\u{430}c\u{44B}\u{43B}\u{43A}\u{430}",
        "Tot\u{430}litas",
        "\u{43C}\u{3BF}\u{440}\u{435}",
        // The Ukrainian modifier apostrophe is a letter of no script: the
        // run goes on through it, so Latin o after it is inside the word.
        "\u{43C}\u{2BC}o\u{440}\u{435}",
    ];
    for token in damaged {
        assert_eq!(alone(token), Some((Damaged, 0.5)), "{token}");
    }
    let clean = [
        // One change of script: a Latin prefix or suffix (the Russian
        // notation of an input voltage, a kinetic energy), the last
        // letter only.
        "U\u{432}\u{445}",
        "E\u{43A}\u{438}\u{43D}",
        "\u{41C}\u{43E}\u{441}\u{43A}\u{432}a",
        // A hyphen or apostrophe ends the run of letters.
        "iPhone-\u{43E}\u{432}",
        "SMS-\u{43A}\u{430}",
        // Latin i and j typed for Ukrainian, Belarusian and Serbian
        // letters change no script.
        "\u{43C}i\u{441}\u{442}\u{43E}",
        "\u{441}i\u{442}\u{443}\u{430}\u{446}\u{44B}\u{44F}\u{445}",
        "\u{41C}i\u{43D}i\u{441}\u{442}\u{44D}\u{440}\u{441}\u{442}\u{432}\u{430}",
        "\u{43A}\u{440}\u{430}j",
        // Latin and Greek mix in science.
        "I\u{3BA}B\u{3B1}",
        "NF-\u{3BA}B",
        "\u{3BC}mol",
        "\u{B5}mol",
        "A\u{3B2}42",
        "PPAR\u{3B3}",
    ];
    for token in clean {
        assert_eq!(alone(token), None, "{token}");
    }
}

#[test]
fn frequent_case_changes_among_non_ascii_letters_are_damage() {
    let damaged = [
        "\u{41F}\u{440}\u{418}\u{432}\u{415}\u{442}",
        "\u{41F}\u{440}\u{418}\u{432}\u{415}\u{442}\u{41C}\u{438}\u{420}",
        "\u{C0}b\u{C0}b\u{C0}b",
        // Five changes among ten cased letters: half.
        "\u{41F}\u{440}\u{418}\u{432}\u{415}\u{442}\u{430}\u{431}\u{432}\u{433}",
        // A modifier letter between Cyrillic letters neither counts nor
        // breaks the changes.
        "\u{41F}\u{440}\u{2BC}\u{418}\u{432}\u{415}\u{442}",
    ];
    for token in damaged {
        assert_eq!(alone(token), Some((Damaged, 0.5)), "{token}");
    }
    // UTF-8 Cyrillic read as Windows-1251: case changes, and the micro
    // sign (UTF-8 `е`), read as the Greek mu, changes the script twice.
    let mojibake = "\u{420}\u{45F}\u{421}\u{402}\u{420}\u{451}\u{420}\u{406}\u{420}\u{B5}\u{421}";
    assert_eq!(alone(mojibake), Some((Gibberish, 0.5)));
    let clean = [
        // Four changes, and five among eleven cased letters.
        "\u{41F}\u{440}\u{418}\u{432}\u{415}",
        "\u{41F}\u{440}\u{418}\u{432}\u{415}\u{442}\u{430}\u{431}\u{432}\u{433}\u{434}",
        // Names, units and abbreviations with a few changes.
        "\u{41C}\u{430}\u{43A}\u{414}\u{43E}\u{43D}\u{430}\u{43B}\u{44C}\u{434}\u{441}",
        "\u{413}\u{43E}\u{441}\u{414}\u{443}\u{43C}\u{430}",
        "\u{43A}\u{412}\u{442}",
        "\u{41C}\u{44D}\u{412}",
        "\u{412}\u{41A}\u{43E}\u{43D}\u{442}\u{430}\u{43A}\u{442}\u{435}",
        // ASCII keeps OpenNLP's verdict: case is only a binary-ish test there.
        "AbAbAb",
        "AbAbAbAbAbAbAbAbAbAbAbA",
        // Changes between two ASCII letters do not count, so a Greek
        // prefix or a subscript digit leaves a chemical formula clean.
        "\u{3B1}-CuInSe\u{2082}",
        "\u{3B1}CuInSe\u{2082}",
        "CuInSe\u{2082}",
        "\u{3B1}-NaCl",
        "\u{3B2}-MnO\u{2082}CuInSeGaAs",
        // Mathematical letters are of no alphabet and carry no case here.
        "\u{1D434}\u{1D465}\u{1D435}\u{1D466}\u{1D436}\u{1D467}",
        "\u{1D400}\u{1D41B}\u{1D402}\u{1D41D}\u{1D404}\u{1D41F}",
    ];
    for token in clean {
        assert_eq!(alone(token), None, "{token}");
    }
}

// ---------------------------------------------------------------------------
// Clean text stays clean

/// Words of Latin, Greek and Cyrillic orthographies with diacritics,
/// unusual vowels, long consonant clusters, apostrophes, mixed case, the
/// yers of Bulgarian and Old Church Slavonic, and a titlo.
const CLEAN_WORDS: &[&str] = &[
    "\u{153}uvre",
    "na\u{EF}ve",
    "\u{E6}blegr\u{F8}d",
    "fj\u{F8}snisse",
    "Stra\u{DF}e",
    "\u{C4}rzte",
    "gr\u{F6}\u{DF}te",
    "Sch\u{F6}nheit",
    "szcz\u{119}\u{15B}cie",
    "chrz\u{105}szcz",
    "\u{17A}d\u{17A}b\u{142}o",
    "bezwzgl\u{119}dny",
    "\u{10D}tvrtlet\u{ED}",
    "nejkr\u{E1}sn\u{11B}j\u{161}\u{ED}",
    "\u{161}tvrtok",
    "\u{131}\u{15F}\u{131}k",
    "k\u{131}l\u{131}\u{E7}",
    "Az\u{259}rbaycan",
    "Nguy\u{1EC5}n",
    "nghi\u{EA}ng",
    "nh\u{1EEF}ng",
    "\u{FE}j\u{F3}\u{F0}f\u{E9}lagi\u{F0}",
    "gy\u{171}r\u{171}",
    "\u{15F}tiin\u{163}\u{103}",
    "G\u{127}awdex",
    "\u{17E}mogus",
    "\u{161}\u{137}\u{113}rsl\u{12B}nija",
    "\u{1EF3}sgrifennwyd",
    "\u{437}\u{434}\u{440}\u{430}\u{432}\u{441}\u{442}\u{432}\u{443}\u{439}\u{442}\u{435}",
    "\u{447}\u{443}\u{432}\u{441}\u{442}\u{432}",
    "\u{431}\u{43E}\u{434}\u{440}\u{441}\u{442}\u{432}\u{43E}\u{432}\u{430}\u{442}\u{44C}",
    "\u{43E}\u{431}\u{44A}\u{44F}\u{432}\u{43B}\u{435}\u{43D}\u{438}\u{435}",
    "\u{43C}\u{2BC}\u{44F}\u{441}\u{43E}",
    "\u{43F}'\u{44F}\u{442}\u{44C}",
    "\u{457}\u{436}\u{430}\u{43A}",
    "\u{41A}\u{438}\u{457}\u{432}",
    "\u{45E}\u{441}\u{451}",
    "\u{447}\u{435}\u{442}\u{432}\u{44A}\u{440}\u{442}\u{44A}\u{43A}",
    "\u{441}\u{43C}\u{44A}\u{440}\u{442}",
    "\u{43C}\u{44A}\u{436}\u{44A}\u{442}",
    "\u{459}\u{443}\u{431}\u{430}\u{432}",
    "\u{452}\u{430}\u{43A}",
    "\u{408}\u{443}\u{433}\u{43E}\u{441}\u{43B}\u{430}\u{432}\u{438}\u{458}\u{430}",
    "\u{455}\u{432}\u{435}\u{437}\u{434}\u{430}",
    "\u{45C}\u{435}\u{440}\u{43A}\u{430}",
    "\u{49A}\u{430}\u{437}\u{430}\u{49B}\u{441}\u{442}\u{430}\u{43D}",
    "\u{43C}\u{435}\u{43C}\u{43B}\u{435}\u{43A}\u{435}\u{442}\u{442}\u{456}\u{43A}",
    "\u{49B}\u{4B1}\u{49B}\u{44B}\u{49B}",
    "\u{4E9}\u{440}\u{433}\u{4E9}\u{4E9}",
    "\u{431}\u{A651}\u{441}\u{442}\u{44A}",
    "\u{43A}\u{440}\u{44A}\u{432}\u{44C}",
    "\u{447}\u{43B}\u{483}\u{432}\u{43A}\u{44A}",
    "\u{442}\u{440}\u{44C}\u{441}\u{442}\u{44C}",
    "\u{395}\u{3BB}\u{3BB}\u{3B7}\u{3BD}\u{3B9}\u{3BA}\u{3AC}",
    "\u{3B5}\u{3C7}\u{3B8}\u{3C1}\u{3CC}\u{3C2}",
    "\u{3C3}\u{3C6}\u{3C1}\u{3B1}\u{3B3}\u{3AF}\u{3B4}\u{3B1}",
    "\u{3A0}\u{3C4}\u{3BF}\u{3BB}\u{3B5}\u{3BC}\u{3B1}\u{3AF}\u{3BF}\u{3C2}",
    "\u{391}\u{398}\u{397}\u{39D}\u{391}",
    "\u{1F04}\u{3BD}\u{3B8}\u{3C1}\u{3C9}\u{3C0}\u{3BF}\u{3C2}",
    "\u{1FE0}\u{3B4}\u{3AE}",
    // Fullwidth letters and ligatures read through their compatibility
    // decomposition.
    "\u{FF34}\u{FF4F}\u{FF4B}\u{FF59}\u{FF4F}",
    "\u{FB01}fths",
];

#[test]
fn words_with_diacritics_greek_and_cyrillic_are_clean() {
    for word in CLEAN_WORDS {
        assert_eq!(alone(word), None, "{word}");
    }
    let text = CLEAN_WORDS.join(" ");
    assert_eq!(score(&text), vec![]);
}

/// The Snowball vocabularies and stopword lists in this repository: real
/// words of fifteen languages, Russian and Bulgarian among them.
const WORD_LISTS: [&str; 19] = [
    include_str!("../../../stem/tests/inputs/danish.txt"),
    include_str!("../../../stem/tests/inputs/dutch.txt"),
    include_str!("../../../stem/tests/inputs/finnish.txt"),
    include_str!("../../../stem/tests/inputs/german.txt"),
    include_str!("../../../stem/tests/inputs/hungarian.txt"),
    include_str!("../../../stem/tests/inputs/irish.txt"),
    include_str!("../../../stem/tests/inputs/italian.txt"),
    include_str!("../../../stem/tests/inputs/norwegian.txt"),
    include_str!("../../../stem/tests/inputs/portuguese.txt"),
    include_str!("../../../stem/tests/inputs/romanian.txt"),
    include_str!("../../../stem/tests/inputs/russian.txt"),
    include_str!("../../../stem/tests/inputs/spanish.txt"),
    include_str!("../../../stem/tests/inputs/swedish.txt"),
    include_str!("../../../stem/tests/inputs/turkish.txt"),
    include_str!("../../../stopword/data/bg.txt"),
    include_str!("../../../stopword/data/ru.txt"),
    include_str!("../../../stopword/data/de.txt"),
    include_str!("../../../stopword/data/fr.txt"),
    include_str!("../../../stopword/data/fi.txt"),
];

#[test]
fn snowball_words_and_stopwords_are_clean() {
    let mut non_ascii = 0;
    for list in WORD_LISTS {
        for word in list.lines().filter(|l| !l.starts_with('#')).filter_map(|l| l.split_whitespace().next()) {
            non_ascii += usize::from(!word.is_ascii());
            assert_eq!(alone(word), None, "{word}");
        }
    }
    // The lists hold non-ASCII words for the test to be about.
    assert!(non_ascii > 2000, "{non_ascii}");
}

#[test]
fn scripts_without_vowel_letters_are_never_flagged() {
    let texts = [
        // Repeated ideographs, kana prolonged sound marks, dates and Latin
        // words without spaces in Chinese, Japanese and Korean.
        "\u{54C8}\u{54C8}\u{54C8}\u{54C8}\u{54C8}",
        "2023\u{5E74}12\u{6708}7\u{65E5}",
        "\u{4F7F}\u{7528}Python\u{7F16}\u{7A0B}",
        "\u{3059}\u{3054}\u{30FC}\u{30FC}\u{30FC}\u{3044}",
        "\u{6771}\u{4EAC}\u{3067}HTTPS\u{3092}\u{4F7F}\u{3046}",
        "\u{FF34}\u{30B7}\u{30E3}\u{30C4}",
        "2023\u{B144}12\u{C6D4}7\u{C77C}",
        // Thai with a repeated letter, a Latin brand and Thai digits.
        "\u{E21}\u{E32}\u{E01}\u{E01}\u{E01}\u{E01}\u{E01}",
        "\u{E43}\u{E0A}\u{E49}iPhone\u{E44}\u{E14}\u{E49}",
        "\u{E55}\u{E55}\u{E55}\u{E55}\u{E55}",
        // Arabic with tatweels, Arabic-Indic digits, Hebrew with points,
        // Persian with ZWNJ.
        "\u{643}\u{640}\u{640}\u{640}\u{640}\u{640}\u{62A}\u{627}\u{628}",
        "\u{661}\u{660}\u{660}\u{660}\u{660}",
        "\u{5E9}\u{5C1}\u{5DC}\u{5D5}\u{5DD}",
        "\u{645}\u{6CC}\u{200C}\u{62E}\u{648}\u{627}\u{647}\u{645}",
        // Devanagari, Tamil, Ethiopic, Armenian, and a Georgian word with
        // eight consonants in a row.
        "\u{939}\u{93F}\u{928}\u{94D}\u{926}\u{940}",
        "\u{BA4}\u{BAE}\u{BBF}\u{BB4}\u{BCD}",
        "\u{12A2}\u{1275}\u{12EE}\u{1335}\u{12EB}",
        "\u{544}\u{56F}\u{580}\u{57F}\u{579}\u{575}\u{561}\u{576}",
        "\u{10D2}\u{10D5}\u{10E4}\u{10E0}\u{10EA}\u{10E5}\u{10D5}\u{10DC}\u{10D8}",
        // Fancy text and rating stars are not letters of any alphabet.
        "\u{1D407}\u{1D41E}\u{1D425}\u{1D425}\u{1D428}",
        "\u{2605}\u{2605}\u{2605}\u{2605}\u{2606}",
    ];
    for text in texts {
        assert_eq!(score(text), vec![], "{text}");
    }
}

// ---------------------------------------------------------------------------
// Properties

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
    let scorer = words(&["\u{10D}tvrt", "clich\u{E9}"]);
    let cases: [(&[&str], Option<NoiseSeverity>); 3] = [
        (&["\u{10D}tvrt", "c\u{30C}tvrt", "\u{10C}TVRT", "C\u{30C}TVRT"], None),
        (&["c1ich\u{E9}", "c1iche\u{301}", "C1ICHE\u{301}"], Some(Misspelled)),
        (&["\u{10D}tvrtx", "c\u{30C}tvrtx"], Some(Damaged)),
    ];
    for (spellings, expected) in cases {
        for spelling in spellings {
            let found = scorer.score(spelling, &[]).unwrap();
            assert_eq!(found.first().map(|f| f.severity), expected, "{spelling:?}");
            assert!(found.iter().all(|f| text_of(spelling, f) == *spelling), "{spelling:?}");
        }
    }
}

#[test]
fn dictionary_repair_composes_the_candidate() {
    let scorer = words(&["a\u{13A}a"]);
    let input = "a1\u{301}a";
    assert_eq!(scorer.score(input, &[]).unwrap(), [f(0, input.len(), Misspelled, 0.9)]);
}

/// Random words of Latin, Greek and Cyrillic letters, composed and bare,
/// with marks that compose with some of them and not others: the word,
/// its NFC and its NFD get one verdict.
#[test]
fn random_spellings_score_as_their_normal_forms() {
    const LETTERS: &[char] = &[
        'a', 'e', 'i', 'o', 'u', 'b', 'c', 'n', 's', 'I', 'E', 'S', '\u{E9}', '\u{C9}', '\u{ED}', '\u{EF}', '\u{130}',
        '\u{131}', '\u{1EB9}', '\u{10D}', '\u{3B1}', '\u{3B9}', '\u{3BA}', '\u{3AC}', '\u{430}', '\u{438}', '\u{439}',
        '\u{456}', '\u{457}', '\u{43A}', '\u{41A}', '\u{423}', '\u{45E}',
    ];
    const MARKS: &[char] = &['\u{301}', '\u{306}', '\u{307}', '\u{308}', '\u{323}', '\u{331}', '\u{342}'];
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = |n: usize| {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        (state.wrapping_mul(0x2545_F491_4F6C_DD1D) % n as u64) as usize
    };
    for _ in 0..20_000 {
        let mut word = String::new();
        for _ in 0..3 + next(8) {
            word.push(LETTERS[next(LETTERS.len())]);
            for _ in 0..[0, 0, 0, 1, 1, 2][next(6)] {
                word.push(MARKS[next(MARKS.len())]);
            }
        }
        let mut composed = String::new();
        normalize(Form::Nfc, &word, &mut composed);
        let verdict = alone(&word);
        assert_eq!(alone(&composed), verdict, "{word:?} as {composed:?}");
        assert_eq!(alone(&nfd(&word)), verdict, "{word:?} as {:?}", nfd(&word));
    }
}
