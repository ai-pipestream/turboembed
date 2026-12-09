//! Unicode noise scoring for Latin, Greek, and Cyrillic, including
//! mixed-script and case-change signals. A letter from another script
//! makes the whole token core unscored unless the scorer classifies it
//! as neutral or reads it as a supported letter, such as the micro
//! sign read as Greek mu.

use turbo_unicode::normalize::{Form, normalize};

use super::*;

/// The single finding of `token` scored alone, as (severity, score).
pub(super) fn alone(token: &str) -> Option<(NoiseSeverity, f64)> {
    let found = score(token);
    assert!(found.len() <= 1, "{token}: {found:?}");
    found.first().map(|f| {
        assert_eq!(text_of(token, f), token, "the finding is the whole token");
        (f.severity, f.score)
    })
}

pub(super) fn nfd(text: &str) -> String {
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
fn acronyms_abbreviations_and_welsh_w_are_clean_in_every_script() {
    let clean = [
        // All-capital acronyms without vowels: РСДРП, ВЛКСМ.
        "\u{420}\u{421}\u{414}\u{420}\u{41F}",
        "\u{412}\u{41B}\u{41A}\u{421}\u{41C}",
        // Dotted and hyphenated abbreviations, judged per letter run:
        // млн.лв, млрд.лв, КХП-БНФ.
        "\u{43C}\u{43B}\u{43D}.\u{43B}\u{432}",
        "\u{43C}\u{43B}\u{440}\u{434}.\u{43B}\u{432}",
        "\u{41A}\u{425}\u{41F}-\u{411}\u{41D}\u{424}",
        // Welsh ŵ is the vowel: crŵth.
        "cr\u{175}th",
    ];
    for token in clean {
        assert_eq!(alone(token), None, "{token}");
    }
    // The lowercase acronym letters are still vowelless (рсдрп), and
    // Czech syllabic r (čtvrt) keeps its verdict: no rule here tells it
    // from consonant garbage, a dictionary does.
    assert_eq!(alone("\u{440}\u{441}\u{434}\u{440}\u{43F}"), Some((Damaged, 0.5)));
    assert_eq!(alone("\u{10D}tvrt"), Some((Damaged, 0.5)));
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
    // The micro sign is the Greek mu: one consonant seven times, changing
    // case six times, as `μΜμΜμΜμ` is.
    for token in ["\u{B5}\u{39C}\u{B5}\u{39C}\u{B5}\u{39C}\u{B5}", "\u{3BC}\u{39C}\u{3BC}\u{39C}\u{3BC}\u{39C}\u{3BC}"]
    {
        assert_eq!(alone(token), Some((Gibberish, 1.0)), "{token}");
    }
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
        "\u{1D400}\u{1D41A}\u{1D401}\u{1D41B}\u{1D402}\u{1D41C}",
        "\u{1D407}\u{1D41E}\u{1D407}\u{1D41E}\u{1D407}\u{1D41E}\u{1D407}\u{1D41E}",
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
pub(super) const CLEAN_WORDS: &[&str] = &[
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

/// The IPA vowels are vowels: a word with one of them has no vowel-less
/// signal and no run of seven consonants.
#[test]
fn ipa_vowels_are_vowels() {
    let vowels = [
        '\u{258}', '\u{25A}', '\u{25C}', '\u{25D}', '\u{25E}', '\u{264}', '\u{276}', '\u{259}', '\u{268}', '\u{1D7B}',
        '\u{1D7F}', '\u{1D8F}',
    ];
    for v in vowels {
        assert_eq!(alone(&format!("b{v}stsk")), None, "{v}");
        assert_eq!(alone(&format!("str{v}kts")), None, "{v}");
    }
}

/// Latin small-capital vowels in Phonetic Extensions (U+1D00..=U+1D2B)
/// class as vowels, so small-caps words stay clean.
#[test]
fn small_capital_vowels_are_vowels() {
    let vowels = ['\u{1D00}', '\u{1D01}', '\u{1D07}', '\u{1D0F}', '\u{1D10}', '\u{1D15}', '\u{1D1C}'];
    for v in vowels {
        assert_eq!(alone(&format!("b{v}stsk")), None, "{v}");
        assert_eq!(alone(&format!("str{v}kts")), None, "{v}");
    }
    let small_caps_words = [
        // ʜᴇʟʟᴏ, ᴡᴏʀʟᴅ, ꜱᴛʀᴇɴɢᴛʜ
        "\u{29C}\u{1D07}\u{29F}\u{29F}\u{1D0F}",
        "\u{1D21}\u{1D0F}\u{280}\u{29F}\u{1D05}",
        "\u{A731}\u{1D1B}\u{280}\u{1D07}\u{274}\u{262}\u{1D1B}\u{29C}",
    ];
    for word in small_caps_words {
        assert_eq!(alone(word), None, "{word}");
    }
}

#[test]
fn small_capital_turned_e_is_a_vowel() {
    assert_eq!(alone("b\u{2C7B}stsk"), None);
    assert_eq!(alone("str\u{2C7B}kts"), None);
    assert_eq!(alone("b\u{1D04}stsk"), Some((Damaged, 0.5)));
}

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
fn unsupported_script_cores_and_standalone_unicode_fixtures_are_clean() {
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
        // A keycap emoji is a digit with marks, not an ASCII character, so
        // four of them are not a repeat.
        "1\u{FE0F}\u{20E3}1\u{FE0F}\u{20E3}1\u{FE0F}\u{20E3}1\u{FE0F}\u{20E3}",
    ];
    for text in texts {
        assert_eq!(score(text), vec![], "{text}");
    }
}
