use super::*;

fn header() -> LearnVocabularyHeader {
    LearnVocabularyHeader {
        min_term_frequency: 1,
        max_terms: 0,
        lowercase: true,
        filter_stopwords: false,
        include_ngrams: true,
        min_ngram_size: 2,
        max_ngram_size: 2,
        min_pmi: -100.0,
        dictionary_artifact_id: String::new(),
        language: "en".into(),
    }
}

fn learn(h: &LearnVocabularyHeader, docs: &[&str], seeds: &[&str]) -> (Learned, Vec<Vec<String>>) {
    let mut l = Learner::new(Options::new(h, 5).unwrap());
    for d in docs {
        l.add(d);
    }
    let seeds: Vec<String> = seeds.iter().map(|s| s.to_string()).collect();
    let learned = l.finish(&seeds);
    let text = String::from_utf8(learned.bytes.clone()).unwrap();
    let rows = text.lines().skip(3).map(|l| l.split('\t').map(str::to_owned).collect()).collect();
    (learned, rows)
}

fn row<'a>(rows: &'a [Vec<String>], term: &str) -> Option<&'a [String]> {
    rows.iter().find(|r| r[0] == term).map(Vec::as_slice)
}

#[test]
fn counts_terms_and_documents_and_scores_adjacent_pairs() {
    let docs = ["New York is big. New York is old.", "York"];
    let (learned, rows) = learn(&header(), &docs, &[]);
    assert_eq!((learned.documents, learned.tokens), (2, 9));
    // tf 3 over two documents, so df 2.
    assert_eq!(row(&rows, "york").unwrap()[1..4], ["term", "3", "2"]);
    // Eight words in the first document, two runs of four: six pair
    // positions. pmi(new york) = log2((2/6) / ((2/9) * (3/9))).
    let want = ((2.0f64 / 6.0) / ((2.0 / 9.0) * (3.0 / 9.0))).log2();
    let ny = row(&rows, "new york").unwrap();
    assert_eq!(ny[1..4], ["ngram", "2", "1"]);
    assert_eq!(ny[5], format!("{want:.6}"));
    // The full stop parts "big" from the next "New".
    assert!(row(&rows, "big new").is_none());
    // Most frequent first, ties in byte order.
    let terms: Vec<&str> = rows.iter().filter(|r| r[1] == "term").map(|r| r[0].as_str()).collect();
    assert_eq!(terms, ["york", "is", "new", "big", "old"]);
    assert_eq!((learned.terms, learned.ngrams), (5, 4));
}

#[test]
fn stopwords_leave_terms_and_pair_edges_but_not_pair_middles() {
    let h = LearnVocabularyHeader { filter_stopwords: true, max_ngram_size: 3, ..header() };
    let (_, rows) = learn(&h, &["The bank of the river", "a bank of fish"], &[]);
    assert!(row(&rows, "the").is_none() && row(&rows, "of").is_none());
    assert_eq!(row(&rows, "bank").unwrap()[2], "2");
    assert!(row(&rows, "bank of").is_none(), "ends with a stopword");
    assert!(row(&rows, "of the river").is_none(), "starts with a stopword");
    assert_eq!(row(&rows, "bank of fish").unwrap()[1..4], ["ngram", "1", "1"]);
}

#[test]
fn thresholds_caps_and_seeds() {
    let h = LearnVocabularyHeader { min_term_frequency: 2, max_terms: 1, ..header() };
    let (learned, rows) = learn(&h, &["red red blue", "red green"], &["Green", "sky blue", "red"]);
    let terms: Vec<&[String]> = rows.iter().filter(|r| r[1] == "term").map(Vec::as_slice).collect();
    // red passes the frequency and the cap; green is a seed under both.
    assert_eq!(terms.len(), 2);
    assert_eq!(terms[0][0..4], ["red", "term", "3", "2"]);
    assert_eq!(terms[0][6], "1");
    assert_eq!(terms[1][0..4], ["green", "term", "1", "1"]);
    // A seed phrase the corpus never has: no counts and no pmi.
    let sky = row(&rows, "sky blue").unwrap();
    assert_eq!(sky[1..4], ["ngram", "0", "0"]);
    assert_eq!((sky[5].as_str(), sky[6].as_str()), ("", "1"));
    assert_eq!(learned.terms, 2);
}

#[test]
fn the_same_documents_give_the_same_bytes() {
    let docs = ["one two three, two three four", "three four five"];
    let (a, _) = learn(&header(), &docs, &[]);
    let (b, _) = learn(&header(), &docs, &[]);
    assert_eq!(a.bytes, b.bytes);
    let text = String::from_utf8(a.bytes).unwrap();
    assert!(text.starts_with("# turbo-vocabulary 1\n# language=en\tdocuments=2\ttokens=9\t"));
    assert_eq!(text.lines().nth(2), Some("term\tkind\ttf\tdf\tidf\tpmi\tseed"));
}

#[test]
fn refused_settings() {
    let bad = [
        LearnVocabularyHeader { min_ngram_size: 1, ..header() },
        LearnVocabularyHeader { min_ngram_size: 3, max_ngram_size: 2, ..header() },
        LearnVocabularyHeader { max_ngram_size: 6, ..header() },
        LearnVocabularyHeader { min_pmi: f64::NAN, ..header() },
        LearnVocabularyHeader { filter_stopwords: true, language: "xx".into(), ..header() },
    ];
    for h in &bad {
        assert!(Options::new(h, 5).is_err(), "{h:?}");
    }
    // Without n-grams their sizes are not read, and a region subtag
    // finds the language's list.
    assert!(Options::new(&LearnVocabularyHeader { include_ngrams: false, min_ngram_size: 0, ..header() }, 5).is_ok());
    assert!(
        Options::new(&LearnVocabularyHeader { filter_stopwords: true, language: "en-US".into(), ..header() }, 5)
            .is_ok()
    );
}

#[test]
fn what_the_learner_writes_the_spellchecker_reads() {
    let docs = ["Bonjour cour supr\u{ea}me. New York. Dix mille. San Francisco. filler filler."];
    let h = LearnVocabularyHeader { min_term_frequency: 2, max_ngram_size: 3, language: "fr".into(), ..header() };
    let untidy = [
        "  Bonjour  ",
        "  Cour  Supr\u{ca}me ",
        "  New \u{a0} York  ",
        "dix\u{3000}mille",
        "San\tFrancisco",
        "bonjour",
        "New",
        "York",
    ];
    let format = crate::vocabulary::formats::find("plain-word-list").unwrap();
    let mut seeds = crate::vocabulary::formats::headwords(format, untidy.join("\n").as_bytes(), "fr", false).unwrap();
    let xml = br#"<dictionary><entry><token>   </token></entry><entry><token>  Bonjour  </token></entry></dictionary>"#;
    let format = crate::vocabulary::formats::find("opennlp-dictionary-xml").unwrap();
    let xml_seeds = crate::vocabulary::formats::headwords(format, xml, "fr", false).unwrap();
    assert_eq!(xml_seeds, ["Bonjour"]);
    seeds.extend(xml_seeds);
    let seeds: Vec<&str> = seeds.iter().map(String::as_str).collect();
    let (learned, rows) = learn(&h, &docs, &seeds);

    let bonjour = row(&rows, "bonjour").unwrap();
    assert_eq!(bonjour[1..4], ["term", "1", "1"], "{rows:?}");
    assert_eq!((bonjour[5].as_str(), bonjour[6].as_str()), ("", "1"));
    assert_eq!(rows.iter().filter(|r| r[0] == "bonjour").count(), 1, "{rows:?}");
    let pmi = ((1.0f64 / 6.0) / ((1.0 / 11.0) * (1.0 / 11.0))).log2();
    for phrase in ["cour supr\u{ea}me", "new york", "dix mille", "san francisco"] {
        let seeded = row(&rows, phrase).unwrap();
        assert_eq!(seeded[1..4], ["ngram", "1", "1"], "{rows:?}");
        assert_eq!((seeded[5].as_str(), seeded[6].as_str()), (format!("{pmi:.6}").as_str(), "1"), "{rows:?}");
    }
    assert!(row(&rows, "bonjour cour").is_none(), "{rows:?}");
    assert!(row(&rows, "").is_none(), "{rows:?}");

    let cfg = turbo_suggest::SpellcheckConfig::default();
    let checker = turbo_suggest::QuerySpellchecker::from_vocabulary_tsv(&learned.bytes, cfg).unwrap();
    assert_eq!(checker.check_query("bonjou", &[]).corrected_query, "bonjour");
    assert_eq!(checker.check_query("new yrok", &[]).corrected_query, "new york");
}

#[test]
fn a_word_is_written_without_the_white_space_around_it() {
    // A run of letters near the tokenizer's 255-unit cut, then U+202F.
    let mut docs: Vec<String> = (250..=258).map(|n| format!("{}\u{202f}more text", "a".repeat(n))).collect();
    // The cut can leave U+202F alone as a piece, which is no word.
    docs.push(format!("{}\u{202f}\u{202f} z", "a".repeat(254)));
    docs.extend(["x\t\u{ff9e} y".to_owned(), "x \u{301} y".to_owned(), "Bonjour\u{202f}! 10\u{202f}000".to_owned()]);
    let docs: Vec<&str> = docs.iter().map(String::as_str).collect();
    let (learned, rows) = learn(&header(), &docs, &[]);
    for r in &rows {
        assert_eq!(r.len(), 7, "{r:?}");
        assert_eq!(r[0].trim_matches(char::is_whitespace), r[0], "{r:?}");
        assert!(!r[0].is_empty());
    }
    assert!(row(&rows, "\u{ff9e}").is_some() && row(&rows, "bonjour").is_some(), "{rows:?}");
    assert!(row(&rows, "10\u{202f}000").is_some(), "{rows:?}");
    // The words on both sides of the skipped piece are counted, as one run.
    assert_eq!(row(&rows, "z").map(|r| r[2].as_str()), Some("1"), "{rows:?}");
    assert!(row(&rows, &format!("{} z", "a".repeat(254))).is_some(), "{rows:?}");
    let cfg = turbo_suggest::SpellcheckConfig::default();
    turbo_suggest::QuerySpellchecker::from_vocabulary_tsv(&learned.bytes, cfg).unwrap();
}

#[test]
fn a_word_that_starts_with_a_space_and_ends_in_ascii_is_trimmed() {
    // The tokenizer joins the space to the joiner and symbol after it.
    let h = LearnVocabularyHeader { lowercase: false, ..header() };
    let (_, rows) = learn(&h, &["x \u{200d}\u{2139}A y"], &[]);
    assert!(row(&rows, "\u{200d}\u{2139}A").is_some(), "{rows:?}");
}

#[test]
fn a_seed_named_twice_is_one_row() {
    let (learned, rows) = learn(&header(), &["red blue"], &["Sky", "sky", "red", "RED", "sea foam", "Sea Foam"]);
    for term in ["sky", "red", "sea foam"] {
        assert_eq!(rows.iter().filter(|r| r[0] == term).count(), 1, "{term}");
        assert_eq!(row(&rows, term).unwrap()[6], "1", "{term}");
    }
    assert_eq!(row(&rows, "blue").unwrap()[6], "0");
    assert_eq!((learned.terms, learned.ngrams), (3, 2));
}

#[test]
fn many_seeds_are_marked_in_near_linear_time() {
    // A seed list is a whole dictionary; one scan of the rows per seed
    // took minutes here, a lookup takes well under a second.
    let n = 100_000;
    let h = LearnVocabularyHeader { include_ngrams: false, ..header() };
    let mut l = Learner::new(Options::new(&h, 5).unwrap());
    l.add(&(0..n).map(|i| format!("w{i} ")).collect::<String>());
    let mut seeds: Vec<String> = (0..n).map(|i| format!("s{i}")).collect();
    seeds.extend((0..n).step_by(7).map(|i| format!("w{i}")));
    let t = std::time::Instant::now();
    let out = l.finish(&seeds);
    assert!(t.elapsed() < std::time::Duration::from_secs(10), "{:?}", t.elapsed());
    assert_eq!(out.terms, 2 * n as u64);
}

#[test]
fn lemmatizer_dictionary_seeds_use_dictionary_row_boundaries() {
    use crate::vocabulary::formats::{find, headwords};

    let format = find("lemmatizer-dictionary").unwrap();
    let h = LearnVocabularyHeader { min_term_frequency: 2, ..header() };
    for ending in ["\n", "\r\n", "\r"] {
        let dictionary = format!("went\tVBD\tgo{ending}saw\tVBD\tsee");
        let seeds = headwords(format, dictionary.as_bytes(), "en", false).unwrap();
        assert_eq!(seeds, ["went", "saw"], "line ending {ending:?}");
        let seeds: Vec<&str> = seeds.iter().map(String::as_str).collect();
        let (_, rows) = learn(&h, &["went saw"], &seeds);
        for word in ["went", "saw"] {
            assert_eq!(row(&rows, word).map(|r| r[6].as_str()), Some("1"), "seed {word} with {ending:?}");
        }
    }
}
