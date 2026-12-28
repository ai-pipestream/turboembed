//! French and Italian write a short word with an apostrophe onto the next
//! one (`l'éléphant`, `dell'università`). Its stem has to be the stem of
//! the word without it, for both apostrophes, or the two are different
//! terms in an index.

use turbo_analysis::{Analyzer, Bound, Document, Key, Provenance, Span, Spans, ViewId};
use turbo_analysis_layers::{Terms, Tokens};
use turbo_stem::{SnowballAlgorithm, SnowballStemmer, Stemmer, TermAnnotator};

const FRENCH: [(&str, &str); 13] = [
    ("l'éléphant", "éléphant"),
    ("l'elephant", "elephant"),
    ("c'était", "était"),
    ("d'eau", "eau"),
    ("j'aimais", "aimais"),
    ("m'appelle", "appelle"),
    ("n'avait", "avait"),
    ("qu'il", "il"),
    ("qu'elles", "elles"),
    ("s'arrêter", "arrêter"),
    ("t'attendre", "attendre"),
    ("l'honneur", "honneur"),
    ("d'habitude", "habitude"),
];

const ITALIAN: [(&str, &str); 12] = [
    ("l'anno", "anno"),
    ("dell'università", "università"),
    ("all'inizio", "inizio"),
    ("dall'altra", "altra"),
    ("nell'acqua", "acqua"),
    ("sull'isola", "isola"),
    ("quest'anno", "anno"),
    ("quell'uomo", "uomo"),
    ("un'opera", "opera"),
    ("d'argento", "argento"),
    ("s'intende", "intende"),
    ("tutt'altro", "altro"),
];

fn curly(word: &str) -> String {
    word.replace('\'', "\u{2019}")
}

#[test]
fn an_elided_word_has_the_stem_of_the_word_alone() {
    for (algorithm, words) in [(SnowballAlgorithm::French, &FRENCH[..]), (SnowballAlgorithm::Italian, &ITALIAN[..])] {
        let stemmer = SnowballStemmer::new(algorithm);
        for (elided, alone) in words {
            let want = stemmer.stem(alone);
            assert_eq!(stemmer.stem(elided), want, "{algorithm:?} {elided}");
            assert_eq!(stemmer.stem(&curly(elided)), want, "{algorithm:?} {}", curly(elided));
        }
    }
}

#[test]
fn an_apostrophe_that_is_no_elision_stays_and_has_one_form() {
    let french = SnowballStemmer::new(SnowballAlgorithm::French);
    let italian = SnowballStemmer::new(SnowballAlgorithm::Italian);
    for (stemmer, word) in [(french, "aujourd'hui"), (french, "prud'homme"), (italian, "c'è"), (italian, "po'")] {
        let stem = stemmer.stem(word);
        assert!(stem.contains('\''), "{word} -> {stem}");
        assert_eq!(stemmer.stem(&curly(word)), stem, "{word}");
    }
    // A word that is only the elided part has nothing left to stem.
    for word in ["l'", "d'", "qu'"] {
        assert!(!french.stem(word).is_empty(), "{word}");
    }
}

#[test]
fn no_other_language_reads_the_curly_apostrophe() {
    for algorithm in SnowballAlgorithm::ALL {
        if matches!(algorithm, SnowballAlgorithm::French | SnowballAlgorithm::Italian) {
            continue;
        }
        let stem = SnowballStemmer::new(algorithm).stem("xl\u{2019}xl");
        assert!(stem.contains('\u{2019}') && !stem.contains('\''), "{algorithm:?} {stem}");
    }
}

/// Capitals, accents and offsets through the term layer of a document: the
/// span stays the whole word as written.
#[test]
fn terms_of_a_document_share_the_stem_and_keep_their_spans() {
    let text = "L'Éléphant l\u{2019}éléphant D'ÉLÉPHANTS éléphant";
    let mut spans = Spans::new(ViewId::SOURCE);
    let mut start = 0;
    for piece in text.split(' ') {
        spans.push(Span::new(start as u32, (start + piece.len()) as u32));
        start += piece.len() + 1;
    }
    let analyzer = Analyzer::builder()
        .given(Key::<Tokens>::DEFAULT)
        .step(Bound::new(TermAnnotator::for_language("fr").unwrap()))
        .build()
        .unwrap();
    let mut doc = Document::new(text);
    doc.add(&Key::DEFAULT, Tokens { spans, sentence: None }, Provenance::by("test")).unwrap();
    let mut docs = vec![doc];
    assert!(analyzer.run(&mut docs).iter().all(Result::is_ok));
    let terms = docs[0].get::<Terms>().unwrap();
    let stems = terms.stem.as_ref().unwrap();
    assert_eq!((0..stems.len()).map(|i| stems.get(i)).collect::<Vec<_>>(), ["eleph"; 4]);
    let tokens = docs[0].get::<Tokens>().unwrap();
    let covered: Vec<&str> = tokens.spans.iter().map(|(_, s)| &text[s.range()]).collect();
    assert_eq!(covered, text.split(' ').collect::<Vec<_>>());
    assert_eq!((0..terms.surface.len()).map(|i| terms.surface.get(i)).collect::<Vec<_>>(), covered);
}
