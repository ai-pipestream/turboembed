//! `QuerySpellchecker::from_vocabulary_tsv` reads a `# turbo-vocabulary 1`
//! artifact as `LearnVocabulary` writes it (docs/grpc-vocabulary.md) and
//! refuses one that breaks the format instead of loading fewer rows.

use turbo_suggest::{QuerySpellchecker, SpellcheckConfig};

const HEAD: &str = "# turbo-vocabulary 1\n# language=en\tdocuments=100\ttokens=600\n\
                    term\tkind\ttf\tdf\tidf\tpmi\tseed\n";

const ROWS: &str = "court\tterm\t40\t40\t0.9\t\t0\n\
                    supreme\tterm\t40\t40\t0.9\t\t0\n\
                    cart\tterm\t60\t60\t0.5\t\t0\n\
                    supreme court\tngram\t40\t40\t0.9\t6.5\t0\n";

fn load(text: &str) -> Result<QuerySpellchecker, String> {
    QuerySpellchecker::from_vocabulary_tsv(text.as_bytes(), SpellcheckConfig::default())
}

#[test]
fn a_learned_vocabulary_corrects_with_its_terms() {
    let checker = load(&format!("{HEAD}{ROWS}")).unwrap();
    let res = checker.check_query("supreem court", &[]);
    assert_eq!(res.corrected_query, "supreme court");
}

#[test]
fn a_vocabulary_with_no_rows_loads_and_changes_nothing() {
    let checker = load(HEAD).unwrap();
    assert!(!checker.check_query("supreem court", &[]).did_change);
}

#[test]
fn a_vocabulary_cut_to_three_fields_is_refused() {
    let cut: String = ROWS.lines().map(|l| l.splitn(4, '\t').take(3).collect::<Vec<_>>().join("\t") + "\n").collect();
    let e = load(&format!("{HEAD}{cut}")).err().unwrap();
    assert_eq!(e, "line 4: 3 fields, expected 7");
}

#[test]
fn text_without_the_format_line_is_refused() {
    let e = load(ROWS).err().unwrap();
    assert_eq!(e, "line 1: expected \"# turbo-vocabulary 1\"");
}

#[test]
fn a_bad_count_or_kind_is_refused() {
    let e = load(&format!("{HEAD}{ROWS}court house\tngram\tmany\t1\t0.1\t1.0\t0\n")).err().unwrap();
    assert_eq!(e, "line 8: tf \"many\" is not a whole number");
    let e = load(&format!("{HEAD}{ROWS}courts\tplural\t3\t1\t0.1\t\t0\n")).err().unwrap();
    assert_eq!(e, "line 8: kind \"plural\", expected \"term\" or \"ngram\"");
}

/// `court`, `supreme` and the more frequent `cart`, with fillers, so that
/// only the bigram picks `court` for `cort` after `supreme`. The learner writes
/// all term rows first, then n-gram rows in descending count order.
fn court_or_cart(ngram: &str, term_seeds: &str, ngram_seeds: &str) -> String {
    let terms = "court\tterm\t2\t2\t0.9\t\t0\nsupreme\tterm\t2\t2\t0.9\t\t0\ncart\tterm\t3\t3\t0.5\t\t0\n\
                 alpha\tterm\t1\t1\t1.0\t\t0\nbravo\tterm\t1\t1\t1.0\t\t0\ndelta\tterm\t1\t1\t1.0\t\t0\n";
    format!("{HEAD}{terms}{term_seeds}{ngram}\tngram\t2\t2\t0.9\t6.5\t0\n{ngram_seeds}")
}

#[test]
fn an_ngram_with_doubled_spaces_still_counts_as_its_bigram() {
    for ngram in ["supreme court", "supreme  court"] {
        let checker = load(&court_or_cart(ngram, "", "")).unwrap();
        assert_eq!(checker.check_query("supreme cort", &[]).corrected_query, "supreme court", "{ngram:?}");
    }
    let checker = load(&court_or_cart("alpha bravo", "", "")).unwrap();
    assert_eq!(checker.check_query("supreme cort", &[]).corrected_query, "supreme cart");
}

#[test]
fn seeds_the_corpus_never_has_change_nothing() {
    let term_seeds: String = (0..10).map(|i| format!("seed{i}\tterm\t0\t0\t1.0\t\t1\n")).collect();
    let ngram_seed = "supreme cart\tngram\t0\t0\t1.0\t\t1\n";
    let plain = load(&court_or_cart("supreme court", "", "")).unwrap();
    let seeded = load(&court_or_cart("supreme court", &term_seeds, ngram_seed)).unwrap();
    // Two words lean on the bigram; one word on the unigram counts alone,
    // where a counted seed would shift the confidence; `bravo` is counted once.
    for (query, fixed) in [("supreme cort", "supreme court"), ("supreem", "supreme"), ("bravoo", "bravo")] {
        let (p, s) = (plain.check_query(query, &[]), seeded.check_query(query, &[]));
        assert_eq!(p.corrected_query, fixed);
        assert_eq!((s.corrected_query, s.confidence), (p.corrected_query, p.confidence), "{query}");
    }
}

#[test]
fn an_ngram_row_counts_with_its_tf() {
    let vocab = |bigram: u64| {
        format!(
            "{HEAD}court\tterm\t2\t2\t0.9\t\t0\nsupreme\tterm\t2\t2\t0.9\t\t0\ncart\tterm\t20\t3\t0.5\t\t0\n\
             alpha\tterm\t1\t1\t1.0\t\t0\nsupreme court\tngram\t{bigram}\t2\t0.9\t6.5\t0\n"
        )
    };
    let fix = |bigram| load(&vocab(bigram)).unwrap().check_query("supreme cort", &[]).corrected_query;
    assert_eq!(fix(40), "supreme court");
    assert_eq!(fix(1), "supreme cart");
}
