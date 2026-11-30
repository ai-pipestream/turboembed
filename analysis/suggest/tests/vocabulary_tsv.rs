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
