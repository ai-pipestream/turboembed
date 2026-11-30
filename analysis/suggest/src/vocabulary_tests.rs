use super::*;

const HEAD: &str = "# turbo-vocabulary 1\n# language=en\tdocuments=3\ttokens=32\n\
                    term\tkind\ttf\tdf\tidf\tpmi\tseed\n";

/// The rows of `body` after the head, as owned `(term, kind, tf)`.
fn read(body: &str) -> Result<Vec<(String, Kind, u64)>, String> {
    let text = format!("{HEAD}{body}");
    Ok(rows(&text)?.into_iter().map(|r| (r.term.to_owned(), r.kind, r.tf)).collect())
}

fn row(term: &str, kind: Kind, tf: u64) -> (String, Kind, u64) {
    (term.to_owned(), kind, tf)
}

fn refused(text: &str) -> String {
    rows(text).expect_err(text)
}

#[test]
fn rows_as_the_learner_writes_them() {
    let got = read("office\tterm\t5\t3\t0.133531\t\t0\nnew york\tngram\t3\t2\t0.470004\t3.245112\t0\n").unwrap();
    assert_eq!(got, [row("office", Kind::Term, 5), row("new york", Kind::Ngram, 3)]);
}

#[test]
fn no_rows_and_a_seed_the_corpus_never_has() {
    assert_eq!(read("").unwrap(), []);
    assert_eq!(read("zebra\tterm\t0\t0\t1.0\t\t1\n").unwrap(), [row("zebra", Kind::Term, 0)]);
}

#[test]
fn a_term_that_starts_with_a_hash_is_a_row() {
    let got = read("#hashtag\tterm\t2\t1\t0.5\t\t1\n").unwrap();
    assert_eq!(got, [row("#hashtag", Kind::Term, 2)]);
}

#[test]
fn crlf_lines_read_as_lf_lines() {
    let text = HEAD.replace('\n', "\r\n") + "office\tterm\t5\t3\t0.1\t\t0\r\n";
    assert_eq!(rows(&text).unwrap(), [Row { term: "office", kind: Kind::Term, tf: 5 }]);
}

#[test]
fn the_format_line_comes_first() {
    assert_eq!(refused(""), "line 1: expected \"# turbo-vocabulary 1\"");
    assert_eq!(refused("# turbo-vocabulary 2\nterm\tkind\ttf\tdf\tidf\tpmi\tseed\n"), refused(""));
    assert_eq!(refused("term\tkind\ttf\tdf\tidf\tpmi\tseed\noffice\tterm\t5\t3\t0.1\t\t0\n"), refused(""));
    assert_eq!(refused("office\nhome\n"), refused(""));
}

#[test]
fn the_column_line_ends_the_metadata() {
    assert_eq!(
        refused("# turbo-vocabulary 1\n# language=en\n"),
        "no column line \"term\\tkind\\ttf\\tdf\\tidf\\tpmi\\tseed\""
    );
    let e = refused("# turbo-vocabulary 1\noffice\tterm\t5\t3\t0.1\t\t0\n");
    assert!(e.starts_with("line 2: expected a `#` line or the column line"), "{e}");
    let e = refused("# turbo-vocabulary 1\nterm\tkind\ttf\n");
    assert!(e.starts_with("line 2: "), "{e}");
}

#[test]
fn a_row_needs_every_field() {
    assert_eq!(read("office\tterm\t5\n").unwrap_err(), "line 4: 3 fields, expected 7");
    assert_eq!(read("office\tterm\t5\t3\t0.1\t\t0\t\n").unwrap_err(), "line 4: 8 fields, expected 7");
    assert_eq!(read("office\tterm\t5\t3\t0.1\t\t0\n# note\n").unwrap_err(), "line 5: 1 fields, expected 7");
    assert_eq!(read("\tterm\t5\t3\t0.1\t\t0\n").unwrap_err(), "line 4: \"\" term is not one word");
}

#[test]
fn a_row_needs_a_known_kind() {
    let e = read("office\tword\t5\t3\t0.1\t\t0\n").unwrap_err();
    assert_eq!(e, "line 4: kind \"word\", expected \"term\" or \"ngram\"");
    assert!(read("office\tTerm\t5\t3\t0.1\t\t0\n").is_err());
}

#[test]
fn tf_is_a_whole_number() {
    for tf in ["", "five", "-1", "+5", "1.5", " 5", "18446744073709551616"] {
        let e = read(&format!("office\tterm\t{tf}\t3\t0.1\t\t0\n")).unwrap_err();
        assert_eq!(e, format!("line 4: tf {tf:?} is not a whole number"));
    }
    let max = read("office\tterm\t18446744073709551615\t3\t0.1\t\t0\n").unwrap();
    assert_eq!(max[0].2, u64::MAX);
}

#[test]
fn the_first_bad_row_is_named() {
    let e = read("office\tterm\t5\t3\t0.1\t\t0\nhome\tterm\tx\t3\t0.1\t\t0\nwork\tword\t5\t3\t0.1\t\t0\n").unwrap_err();
    assert!(e.starts_with("line 5: tf"), "{e}");
}

#[test]
fn a_term_is_one_word_and_an_ngram_two_or_more() {
    let e = read("   \tngram\t40\t40\t0.9\t6.5\t0\n").unwrap_err();
    assert_eq!(e, "line 4: \"   \" ngram is not two or more words joined by single spaces");
    assert!(read("supreme\tngram\t40\t40\t0.9\t6.5\t0\n").is_err());
    assert!(read("supreme  court\tngram\t40\t40\t0.9\t6.5\t0\n").is_err());
    assert!(read(" supreme court\tngram\t40\t40\t0.9\t6.5\t0\n").is_err());
    assert!(read("supreme\u{a0}court\tngram\t40\t40\t0.9\t6.5\t0\n").is_err());
    let e = read("supreme court\tterm\t40\t40\t0.9\t\t0\n").unwrap_err();
    assert_eq!(e, "line 4: \"supreme court\" term is not one word");
    assert!(read("   \tterm\t40\t40\t0.9\t\t0\n").is_err());
    assert!(read("\tterm\t5\t3\t0.1\t\t0\n").is_err());
    let got = read("united states supreme\tngram\t3\t2\t0.4\t2.0\t0\n").unwrap();
    assert_eq!(got, [row("united states supreme", Kind::Ngram, 3)]);
}

#[test]
fn a_carriage_return_only_ends_a_line_before_its_line_feed() {
    let bare = |text: &str| rows(text).unwrap_err();
    let doubled = HEAD.replacen('\n', "\r\r\n", 1);
    assert_eq!(bare(&doubled), "line 1: a carriage return that does not end the line");
    let e = read("sup\rreme\tterm\t40\t40\t0.9\t\t0\n").unwrap_err();
    assert_eq!(e, "line 4: a carriage return that does not end the line");
    assert!(read("office\tterm\t5\t3\t0.1\t\t0\r\r\n").is_err());
    assert!(read("office\tterm\t5\t3\t0.1\t\t0\r").is_err());
}
