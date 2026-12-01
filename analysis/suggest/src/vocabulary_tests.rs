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
    assert_eq!(read("\tterm\t5\t3\t0.1\t\t0\n").unwrap_err(), "line 4: \"\" term has a piece that is no word");
}

#[test]
fn a_row_needs_a_known_kind() {
    let e = read("office\tword\t5\t3\t0.1\t\t0\n").unwrap_err();
    assert_eq!(e, "line 4: kind \"word\", expected \"term\" or \"ngram\"");
    assert!(read("office\tTerm\t5\t3\t0.1\t\t0\n").is_err());
}

#[test]
fn tf_is_a_whole_number() {
    for tf in ["", "five", "-1", "+5", "1.5", " 5", "18446744073709551616", "1:", "/"] {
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
fn a_row_needs_a_word_and_an_ngram_a_space() {
    let e = read("   \tngram\t40\t40\t0.9\t6.5\t0\n").unwrap_err();
    assert_eq!(e, "line 4: \"   \" ngram has a piece that is no word");
    assert_eq!(read("   \tterm\t40\t40\t0.9\t\t0\n").unwrap_err(), "line 4: \"   \" term has a piece that is no word");
    assert!(read("\u{202f}\tterm\t4\t1\t0.9\t\t0\n").is_err());
    let e = read("supreme\tngram\t40\t40\t0.9\t6.5\t0\n").unwrap_err();
    assert_eq!(e, "line 4: \"supreme\" ngram is not two or more words");
    assert!(read("10\u{202f}000\tngram\t4\t1\t0.9\t1.0\t0\n").is_err());
    // A space at an end does not make a second word.
    for t in [" supreme", "supreme ", " \u{ff9e}", "supreme \u{a0}", "new \u{b}", "\u{b} york"] {
        let e = read(&format!("{t}\tngram\t1\t1\t0.9\t6.5\t0\n")).unwrap_err();
        assert_eq!(e, format!("line 4: {t:?} ngram is not two or more words"));
    }
}

#[test]
fn a_blank_line_among_the_rows_is_passed_over() {
    let got = read("office\tterm\t5\t3\t0.1\t\t0\n\nhome\tterm\t4\t3\t0.1\t\t0\n").unwrap();
    assert_eq!(got, [row("office", Kind::Term, 5), row("home", Kind::Term, 4)]);
}

#[test]
fn words_keep_the_white_space_the_tokenizer_left_in_them() {
    // U+202F inside a number stays in the word; spaces around words are
    // passed over.
    let got = read(concat!(
        "10\u{202f}000\tterm\t4\t1\t0.9\t\t0\n",
        " \u{ff9e}\tterm\t2\t1\t0.9\t\t0\n",
        "10\u{202f}000 d\u{e9}cisions\tngram\t2\t1\t0.9\t1.0\t0\n",
        "a  \u{ff9e}\tngram\t2\t1\t0.9\t1.0\t0\n",
        "united states supreme\tngram\t3\t2\t0.4\t2.0\t0\n",
    ))
    .unwrap();
    let terms: Vec<&str> = got.iter().map(|r| r.0.as_str()).collect();
    assert_eq!(
        terms,
        ["10\u{202f}000", "\u{ff9e}", "10\u{202f}000 d\u{e9}cisions", "a  \u{ff9e}", "united states supreme"]
    );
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

#[test]
fn the_first_broken_line_is_named_whatever_breaks_it() {
    assert_eq!(rows("not a header\nsup\rreme\n").unwrap_err(), "line 1: expected \"# turbo-vocabulary 1\"");
    let e = read("office\tterm\tx\t3\t0.1\t\t0\nsup\rreme\tterm\t4\t1\t0.9\t\t0\n").unwrap_err();
    assert_eq!(e, "line 4: tf \"x\" is not a whole number");
}

#[test]
fn a_piece_of_ascii_white_space_alone_is_no_word() {
    for t in ["new \u{b} york", "new \u{c} york"] {
        let e = read(&format!("{t}\tngram\t1\t1\t0.9\t6.5\t0\n")).unwrap_err();
        assert_eq!(e, format!("line 4: {t:?} ngram has a piece that is no word"));
    }
    assert_eq!(read("new\u{1} york\tngram\t1\t1\t0.9\t6.5\t0\n").unwrap(), [row("new\u{1} york", Kind::Ngram, 1)]);
}

#[test]
fn each_hands_over_the_rows_before_the_first_broken_line() {
    let text =
        format!("{HEAD}office\tterm\t5\t3\t0.1\t\t0\nnew york\tngram\t3\t2\t0.4\t3.2\t0\nhome\tterm\tx\t3\t0.1\t\t0\n");
    let mut got = Vec::new();
    let e = each(&text, |r| got.push((r.term, r.kind, r.tf))).unwrap_err();
    assert_eq!(e, "line 6: tf \"x\" is not a whole number");
    assert_eq!(got, [("office", Kind::Term, 5), ("new york", Kind::Ngram, 3)]);
}

#[test]
fn the_last_row_is_read_without_its_line_feed() {
    let got = read("a\tterm\t2\t1\t0.1\t\t0\nb\tterm\t1\t1\t0.1\t\t0").unwrap();
    assert_eq!(got, [row("a", Kind::Term, 2), row("b", Kind::Term, 1)]);
    assert_eq!(read("a\tterm\t2\t1\t0.1\t\t0\nb\tterm\t1").unwrap_err(), "line 5: 3 fields, expected 7");
}

#[test]
fn a_space_after_the_term_does_not_count_a_word() {
    let e = read("a\tngram\t1\t1 2\t0.5\t\t0\n").unwrap_err();
    assert_eq!(e, "line 4: \"a\" ngram is not two or more words");
    assert_eq!(read("a b\tngram\t1\t1\t0.5\t3 4\t0\n").unwrap(), [row("a b", Kind::Ngram, 1)]);
}

#[test]
fn a_term_is_read_without_white_space_at_its_ends() {
    let got =
        read("bonjour\u{202f}\tterm\t1\t1\t0.1\t\t0\n\u{a0}10\u{202f}000 ans\tngram\t1\t1\t0.1\t1.0\t0\n").unwrap();
    assert_eq!(got, [row("bonjour", Kind::Term, 1), row("10\u{202f}000 ans", Kind::Ngram, 1)]);
}

#[test]
fn mixed_edge_padding_does_not_change_the_words() {
    for (field, kind, expected, parsed_kind) in [
        ("\u{a0} apple pie", "ngram", "apple pie", Kind::Ngram),
        ("apple pie \u{202f}", "ngram", "apple pie", Kind::Ngram),
        (" \u{a0} 10\u{202f}000 \u{b} ", "term", "10\u{202f}000", Kind::Term),
    ] {
        let got = read(&format!("{field}\t{kind}\t3\t1\t0.9\t\t0\n")).unwrap();
        assert_eq!(got, [row(expected, parsed_kind, 3)]);
    }
}

#[test]
fn trimming_the_edges_does_not_hide_an_empty_word() {
    for field in ["\u{a0}   \u{202f}", " apple \u{a0} pie "] {
        let e = read(&format!("{field}\tterm\t3\t1\t0.9\t\t0\n")).unwrap_err();
        assert_eq!(e, format!("line 4: {field:?} term has a piece that is no word"));
    }
}

#[test]
fn rows_read_the_same_at_every_byte_offset() {
    let body = "office\tterm\t5\t3\t0.1\t\t0\r\nnew york\tngram\t3\t2\t0.4\t3.2\t0\n\
                caf\u{e9}\u{3000}\tterm\t7\t1\t0.2\t\t0\n x\tterm\t9\t1\t0.2\t\t0";
    let want = [
        row("office", Kind::Term, 5),
        row("new york", Kind::Ngram, 3),
        row("caf\u{e9}", Kind::Term, 7),
        row("x", Kind::Term, 9),
    ];
    for pad in 0..16 {
        let text = format!("# turbo-vocabulary 1\n#{}\nterm\tkind\ttf\tdf\tidf\tpmi\tseed\n{body}", "=".repeat(pad));
        let got: Vec<_> = rows(&text).unwrap().into_iter().map(|r| (r.term.to_owned(), r.kind, r.tf)).collect();
        assert_eq!(got, want, "pad {pad}");
        let broken = text.replace("\t0.2\t\t0\n x", "\t0.2\t\t0\r x");
        assert_eq!(rows(&broken).unwrap_err(), "line 6: a carriage return that does not end the line", "pad {pad}");
    }
}

#[test]
fn tf_of_nineteen_digits_or_more_is_read_whole() {
    for (tf, want) in [("9999999999999999999", Some(9_999_999_999_999_999_999)), ("00000000000000000005", Some(5))] {
        let got = read(&format!("office\tterm\t{tf}\t3\t0.1\t\t0\n")).ok().map(|r| r[0].2);
        assert_eq!(got, want, "{tf}");
    }
    assert!(read("office\tterm\t99999999999999999999\t3\t0.1\t\t0\n").is_err());
}
