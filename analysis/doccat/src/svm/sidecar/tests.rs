use super::*;

const SIDECAR: &str = "svm-doccat 1\n\
    language\teng\n\
    weighting\tTF_IDF\n\
    selection\tCHI_SQUARE\t40\n\
    scaling\t-1.0\t1.0\n\
    generator\tbag-of-words\n\
    generator\tngram\t2\t3\n\
    category\t0\tsports\n\
    category\t1\ttech\\tnology\n\
    feature\t1\t0.6931471805599453\t0.0\t2.0794415416798357\tbow=goal\n\
    feature\t2\t1.0E-5\t-0.0\t3.0\tng=:a:b\n";

#[test]
fn a_sidecar_reads_and_writes_back_the_same_text() {
    let s = Sidecar::read(SIDECAR).unwrap();
    assert_eq!(s.language.as_deref(), Some("eng"));
    assert_eq!(s.weighting, TermWeighting::TfIdf);
    assert_eq!((s.selection, s.max_features), (FeatureSelection::ChiSquare, 40));
    assert_eq!(s.scaling, Scaling::Range { lower: -1.0, upper: 1.0 });
    assert_eq!(s.generators, [FeatureGenerator::BagOfWords, FeatureGenerator::NGram { min: 2, max: 3 }]);
    assert_eq!(s.categories, ["sports", "tech\tnology"]);
    assert_eq!(s.vocabulary.len(), 2);
    assert_eq!(s.vocabulary.index("bow=goal"), Some(1));
    assert_eq!(s.vocabulary.index("ng=:a:b"), Some(2));
    assert_eq!(s.vocabulary.index("bow=other"), None);
    assert_eq!(s.vocabulary.idf(1), std::f64::consts::LN_2);
    assert_eq!(s.vocabulary.idf(2), 1e-5);
    assert_eq!(s.vocabulary.range(2).0.to_bits(), (-0.0f64).to_bits());
    assert_eq!(s.try_write().unwrap(), SIDECAR);
    assert_eq!(s.write(), SIDECAR);
}

#[test]
fn no_scaling_and_no_language_are_allowed() {
    let text = SIDECAR.replace("scaling\t-1.0\t1.0\n", "scaling\tnone\n").replace("language\teng\n", "");
    let s = Sidecar::read(&text).unwrap();
    assert_eq!(s.scaling, Scaling::None);
    assert_eq!(s.language, None);
    assert_eq!(s.try_write().unwrap(), text);
    assert_eq!(s.write(), text);
}

/// Every pair of bounds `FeatureGenerator::ngram` takes is written as
/// text `read` takes back, the ones past `i32::MAX` included (#2686).
#[test]
fn every_ngram_range_a_generator_holds_reads_back() {
    for (min, max) in [(1, 1), (2, 2147483647), (2147483648, 2147483648), (3000000000, 3000000001), (1, 4294967295)] {
        let generator = FeatureGenerator::ngram(min, max).unwrap();
        let mut s = Sidecar::read(SIDECAR).unwrap();
        s.generators = vec![generator];
        let text = s.try_write().unwrap_or_else(|e| panic!("{min}..={max}: {e}"));
        assert_eq!(s.write(), text);
        assert!(text.contains(&format!("generator\tngram\t{min}\t{max}\n")), "{text}");
        let back = Sidecar::read(&text).unwrap_or_else(|e| panic!("{min}..={max}: {e}"));
        assert_eq!(back.generators, [generator]);
        assert_eq!(back.write(), text);
    }
    // A signed bound reads as its number.
    let s = Sidecar::read(&SIDECAR.replace("ngram\t2\t3", "ngram\t+2\t+4294967295")).unwrap();
    assert_eq!(s.generators[1], FeatureGenerator::NGram { min: 2, max: u32::MAX });
}

#[test]
fn ngram_bounds_out_of_range_or_not_numbers_are_refused() {
    let refused = |bounds: &str, named: &str| {
        assert_eq!(
            error(&SIDECAR.replace("ngram\t2\t3", &format!("ngram\t{bounds}"))),
            format!("SVM doccat sidecar line 7: generator: {named:?} does not parse"),
            "{bounds:?}"
        );
    };
    // A pair outside the range is named whole.
    for bounds in
        ["1\t4294967296", "0\t3", "-1\t3", "2\t-3", "4294967295\t1", "9223372036854775807\t9223372036854775807"]
    {
        refused(bounds, bounds);
    }
    // A value that is no integer at all is named alone.
    for (bounds, named) in [
        ("2\t9223372036854775808", "9223372036854775808"),
        ("x\t3", "x"),
        ("2\t", ""),
        ("2\t3.0", "3.0"),
        ("2\t-", "-"),
        ("\u{662}\t3", "\u{662}"),
        ("2\t\u{ff13}", "\u{ff13}"),
    ] {
        refused(bounds, named);
    }
}

#[test]
fn checked_writer_rejects_invalid_in_memory_numbers() {
    let mut sidecar = Sidecar::read(SIDECAR).unwrap();
    for (lower, upper) in [(0.0, f64::INFINITY), (f64::NAN, 1.0), (1.0, 1.0), (2.0, 1.0)] {
        sidecar.scaling = Scaling::Range { lower, upper };
        assert!(matches!(sidecar.try_write(), Err(ModelError::Invalid { file: File::Sidecar, detail })
            if detail.contains("scaling bounds")));
    }
    sidecar.scaling = Scaling::None;
    for (idf, min, max) in
        [(f64::NAN, 0.0, 1.0), (0.0, f64::NEG_INFINITY, 0.0), (0.0, 0.0, f64::INFINITY), (1.0, 3.0, 2.0)]
    {
        let mut sidecar = sidecar.clone();
        assert!(sidecar.vocabulary.push("new", idf, min, max));
        assert!(matches!(sidecar.try_write(), Err(ModelError::Invalid { file: File::Sidecar, detail })
            if detail.contains("feature 3")));
    }
}

#[test]
fn checked_writer_requires_representable_spans() {
    let mut scaling = Sidecar::read(SIDECAR).unwrap();
    let mut features = scaling.clone();
    scaling.scaling = Scaling::Range { lower: -f64::MAX, upper: f64::MAX };
    assert!(features.vocabulary.push("new", 1.0, -f64::MAX, f64::MAX));
    let refused =
        |sidecar: &Sidecar| matches!(sidecar.try_write(), Err(ModelError::Invalid { file: File::Sidecar, .. }));
    assert_eq!((refused(&scaling), refused(&features)), (true, true));

    // A span may reach the largest finite width. A constant feature is valid too.
    scaling.scaling = Scaling::Range { lower: -f64::MAX, upper: 0.0 };
    assert!(scaling.vocabulary.push("wide", 1.0, 0.0, f64::MAX));
    assert!(scaling.vocabulary.push("constant", 1.0, f64::MAX, f64::MAX));
    assert_eq!(scaling.try_write().unwrap(), scaling.write());
}

#[test]
fn checked_writer_checks_public_generator_and_category_fields() {
    let mut sidecar = Sidecar::read(SIDECAR).unwrap();
    for (min, max) in [(0, 2), (2, 1)] {
        sidecar.generators = vec![FeatureGenerator::NGram { min, max }];
        assert!(matches!(sidecar.try_write(), Err(ModelError::Invalid { file: File::Sidecar, detail })
            if detail.contains("n-gram range")));
    }
    sidecar.generators.clear();
    assert!(matches!(sidecar.try_write(), Err(ModelError::Missing { file: File::Sidecar, field: "generator" })));
    sidecar.generators.push(FeatureGenerator::BagOfWords);
    sidecar.categories.push(sidecar.categories[0].clone());
    assert!(matches!(sidecar.try_write(), Err(ModelError::Invalid { file: File::Sidecar, detail })
        if detail.contains("category")));
    sidecar.categories.clear();
    assert!(matches!(sidecar.try_write(), Err(ModelError::Missing { file: File::Sidecar, field: "category" })));
}

#[test]
fn legacy_writer_preserves_unchecked_values_while_checked_writer_returns_an_error() {
    let mut sidecar = Sidecar::read(SIDECAR).unwrap();
    sidecar.scaling = Scaling::Range { lower: 1.0, upper: 0.0 };
    let expected = SIDECAR.replace("scaling\t-1.0\t1.0", "scaling\t1.0\t0.0");
    assert_eq!(sidecar.write(), expected);
    assert!(matches!(sidecar.try_write(), Err(ModelError::Invalid { file: File::Sidecar, .. })));
}

fn error(text: &str) -> String {
    Sidecar::read(text).unwrap_err().to_string()
}

#[test]
fn a_malformed_sidecar_names_the_line() {
    assert_eq!(error("svm-doccat 2\n"), "SVM doccat sidecar line 1: the first line is \"svm-doccat 2\"");
    assert_eq!(error(""), "SVM doccat sidecar line 1: the first line is \"\"");
    assert_eq!(
        error(&SIDECAR.replace("TF_IDF", "TFIDF")),
        "SVM doccat sidecar line 3: weighting: \"TFIDF\" does not parse"
    );
    assert_eq!(
        error(&SIDECAR.replace("category\t1\t", "category\t2\t")),
        "SVM doccat sidecar line 9: category: index 2 is not above the one before it"
    );
    assert_eq!(
        error(&SIDECAR.replace("feature\t2\t", "feature\t3\t")),
        "SVM doccat sidecar line 11: feature: index 3 is not above the one before it"
    );
    assert_eq!(
        error(&SIDECAR.replace("ng=:a:b", "bow=goal")),
        "SVM doccat sidecar line 11: feature: \"bow=goal\" does not parse"
    );
    assert_eq!(error(&format!("{SIDECAR}weighting\tBINARY\n")), "SVM doccat sidecar line 12: weighting is given twice");
    assert_eq!(error(&format!("{SIDECAR}idf\t1\n")), "SVM doccat sidecar line 12: unknown keyword \"idf\"");
    assert_eq!(
        error(&SIDECAR.replace("scaling\t-1.0\t1.0", "scaling\t1.0\t1.0")),
        "SVM doccat sidecar line 5: scaling: \"1.0\\t1.0\" does not parse"
    );
    assert_eq!(
        error(&SIDECAR.replace("ngram\t2\t3", "ngram\t3\t2")),
        "SVM doccat sidecar line 7: generator: \"3\\t2\" does not parse"
    );
    assert_eq!(error(&SIDECAR.replace("selection\tCHI_SQUARE\t40\n", "")), "SVM doccat sidecar: no selection record");
    assert_eq!(
        error(&SIDECAR.replace("tech\\tnology", "sports")),
        "SVM doccat sidecar: the category \"sports\" is given twice"
    );
    assert_eq!(
        error(&SIDECAR.replace("\tbow=goal", "\tbow=goal\textra")),
        "SVM doccat sidecar line 10: feature: 6 values expected, 7 found"
    );
}

#[test]
fn inverted_and_non_finite_bounds_are_refused() {
    assert_eq!(
        error(&SIDECAR.replace("scaling\t-1.0\t1.0", "scaling\t0.0\tInfinity")),
        "SVM doccat sidecar line 5: scaling: \"0.0\\tInfinity\" does not parse"
    );
    assert_eq!(
        error(&SIDECAR.replace("scaling\t-1.0\t1.0", "scaling\t-Infinity\tInfinity")),
        "SVM doccat sidecar line 5: scaling: \"-Infinity\\tInfinity\" does not parse"
    );
    assert_eq!(
        error(&SIDECAR.replace("0.0\t2.0794415416798357", "3.0\t2.0")),
        "SVM doccat sidecar line 10: feature: \"3.0\\t2.0\" does not parse"
    );
    let overflow = "-1.7976931348623157E308\t1.7976931348623157E308";
    assert_eq!(
        error(&SIDECAR.replace("scaling\t-1.0\t1.0", &format!("scaling\t{overflow}"))),
        "SVM doccat sidecar line 5: scaling: \"-1.7976931348623157E308\\t1.7976931348623157E308\" does not parse"
    );
    assert_eq!(
        error(&SIDECAR.replace("0.0\t2.0794415416798357", overflow)),
        "SVM doccat sidecar line 10: feature: \"-1.7976931348623157E308\\t1.7976931348623157E308\" does not parse"
    );
    for bad in ["NaN", "Infinity", "-Infinity"] {
        assert_eq!(
            error(&SIDECAR.replace("0.6931471805599453", bad)),
            format!("SVM doccat sidecar line 10: feature: {bad:?} does not parse")
        );
        assert_eq!(
            error(&SIDECAR.replace("0.0\t2.0794415416798357", &format!("{bad}\t2.0"))),
            format!("SVM doccat sidecar line 10: feature: {bad:?} does not parse")
        );
        assert_eq!(
            error(&SIDECAR.replace("0.0\t2.0794415416798357", &format!("0.0\t{bad}"))),
            format!("SVM doccat sidecar line 10: feature: {bad:?} does not parse")
        );
    }
}

#[test]
fn names_escape_controls_and_backslashes() {
    let names = ["plain", "tab\there", "line\nend", "cr\rhere", "back\\slash", "bell\u{7}", "emoji \u{1f600}", ""];
    for n in names {
        assert_eq!(unescape(&escape(n)).as_deref(), Some(n), "{n:?}");
    }
    assert_eq!(escape("a\u{1}b"), "a\\u0001b");
    assert_eq!(unescape("\\ud83d\\ude00").as_deref(), Some("\u{1f600}"));
    assert_eq!(unescape("\\ud83d"), None);
    assert_eq!(unescape("\\ude00"), None);
    assert_eq!(unescape("\\ud83dx"), None);
    assert_eq!(unescape("\\x"), None);
    assert_eq!(unescape("\\u12"), None);
    assert_eq!(unescape("raw\ttab"), None);
    for byte in 0u8..0x20 {
        let c = char::from(byte);
        assert_eq!(unescape(&format!("a{c}b")), None, "raw {byte:#04x}");
        assert_eq!(unescape(&format!("a\\tb{c}")), None, "escaped+raw {byte:#04x}");
    }
    assert_eq!(
        error(&SIDECAR.replace("bow=goal", "bow=\0goal")),
        "SVM doccat sidecar line 10: feature: \"bow=\\0goal\" does not parse"
    );
    assert_eq!(
        error(&SIDECAR.replace("sports", "spo\x1frts")),
        "SVM doccat sidecar line 8: category: \"spo\\u{1f}rts\" does not parse"
    );
    assert_eq!(unescape("trailing\\"), None);
}
