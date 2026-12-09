use turbo_analysis::Annotator;
use turbo_query::{Date, FieldQuerySpec, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryGrammarAnnotator, TermForm};

#[test]
fn iso639_2b_codes_analyze_without_error_and_match_canonical_codes() {
    let cases = [
        ("dut", "nl", "rapporten van morgen"),
        ("ger", "de", "B\u{00FC}cher und Berichte"),
        ("fre", "fr", "\u{00C9}l\u{00E8}ves et rapports"),
        ("gre", "el", "\u{03B2}\u{03B9}\u{03B2}\u{03BB}\u{03AF}\u{03B1} 2026"),
        ("rum", "ro", "rapoarte zilnice"),
    ];

    let ref_date = Date::new(2026, 7, 14).unwrap();
    for (bib, iso1, query) in cases {
        let bib_profile =
            QueryAnalysisProfile::builder().with_default_language(bib).with_reference_date(ref_date).build().unwrap();
        let iso1_profile =
            QueryAnalysisProfile::builder().with_default_language(iso1).with_reference_date(ref_date).build().unwrap();

        let bib_analysis = bib_profile.analyze(query).unwrap();
        let iso1_analysis = iso1_profile.analyze(query).unwrap();

        assert_eq!(bib_analysis.filters, iso1_analysis.filters, "filters mismatch for {bib} vs {iso1}");
        assert_eq!(bib_analysis.bm25_terms, iso1_analysis.bm25_terms, "bm25_terms mismatch for {bib} vs {iso1}");
        assert_eq!(
            bib_analysis.residual_terms, iso1_analysis.residual_terms,
            "residual_terms mismatch for {bib} vs {iso1}"
        );
        assert_eq!(bib_analysis.bm25_terms, bib_profile.document_terms(query).unwrap(), "doc parity for {bib}");
        assert!(
            bib_analysis.terms.iter().all(|t| t.stem.is_some()),
            "expected stemmed terms for {bib}, got {:?}",
            bib_analysis.terms
        );

        let bib_one_pass =
            OnePassQueryAnalyzer::builder().with_default_language(bib).with_reference_date(ref_date).build().unwrap();
        let iso1_one_pass =
            OnePassQueryAnalyzer::builder().with_default_language(iso1).with_reference_date(ref_date).build().unwrap();
        let bib_plan = bib_one_pass.analyze(query).unwrap();
        let iso1_plan = iso1_one_pass.analyze(query).unwrap();
        assert_eq!(bib_plan.filters, iso1_plan.filters, "one-pass filters mismatch for {bib} vs {iso1}");
        assert_eq!(bib_plan.fields[0].bm25_terms, iso1_plan.fields[0].bm25_terms, "one-pass terms for {bib} vs {iso1}");
    }
}

#[test]
fn dut_matches_nl_for_rapporten_van_morgen() {
    let ref_date = Date::new(2026, 7, 14).unwrap();
    let query = "rapporten van morgen";

    let nl = QueryAnalysisProfile::builder().with_default_language("nl").with_reference_date(ref_date).build().unwrap();
    let dut =
        QueryAnalysisProfile::builder().with_default_language("dut").with_reference_date(ref_date).build().unwrap();
    let dut_padded =
        QueryAnalysisProfile::builder().with_default_language(" DUT ").with_reference_date(ref_date).build().unwrap();

    let nl_analysis = nl.analyze(query).unwrap();
    let dut_analysis = dut.analyze(query).unwrap();
    let dut_padded_analysis = dut_padded.analyze(query).unwrap();

    assert!(!nl_analysis.filters.is_empty(), "expected Dutch temporal filter for {query:?}");
    assert_eq!(dut_analysis.filters, nl_analysis.filters);
    assert_eq!(dut_padded_analysis.filters, nl_analysis.filters);
    assert_eq!(dut_analysis.bm25_terms, nl_analysis.bm25_terms);
    assert_eq!(dut_analysis.residual_terms, nl_analysis.residual_terms);

    assert_eq!(
        QueryGrammarAnnotator::for_language("dut").config_hash(),
        QueryGrammarAnnotator::for_language("nl").config_hash()
    );
}

#[test]
fn languages_without_stemmer_fall_back_to_folded_terms() {
    let ref_date = Date::new(2026, 7, 14).unwrap();
    let cases = [
        ("pl", "Raporty z 2026-07-14", vec!["raporty", "z", "2026", "07", "14"]),
        ("ja", "\u{6771}\u{4EAC} 2026-07-14", vec!["\u{6771}", "\u{4EAC}", "2026", "07", "14"]),
        ("xx", "Hello World 2026-07-14", vec!["hello", "world", "2026", "07", "14"]),
    ];

    for (lang, query, expected_terms) in cases {
        let profile =
            QueryAnalysisProfile::builder().with_default_language(lang).with_reference_date(ref_date).build().unwrap();
        let analysis = profile.analyze(query).unwrap();
        assert_eq!(analysis.bm25_terms, expected_terms, "profile bm25_terms for {lang}");
        assert_eq!(profile.document_terms(query).unwrap(), expected_terms, "document_terms parity for {lang}");
        assert!(analysis.terms.iter().all(|t| t.stem.is_none()), "no stemmer expected for {lang}");
        assert!(!analysis.filters.is_empty(), "expected date filter for {lang}");

        let one_pass = OnePassQueryAnalyzer::builder()
            .with_default_language(lang)
            .with_reference_date(ref_date)
            .add_field(FieldQuerySpec::new("body").with_language(lang).with_term_form(TermForm::Stem))
            .build()
            .unwrap();
        let plan = one_pass.analyze(query).unwrap();
        let got: Vec<&str> = plan.fields[0].bm25_terms.iter().map(|t| t.term.as_str()).collect();
        assert_eq!(got, expected_terms, "one-pass bm25_terms for {lang}");
    }
}

#[test]
fn missing_lemma_column_still_errors() {
    let profile =
        QueryAnalysisProfile::builder().with_default_language("pl").with_term_form(TermForm::Lemma).build().unwrap();
    let err = profile.analyze("raporty").unwrap_err();
    assert!(err.to_string().contains("Lemma"), "unexpected error: {err}");
}

#[test]
fn synonym_matching_uses_stems_only_where_available() {
    use std::sync::Arc;
    use turbo_matcher::{Attr, Field, PhraseSynonymExpander};

    let mut stem_synonyms = PhraseSynonymExpander::new(Field::Attr(Attr::Stem));
    stem_synonyms.add_synonym(&["report"], &["documents"]).unwrap();
    let stem_synonyms = Arc::new(stem_synonyms);
    let mut lower_synonyms = PhraseSynonymExpander::lower();
    lower_synonyms.add_synonym(&["reports"], &["RAPORTY"]).unwrap();

    let analyzer = OnePassQueryAnalyzer::builder()
        .add_field(FieldQuerySpec::new("pl-stem").with_language("pl").with_synonyms(stem_synonyms.clone()))
        .add_field(FieldQuerySpec::new("en-stem").with_language("en").with_synonyms(stem_synonyms))
        .add_field(FieldQuerySpec::new("pl-lower").with_language("pl").with_synonyms(Arc::new(lower_synonyms)))
        .build()
        .unwrap();

    let plan = analyzer.analyze("Reports").unwrap();
    assert_eq!(plan.fields[0].bm25_terms[0].term, "reports");
    assert!(plan.fields[0].synonyms.is_empty());
    assert_eq!(plan.fields[1].bm25_terms[0].term, "report");
    assert_eq!(plan.fields[1].synonyms[0].terms, ["document"]);
    assert_eq!(plan.fields[2].synonyms[0].terms, ["raporty"]);
}
