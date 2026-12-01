//! The sentence language a client uses when none is set (`#2931`): the
//! lexical analyzer and the one-pass NLP both break English text with
//! the English abbreviations.

use turbo_client::nlp::{OnePassDocumentNlp, OnePassNlpBuilder, SentimentSummary};
use turbo_client::{FieldAnalysisConfig, LexicalAnalyzer};

/// The default field configuration keeps a title, "e.g." and a month
/// inside their sentence.
#[test]
fn the_default_field_keeps_an_english_abbreviation_in_its_sentence() {
    let text = "Dr. Jane Smith flew to Boston. Mr. Brown agreed, e.g. at 5 p.m. on Jan. 4.";
    let field = LexicalAnalyzer::new(FieldAnalysisConfig::default()).analyze(text).unwrap();
    let sentences: Vec<&str> =
        field.sentences.iter().map(|s| &text[s.spans.utf8.0 as usize..s.spans.utf8.1 as usize]).collect();
    assert_eq!(sentences, ["Dr. Jane Smith flew to Boston.", "Mr. Brown agreed, e.g. at 5 p.m. on Jan. 4."]);
}

/// The one-pass NLP gives no sentences back, but it reads the sentiment
/// of a text a sentence at a time. Built with no language set, it reads
/// a text with an English title as one built for "en" does. It does not
/// read it as one built for a tag with no abbreviations, or for "de",
/// whose abbreviations do not hold "Mr.": there the title ends a sentence.
#[test]
fn the_default_one_pass_nlp_reads_sentences_as_english() {
    let text = "We never found Mr. Brown helpful or friendly.";
    let sentiment =
        |builder: OnePassNlpBuilder| -> SentimentSummary { builder.build().unwrap().analyze(text).unwrap().sentiment };
    let default = sentiment(OnePassDocumentNlp::builder());
    assert_eq!(default, sentiment(OnePassDocumentNlp::builder().with_language("en")));
    for other in ["und", "de"] {
        assert_ne!(default, sentiment(OnePassDocumentNlp::builder().with_language(other)), "{other} ends at the title");
    }
}
