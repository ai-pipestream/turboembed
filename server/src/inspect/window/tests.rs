use super::*;
use crate::api::TURBO_E_CAPACITY;
use crate::offsets::OffsetMode;
use turbo_analysis::{IxRange, Key, Provenance, TagSet};
use turbo_analysis_layers::{Tokens, WordPosTags, Words};

#[test]
fn annotation_total_is_checked_before_cloning_another_segment() {
    let mut doc = Document::new("abcdef");
    let mut spans = Spans::new(ViewId::SOURCE);
    spans.push(Span::new(0, 6));
    spans.push(Span::new(1, 5));
    doc.add(&Key::DEFAULT, Tokens { spans, sentence: None }, Provenance::by("test")).unwrap();
    let codecs = crate::results::document::codecs();
    let bytes = turbo_analysis::export::export(&doc, codecs).unwrap().to_bytes().unwrap();
    let graph = turbo_analysis::export::DocumentGraph::from_bytes(&bytes).unwrap();
    let doc = turbo_analysis::export::import(&graph, codecs).unwrap();
    let text = doc.source();
    let offsetter = Offsetter::new(text, OffsetMode::Utf8);
    let span = Span::new(0, text.len() as u32);
    let names = vec![Tokens::ID.to_owned()];
    let filter = LayerFilter { layers: &names, instances: &[] };

    // Three intervals carry 1 + 2 + 1 annotations. The small budget exercises
    // the production sweep's capacity check without constructing millions.
    let error = combine_with_budget(&doc, ViewId::SOURCE, text, span, &offsetter, filter, 3).unwrap_err();
    assert_eq!(error.code, TURBO_E_CAPACITY);
    assert!(error.message.contains("annotation memberships"));
    let segments = combine_with_budget(&doc, ViewId::SOURCE, text, span, &offsetter, filter, 4).unwrap();
    assert_eq!(segments.len(), 3);
    assert_eq!(segments.iter().map(|s| s.annotations.len()).sum::<usize>(), 4);
}

#[test]
fn window_labels_one_word_tokens_from_word_pos_and_shows_split_words() {
    let text = "Zoë didn't visit del río";
    let mut doc = Document::new(text);
    let mut spans = Spans::new(ViewId::SOURCE);
    spans.push(Span::new(0, 4)); // "Zoë"
    spans.push(Span::new(5, 11)); // "didn't"
    spans.push(Span::new(12, 17)); // "visit"
    spans.push(Span::new(18, 21)); // "del"
    spans.push(Span::new(22, 26)); // "río"
    doc.add(&Key::DEFAULT, Tokens { spans, sentence: None }, Provenance::by("tok")).unwrap();

    let mut words = Words::new();
    words.push_token(Ix::new(0));
    words.push_word(IxRange::new(1, 2), None, Some(Span::new(5, 8)));
    words.push_word(IxRange::new(1, 2), None, Some(Span::new(8, 11)));
    words.push_token(Ix::new(2));
    words.push_word(IxRange::new(3, 4), Some("de"), None);
    words.push_word(IxRange::new(3, 4), Some("el"), None);
    words.push_token(Ix::new(4));
    doc.add(&Key::DEFAULT, words, Provenance::by("split")).unwrap();

    let upos = TagSet::new("upos", &["PROPN", "AUX", "PART", "VERB", "ADP", "DET", "NOUN"]);
    doc.add(
        &Key::DEFAULT,
        WordPosTags {
            tagset: upos,
            tags: (0..7).map(Tag).collect(),
            prob: Some(vec![0.9, 0.8, 0.7, 0.95, 0.85, 0.75, 0.92]),
        },
        Provenance::by("pos"),
    )
    .unwrap();

    let offsetter = Offsetter::new(text, OffsetMode::Utf8);
    let full = Span::new(0, text.len() as u32);

    let tok_only = vec![Tokens::ID.to_owned()];
    let tok_segs = combined_segments(
        &doc,
        ViewId::SOURCE,
        text,
        full,
        &offsetter,
        LayerFilter { layers: &tok_only, instances: &[] },
    )
    .unwrap();
    let tok_labels: Vec<(&str, &str, f64)> = tok_segs
        .iter()
        .filter(|s| !s.annotations.is_empty())
        .map(|s| (s.text.as_str(), s.annotations[0].label.as_str(), s.annotations[0].score))
        .collect();
    assert_eq!(
        tok_labels,
        [
            ("Zoë", "PROPN", 0.9),
            ("didn't", "did/AUX n't/PART", 0.7),
            ("visit", "VERB", 0.95),
            ("del", "de/ADP el/DET", 0.75),
            ("río", "NOUN", 0.92),
        ]
    );

    let words_only = vec![Words::ID.to_owned()];
    let word_segs = combined_segments(
        &doc,
        ViewId::SOURCE,
        text,
        full,
        &offsetter,
        LayerFilter { layers: &words_only, instances: &[] },
    )
    .unwrap();
    let did_seg = word_segs.iter().find(|s| s.text == "did").unwrap();
    assert_eq!(did_seg.annotations[0].item, 1);
    assert_eq!(did_seg.annotations[0].label, "AUX");
    let nt_seg = word_segs.iter().find(|s| s.text == "n't").unwrap();
    assert_eq!(nt_seg.annotations[0].item, 2);
    assert_eq!(nt_seg.annotations[0].label, "PART");
    let del_seg = word_segs.iter().find(|s| s.text == "del").unwrap();
    let del_anns: Vec<(u32, &str)> = del_seg.annotations.iter().map(|a| (a.item, a.label.as_str())).collect();
    assert_eq!(del_anns, [(4, "de/ADP"), (5, "el/DET")]);
}

/// The step that says when no country won its vote has a chip only for a
/// winner. The first country of another step has one as before.
#[test]
fn a_vote_without_a_winner_has_no_country_chip() {
    let countries = |shares: &[(&str, f64)], annotator: &'static str| -> Vec<String> {
        let mut regions = Regions::default();
        for &(code, share) in shares {
            regions.country.push(turbo_analysis_layers::RegionCode::parse(code).unwrap());
            regions.share.push(share);
        }
        let mut doc = Document::new("text");
        doc.add(&Key::DEFAULT, regions, Provenance::by(annotator)).unwrap();
        document_chips(&doc).into_iter().map(|chip| chip.label).collect()
    };
    let (even, won) = ([("AU", 0.5), ("CA", 0.5)], [("AU", 0.7), ("CA", 0.3)]);
    assert_eq!(countries(&even, DocumentCountryAnnotator::ID), [""; 0]);
    assert_eq!(countries(&won, DocumentCountryAnnotator::ID), ["AU"]);
    assert_eq!(countries(&even, "turbo-geo:document-region"), ["AU"]);
}
