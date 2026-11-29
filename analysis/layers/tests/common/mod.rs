use turbo_analysis::{Document, Ix, Key, Provenance, Span, Spans, TagSet, ViewId};
use turbo_analysis_layers::{Lemmas, PosTags, Sentences, Strs, Tokens};

/// Builds a `Document` from `text` and whitespace-delimited `"surface/POS"` or `"surface/POS/lemma"` specs.
pub fn build_doc(text: &str, tagged_tokens: &str) -> Document {
    let mut doc = Document::new(text);
    let mut sentences = Sentences { spans: Spans::new(ViewId::SOURCE) };
    sentences.spans.push(Span::new(0, text.len() as u32));

    let parsed: Vec<(&str, &str, Option<&str>)> = tagged_tokens
        .split_whitespace()
        .map(|tok| {
            let parts: Vec<&str> = tok.split('/').collect();
            assert!(parts.len() >= 2, "invalid tagged token: {tok}");
            (parts[0], parts[1], parts.get(2).copied())
        })
        .collect();

    let mut unique_pos: Vec<&str> = parsed.iter().map(|&(_, pos, _)| pos).collect();
    unique_pos.sort_unstable();
    unique_pos.dedup();
    let tagset = TagSet::new("penn", &unique_pos);

    let mut tok_spans = Spans::new(ViewId::SOURCE);
    let mut tok_sentence = Vec::new();
    let mut tags = Vec::new();
    let mut lemmas = Strs::default();
    let mut has_lemmas = false;

    let mut cursor = 0usize;
    for &(surf, pos, lemma) in &parsed {
        let rel =
            text[cursor..].find(surf).unwrap_or_else(|| panic!("token {surf:?} not found after {cursor} in {text:?}"));
        let start = cursor + rel;
        let end = start + surf.len();
        cursor = end;
        tok_spans.push(Span::new(start as u32, end as u32));
        tok_sentence.push(Ix::new(0));
        tags.push(tagset.tag(pos).unwrap());
        if let Some(l) = lemma {
            has_lemmas = true;
            lemmas.push(l);
        } else {
            lemmas.push(&surf.to_ascii_lowercase());
        }
    }

    doc.add(&Key::<Sentences>::DEFAULT, sentences, Provenance::by("test:sent")).unwrap();
    doc.add(
        &Key::<Tokens>::DEFAULT,
        Tokens { spans: tok_spans, sentence: Some(tok_sentence) },
        Provenance::by("test:tok"),
    )
    .unwrap();
    doc.add(&Key::<PosTags>::DEFAULT, PosTags { tagset, tags, prob: None }, Provenance::by("test:pos")).unwrap();
    if has_lemmas {
        doc.add(&Key::<Lemmas>::DEFAULT, Lemmas { lemma: lemmas }, Provenance::by("test:lemma")).unwrap();
    }
    doc
}

pub fn adverbs(count: usize) -> String {
    (0..count).map(|_| "very/RB ").collect()
}
