use turbo_analysis::{Annotator, Document, Key, Provenance, View, ViewBuilder, ViewId};
use turbo_analysis_layers::Structure;
use turbo_structure::{StructureProjector, Syntax, detect};

fn decode(hex: &str) -> String {
    String::from_utf8((0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect())
        .unwrap()
}

/// Exercise the actual projector on all published spec inputs, including
/// the documented block differences. Newline expansion changes byte offsets
/// without deleting a block or making its endpoints ambiguous.
#[test]
fn commonmark_blocks_project_through_crlf_and_back() {
    let mut examples = 0;
    let mut blocks = 0;
    let mut shifted = 0;
    for line in include_str!("../../markdown-parser/tests/data/commonmark.tsv").lines() {
        let fields: Vec<_> = line.split('\t').collect();
        let text = decode(fields[2]);
        let mut doc = Document::new(text.clone());
        let original = detect(&text, Syntax::Markdown, ViewId::SOURCE);
        let mut builder = ViewBuilder::new(&text);
        for (i, c) in text.char_indices() {
            if c == '\n' {
                builder.keep(i);
                builder.replace(i + 1, "\r\n");
            }
        }
        let (expanded, align) = builder.finish();
        let child = View::derived(doc.get::<View>().unwrap(), expanded, align);
        doc.add(&Key::<View>::named("crlf"), child, Provenance::by("test")).unwrap();
        let child = doc.get_key(&Key::<View>::named("crlf")).unwrap();
        let (projected,) = StructureProjector.annotate((child, &original)).unwrap();
        assert_eq!(projected.kind, original.kind, "example {}", fields[0]);
        assert_eq!(projected.parent, original.parent, "example {}", fields[0]);
        assert_eq!(projected.depth, original.depth, "example {}", fields[0]);
        for ((_, source), (_, target)) in original.spans.iter().zip(projected.spans.iter()) {
            assert_eq!(child.alignment().span_to_child(source), target, "example {}", fields[0]);
            assert_eq!(doc.to_source(child.id(), target), source, "example {}", fields[0]);
            assert_eq!(child.text()[target.range()].replace("\r\n", "\n"), text[source.range()]);
            shifted += usize::from(source != target);
            blocks += 1;
        }
        doc.add(&Key::<Structure>::named("source"), original, Provenance::by("test")).unwrap();
        doc.add(&Key::<Structure>::named("crlf"), projected, Provenance::by("test")).unwrap();
        examples += 1;
    }
    assert_eq!(examples, 652);
    assert!(blocks > 652);
    assert!(shifted > 100);
    println!("CommonMark projection: {examples} examples, {blocks} blocks, {shifted} shifted spans");
}
