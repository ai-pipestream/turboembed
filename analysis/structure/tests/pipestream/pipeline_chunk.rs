//! Normalizer projection, DP chunking, `ChunkTableHeaders`, and cross-view
//! `locate_in_view` tests for `turbo_structure::pipestream`.

use turbo_analysis::{Analyzer, Bound, Key, ModelRef, Provenance, Span, Spans, View, ViewId};
use turbo_analysis_layers::{
    Boilerplate, ChunkTableHeaders, Chunks, KeyValuePairs, LayoutBoxes, Sentences, Structure, Subwords, Tables, Tokens,
};
use turbo_chunker::{
    Budget, Chunker, Costs, LayoutBoundaries, STRUCTURE, StructureBoundaries, TableHeaderAnnotator,
    WeighLayoutBoundaries,
};
use turbo_normalize::{NormalizeStep, Whitespace};
use turbo_structure::pipestream::seed_document;
use turbo_structure::{LayoutProjector, StructureProjector};

use crate::build_rich_wire_document;

#[test]
fn projects_across_normalizer_and_chunks_tables_with_headers_and_locator() {
    let wire = build_rich_wire_document();
    let (mut doc, locator) = seed_document(&wire).unwrap();

    let src = doc.source().to_owned();
    let mut sent_spans = Spans::<Sentences>::new(ViewId::SOURCE);
    let mut tok_spans = Spans::<Tokens>::new(ViewId::SOURCE);
    let mut sub_spans = Spans::<Subwords>::new(ViewId::SOURCE);
    let mut offset = 0usize;
    for line in src.split('\n') {
        let start = offset;
        let end = start + line.len();
        offset = end + 1;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lead = line.len() - line.trim_start().len();
        let s_start = (start + lead) as u32;
        let s_end = (s_start as usize + trimmed.len()) as u32;
        sent_spans.push(Span::new(s_start, s_end));
        for w in trimmed.split_ascii_whitespace() {
            let ws = w.as_ptr() as usize - src.as_ptr() as usize;
            let sp = Span::new(ws as u32, (ws + w.len()) as u32);
            tok_spans.push(sp);
            sub_spans.push(sp);
        }
    }
    let sub_len = sub_spans.len();
    let model = ModelRef { id: "test-embed".into(), revision: "1".into(), sha256: "0".into() };
    doc.add(&Key::DEFAULT, Sentences { spans: sent_spans }, Provenance::by("test")).unwrap();
    doc.add(&Key::DEFAULT, Tokens { spans: tok_spans, sentence: None }, Provenance::by("test")).unwrap();
    doc.add(
        &Key::DEFAULT,
        Subwords { spans: sub_spans, ids: vec![1; sub_len], model, token: None },
        Provenance::by("test"),
    )
    .unwrap();

    let analyzer = Analyzer::builder()
        .given(Key::<Structure>::DEFAULT)
        .given(Key::<Tables>::DEFAULT)
        .given(Key::<LayoutBoxes>::DEFAULT)
        .given(Key::<KeyValuePairs>::DEFAULT)
        .given(Key::<Boilerplate<Structure>>::DEFAULT)
        .given(Key::<Sentences>::DEFAULT)
        .given(Key::<Tokens>::DEFAULT)
        .given(Key::<Subwords>::DEFAULT)
        .step(Bound::new(NormalizeStep::new(Whitespace::keep_paragraphs())).write(0, "clean"))
        .step(Bound::new(StructureProjector).read(0, "clean").write(0, "clean"))
        .step(Bound::new(LayoutProjector).read(0, "clean").write(0, "clean"))
        .step(Bound::new(StructureBoundaries { costs: Costs::default() }).write(0, STRUCTURE))
        .step(LayoutBoundaries::default().bound())
        .step(WeighLayoutBoundaries::default().bound())
        .add(Chunker { budget: Budget { max: 10, target: 6, size_weight: 10, overhead: 0 } })
        .add(TableHeaderAnnotator)
        .build()
        .expect("valid DAG");

    let mut docs = vec![doc];
    for res in analyzer.run(&mut docs) {
        res.expect("pipeline step succeeded");
    }
    let out = &docs[0];
    let clean_view = out.get_key(&Key::<View>::named("clean")).unwrap();
    let clean_struct = out.get_key(&Key::<Structure>::named("clean")).unwrap();
    let clean_layout = out.get_key(&Key::<LayoutBoxes>::named("clean")).unwrap();
    assert_eq!(clean_struct.kind.len(), out.get::<Structure>().unwrap().kind.len());
    assert_eq!(clean_layout.spans.len(), out.get::<LayoutBoxes>().unwrap().spans.len());

    let z_pos = clean_view.text().find("Zürich").unwrap() as u32;
    let z_hits = locator.locate_in_view(out, clean_view.id(), Span::new(z_pos, z_pos + "Zürich".len() as u32)).unwrap();
    assert_eq!(z_hits.len(), 1);
    assert_eq!(z_hits[0].item.self_ref, "#/texts/2");
    assert_eq!(z_hits[0].bytes, (0, "Zürich".len() as u32));

    let chunks = out.get::<Chunks>().unwrap();
    let headers = out.get::<ChunkTableHeaders>().unwrap();
    let mut saw_table_header_ctx = false;
    for (ix, c_span) in chunks.spans.iter() {
        let located = locator.locate(c_span);
        assert!(!located.is_empty(), "every chunk overlaps at least one SeededItem");
        if chunks.level[ix.get()] == 0
            && located.iter().any(|l| l.item.self_ref == "#/tables/0" && l.item.cell.is_some_and(|c| c.row >= 1))
        {
            for ctx in headers.for_chunk(ix.get() as u32) {
                if ctx.table_id == 0 {
                    assert!(ctx.header_prefix.contains("Region"), "header={:?}", ctx.header_prefix);
                    assert!(ctx.header_prefix.contains("Q1 EUR"), "header={:?}", ctx.header_prefix);
                    saw_table_header_ctx = true;
                }
            }
        }
    }
    assert!(saw_table_header_ctx, "expected data-row chunk of #/tables/0 to carry ChunkTableHeaders");
}
