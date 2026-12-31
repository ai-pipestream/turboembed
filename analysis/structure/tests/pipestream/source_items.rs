//! `turbo:source-items`: the seeded items as a layer of the Document, through
//! a graph export and a normalized view (#5234).

use turbo_analysis::export::{export, import};
use turbo_analysis::{Analyzer, Bound, Key, Layer, Span, View};
use turbo_analysis_layers::export::codecs;
use turbo_analysis_layers::{SourceItem, SourceItems};
use turbo_normalize::{NormalizeStep, Whitespace};
use turbo_structure::pipestream::{SEED_ANNOTATOR, seed_document};

use crate::build_rich_wire_document;
use crate::wire_enc::{CellSpec, ProtoBuf, TextBaseSpec, enc_cell, enc_group, enc_wrapped_text};

/// What an item is without where it sits: equal across views.
fn facts<'a>(item: SourceItem<'a>) -> (&'a str, Option<&'a str>, &'a str, bool) {
    (item.self_ref, item.container_ref, item.label, item.furniture)
}

#[test]
fn the_seed_writes_one_source_item_per_item_with_text() {
    let (doc, locator) = seed_document(&build_rich_wire_document()).unwrap();
    let layer = doc.get::<SourceItems>().expect("the seed writes turbo:source-items");
    assert_eq!(layer.check(), Ok(()));
    assert_eq!(doc.provenance(Key::<SourceItems>::DEFAULT.id()).unwrap().annotator, SEED_ANNOTATOR);

    let seeded: Vec<_> = locator.items.iter().filter(|item| !item.span.is_empty()).collect();
    assert!(seeded.len() > 20, "the fixture has texts, table cells, keys and values: {}", seeded.len());
    assert_eq!(layer.len(), seeded.len());
    for (got, want) in layer.iter().zip(&seeded) {
        assert_eq!(got.span, want.span);
        assert_eq!(facts(got), (want.self_ref.as_str(), want.container_ref.as_deref(), want.label, want.furniture));
    }

    let title = layer.iter().find(|item| item.self_ref == "#/texts/0").unwrap();
    assert_eq!((title.label, title.container_ref, title.furniture), ("title", None, false));
    assert!(layer.iter().any(|item| item.furniture), "the fixture has page furniture");
    assert!(layer.iter().any(|item| item.container_ref.is_some()), "the fixture has a child item");
    let table_cells = layer.iter().filter(|item| item.self_ref == "#/tables/0").count();
    assert!(table_cells > 1, "each cell without a reference has the table's: {table_cells}");
}

#[test]
fn source_items_return_from_a_graph_and_follow_a_normalized_view() {
    let (doc, _) = seed_document(&build_rich_wire_document()).unwrap();
    let restored = import(&export(&doc, &codecs()).unwrap(), &codecs()).unwrap();
    let before = doc.get::<SourceItems>().unwrap();
    let after = restored.get::<SourceItems>().expect("turbo:source-items in the imported graph");
    assert_eq!(after.iter().collect::<Vec<_>>(), before.iter().collect::<Vec<_>>());

    let pipeline = Analyzer::builder()
        .given(Key::<SourceItems>::DEFAULT)
        .step(Bound::new(NormalizeStep::new(Whitespace::keep_paragraphs())).write(0, "clean"))
        .build()
        .unwrap();
    let mut docs = [doc];
    assert_eq!(pipeline.run(&mut docs)[0], Ok(()));
    let doc = &docs[0];
    let clean = doc.get_key(&Key::<View>::named("clean")).unwrap();
    let source = doc.get::<SourceItems>().unwrap();
    let projected = doc.project_layer(source, clean.id()).unwrap();
    assert_eq!(projected.spans.view(), clean.id());
    assert_eq!(projected.len(), source.len());
    for (a, b) in source.iter().zip(projected.iter()) {
        assert_eq!(facts(a), facts(b));
        assert_eq!(doc.to_source(clean.id(), b.span), a.span);
    }
}

#[test]
fn a_table_cell_with_a_reference_names_its_table_as_container() {
    let mut wire = ProtoBuf::new();
    wire.raw_bytes(5, &enc_group("#/body", 0, 1, &["#/tables/0"]));
    let item = TextBaseSpec { parent: Some("#/tables/0"), ..TextBaseSpec::simple("#/texts/0", 17, "Zürich") };
    wire.raw_bytes(7, &enc_wrapped_text(6, &item, |_| {}));
    let header = enc_cell(&CellSpec::new(0, 0, 1, 1, "City", true, false, 0));
    let by_ref = enc_cell(&CellSpec { ref_item: Some("#/texts/0"), ..CellSpec::new(1, 0, 1, 1, "", false, false, 0) });
    wire.msg(9, |t| {
        t.str_val(1, "#/tables/0").int32(4, 1).int32(6, 21);
        t.msg(12, |d| {
            d.int32(2, 2).int32(3, 1).raw_bytes(1, &header).raw_bytes(1, &by_ref);
        });
    });
    let (doc, _) = seed_document(&wire.into_bytes()).unwrap();
    let layer = doc.get::<SourceItems>().unwrap();
    let text = |span: Span| &doc.source()[span.start as usize..span.end as usize];
    let rows: Vec<_> = layer.iter().map(|item| (text(item.span), item.self_ref, item.container_ref)).collect();
    assert_eq!(rows, [("City", "#/tables/0", None), ("Zürich", "#/texts/0", Some("#/tables/0"))]);
    assert!(
        layer.iter().all(|item| item.label == "table" && !item.furniture),
        "{:?}",
        layer.iter().collect::<Vec<_>>()
    );
}
