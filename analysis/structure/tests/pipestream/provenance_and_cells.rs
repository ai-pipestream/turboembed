//! Tests covering page-only provenance `LayoutBoxes` exclusion, recursive
//! `Group` cell text extraction, multi-entry `ProvenanceItem` box unioning and
//! `charspan` sub-span projection, `charspan`-only locators, and non-inheritance
//! of parent `PageBoundingBox` geometry onto bbox-less children and cells.

use turbo_analysis::{Analyzer, Bound, Ix, IxRange, Key, Provenance, Span, Spans, View, ViewId};
use turbo_analysis_layers::{Chunks, Cut, KeyValuePairs, LayoutBoxes, PageBoundingBox, Sentences, Structure};
use turbo_chunker::{LayoutCosts, chunk_citations, layout_boundaries};
use turbo_normalize::{NormalizeStep, Whitespace};
use turbo_structure::pipestream::{decode_document, seed_document};
use turbo_structure::{LayoutProjector, StructureProjector};

use crate::wire_enc::{
    CellSpec, ProtoBuf, TextBaseSpec, enc_bbox, enc_cell, enc_group_parent, enc_prov_charspan, enc_prov_page, enc_ref,
    enc_wrapped_text,
};

#[test]
fn page_only_provenance_never_fabricates_zero_layout_box_or_corrupts_citations() {
    let page_only_p2 = enc_prov_page(2, None);
    let real_box_p2 = enc_prov_page(2, Some(&enc_bbox(100.0, 120.0, 300.0, 160.0, 1)));

    let mut pb = ProtoBuf::new();
    pb.raw_bytes(5, &enc_group_parent("#/body", None, 0, 1, &["#/texts/0", "#/texts/1"]));
    let t0 = TextBaseSpec {
        parent: Some("#/body"),
        prov: std::slice::from_ref(&page_only_p2),
        ..TextBaseSpec::simple("#/texts/0", 16, "Page 2 Running Header")
    };
    let t1 = TextBaseSpec {
        parent: Some("#/body"),
        prov: std::slice::from_ref(&real_box_p2),
        ..TextBaseSpec::simple("#/texts/1", 17, "Genuine boxed paragraph on page two.")
    };
    pb.raw_bytes(7, &enc_wrapped_text(6, &t0, |_| {}));
    pb.raw_bytes(7, &enc_wrapped_text(6, &t1, |_| {}));

    let (doc, locator) = seed_document(&pb.into_bytes()).expect("seeded page-only + boxed items");
    let item0 = locator.items_for_ref("#/texts/0")[0];
    let item1 = locator.items_for_ref("#/texts/1")[0];

    // SeededItem preserves page-only provenance without fabricating a zero bbox.
    assert_eq!(item0.page, Some(2));
    assert_eq!(item0.pages, vec![2]);
    assert_eq!(item0.bbox, None);
    assert!(item0.bboxes.is_empty());

    let want_box = PageBoundingBox::new(2, 100.0, 120.0, 300.0, 160.0);
    assert_eq!(item1.page, Some(2));
    assert_eq!(item1.bbox, Some(want_box));
    assert_eq!(item1.bboxes, vec![want_box]);

    // LayoutBoxes contains ONLY the real box (never (2, 0, 0, 0, 0)).
    let boxes = doc.get::<LayoutBoxes>().unwrap();
    let all_boxes: Vec<_> = boxes.iter().collect();
    assert_eq!(all_boxes.len(), 1);
    assert_eq!(all_boxes[0].span, item1.span);
    assert_eq!(all_boxes[0].page_box(), want_box);

    let full_span = Span::new(0, doc.source().len() as u32);
    assert_eq!(boxes.union_boxes_by_page(full_span), vec![want_box]);

    // LayoutBoundaries does not inject a spurious visual_gap_bonus from y=0.0, and ChunkCitations keeps want_box intact.
    let mut sents = Spans::<Sentences>::new(ViewId::SOURCE);
    sents.push(item0.span);
    sents.push(item1.span);
    let boundaries = layout_boundaries(&Sentences { spans: sents }, Some(boxes), LayoutCosts::default()).unwrap();
    assert_eq!(boundaries.cost, vec![0, 0]);

    let mut chunk_spans = Spans::<Chunks>::new(ViewId::SOURCE);
    chunk_spans.push(full_span);
    let chunks = Chunks {
        spans: chunk_spans,
        level: vec![0],
        parent: vec![None],
        sentences: vec![IxRange::new(0, 2)],
        cut: vec![Cut::Section],
        cost: vec![0],
        model_tokens: vec![8],
        over_budget: vec![false],
        prompt_overhead: 0,
    };
    let citations = chunk_citations(&chunks, Some(boxes)).unwrap();
    let cit0 = citations.get(Ix::new(0));
    assert_eq!(cit0.page_span, Some((2, 2)));
    assert_eq!(cit0.pages, vec![want_box]);
}

fn append_parented_texts(pb: &mut ProtoBuf, items: &[(&str, &str, &str, &[Vec<u8>])]) {
    for &(self_ref, parent, txt, prov) in items {
        let spec = TextBaseSpec { parent: Some(parent), prov, ..TextBaseSpec::simple(self_ref, 17, txt) };
        pb.raw_bytes(7, &enc_wrapped_text(6, &spec, |_| {}));
    }
}

#[test]
fn recursive_nested_groups_in_table_and_graph_cells_extract_all_text_and_visit_subtrees() {
    let mut pb = ProtoBuf::new();
    pb.msg(12, |entry| {
        entry.int32(1, 1).msg(2, |pg| {
            pg.msg(1, |sz| {
                sz.f64_val(1, 612.0).f64_val(2, 800.0);
            })
            .int32(3, 1);
        });
    });
    pb.raw_bytes(5, &enc_group_parent("#/body", None, 0, 1, &["#/tables/0", "#/key_value_items/0"]));

    // 3-level nested group for TableCell.ref, 2-level for unplaced_cells, 2-level for GraphCell.item_ref.
    pb.raw_bytes(6, &enc_group_parent("#/groups/0", Some("#/tables/0"), 4, 1, &["#/groups/1"]));
    pb.raw_bytes(6, &enc_group_parent("#/groups/1", Some("#/groups/0"), 4, 1, &["#/texts/0", "#/texts/1"]));
    pb.raw_bytes(6, &enc_group_parent("#/groups/2", Some("#/tables/0"), 4, 1, &["#/texts/2"]));
    pb.raw_bytes(6, &enc_group_parent("#/groups/3", Some("#/key_value_items/0"), 4, 1, &["#/groups/4"]));
    pb.raw_bytes(6, &enc_group_parent("#/groups/4", Some("#/groups/3"), 4, 1, &["#/texts/3", "#/texts/4"]));

    let b1 = [enc_prov_page(1, Some(&enc_bbox(50.0, 100.0, 150.0, 120.0, 1)))];
    let b2 = [enc_prov_page(1, Some(&enc_bbox(60.0, 125.0, 180.0, 145.0, 1)))];
    append_parented_texts(
        &mut pb,
        &[
            ("#/texts/0", "#/groups/1", "Alpha", &b1),
            ("#/texts/1", "#/groups/1", "Beta 🚀", &b2),
            ("#/texts/2", "#/groups/2", "Unplaced nested", &[]),
            ("#/texts/3", "#/groups/4", "Zürich", &[]),
            ("#/texts/4", "#/groups/4", "HQ", &[]),
        ],
    );

    pb.msg(9, |t| {
        t.str_val(1, "#/tables/0")
            .raw_bytes(2, &enc_ref("#/body"))
            .raw_bytes(3, &enc_ref("#/groups/0"))
            .raw_bytes(3, &enc_ref("#/groups/2"))
            .int32(4, 1)
            .int32(6, 21)
            .msg(12, |d| {
                d.int32(2, 1).int32(3, 2);
                d.raw_bytes(1, &enc_cell(&CellSpec::new(0, 0, 1, 1, "Col", true, false, 1)));
                d.raw_bytes(
                    1,
                    &enc_cell(&CellSpec {
                        ref_item: Some("#/groups/0"),
                        ..CellSpec::new(0, 1, 1, 1, "", false, false, 1)
                    }),
                );
                d.raw_bytes(
                    12,
                    &enc_cell(&CellSpec {
                        ref_item: Some("#/groups/2"),
                        ..CellSpec::new(0, 0, 1, 1, "", false, false, 0)
                    }),
                );
            });
    });

    pb.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0")
            .raw_bytes(2, &enc_ref("#/body"))
            .raw_bytes(3, &enc_ref("#/groups/3"))
            .int32(4, 1)
            .int32(6, 13)
            .msg(12, |g| {
                g.msg(1, |c| {
                    c.int32(1, 1).int32(2, 1).str_val(3, "Office");
                });
                g.msg(1, |c| {
                    c.int32(1, 2).int32(2, 2).raw_bytes(6, &enc_ref("#/groups/3"));
                });
                g.msg(2, |l| {
                    l.int32(1, 1).int32(2, 1).int32(3, 2);
                });
            });
    });

    let (doc, locator) = seed_document(&pb.into_bytes()).expect("nested group cells succeed");
    let src = doc.source();
    assert_eq!(src.matches("Alpha Beta 🚀").count(), 1, "src={src:?}");
    assert_eq!(src.matches("Unplaced nested").count(), 1, "src={src:?}");

    let kv = doc.get::<KeyValuePairs>().unwrap();
    assert_eq!(kv.pairs().len(), 1);
    let pair = kv.pairs()[0];
    assert_eq!(&src[pair.key.range()], "Office");
    assert_eq!(&src[pair.value.range()], "Zürich HQ");

    // Rich table cell unioned the nested group children's bboxes without losing either box.
    let grp_cell = locator.items_for_ref("#/groups/0")[0];
    assert_eq!(grp_cell.bbox, Some(PageBoundingBox::new(1, 50.0, 100.0, 180.0, 145.0)));
    assert_eq!(grp_cell.bboxes.len(), 2);
}

fn build_multi_entry_prov_doc() -> Vec<u8> {
    let mut pb = ProtoBuf::new();
    pb.msg(12, |e| {
        e.int32(1, 1).msg(2, |pg| {
            pg.msg(1, |sz| {
                sz.f64_val(1, 612.0).f64_val(2, 800.0);
            })
            .int32(3, 1);
        });
    });
    pb.raw_bytes(5, &enc_group_parent("#/body", None, 0, 1, &["#/texts/0", "#/texts/1", "#/texts/2", "#/texts/3"]));

    let p1_none = enc_prov_page(1, None);
    let p1_a = enc_prov_page(1, Some(&enc_bbox(70.0, 100.0, 250.0, 118.0, 1)));
    let p1_b = enc_prov_page(1, Some(&enc_bbox(65.0, 122.0, 310.0, 140.0, 1)));
    let t0 = TextBaseSpec {
        prov: &[p1_none, p1_a, p1_b],
        ..TextBaseSpec::simple("#/texts/0", 17, "Two-line paragraph unioned on page one.")
    };
    pb.raw_bytes(7, &enc_wrapped_text(6, &t0, |_| {}));

    let cs_p1 = enc_prov_charspan(Some(1), Some(&enc_bbox(72.0, 80.0, 500.0, 50.0, 2)), Some((0, 16)));
    let cs_p2 = enc_prov_charspan(Some(2), Some(&enc_bbox(72.0, 40.0, 420.0, 70.0, 1)), Some((17, 29)));
    let t1 = TextBaseSpec {
        prov: &[cs_p1, cs_p2],
        ..TextBaseSpec::simple("#/texts/1", 17, "Café 🚀 page one. 東京 page two.")
    };
    pb.raw_bytes(7, &enc_wrapped_text(6, &t1, |_| {}));

    let no_cs_p1 = enc_prov_page(1, Some(&enc_bbox(80.0, 700.0, 500.0, 740.0, 1)));
    let no_cs_p2 = enc_prov_page(2, Some(&enc_bbox(80.0, 80.0, 500.0, 120.0, 1)));
    let t2 = TextBaseSpec {
        prov: &[no_cs_p1, no_cs_p2],
        ..TextBaseSpec::simple("#/texts/2", 17, "Cross-page without charspans.")
    };
    pb.raw_bytes(7, &enc_wrapped_text(6, &t2, |_| {}));

    let mut split_cs_prov = ProtoBuf::new();
    split_cs_prov
        .int32(1, 0)
        .msg(3, |cs| {
            cs.int32(1, 2);
        })
        .msg(3, |cs| {
            cs.int32(2, 9);
        });
    let t3 = TextBaseSpec {
        prov: &[split_cs_prov.into_bytes()],
        ..TextBaseSpec::simple("#/texts/3", 17, "Charspan only item.")
    };
    pb.raw_bytes(7, &enc_wrapped_text(6, &t3, |_| {}));
    pb.into_bytes()
}

#[test]
fn multi_entry_provenance_unions_same_page_projects_charspans_and_accepts_charspan_only() {
    let wire = build_multi_entry_prov_doc();
    let raw = decode_document(&wire).unwrap();
    assert_eq!(raw.texts[3].variant.as_ref().unwrap().base().prov[0].charspan, Some((2, 9)));

    let (doc, locator) = seed_document(&wire).expect("multi-entry prov seeds cleanly");
    let boxes = doc.get::<LayoutBoxes>().unwrap();

    let i0 = locator.items_for_ref("#/texts/0")[0];
    let want_union0 = PageBoundingBox::new(1, 65.0, 100.0, 310.0, 140.0);
    assert_eq!(i0.bbox, Some(want_union0));
    assert_eq!(i0.bboxes.len(), 2);
    assert_eq!(boxes.covering_at(i0.span.start).unwrap().page_box(), want_union0);

    // Verify disjoint charspan projection on #/texts/1 across page 1 and page 2.
    let i1 = locator.items_for_ref("#/texts/1")[0];
    let want_p1 = PageBoundingBox::new(1, 72.0, 720.0, 500.0, 750.0);
    let want_p2 = PageBoundingBox::new(2, 72.0, 40.0, 420.0, 70.0);
    assert_eq!(i1.pages, vec![1, 2]);
    assert_eq!(i1.bboxes, vec![want_p1, want_p2]);
    let i1_boxes: Vec<_> = boxes.overlapping(i1.span).collect();
    assert_eq!(i1_boxes.len(), 2);
    assert_eq!(&doc.source()[i1_boxes[0].span.range()], "Café 🚀 page one.");
    assert_eq!(i1_boxes[0].page_box(), want_p1);
    assert_eq!(&doc.source()[i1_boxes[1].span.range()], "東京 page two.");
    assert_eq!(i1_boxes[1].page_box(), want_p2);
    assert_eq!(boxes.union_boxes_by_page(i1.span), vec![want_p1, want_p2]);

    // Cross-page without charspans keeps Overlap::None in LayoutBoxes and all pages/bboxes on SeededItem.
    let i2 = locator.items_for_ref("#/texts/2")[0];
    assert_eq!(i2.pages, vec![1, 2]);
    assert_eq!(i2.bboxes.len(), 2);
    assert_eq!(boxes.overlapping(i2.span).count(), 1);

    // Charspan-only item has no page and no LayoutBoxes entry, while preserving its declared charspan.
    let i3 = locator.items_for_ref("#/texts/3")[0];
    assert_eq!((i3.page, i3.bbox), (None, None));
    assert!(i3.pages.is_empty());
    assert_eq!(i3.charspans, vec![(2, 9)]);
    assert_eq!(boxes.overlapping(i3.span).count(), 0);

    // Project Structure + LayoutBoxes across Whitespace normalizer to ensure charspan sub-boxes project cleanly.
    let analyzer = Analyzer::builder()
        .given(Key::<Structure>::DEFAULT)
        .given(Key::<LayoutBoxes>::DEFAULT)
        .step(Bound::new(NormalizeStep::new(Whitespace::keep_paragraphs())).write(0, "clean"))
        .step(Bound::new(StructureProjector).read(0, "clean").write(0, "clean"))
        .step(Bound::new(LayoutProjector).read(0, "clean").write(0, "clean"))
        .build()
        .unwrap();
    let mut docs = vec![doc];
    for res in analyzer.run(&mut docs) {
        res.expect("projection across normalizer succeeded");
    }
    let clean_boxes = docs[0].get_key(&Key::<LayoutBoxes>::named("clean")).unwrap();
    let clean_view = docs[0].get_key(&Key::<View>::named("clean")).unwrap();
    assert_eq!(clean_boxes.spans.len(), 4);
    assert!(clean_boxes.iter().any(|b| b.page == 2 && &clean_view.text()[b.span.range()] == "東京 page two."));
    let _ = Provenance::by("test");
}

fn build_non_inheriting_bbox_doc() -> Vec<u8> {
    let parent_box = enc_prov_page(1, Some(&enc_bbox(40.0, 50.0, 560.0, 400.0, 1)));
    let cell00_box = enc_bbox(50.0, 120.0, 200.0, 145.0, 1);

    let mut pb = ProtoBuf::new();
    pb.raw_bytes(
        5,
        &enc_group_parent(
            "#/body",
            None,
            0,
            1,
            &["#/texts/0", "#/tables/0", "#/key_value_items/0", "#/field_regions/0"],
        ),
    );

    // #/texts/0 (boxed parent) -> #/texts/1 (bbox-less child).
    let t0 = TextBaseSpec {
        prov: std::slice::from_ref(&parent_box),
        children: &["#/texts/1"],
        ..TextBaseSpec::simple("#/texts/0", 20, "Parent Heading")
    };
    pb.raw_bytes(
        7,
        &enc_wrapped_text(2, &t0, |m| {
            m.int32(2, 1);
        }),
    );
    pb.raw_bytes(7, &enc_wrapped_text(6, &TextBaseSpec::simple("#/texts/1", 17, "Child without bbox"), |_| {}));
    // #/texts/2: bbox-less table caption; #/texts/3: bbox-less table footnote.
    pb.raw_bytes(7, &enc_wrapped_text(6, &TextBaseSpec::simple("#/texts/2", 1, "Table caption no bbox"), |_| {}));
    pb.raw_bytes(7, &enc_wrapped_text(6, &TextBaseSpec::simple("#/texts/3", 8, "Table footnote no bbox"), |_| {}));
    // #/texts/4 & #/texts/5: bbox-less paired FieldHeading + FieldValue inside boxed #/field_regions/0.
    pb.raw_bytes(
        7,
        &enc_wrapped_text(7, &TextBaseSpec::simple("#/texts/4", 25, "RegionKey"), |m| {
            m.int32(2, 1);
        }),
    );
    pb.raw_bytes(7, &enc_wrapped_text(8, &TextBaseSpec::simple("#/texts/5", 28, "RegionVal"), |_| {}));

    // #/tables/0: carries full-table parent_box; cell (0,0) has cell00_box, cell (0,1) and unplaced cell have no bbox.
    pb.msg(9, |t| {
        t.str_val(1, "#/tables/0")
            .int32(4, 1)
            .int32(6, 21)
            .raw_bytes(7, &parent_box)
            .raw_bytes(8, &enc_ref("#/texts/2"))
            .raw_bytes(10, &enc_ref("#/texts/3"))
            .msg(12, |d| {
                d.int32(2, 1).int32(3, 2);
                d.raw_bytes(
                    1,
                    &enc_cell(&CellSpec {
                        bbox: Some(cell00_box),
                        ..CellSpec::new(0, 0, 1, 1, "BoxedCell", true, false, 1)
                    }),
                );
                d.raw_bytes(1, &enc_cell(&CellSpec::new(0, 1, 1, 1, "PlainCell", true, false, 1)));
                d.raw_bytes(12, &enc_cell(&CellSpec::new(0, 0, 1, 1, "PlainUnplaced", false, false, 0)));
            });
    });

    // #/key_value_items/0: carries parent_box, GraphCells have no prov.
    pb.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0").int32(4, 1).int32(6, 13).raw_bytes(7, &parent_box).msg(12, |g| {
            g.msg(1, |c| {
                c.int32(1, 1).int32(2, 1).str_val(3, "KvKey");
            });
            g.msg(1, |c| {
                c.int32(1, 2).int32(2, 2).str_val(3, "KvVal");
            });
            g.msg(2, |l| {
                l.int32(1, 1).int32(2, 1).int32(3, 2);
            });
        });
    });

    // #/field_regions/0: carries parent_box, children #/texts/4 & #/texts/5 have no prov.
    pb.msg(14, |fr| {
        fr.str_val(1, "#/field_regions/0")
            .raw_bytes(3, &enc_ref("#/texts/4"))
            .raw_bytes(3, &enc_ref("#/texts/5"))
            .int32(4, 1)
            .int32(6, 24)
            .raw_bytes(7, &parent_box);
    });
    pb.into_bytes()
}

#[test]
fn bbox_less_children_cells_captions_and_kv_fields_never_inherit_parent_bbox() {
    let (doc, locator) = seed_document(&build_non_inheriting_bbox_doc()).expect("seeded without parent bbox stamping");
    let boxes = doc.get::<LayoutBoxes>().unwrap();

    // Only #/texts/0 ("Parent Heading") and cell (0,0) ("BoxedCell") have LayoutBoxes!
    assert_eq!(boxes.spans.len(), 2);
    for item in &locator.items {
        let slice = &doc.source()[item.span.range()];
        if slice == "Parent Heading" || slice == "BoxedCell" {
            assert_eq!(item.page, Some(1), "expected own/box page 1 on {slice:?}");
            assert_eq!(item.pages, vec![1], "expected own/box pages on {slice:?}");
            assert!(item.bbox.is_some(), "expected bbox on {slice:?}");
            assert_eq!(boxes.overlapping(item.span).count(), 1);
        } else {
            assert_eq!(item.page, None, "pageless item must not inherit parent page on {slice:?}");
            assert!(item.pages.is_empty(), "pageless item must have empty pages on {slice:?}");
            assert_eq!(item.bbox, None, "unexpected inherited bbox on {slice:?}");
            assert!(item.bboxes.is_empty(), "unexpected bboxes on {slice:?}");
            assert_eq!(boxes.overlapping(item.span).count(), 0, "unexpected LayoutBox on {slice:?}");
        }
    }
}
