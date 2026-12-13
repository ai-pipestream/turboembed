//! Protobuf `MergeFrom` wire merging tests across concatenated `Document`
//! chunks and repeated singular embedded submessage tags.

use turbo_analysis_layers::{KeyValuePairs, Tables};
use turbo_structure::pipestream::{decode_document, seed_document};

use crate::wire_enc::{CellSpec, ProtoBuf, TextBaseSpec, enc_bbox, enc_cell, enc_prov_page, enc_ref, enc_wrapped_text};

#[test]
fn merges_repeated_singular_submessage_tags_per_protobuf_merge_from() {
    // Chunk 1 of concatenated Document wire payload.
    let mut part1 = ProtoBuf::new();
    part1.str_val(1, "DoclingDocument").str_val(3, "split-wire.pdf");
    part1.msg(4, |o| {
        o.str_val(1, "application/pdf").uint64(2, 0xABCD_EF01);
    });
    part1.msg(16, |sm| {
        sm.str_val(1, "Merged Wire Title");
    });
    part1.msg(29, |pi| {
        pi.str_val(1, "grparse").str_val(2, "opt-part-1");
    });
    // PagesEntry with PageItem and Size split across two tags inside the entry.
    part1.msg(12, |entry| {
        entry
            .int32(1, 1)
            .msg(2, |pg| {
                pg.msg(1, |sz| {
                    sz.f64_val(1, 612.0);
                });
            })
            .msg(2, |pg| {
                pg.msg(1, |sz| {
                    sz.f64_val(2, 800.0);
                })
                .int32(3, 1);
            });
    });
    part1.msg(5, |body| {
        body.str_val(1, "#/body").raw_bytes(3, &enc_ref("#/texts/0"));
    });
    part1.msg(13, |furn| {
        furn.str_val(1, "#/furniture");
    });

    // BaseTextItem (#/texts/0) splitting TextItem (tag 6), TextItem.base (tag 1), and SourceType.track (tag 1).
    part1.msg(7, |bt| {
        bt.msg(6, |ti| {
            ti.msg(1, |base| {
                base.str_val(1, "#/texts/0").int32(4, 1).int32(6, 17);
            })
            .msg(1, |base| {
                base.str_val(8, "Merged text body.");
            });
        })
        .msg(6, |ti| {
            ti.msg(1, |base| {
                base.str_val(9, "Merged text body.").msg(12, |src| {
                    src.msg(1, |ts| {
                        ts.f64_val(1, 1.25);
                    })
                    .msg(1, |ts| {
                        ts.f64_val(2, 3.75).str_val(4, "Narrator");
                    });
                });
            });
        });
    });

    // Furniture item (#/texts/1).
    part1.raw_bytes(
        7,
        &enc_wrapped_text(6, &TextBaseSpec { layer: 2, ..TextBaseSpec::simple("#/texts/1", 16, "HDR") }, |_| {}),
    );

    // TableItem (#/tables/0) splitting TableItem.meta (tag 5), TableItem.data (tag 12), and TableCell.bbox (tag 1).
    part1.msg(9, |tbl| {
        tbl.str_val(1, "#/tables/0")
            .int32(4, 1)
            .int32(6, 21)
            .raw_bytes(7, &enc_prov_page(1, None))
            .msg(5, |m| {
                m.msg(1, |s| {
                    s.str_val(3, "Fallback table summary");
                });
            })
            .msg(5, |m| {
                m.msg(2, |d| {
                    d.str_val(3, "Authoritative table description");
                });
            })
            .msg(12, |d| {
                d.int32(2, 1);
                d.msg(1, |c| {
                    c.int32(4, 0)
                        .int32(6, 0)
                        .str_val(8, "LeftCell")
                        .bool_val(9, true)
                        .msg(1, |bb| {
                            bb.f64_val(1, 10.0).f64_val(2, 20.0);
                        })
                        .msg(1, |bb| {
                            bb.f64_val(3, 110.0).f64_val(4, 40.0).int32(5, 1);
                        });
                });
            })
            .msg(12, |d| {
                d.int32(3, 2);
                d.raw_bytes(1, &enc_cell(&CellSpec::new(0, 1, 1, 1, "RightCell", true, false, 0)));
                d.raw_bytes(12, &enc_cell(&CellSpec::new(0, 0, 1, 1, "Merged unplaced cell", false, false, 0)));
            });
    });

    // PictureItem (#/pictures/0) splitting PictureItem.meta (tag 5) and TabularChartMetaField.chart_data (tag 4).
    part1.msg(8, |pic| {
        pic.str_val(1, "#/pictures/0")
            .int32(4, 1)
            .int32(6, 2)
            .msg(5, |m| {
                m.str_val(13, "Merged chart alt").msg(5, |tc| {
                    tc.str_val(3, "Merged Chart Title").msg(4, |td| {
                        td.int32(2, 1);
                        td.raw_bytes(1, &enc_cell(&CellSpec::new(0, 0, 1, 1, "ChartA", true, false, 0)));
                    });
                });
            })
            .msg(5, |m| {
                m.msg(5, |tc| {
                    tc.msg(4, |td| {
                        td.int32(3, 2);
                        td.raw_bytes(1, &enc_cell(&CellSpec::new(0, 1, 1, 1, "ChartB", true, false, 0)));
                    });
                });
            });
    });

    // KeyValueItem (#/key_value_items/0) splitting GraphData (tag 12) and GraphCell.prov (tag 5).
    part1.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0")
            .int32(4, 1)
            .int32(6, 13)
            .msg(12, |g| {
                g.msg(1, |c| {
                    c.int32(1, 1)
                        .int32(2, 1)
                        .str_val(3, "MergedKey")
                        .msg(5, |pr| {
                            pr.int32(1, 1);
                        })
                        .msg(5, |pr| {
                            pr.raw_bytes(2, &enc_bbox(10.0, 50.0, 90.0, 70.0, 1));
                        });
                });
                g.msg(1, |c| {
                    c.int32(1, 2).int32(2, 2).str_val(3, "MergedVal");
                });
            })
            .msg(12, |g| {
                g.msg(2, |l| {
                    l.int32(1, 1).int32(2, 1).int32(3, 2);
                });
            });
    });

    // TrackItem (#/tracks/0) splitting TrackItem.meta (tag 5) and TrackItem.audio (tag 15).
    part1.msg(33, |tr| {
        tr.str_val(1, "#/tracks/0")
            .int32(4, 1)
            .int32(6, 35)
            .msg(5, |m| {
                m.msg(2, |d| {
                    d.str_val(3, "Merged track description");
                });
            })
            .msg(5, |m| {
                m.msg(1, |s| {
                    s.str_val(3, "Track summary");
                });
            })
            .msg(15, |media| {
                media.int32(1, 1);
            })
            .msg(15, |media| {
                media.str_val(2, "https://cdn.example.com/merged.mp3");
            });
    });

    // Chunk 2 of concatenated Document wire payload appending origin, parse, source_meta, body.children, furniture.children.
    let mut part2 = ProtoBuf::new();
    part2.msg(4, |o| {
        o.str_val(3, "split-wire.pdf").str_val(4, "s3://docs/split-wire.pdf");
    });
    part2.msg(16, |sm| {
        sm.str_val(5, "en");
    });
    part2.msg(29, |pi| {
        pi.str_val(3, "set-part-2").str_val(4, "2026.12.1");
    });
    part2.msg(5, |body| {
        body.int32(4, 1)
            .raw_bytes(3, &enc_ref("#/tables/0"))
            .raw_bytes(3, &enc_ref("#/pictures/0"))
            .raw_bytes(3, &enc_ref("#/key_value_items/0"))
            .raw_bytes(3, &enc_ref("#/tracks/0"));
    });
    part2.msg(13, |furn| {
        furn.int32(4, 2).raw_bytes(3, &enc_ref("#/texts/1"));
    });

    let mut combined = part1.into_bytes();
    combined.extend_from_slice(&part2.into_bytes());

    let raw = decode_document(&combined).expect("concatenated wire document decodes");
    let origin = raw.origin.as_ref().expect("merged DocumentOrigin");
    assert_eq!(origin.mimetype, "application/pdf");
    assert_eq!(origin.binary_hash, 0xABCD_EF01);
    assert_eq!(origin.filename, "split-wire.pdf");
    assert_eq!(origin.uri.as_deref(), Some("s3://docs/split-wire.pdf"));

    let parse = raw.parse.as_ref().expect("merged ParseIdentity");
    assert_eq!(parse.producer, "grparse");
    assert_eq!(parse.options_digest, "opt-part-1");
    assert_eq!(parse.settings_digest, "set-part-2");
    assert_eq!(parse.build, "2026.12.1");
    assert_eq!(raw.source_title.as_deref(), Some("Merged Wire Title"));
    assert_eq!(raw.source_language.as_deref(), Some("en"));
    assert_eq!(raw.pages[&1].size.as_ref().unwrap().width, 612.0);
    assert_eq!(raw.pages[&1].size.as_ref().unwrap().height, 800.0);

    let (doc, locator) = seed_document(&combined).expect("concatenated wire document seeds");
    let src = doc.source();
    for expected in [
        "Merged text body.",
        "LeftCell",
        "RightCell",
        "Merged unplaced cell",
        "Authoritative table description",
        "Merged Chart Title",
        "ChartA",
        "ChartB",
        "MergedKey: MergedVal",
        "Merged track description",
        "HDR",
    ] {
        assert!(src.contains(expected), "missing {expected:?} in {src:?}");
    }
    assert_eq!(doc.get::<Tables>().unwrap().table_bounds.len(), 2);
    assert_eq!(doc.get::<KeyValuePairs>().unwrap().pairs().len(), 1);
    let cue = locator.items_for_ref("#/texts/0")[0].media_time.as_ref().expect("merged TrackSource");
    assert_eq!((cue.start_time, cue.end_time, cue.speaker.as_deref()), (1.25, 3.75, Some("Narrator")));
}
