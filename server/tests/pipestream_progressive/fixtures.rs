//! Binary protobuf wire encoder and sample `ai.pipestream.document.v1.Document`
//! fixtures for `pipestream_progressive` end-to-end gRPC tests.

use tokio_stream::StreamExt as _;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::{AnalyzePipelineRequest, DocumentGraphResponse, ProcessingReceipt};

use crate::pipestream_progressive::common;

#[derive(Default)]
pub(crate) struct Wire {
    pub(crate) b: Vec<u8>,
}

impl Wire {
    pub(crate) fn varint(&mut self, mut v: u64) {
        loop {
            let mut byte = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                byte |= 0x80;
            }
            self.b.push(byte);
            if v == 0 {
                break;
            }
        }
    }

    pub(crate) fn tag(&mut self, field: u32, wt: u8) {
        self.varint((u64::from(field) << 3) | u64::from(wt));
    }

    pub(crate) fn uint64(&mut self, field: u32, v: u64) -> &mut Self {
        self.tag(field, 0);
        self.varint(v);
        self
    }

    pub(crate) fn int32(&mut self, field: u32, v: i32) -> &mut Self {
        self.uint64(field, v as i64 as u64)
    }

    pub(crate) fn bool_val(&mut self, field: u32, v: bool) -> &mut Self {
        self.uint64(field, u64::from(v))
    }

    pub(crate) fn f64_val(&mut self, field: u32, v: f64) -> &mut Self {
        self.tag(field, 1);
        self.b.extend_from_slice(&v.to_le_bytes());
        self
    }

    pub(crate) fn bytes_val(&mut self, field: u32, p: &[u8]) -> &mut Self {
        self.tag(field, 2);
        self.varint(p.len() as u64);
        self.b.extend_from_slice(p);
        self
    }

    pub(crate) fn str_val(&mut self, field: u32, s: &str) -> &mut Self {
        self.bytes_val(field, s.as_bytes())
    }

    pub(crate) fn msg(&mut self, field: u32, f: impl FnOnce(&mut Wire)) -> &mut Self {
        let mut sub = Wire::default();
        f(&mut sub);
        self.bytes_val(field, &sub.b)
    }
}

pub(crate) fn ref_msg(r: &str) -> Vec<u8> {
    let mut w = Wire::default();
    w.str_val(1, r);
    w.b
}

pub(crate) fn bbox_msg(l: f64, t: f64, r: f64, b: f64, origin: i32) -> Vec<u8> {
    let mut bb = Wire::default();
    bb.f64_val(1, l).f64_val(2, t).f64_val(3, r).f64_val(4, b).int32(5, origin);
    bb.b
}

pub(crate) fn prov_bbox(page: i32, l: f64, t: f64, r: f64, b: f64, origin: i32) -> Vec<u8> {
    let mut w = Wire::default();
    if page != 0 {
        w.int32(1, page);
    }
    w.bytes_val(2, &bbox_msg(l, t, r, b, origin));
    w.b
}

pub(crate) fn text_item(
    oneof_tag: u32,
    self_ref: &str,
    label: i32,
    layer: i32,
    text: &str,
    prov: Option<&[u8]>,
    level: Option<i32>,
) -> Vec<u8> {
    let mut w = Wire::default();
    w.msg(oneof_tag, |v| {
        v.msg(1, |base| {
            base.str_val(1, self_ref).int32(4, layer).int32(6, label).str_val(8, text).str_val(9, text);
            if let Some(p) = prov {
                base.bytes_val(7, p);
            }
        });
        if let Some(lvl) = level {
            v.int32(2, lvl);
        }
    });
    w.b
}

fn append_sample_arenas(doc: &mut Wire, p1_tl: &[u8]) {
    doc.msg(9, |tbl| {
        tbl.str_val(1, "#/tables/0").int32(4, 1).int32(6, 21).bytes_val(7, p1_tl).msg(12, |d| {
            d.int32(2, 3).int32(3, 2);
            for (r, c, txt, hdr) in [
                (0, 0, "Metric", true),
                (0, 1, "Q1 Value", true),
                (1, 0, "Throughput", false),
                (1, 1, "9400 rps", false),
                (2, 0, "Availability", false),
                (2, 1, "99.98 pct", false),
            ] {
                d.msg(1, |cell| {
                    cell.int32(2, 1).int32(3, 1).int32(4, r).int32(6, c).str_val(8, txt);
                    if hdr {
                        cell.bool_val(9, true);
                    }
                });
            }
        });
    });

    doc.msg(10, |kv| {
        kv.str_val(1, "#/key_value_items/0").int32(4, 1).int32(6, 13).msg(12, |g| {
            g.msg(1, |c| {
                c.int32(1, 1).int32(2, 1).str_val(3, "Owner");
            });
            g.msg(1, |c| {
                c.int32(1, 2).int32(2, 2).str_val(3, "Platform Team");
            });
            g.msg(2, |l| {
                l.int32(1, 1).int32(2, 1).int32(3, 2);
            });
        });
    });

    doc.msg(15, |fi| {
        fi.str_val(1, "#/field_items/0").int32(4, 1).int32(6, 26).str_val(10, "Tier").str_val(16, "Production");
    });

    doc.msg(8, |pic| {
        pic.str_val(1, "#/pictures/0").int32(4, 1).int32(6, 18).msg(5, |m| {
            m.str_val(13, "System topology diagram").msg(2, |desc| {
                desc.str_val(3, "Active-active replication across two zones.");
            });
        });
    });

    doc.msg(33, |tr| {
        tr.str_val(1, "#/tracks/0")
            .int32(4, 1)
            .int32(6, 35)
            .bytes_val(3, &ref_msg("#/texts/3"))
            .msg(12, |src| {
                src.msg(1, |ts| {
                    ts.f64_val(1, 2.0).f64_val(2, 6.5).str_val(4, "Moderator");
                });
            })
            .msg(15, |media| {
                media.int32(1, 1).str_val(2, "https://cdn.example.com/briefing.mp3");
            });
    });
}

pub(crate) fn sample_pipestream_document(with_parse: bool) -> Vec<u8> {
    let mut doc = Wire::default();
    doc.str_val(1, "DoclingDocument").str_val(2, "1.9.0").str_val(3, "zurich-audit.pdf");
    doc.msg(12, |entry| {
        entry.int32(1, 1).msg(2, |pg| {
            pg.msg(1, |sz| {
                sz.f64_val(1, 612.0).f64_val(2, 800.0);
            })
            .int32(3, 1);
        });
    });
    if with_parse {
        doc.msg(29, |pi| {
            pi.str_val(1, "grparse").str_val(2, "opt-digest-a").str_val(3, "set-digest-b").str_val(4, "2026.12.0");
        });
    }
    doc.bytes_val(30, &[0x0A, 0x04, b's', b'k', b'i', b'p']);

    doc.msg(5, |body| {
        body.str_val(1, "#/body").int32(4, 1);
        for r in [
            "#/texts/0",
            "#/texts/1",
            "#/texts/2",
            "#/tables/0",
            "#/key_value_items/0",
            "#/field_items/0",
            "#/pictures/0",
            "#/tracks/0",
        ] {
            body.bytes_val(3, &ref_msg(r));
        }
    });
    doc.msg(13, |furn| {
        furn.str_val(1, "#/furniture")
            .int32(4, 2)
            .bytes_val(3, &ref_msg("#/texts/4"))
            .bytes_val(3, &ref_msg("#/texts/5"));
    });

    let p1_bl = prov_bbox(1, 50.0, 760.0, 520.0, 730.0, 2);
    let p1_tl = prov_bbox(1, 50.0, 120.0, 520.0, 180.0, 1);

    doc.bytes_val(7, &text_item(1, "#/texts/0", 23, 1, "Café 🚀 東京 Briefing", Some(&p1_bl), None));
    doc.bytes_val(7, &text_item(2, "#/texts/1", 20, 1, "1. Operations", Some(&p1_tl), Some(1)));
    doc.bytes_val(
        7,
        &text_item(
            6,
            "#/texts/2",
            17,
            1,
            "Zürich engineering contact alice.planted@example.com confirmed readiness.",
            Some(&p1_tl),
            None,
        ),
    );
    doc.bytes_val(7, &text_item(6, "#/texts/3", 17, 1, "Opening remarks from Zürich.", None, None));
    doc.bytes_val(7, &text_item(6, "#/texts/4", 16, 2, "INTERNAL HEADER", None, None));
    doc.bytes_val(7, &text_item(6, "#/texts/5", 15, 2, "Footer Page 1", None, None));
    append_sample_arenas(&mut doc, &p1_tl);
    doc.b
}

pub(crate) async fn run_progressive(
    client: &mut common::Analysis,
    req: AnalyzePipelineRequest,
) -> (DocumentGraphResponse, ProcessingReceipt) {
    let mut stream = client.analyze_document_progressive(req).await.unwrap().into_inner();
    let mut complete = None;
    let mut receipt = None;
    while let Some(ev) = stream.next().await {
        match ev.unwrap().event.unwrap() {
            Event::StepFailed(f) => panic!("step '{}' failed: {:?}", f.step_id, f.failure),
            Event::Complete(c) => complete = Some(c),
            Event::Receipt(r) => receipt = Some(r),
            Event::Started(_) | Event::LayersReady(_) => {}
        }
    }
    (complete.expect("Complete event"), receipt.expect("Receipt event"))
}
