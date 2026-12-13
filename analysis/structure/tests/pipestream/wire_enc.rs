//! Pure-Rust binary protobuf wire encoder matching `ai.pipestream.document.v1`
//! field tags (`1..33`) for authentic wire round-trip and negative tests.

#[derive(Clone, Default)]
pub struct ProtoBuf {
    bytes: Vec<u8>,
}

impl ProtoBuf {
    pub fn new() -> Self {
        Self { bytes: Vec::new() }
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    pub fn push_raw_varint(&mut self, mut v: u64) {
        loop {
            let mut b = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            self.bytes.push(b);
            if v == 0 {
                break;
            }
        }
    }

    pub fn tag(&mut self, field: u32, wire_type: u8) {
        self.push_raw_varint((u64::from(field) << 3) | u64::from(wire_type));
    }

    pub fn uint64(&mut self, field: u32, v: u64) -> &mut Self {
        self.tag(field, 0);
        self.push_raw_varint(v);
        self
    }

    pub fn int32(&mut self, field: u32, v: i32) -> &mut Self {
        self.uint64(field, v as i64 as u64)
    }

    pub fn bool_val(&mut self, field: u32, v: bool) -> &mut Self {
        self.uint64(field, u64::from(v))
    }

    pub fn f64_val(&mut self, field: u32, v: f64) -> &mut Self {
        self.tag(field, 1);
        self.bytes.extend_from_slice(&v.to_le_bytes());
        self
    }

    pub fn fixed32(&mut self, field: u32, v: u32) -> &mut Self {
        self.tag(field, 5);
        self.bytes.extend_from_slice(&v.to_le_bytes());
        self
    }

    pub fn raw_bytes(&mut self, field: u32, payload: &[u8]) -> &mut Self {
        self.tag(field, 2);
        self.push_raw_varint(payload.len() as u64);
        self.bytes.extend_from_slice(payload);
        self
    }

    pub fn str_val(&mut self, field: u32, s: &str) -> &mut Self {
        self.raw_bytes(field, s.as_bytes())
    }

    pub fn msg(&mut self, field: u32, build: impl FnOnce(&mut ProtoBuf)) -> &mut Self {
        let mut sub = ProtoBuf::new();
        build(&mut sub);
        self.raw_bytes(field, &sub.bytes)
    }

    pub fn group(&mut self, field: u32, build: impl FnOnce(&mut ProtoBuf)) -> &mut Self {
        self.tag(field, 3);
        build(self);
        self.tag(field, 4);
        self
    }
}

pub fn enc_ref(r: &str) -> Vec<u8> {
    let mut p = ProtoBuf::new();
    p.str_val(1, r);
    p.into_bytes()
}

pub fn enc_bbox(l: f64, t: f64, r: f64, b: f64, origin: i32) -> Vec<u8> {
    let mut p = ProtoBuf::new();
    p.f64_val(1, l).f64_val(2, t).f64_val(3, r).f64_val(4, b);
    if origin != 0 {
        p.int32(5, origin);
    }
    p.into_bytes()
}

pub fn enc_prov_page(page_no: i32, bbox: Option<&[u8]>) -> Vec<u8> {
    let mut p = ProtoBuf::new();
    if page_no != 0 {
        p.int32(1, page_no);
    }
    if let Some(bb) = bbox {
        p.raw_bytes(2, bb);
    }
    p.into_bytes()
}

pub fn enc_prov_charspan(page_no: Option<i32>, bbox: Option<&[u8]>, charspan: Option<(i32, i32)>) -> Vec<u8> {
    let mut p = ProtoBuf::new();
    if let Some(pg) = page_no {
        p.int32(1, pg);
    }
    if let Some(bb) = bbox {
        p.raw_bytes(2, bb);
    }
    if let Some((start, end)) = charspan {
        p.msg(3, |cs| {
            if start != 0 {
                cs.int32(1, start);
            }
            if end != 0 {
                cs.int32(2, end);
            }
        });
    }
    p.into_bytes()
}

pub fn enc_prov_time(start_ms: f64, end_ms: f64, speaker: Option<&str>) -> Vec<u8> {
    let mut p = ProtoBuf::new();
    p.msg(4, |ts| {
        ts.f64_val(1, start_ms).f64_val(2, end_ms);
        if let Some(sp) = speaker {
            ts.str_val(4, sp);
        }
    });
    p.into_bytes()
}

pub fn enc_source_track(start_s: Option<f64>, end_s: Option<f64>, voice: Option<&str>) -> Vec<u8> {
    let mut p = ProtoBuf::new();
    p.msg(1, |ts| {
        if let Some(s) = start_s {
            ts.f64_val(1, s);
        }
        if let Some(e) = end_s {
            ts.f64_val(2, e);
        }
        if let Some(v) = voice {
            ts.str_val(4, v);
        }
    });
    p.into_bytes()
}

pub fn enc_group(self_ref: &str, label: i32, layer: i32, children: &[&str]) -> Vec<u8> {
    enc_group_parent(self_ref, None, label, layer, children)
}

pub fn enc_group_parent(self_ref: &str, parent: Option<&str>, label: i32, layer: i32, children: &[&str]) -> Vec<u8> {
    let mut p = ProtoBuf::new();
    p.str_val(1, self_ref);
    if let Some(pr) = parent {
        p.raw_bytes(2, &enc_ref(pr));
    }
    for c in children {
        p.raw_bytes(3, &enc_ref(c));
    }
    if layer != 0 {
        p.int32(4, layer);
    }
    if label != 0 {
        p.int32(7, label);
    }
    p.into_bytes()
}

pub struct TextBaseSpec<'a> {
    pub self_ref: &'a str,
    pub parent: Option<&'a str>,
    pub label: i32,
    pub layer: i32,
    pub text: &'a str,
    pub prov: &'a [Vec<u8>],
    pub children: &'a [&'a str],
    pub sources: &'a [Vec<u8>],
    pub admonition: Option<&'a str>,
}

impl<'a> TextBaseSpec<'a> {
    pub fn simple(self_ref: &'a str, label: i32, text: &'a str) -> Self {
        Self { self_ref, parent: None, label, layer: 1, text, prov: &[], children: &[], sources: &[], admonition: None }
    }
}

pub fn enc_text_base(spec: &TextBaseSpec<'_>) -> Vec<u8> {
    let mut p = ProtoBuf::new();
    p.str_val(1, spec.self_ref);
    if let Some(pr) = spec.parent {
        p.raw_bytes(2, &enc_ref(pr));
    }
    for c in spec.children {
        p.raw_bytes(3, &enc_ref(c));
    }
    if spec.layer != 0 {
        p.int32(4, spec.layer);
    }
    if spec.label != 0 {
        p.int32(6, spec.label);
    }
    for pr in spec.prov {
        p.raw_bytes(7, pr);
    }
    p.str_val(8, spec.text).str_val(9, spec.text);
    for src in spec.sources {
        p.raw_bytes(12, src);
    }
    if let Some(adm) = spec.admonition {
        p.str_val(15, adm);
    }
    p.into_bytes()
}

pub fn enc_wrapped_text(oneof_tag: u32, spec: &TextBaseSpec<'_>, extra: impl FnOnce(&mut ProtoBuf)) -> Vec<u8> {
    let mut outer = ProtoBuf::new();
    outer.msg(oneof_tag, |inner| {
        inner.raw_bytes(1, &enc_text_base(spec));
        extra(inner);
    });
    outer.into_bytes()
}

pub fn enc_code_text(self_ref: &str, code: &str, lang: &str, prov: &[Vec<u8>], captions: &[&str]) -> Vec<u8> {
    let mut outer = ProtoBuf::new();
    outer.msg(4, |c| {
        c.str_val(1, self_ref).int32(4, 1).int32(6, 5);
        for pr in prov {
            c.raw_bytes(7, pr);
        }
        c.str_val(8, code).str_val(9, code);
        for cap in captions {
            c.raw_bytes(14, &enc_ref(cap));
        }
        c.str_val(19, lang);
    });
    outer.into_bytes()
}

pub struct CellSpec<'a> {
    pub r: i32,
    pub c: i32,
    pub r_span: i32,
    pub c_span: i32,
    pub text: &'a str,
    pub col_hdr: bool,
    pub row_hdr: bool,
    pub bbox: Option<Vec<u8>>,
    pub ref_item: Option<&'a str>,
    pub align: i32,
}

impl<'a> CellSpec<'a> {
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        r: i32,
        c: i32,
        r_span: i32,
        c_span: i32,
        text: &'a str,
        col_hdr: bool,
        row_hdr: bool,
        align: i32,
    ) -> Self {
        Self { r, c, r_span, c_span, text, col_hdr, row_hdr, bbox: None, ref_item: None, align }
    }
}

pub fn enc_cell(s: &CellSpec<'_>) -> Vec<u8> {
    let mut p = ProtoBuf::new();
    if let Some(bb) = &s.bbox {
        p.raw_bytes(1, bb);
    }
    if s.r_span != 0 {
        p.int32(2, s.r_span);
    }
    if s.c_span != 0 {
        p.int32(3, s.c_span);
    }
    p.int32(4, s.r).int32(6, s.c).str_val(8, s.text);
    if s.col_hdr {
        p.bool_val(9, true);
    }
    if s.row_hdr {
        p.bool_val(10, true);
    }
    if let Some(r) = s.ref_item {
        p.raw_bytes(13, &enc_ref(r));
    }
    if s.align != 0 {
        p.int32(16, s.align);
    }
    p.into_bytes()
}
