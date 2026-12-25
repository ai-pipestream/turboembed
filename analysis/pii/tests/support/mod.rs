//! Helpers shared by the integration tests.

#![allow(dead_code)]

use std::collections::BTreeMap;

use turbo_analysis::{Layer, Span, ViewId};
use turbo_goldens::{escape::unescape, hex::to_hex, sha256};
use turbo_pii::rewrite::PiiRewrite;
use turbo_pii::{CustomKindId, CustomKinds, Extractor, Pack, Pii, PiiDetector, PiiKind, PiiKinds, Scanner};

/// The custom kinds the tests name, in table order: entry `i` is
/// [`test_kind`]`(i)` of [`test_kinds`].
pub const TEST_KIND_NAMES: [&str; 12] = [
    "person-name",
    "account-number",
    "se-personnummer",
    "employee-badge",
    "project-codename",
    "internal-codename",
    "codename-a",
    "codename-b",
    "codename",
    "ticket",
    "passport",
    "fresh-acct-num",
];

/// Entry `i` of [`test_kinds`].
pub const fn test_kind(i: u16) -> PiiKind {
    PiiKind::Custom(CustomKindId::new(i))
}

/// The custom-kind table of [`TEST_KIND_NAMES`].
pub fn test_kinds() -> CustomKinds {
    CustomKinds::from_names(TEST_KIND_NAMES).expect("valid test kind names")
}

/// A detector over [`test_kinds`] with a deny list appended.
pub trait Denying {
    fn denying(self, deny: turbo_pii::DenyList) -> PiiDetector;
}

impl Denying for PiiDetector {
    fn denying(self, deny: turbo_pii::DenyList) -> PiiDetector {
        self.with_custom_kinds(test_kinds()).with_deny_list(deny).expect("a deny list of a test kind")
    }
}

/// The test kind named `name`.
pub fn custom(name: &str) -> PiiKind {
    test_kinds().find(name).unwrap_or_else(|| panic!("{name} is a test kind"))
}

/// The table index of the custom `kind`.
pub fn kind_index(kind: PiiKind) -> u16 {
    match kind {
        PiiKind::Custom(c) => c.index(),
        _ => panic!("a custom kind"),
    }
}

/// The name of `kind` in [`test_kinds`] (built-in kinds by their name).
pub fn kind_name(kind: PiiKind) -> String {
    test_kinds().name(kind).expect("a known kind").to_owned()
}

/// One mention as the tests compare it: start, end, kind name, normalized.
pub type Row = (u32, u32, &'static str, String);

pub fn layer(d: &PiiDetector, text: &str) -> Pii {
    d.layer(text, ViewId::SOURCE)
}

pub fn rows(d: &PiiDetector, text: &str) -> Vec<Row> {
    layer(d, text)
        .mentions()
        .map(|m| (m.span.start, m.span.end, m.kind.builtin_name().unwrap(), m.normalized.to_owned()))
        .collect()
}

/// Asserts the mentions of `text`, in order.
#[track_caller]
pub fn assert_found(d: &PiiDetector, text: &str, expected: &[(u32, u32, &str, &str)]) {
    let got = rows(d, text);
    let want: Vec<(u32, u32, &str, &str)> = expected.to_vec();
    let got_ref: Vec<(u32, u32, &str, &str)> = got.iter().map(|r| (r.0, r.1, r.2, r.3.as_str())).collect();
    assert_eq!(got_ref, want, "{text:?}");
}

#[track_caller]
pub fn assert_none(d: &PiiDetector, text: &str) {
    assert_eq!(rows(d, text), Vec::<Row>::new(), "{text:?}");
}

/// The covered text of each mention.
pub fn covered<'t>(d: &PiiDetector, text: &'t str) -> Vec<&'t str> {
    layer(d, text).mentions().map(|m| &text[m.span.start as usize..m.span.end as usize]).collect()
}

pub fn normalized(d: &PiiDetector, text: &str) -> Vec<String> {
    rows(d, text).into_iter().map(|r| r.3).collect()
}

pub fn kinds(d: &PiiDetector, text: &str) -> Vec<&'static str> {
    rows(d, text).into_iter().map(|r| r.2).collect()
}

/// One labelled text: the text and its labels as (start, end, kind).
pub struct Labelled {
    pub text: String,
    pub labels: Vec<(u32, u32, &'static str)>,
}

#[derive(Default, Debug)]
pub struct Counts {
    pub tp: usize,
    pub fp: usize,
    pub fn_: usize,
}

pub fn ratio(a: usize, b: usize) -> f64 {
    if b == 0 { f64::NAN } else { a as f64 / b as f64 }
}

/// Display unsupported metrics without suggesting perfect precision or recall.
pub fn ratio_text(a: usize, b: usize) -> String {
    if b == 0 { "N/A".to_owned() } else { format!("{:.3}", ratio(a, b)) }
}

/// Per-kind true/false/missed counts of the widest pack over `set`.
/// PII_SHOW_FALSE=1 lists each false mention.
pub fn measure(set: &[Labelled]) -> BTreeMap<&'static str, Counts> {
    measure_with(&wide(), set)
}

/// Per-kind true/false/missed counts of `d` over `set`.
pub fn measure_with(d: &PiiDetector, set: &[Labelled]) -> BTreeMap<&'static str, Counts> {
    let show_false = std::env::var("PII_SHOW_FALSE").is_ok_and(|v| v == "1");
    let mut by_kind: BTreeMap<&'static str, Counts> = BTreeMap::new();
    for l in set {
        let found: Vec<(u32, u32, &'static str)> = rows(d, &l.text).into_iter().map(|r| (r.0, r.1, r.2)).collect();
        for f in &found {
            let c = by_kind.entry(f.2).or_default();
            if l.labels.contains(f) {
                c.tp += 1
            } else {
                c.fp += 1;
                if show_false {
                    eprintln!("false {f:?} in {:?}", l.text);
                }
            }
        }
        for label in &l.labels {
            if !found.contains(label) {
                by_kind.entry(label.2).or_default().fn_ += 1;
            }
        }
    }
    by_kind
}

/// Documents of `table` (id, goldens-escaped, file, pinned SHA-256)
/// under `tests/data/human-eval`, labelled from `labels_file` there
/// (five TSV columns; newlines in covered text escaped as `\n` when
/// `escaped_newlines`).
pub fn load_labelled(table: &[(&str, bool, &str, &str)], labels_file: &str, escaped_newlines: bool) -> Vec<Labelled> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/human-eval");
    let mut docs: Vec<(&str, Labelled)> = Vec::with_capacity(table.len());
    for &(id, escaped, file, expected_sha) in table {
        let raw = std::fs::read_to_string(dir.join(file)).expect("human-eval document on disk");
        let text = if escaped { unescape(raw.trim_end_matches('\n')).expect("valid escaped text") } else { raw };
        assert_eq!(to_hex(sha256(text.as_bytes())), expected_sha, "{id} SHA-256");
        docs.push((id, Labelled { text, labels: Vec::new() }));
    }
    let labels_raw = std::fs::read_to_string(dir.join(labels_file)).expect("human-eval labels");
    for line in labels_raw.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')) {
        let f: Vec<&str> = line.splitn(5, '\t').collect();
        assert_eq!(f.len(), 5, "five columns in {labels_file}: {line:?}");
        let start: u32 = f[1].parse().expect("start offset");
        let end: u32 = f[2].parse().expect("end offset");
        let kind = PiiKind::parse(f[3]).expect("a built-in kind").builtin_name().unwrap();
        let (_, doc) = docs.iter_mut().find(|(id, _)| *id == f[0]).expect("known document id");
        let covered = if escaped_newlines { f[4].replace("\\n", "\n") } else { f[4].to_owned() };
        assert_eq!(&doc.text[start as usize..end as usize], covered, "{} {start}..{end}", f[0]);
        let label = (start, end, kind);
        assert!(!doc.labels.contains(&label), "duplicate label {label:?} in {}", f[0]);
        doc.labels.push(label);
    }
    docs.into_iter().map(|(_, d)| d).collect()
}

/// One extractor limited to `kinds`.
pub fn only(extractor: Extractor, kinds: &[PiiKind]) -> PiiDetector {
    PiiDetector::new(vec![Scanner::with_kinds(extractor, PiiKinds::of(kinds)).unwrap()])
}

pub fn pack(pack: Pack) -> PiiDetector {
    PiiDetector::pack(pack)
}

pub fn wide() -> PiiDetector {
    PiiDetector::pack(Pack::AllStructured)
}

/// `number` with `separator` after every `size` characters.
pub fn grouped(number: &str, size: usize, separator: char) -> String {
    let mut out = String::new();
    for (i, c) in number.chars().enumerate() {
        if i > 0 && i % size == 0 {
            out.push(separator);
        }
        out.push(c);
    }
    out
}

/// Unpadded base64url, as `Base64.getUrlEncoder().withoutPadding()`.
pub fn base64url(bytes: &[u8]) -> String {
    const A: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let n = chunk.iter().enumerate().fold(0u32, |n, (i, &b)| n | u32::from(b) << (16 - 8 * i));
        for i in 0..=chunk.len() {
            out.push(A[(n >> (18 - 6 * i) & 63) as usize] as char);
        }
    }
    out
}

/// A layer of the given mentions, in the order given, over [`test_kinds`].
pub fn manual(mentions: &[(u32, u32, PiiKind, &str)]) -> Pii {
    let mut pii = Pii::with_custom_kinds(ViewId::SOURCE, test_kinds());
    let detector = pii.detector("test", "1").unwrap();
    for &(start, end, kind, normalized) in mentions {
        pii.push(turbo_pii::PiiMention {
            span: turbo_analysis::Span::new(start, end),
            kind,
            detector,
            evidence: &[turbo_pii::PiiEvidence::Shape],
            score: None,
            normalized,
        });
    }
    pii
}

/// Reference offset mapping from `rewrite.rs`: where a rewrite puts
/// `offset` of the source, given each replaced span and its label.
pub fn expected_offset(offset: u32, end: bool, sources: &[Span], labels: &[Span]) -> u32 {
    let mut shift: i64 = 0;
    for (source, label) in sources.iter().zip(labels) {
        if offset <= source.start {
            return (i64::from(offset) + shift) as u32;
        }
        if offset < source.end {
            return if end { label.end } else { label.start };
        }
        shift += i64::from(label.end - label.start) - i64::from(source.end - source.start);
    }
    (i64::from(offset) + shift) as u32
}

#[track_caller]
pub fn assert_offset_and_span_maps(text: &str, sources: &[Span], rewrite: &PiiRewrite) {
    assert_eq!(rewrite.labels().check(), Ok(()));
    let labels: Vec<Span> = rewrite.labels().mentions().map(|m| m.span).collect();
    assert_eq!(sources.len(), labels.len());
    for m in rewrite.labels().mentions() {
        assert_eq!(&rewrite.text()[m.span.range()], m.normalized);
    }
    let bounds: Vec<u32> = (0..=text.len()).filter(|&i| text.is_char_boundary(i)).map(|i| i as u32).collect();
    for &s in &bounds {
        let start = expected_offset(s, false, sources, &labels);
        // An empty span strictly inside a replaced mention stands for that
        // mention, so it takes in the whole label; any other empty span
        // stays empty.
        let inside = sources.iter().position(|m| m.start < s && s < m.end);
        for &e in bounds.iter().filter(|&&e| e >= s) {
            let want = match inside {
                Some(k) if s == e => labels[k],
                _ if s == e => Span::new(start, start),
                _ => Span::new(start, expected_offset(e, true, sources, &labels)),
            };
            assert_eq!(rewrite.to_derived(Span::new(s, e)), Ok(want), "span {s}..{e} in {text:?}");
            assert!(rewrite.to_original(want).unwrap().contains(Span::new(s, e)), "{s}..{e} in {text:?}");
        }
    }
}

/// One document of the human-written evaluation set (`tests/data/human-eval/`): id, whether the file is
/// `turbo_goldens::escape`-encoded, file name, and expected UTF-8 SHA-256 digest.
pub const HUMAN_DOCS: [(&str, bool, &str, &str); 10] = [
    ("masc-att2", true, "masc-att2.escaped", "f8f2cfd3ca288dcb9728092365b5c6d315de7b8b399f9f34bfc1da15302750ee"),
    ("masc-hsus4", true, "masc-hsus4.escaped", "88f06a9dc3c1338f01959b2599c0a3b6b10058c77a1c5e5811c5ff9f0aa0d700"),
    ("masc-united1", true, "masc-united1.escaped", "f9f0a966371aadd4ea29166109700d0ff77cc9e6d2899da90b204d945756ffaf"),
    ("masc-nyt6", true, "masc-nyt6.escaped", "d380182bfb346fb3e73bcf2189964dbab1adf1b269abe5b4c77ff0befba3bb2f"),
    (
        "masc-lsc-access",
        true,
        "masc-lsc-access.escaped",
        "ec16a1e1e8d0deca3db0d6e25800e815e518441c29b7187b4bed6fd2773275f3",
    ),
    ("eip-55", false, "eip-55.txt", "5359191d91cf2c6e707bc4a790ef90155da0499e788b386805ba10022ef6b848"),
    ("bip-173-350", false, "bip-173-350.txt", "a8d1e9b7621ff57df9a51e67fe636cd08cd7bd14ed1ef7014473a0402a9d14ae"),
    (
        "operational-memos",
        false,
        "operational-memos.txt",
        "260fc461b579030279741b25a1b1c7f03c4fa5c3929fb5585bf12ee38dc3fe9c",
    ),
    (
        "us-identifiers-memos",
        false,
        "us-identifiers-memos.txt",
        "248776341fb8d0d4759f319e758a5c42453ee9c80da5ac3d0628286301c02232",
    ),
    ("intake-memos", false, "intake-memos.txt", "5fdc30947b05300e1d392a941232cfb2718f72e318f2c92481111000646297c0"),
];

/// Asserts that the section of docs/pii.md under `heading` says what an evaluation measured: every phrase
/// of `says`, a table row per kind of `rows`, and the total row.
#[track_caller]
pub fn assert_documented(heading: &str, says: &[String], rows: &[(&str, &Counts)], total: &Counts) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/pii.md");
    let doc = std::fs::read_to_string(&path).unwrap();
    let (_, rest) = doc.split_once(&format!("\n### {heading}")).unwrap_or_else(|| panic!("no section {heading:?}"));
    let section = rest.split("\n### ").next().unwrap();
    let prose = section.split_whitespace().collect::<Vec<_>>().join(" ");
    for phrase in says {
        assert!(prose.contains(phrase.as_str()), "docs/pii.md, {heading:?} does not say {phrase:?}");
    }
    let table: Vec<String> = section.lines().filter(|l| l.starts_with('|')).map(|l| l.replace('*', "")).collect();
    for &(name, c) in rows.iter().chain([&("all kinds", total)]) {
        let label = if name.contains(' ') { format!("| {name}") } else { format!("| `{name}`") };
        let (p, r) = (ratio_text(c.tp, c.tp + c.fp), ratio_text(c.tp, c.tp + c.fn_));
        let cells = format!("| {} | {} | {} | {p} | {r} |", c.tp, c.fp, c.fn_);
        assert!(
            table.iter().any(|l| l.starts_with(&label) && l.ends_with(&cells)),
            "docs/pii.md, {heading:?} has no row {label} ... {cells}"
        );
    }
}

/// `n` with a comma before every three digits, as the documents write sizes.
pub fn with_commas(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, d) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(d);
    }
    out
}
