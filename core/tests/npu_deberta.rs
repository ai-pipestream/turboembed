//! A static DeBERTa export of docs/npu.md through the npu backend itself:
//! the compiler in the driver builds the IR over Level Zero, a session runs
//! it, and every live row of the export's sealed cases is held to the limits
//! of bundle/reference/deberta_rows.py. No OpenVINO is involved, and nothing
//! runs on any other device in its place.
//!
//! The export keeps its layer norms and residual sums in F32 with marks the
//! compiler may ignore in silence, so the same IR without its marks is run
//! too, and must compute other rows.
//!
//! Built with the `npu` feature only. The device test is ignored unless
//! asked for: it reads the directory TURBO_TEST_NPU_DEBERTA names. Run it
//! with --release and --nocapture to see each load's steps and the time of
//! a run.

#![cfg(feature = "npu")]

mod common;

use std::ffi::c_void;
use std::path::PathBuf;
use std::ptr;
use std::time::Instant;

use common::*;
use turbo::backend::*;
use turbo::*;

/// GLiNER's live-row limits, as analysis/gliner/tests/real_device.rs has them.
const MAX_ABS: f32 = 0.025;
const MIN_COSINE: f64 = 0.99999;
const WARMUP: usize = 5;
const RUNS: usize = 50;

fn at<const N: usize>(bytes: &[u8], from: usize) -> [u8; N] {
    bytes[from..from + N].try_into().unwrap()
}

/// The values of `name` in an archive `numpy.savez` wrote, which stores its
/// arrays uncompressed, as the four bytes of each. `dtype` is what the
/// array's header must say.
fn array(zip: &[u8], name: &str, dtype: &str) -> Vec<[u8; 4]> {
    let end = zip.windows(4).rposition(|w| w == b"PK\x05\x06").expect("a zip archive");
    let mut entry = u32::from_le_bytes(at(zip, end + 16)) as usize;
    for _ in 0..u16::from_le_bytes(at(zip, end + 10)) {
        assert_eq!(&zip[entry..entry + 4], b"PK\x01\x02", "a central directory entry");
        let field = |from: usize| usize::from(u16::from_le_bytes(at(zip, entry + from)));
        let bytes = u32::from_le_bytes(at(zip, entry + 20)) as usize;
        let local = u32::from_le_bytes(at(zip, entry + 42)) as usize;
        if &zip[entry + 46..entry + 46 + field(28)] == name.as_bytes() {
            assert_eq!(field(10), 0, "{name} is compressed");
            let skip = |from: usize| usize::from(u16::from_le_bytes(at(zip, local + from)));
            let data = local + 30 + skip(26) + skip(28);
            let npy = &zip[data..data + bytes];
            assert_eq!(&npy[..8], b"\x93NUMPY\x01\x00", "{name} is no version 1 array");
            let body = 10 + usize::from(u16::from_le_bytes(at(npy, 8)));
            let header = std::str::from_utf8(&npy[10..body]).unwrap();
            assert!(header.contains(&format!("'descr': '{dtype}'")), "{name}: {header}");
            return npy[body..].as_chunks::<4>().0.to_vec();
        }
        entry += 46 + field(28) + field(30) + field(32);
    }
    panic!("the archive has no {name}")
}

/// The largest difference and the lowest cosine of `got` from `want`, rows
/// of `hidden`. A row that is not finite, or is zero, is a failure and not a
/// measurement.
fn differences(want: &[f32], got: &[f32], hidden: usize) -> (f32, f64) {
    assert_eq!(want.len(), got.len());
    let (mut worst, mut lowest) = (0f32, f64::INFINITY);
    for (row, (w, g)) in want.chunks(hidden).zip(got.chunks(hidden)).enumerate() {
        assert!(g.iter().all(|v| v.is_finite()), "row {row} is not finite");
        let (mut dot, mut ww, mut gg) = (0f64, 0f64, 0f64);
        for (&a, &b) in w.iter().zip(g) {
            worst = worst.max((a - b).abs());
            dot += f64::from(a) * f64::from(b);
            ww += f64::from(a) * f64::from(a);
            gg += f64::from(b) * f64::from(b);
        }
        assert!(gg > 0.0, "row {row} is zero");
        lowest = lowest.min(dot / (ww.sqrt() * gg.sqrt()));
    }
    (worst, lowest)
}

fn within((worst, lowest): (f32, f64)) -> bool {
    worst < MAX_ABS && lowest >= MIN_COSINE
}

/// The export: its IR, the frame it was reshaped to, and its cases' token
/// ids with the rows sealed for them.
struct Export {
    xml: Vec<u8>,
    bin: Vec<u8>,
    seq: usize,
    hidden: usize,
    cases: Vec<(Vec<i32>, Vec<f32>)>,
}

impl Export {
    fn read() -> Export {
        let dir = PathBuf::from(std::env::var_os("TURBO_TEST_NPU_DEBERTA").expect("TURBO_TEST_NPU_DEBERTA is not set"));
        let bytes = |name: &str| std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let report: serde_json::Value = serde_json::from_slice(&bytes("cpu.json")).unwrap();
        let (xml, bin, npz) = (bytes("model.xml"), bytes("model.bin"), bytes("cases.npz"));
        for (name, data) in [("xml_sha256", &xml), ("bin_sha256", &bin), ("cases_sha256", &npz)] {
            assert_eq!(report[name].as_str(), Some(&*sha256_hex(data)), "{name}");
        }
        assert_eq!(report["fixed_batch"], 1);
        let ids: Vec<i32> = array(&npz, "ids.npy", "<i4").into_iter().map(i32::from_le_bytes).collect();
        let rows: Vec<f32> = array(&npz, "expected.npy", "<f4").into_iter().map(f32::from_le_bytes).collect();
        let hidden = rows.len() / ids.len();
        let (mut from, mut cases) = (0, Vec::new());
        for case in report["cases"].as_array().unwrap() {
            let to = from + case["length"].as_u64().unwrap() as usize;
            cases.push((ids[from..to].to_vec(), rows[from * hidden..to * hidden].to_vec()));
            from = to;
        }
        assert_eq!((from, from * hidden), (ids.len(), rows.len()), "every token belongs to a case");
        Export { xml, bin, seq: report["fixed_seq"].as_u64().unwrap() as usize, hidden, cases }
    }
}

/// `xml` with the attributes that keep a layer in F32 taken out.
fn unmarked(xml: &[u8]) -> Vec<u8> {
    let mut text = std::str::from_utf8(xml).unwrap().to_owned();
    for mark in ["precise", "DisablePrecisionConversion"] {
        let start = format!("<attribute name=\"{mark}\"");
        while let Some(from) = text.find(&start) {
            let to = from + text[from..].find("/>").expect("the attribute ends") + 2;
            text.replace_range(from..to, "");
        }
    }
    text.into_bytes()
}

fn done(rc: i32, err: &turbo_error) {
    assert_eq!(rc, 0, "{:?}", failure(rc, err));
}

/// The IR loaded on the first NPU, with one session of a whole frame whose
/// ranges are single tokens, so that a run gives every live row.
struct Loaded {
    table: &'static turbo_backend,
    context: *mut c_void,
    model: *mut c_void,
    session: *mut c_void,
    hidden: usize,
}

impl Loaded {
    fn new(export: &Export, xml: &[u8]) -> Loaded {
        let table = turbo::npu::backend();
        let mut err = new_error();
        let (mut context, mut model, mut session) = (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
        // SAFETY: every pointer is to a live local or is NULL where the
        // table's contract allows it, and a zeroed description is valid.
        unsafe {
            done(table.context_create.unwrap()(0, None, ptr::null_mut(), &mut context, &mut err), &err);
            let mut desc: turbo_backend_model = std::mem::zeroed();
            desc.struct_size = size_of::<turbo_backend_model>() as u32;
            desc.hidden = export.hidden as u32;
            desc.format = TURBO_FORMAT_OPENVINO_IR;
            desc.graph_input = TURBO_INPUT_TOKEN_IDS;
            desc.graph_output = TURBO_OUTPUT_HIDDEN_STATES;
            desc.fixed_seq = export.seq as u32;
            desc.fixed_batch = 1;
            (desc.artifact, desc.artifact_bytes) = (xml.as_ptr().cast(), xml.len() as u64);
            (desc.artifact2, desc.artifact2_bytes) = (export.bin.as_ptr().cast(), export.bin.len() as u64);
            desc.artifact_sha256 = turbo_sha256::sha256(xml).0;
            desc.artifact2_sha256 = turbo_sha256::sha256(&export.bin).0;
            let start = Instant::now();
            done(table.model_load.unwrap()(context, &desc, &mut model, &mut err), &err);
            println!(
                "loaded in {:.1} ms from {}: {:.1?}",
                start.elapsed().as_secs_f64() * 1e3,
                turbo::npu::last_load().unwrap(),
                turbo::npu::last_phases()
            );
            let desc = turbo_backend_session_desc {
                struct_size: size_of::<turbo_backend_session_desc>() as u32,
                task: TURBO_TASK_EMBED,
                max_batch: 1,
                max_seq: export.seq as u32,
                precision: TURBO_PRECISION_MODEL,
                cpu_threads: 0,
                max_ranges: export.seq as u32,
                reserved: 0,
            };
            let mut dtype = 0;
            let open = table.session_open.unwrap();
            done(open(model, &desc, ptr::null_mut(), &mut dtype, &mut session, &mut err), &err);
            assert_eq!(dtype, TURBO_DTYPE_F16);
        }
        Loaded { table, context, model, session, hidden: export.hidden }
    }

    /// The rows of the first `rows` tokens of `ids`.
    fn rows(&self, ids: &[i32], rows: usize) -> Vec<f32> {
        let mask = vec![1; ids.len()];
        let written = turbo_backend_embed_rows {
            struct_size: size_of::<turbo_backend_embed_rows>() as u32,
            batch: 1,
            seq: ids.len() as u32,
            row_stride: ids.len() as u32,
            ids: ids.as_ptr(),
            mask: mask.as_ptr(),
            types: ptr::null(),
            pooling: TURBO_POOLING_MEAN,
            normalize: TURBO_NORMALIZE_NONE,
            output_dim: self.hidden as u32,
            head: 0,
            taps: 0,
            tap_alone: 0,
        };
        let ranges: Vec<turbo_token_range> =
            (0..rows as u32).map(|start| turbo_token_range { row: 0, start, end: start + 1 }).collect();
        let mut err = new_error();
        // SAFETY: as in `new`; the session is used by this thread alone, and
        // its vectors are read before the next run writes them.
        unsafe {
            let write = self.table.embed_write_ranges.unwrap();
            done(write(self.session, &written, ranges.as_ptr(), rows as u32, &mut err), &err);
            let mut run: turbo_backend_run = std::mem::zeroed();
            run.struct_size = size_of::<turbo_backend_run>() as u32;
            done(self.table.session_run.unwrap()(self.session, &mut run, &mut err), &err);
            assert_eq!(run.stage[TURBO_EMBED_STAGE_ENCODE], TURBO_STAGE_DEVICE, "the encoder ran on the NPU");
            std::slice::from_raw_parts(run.host as *const f32, rows * self.hidden).to_vec()
        }
    }

    /// Prints the time of a run over `ids`, with one row read back, which
    /// leaves little but the device's own time, and with every row.
    fn time(&self, what: &str, ids: &[i32]) {
        for rows in [1, ids.len()] {
            let mut times: Vec<f64> = (0..WARMUP + RUNS)
                .map(|_| {
                    let start = Instant::now();
                    self.rows(ids, rows);
                    start.elapsed().as_secs_f64() * 1e3
                })
                .skip(WARMUP)
                .collect();
            times.sort_by(f64::total_cmp);
            let (p50, p95) = (times[RUNS / 2], times[RUNS * 95 / 100]);
            println!(
                "{what}, {} tokens, {rows} rows read: p50 {p50:.2} ms, p95 {p95:.2} ms over {RUNS} runs",
                ids.len()
            );
        }
    }
}

impl Drop for Loaded {
    fn drop(&mut self) {
        // SAFETY: each was made by `new` and is released once, the last first.
        unsafe {
            self.table.session_release.unwrap()(self.session);
            self.table.model_release.unwrap()(self.model);
            self.table.context_release.unwrap()(self.context);
        }
    }
}

#[test]
#[ignore = "needs an Intel NPU and TURBO_TEST_NPU_DEBERTA with a static DeBERTa export"]
fn a_static_deberta_export_keeps_its_rows_through_the_drivers_compiler() {
    let _turn = device_turn();
    let export = Export::read();
    let loaded = Loaded::new(&export, &export.xml);
    let computed: Vec<Vec<f32>> = export.cases.iter().map(|(ids, _)| loaded.rows(ids, ids.len())).collect();
    let mut outside = Vec::new();
    for (i, ((ids, want), got)) in export.cases.iter().zip(&computed).enumerate() {
        let found = differences(want, got, export.hidden);
        println!("case {}: {} tokens, max {:.5}, cosine {:.8}", i + 1, ids.len(), found.0, found.1);
        if !within(found) {
            outside.push(i + 1);
        }
    }

    let (longest, _) = export.cases.iter().max_by_key(|(ids, _)| ids.len()).unwrap();
    loaded.time("marked", longest);
    drop(loaded);
    assert!(outside.is_empty(), "cases {outside:?} are outside max {MAX_ABS} or cosine {MIN_COSINE}");

    let plain = unmarked(&export.xml);
    assert_ne!(plain, export.xml, "the export marks no layer");
    let (ids, _) = &export.cases[0];
    let lowered = Loaded::new(&export, &plain);
    lowered.time("unmarked", longest);
    assert_ne!(
        lowered.rows(ids, ids.len()),
        computed[0],
        "the compiler ignored the marks: the rows are the same without them"
    );
}

#[test]
fn a_row_outside_either_limit_is_seen() {
    let want = [3.0, 4.0, 6.0, 8.0];
    assert!(within(differences(&want, &want, 2)));
    assert!(within(differences(&want, &[3.0, 4.0, 6.0, 8.02], 2)));
    assert!(!within(differences(&want, &[3.0, 4.0, 6.0, 8.03], 2)), "over the difference");
    let (worst, lowest) = differences(&[0.003, 0.004], &[0.004, 0.003], 2);
    assert!(worst < MAX_ABS && !within((worst, lowest)), "small values, another direction");
}

#[test]
fn an_ir_loses_its_marks_and_nothing_else() {
    let xml = br#"<layer><rt_info><attribute name="precise" version="0" /><attribute name="DisablePrecisionConversion" version="0" value="dynamic:f16" /><attribute name="fused" /></rt_info></layer>"#;
    assert_eq!(unmarked(xml), br#"<layer><rt_info><attribute name="fused" /></rt_info></layer>"#);
}
