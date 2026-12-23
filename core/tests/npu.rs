//! The npu backend through the C interface: its table, the devices it
//! lists (Intel NPUs whose driver's graph extension answered the probe),
//! its capability, contexts and host buffers, and, on a bundle with an
//! OpenVINO IR for it, a session's embed run through the driver's
//! compiler. tests/conformance.rs with TURBO_TEST_DEVICE=npu holds the
//! vectors to the bundle's reference.
//!
//! Built with the `npu` feature only. A test that needs a device fails when
//! the backend lists none; nothing is run on anything else in its place.
//! TURBO_TEST_REQUIRE_NPU=0 lets it say it was skipped, and pass. The tests
//! that need a bundle with an IR for the npu backend are ignored unless
//! asked for, and read it from TURBO_TEST_BUNDLE. docs/npu.md says how to
//! run them.

#![cfg(feature = "npu")]

mod common;

use std::ptr;
use std::sync::{Mutex, MutexGuard};

use common::*;
use turbo::status::{BUNDLE_NO_ARTIFACT, UNSUPPORTED, UNSUPPORTED_OPTION};
use turbo::*;

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// The tests that load a bundle take turns: the driver refuses to
/// initialize a large graph beside the copies other tests hold.
fn turn() -> MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|p| p.into_inner())
}

struct Rt(*mut turbo_runtime);

// turbo.h: a runtime may be used from any thread.
unsafe impl Send for Rt {}
unsafe impl Sync for Rt {}

impl Rt {
    fn new() -> Rt {
        let mut rt = ptr::null_mut();
        assert_eq!(unsafe { turbo_runtime_create(ptr::null(), &mut rt, ptr::null_mut()) }, 0);
        Rt(rt)
    }

    fn count(&self) -> u32 {
        let mut n = 0;
        assert_eq!(unsafe { turbo_runtime_device_count(self.0, &mut n, ptr::null_mut()) }, 0);
        n
    }

    fn info(&self, i: u32) -> turbo_device_info {
        let mut out: turbo_device_info = unsafe { std::mem::zeroed() };
        out.struct_size = size_of::<turbo_device_info>() as u32;
        let mut err = new_error();
        let rc = unsafe { turbo_runtime_device_info(self.0, i, &mut out, &mut err) };
        assert_eq!(rc, 0, "{:?}", failure(rc, &err));
        out
    }

    /// The runtime's indices of the devices the npu backend listed.
    fn npu(&self) -> Vec<u32> {
        (0..self.count()).filter(|&i| field(&self.info(i).backend) == "npu").collect()
    }
}

impl Drop for Rt {
    fn drop(&mut self) {
        unsafe { turbo_runtime_release(self.0) };
    }
}

/// The runtime's first npu device, or None after saying the test is
/// skipped.
fn npu_device(rt: &Rt, test: &str) -> Option<u32> {
    let d = rt.npu().first().copied();
    if d.is_none() {
        assert!(
            turbo_pins::device_skip_allowed("npu"),
            "{test}: the npu backend lists no device; TURBO_TEST_REQUIRE_NPU=0 lets the test skip"
        );
        println!("{test}: skipped: the npu feature is on and the npu backend lists no device");
    }
    d
}

// ---- Without a device ------------------------------------------------------------

#[test]
fn the_table_is_whole_and_loads_openvino_ir_alone() {
    let b = turbo::npu::backend();
    assert_eq!(b.name(), "npu");
    assert_eq!(b.struct_size as usize, size_of::<turbo::backend::turbo_backend>());
    turbo::backend::check_table(b).unwrap();
    assert_eq!(b.formats, 1 << (backend::TURBO_FORMAT_OPENVINO_IR - 1), "FORMAT_OPENVINO_IR and nothing else");
    assert!(b.model_load.is_some() && b.session_run.is_some() && b.buffer_alloc.is_some());
    assert!(b.buffer_read.is_none(), "every buffer it gives has a host address");
    assert!(b.buffer_import.is_none(), "no import path is built");
    assert!(
        b.session_create_tuned.is_some(),
        "the graph format the driver selected is reported through session_create_tuned"
    );
    assert!(
        b.session_open.is_some() && b.embed_write_ranges.is_some(),
        "sessions take the whole description, and ranges are pooled on the host"
    );
    assert!(turbo::backend::linked().iter().any(|l| std::ptr::eq(*l, b)));
    let v = unsafe { std::ffi::CStr::from_ptr(turbo_version()) }.to_str().unwrap();
    assert!(v.split(' ').any(|w| w == "npu"), "turbo_version() = {v}");
}

// ---- Devices ---------------------------------------------------------------------

/// Every device listed is an NPU over host memory, named, labeled and
/// versioned; with none, the runtime is made and lists the rest.
#[test]
fn the_devices_listed_are_npus_that_answered_the_graph_probe() {
    let rt = Rt::new();
    let listed = rt.npu();
    if listed.is_empty() {
        assert!(
            turbo_pins::device_skip_allowed("npu"),
            "the npu backend lists no device; TURBO_TEST_REQUIRE_NPU=0 lets the test skip"
        );
        println!("the npu backend lists no device: nothing to check but that the runtime was made");
        return;
    }
    for (o, &i) in listed.iter().enumerate() {
        let d = rt.info(i);
        assert_eq!(d.ordinal, o as u32);
        assert_eq!(d.kind, TURBO_DEVICE_NPU);
        assert_eq!(d.unified_memory, 1, "an NPU computes over the host's memory");
        assert_eq!(d.memory_free, 0, "nothing says what is free");
        let arch = field(&d.arch);
        assert!(!arch.is_empty());
        let name = field(&d.name);
        assert!(!name.is_empty());
        assert_eq!(name, name.trim(), "no padding around the name");
        let vendor = field(&d.vendor);
        assert!(!vendor.is_empty());
        let driver = field(&d.driver_version);
        assert!(!driver.is_empty());
        println!(
            "npu device {o}: {name}, arch {arch}, vendor {vendor}, loader {}, driver {driver}",
            field(&d.runtime_version)
        );
    }
}

// ---- Capability ------------------------------------------------------------------

const PRECISIONS: [(u32, &str); 2] = [(TURBO_PRECISION_MODEL, "model"), (TURBO_PRECISION_FASTEST, "fastest")];

/// The committed ROWS_MIXED record that backs the embed cell of an npu
/// device with this operating system, arch and graph format, at the
/// precision named `label`. Two cells have one, both windows on arl-npu:
/// the NGRAPH_LITE graph, measured on BGE-large, and the NATIVE graph
/// from the driver's exported blob, measured on all-MiniLM-L6-v2. Each
/// lists cases 0 through 7, each its own [1, 128] frame, and falls short
/// of nothing, so the core promotes those cells to SUPPORTED.
fn backing_record(os: &str, arch: &str, format: &str, label: &str) -> Option<String> {
    let (graph, model) = match (os, arch, format) {
        ("windows", "arl-npu", "NGRAPH_LITE") => ("ngraph-lite", "bge-large-en-v1-5-7ff68f5c.de964e7a6bcf"),
        ("windows", "arl-npu", "NATIVE") => ("native", "all-minilm-l6-v2-da08a0f9.db0514120b6a"),
        _ => return None,
    };
    Some(format!("arl-npu.npu.{graph}.embed.{label}.b1.{model}.json"))
}

/// The cell the core asks the records about for an npu device.
fn cell<'a>(os: &'a str, arch: &'a str, name: &'a str, format: &'a str, precision: u32) -> record::Cell<'a> {
    record::Cell {
        arch,
        name,
        cpu: false,
        backend: "npu",
        task: TURBO_TASK_EMBED,
        precision,
        dtype: TURBO_DTYPE_F16,
        version: record::library_version(),
        os,
        graph_format: Some(format),
    }
}

/// Needs no device: the records name the cells the device test expects
/// SUPPORTED on, and no other.
#[test]
fn the_committed_records_back_the_ngraph_lite_and_the_native_cell() {
    let verdict = |os, arch, format, p| record::decide_embedded(&cell(os, arch, "Intel(R) AI Boost", format, p));
    for (p, label) in PRECISIONS {
        for format in ["NGRAPH_LITE", "NATIVE"] {
            let name = backing_record("windows", "arl-npu", format, label).unwrap();
            match verdict("windows", "arl-npu", format, p) {
                record::Verdict::Supported { benchmark, .. } => assert_eq!(benchmark, name),
                record::Verdict::Not(why) => panic!("{name} not supported: {why}"),
            }
        }
        for (os, arch, format) in [("linux", "arl-npu", "NATIVE"), ("windows", "lnl-npu", "NATIVE")] {
            assert_eq!(backing_record(os, arch, format, label), None);
            let v = verdict(os, arch, format, p);
            assert!(matches!(v, record::Verdict::Not(_)), "{os}, {arch}, {format}, {label}: {v:?}");
        }
    }
}

#[test]
fn embed_is_offered_and_exact_is_refused() {
    let rt = Rt::new();
    let Some(d) = npu_device(&rt, "embed_is_offered_and_exact_is_refused") else { return };
    let cap = |p| {
        let mut cap: turbo_capability = unsafe { std::mem::zeroed() };
        cap.struct_size = size_of::<turbo_capability>() as u32;
        assert_eq!(unsafe { turbo_runtime_capability(rt.0, d, TURBO_TASK_EMBED, p, &mut cap, ptr::null_mut()) }, 0);
        cap
    };
    let (arch, device_name) = (field(&rt.info(d).arch), field(&rt.info(d).name));
    // The first listed npu device is ordinal 0 in the backend's own list.
    let format = turbo::npu::load_format(0).expect("a listed device has a graph format");
    for (p, label) in PRECISIONS {
        let c = cap(p);
        assert_eq!(c.dtype, TURBO_DTYPE_F16, "the recipe's declared compute dtype, without a load");
        assert!(!field(&c.reason).contains("dtype 0"), "{}", field(&c.reason));
        // The backend claims normalize, pooling and output_dim
        // (0b111000); the core sets the bits of truncate, max_tokens and
        // prompt_role itself, which it applies before any backend sees
        // the rows.
        assert_eq!(c.options_honored, 0b1111_1111, "every field of turbo_embed_options but layers (9)");
        let Some(name) = backing_record(std::env::consts::OS, &arch, format, label) else {
            assert_eq!(c.status, backend::TURBO_CAP_EXPERIMENTAL, "{}", field(&c.reason));
            assert!(field(&c.benchmark).is_empty(), "{}", field(&c.benchmark));
            assert_eq!(field(&c.reason), "no benchmark record for this cell");
            continue;
        };
        assert_eq!(c.status, backend::TURBO_CAP_SUPPORTED, "{format}: {}", field(&c.reason));
        assert_eq!(field(&c.benchmark), name);
        assert_eq!(field(&c.reason), "");
        match record::decide_embedded(&cell(std::env::consts::OS, &arch, &device_name, format, p)) {
            record::Verdict::Supported { benchmark, cosine_floor, speed_ratio } => {
                assert_eq!(benchmark, name);
                assert_eq!((c.cosine_floor, c.speed_ratio), (cosine_floor as f32, speed_ratio as f32));
            }
            record::Verdict::Not(why) => panic!("{name} not supported: {why}"),
        }
    }
    let c = cap(TURBO_PRECISION_EXACT);
    assert_eq!((c.status, c.dtype, c.options_honored), (backend::TURBO_CAP_UNSUPPORTED, 0, 0));
    assert!(field(&c.reason).contains("EXACT"), "{}", field(&c.reason));
}

// ---- Contexts and buffers --------------------------------------------------------

struct Ctx(*mut turbo_context);

impl Ctx {
    fn create(rt: &Rt, d: u32) -> Ctx {
        let mut c = ptr::null_mut();
        let mut err = new_error();
        let rc = unsafe { turbo_context_create(rt.0, d, &mut c, &mut err) };
        assert_eq!(rc, 0, "{:?}", failure(rc, &err));
        Ctx(c)
    }

    fn alloc(&self, placement: u32, bytes: u64) -> Result<*mut turbo_buffer, Failure> {
        let desc = turbo_buffer_desc {
            struct_size: size_of::<turbo_buffer_desc>() as u32,
            placement,
            dtype: TURBO_DTYPE_F32,
            ndim: 1,
            shape: [bytes / 4, 0],
            bytes: 0,
        };
        let mut b = ptr::null_mut();
        let mut err = new_error();
        match unsafe { turbo_buffer_alloc(self.0, &desc, &mut b, &mut err) } {
            0 => Ok(b),
            rc => Err(failure(rc, &err)),
        }
    }
}

impl Drop for Ctx {
    fn drop(&mut self) {
        unsafe { turbo_context_release(self.0) };
    }
}

/// The NPU runs the encoder, with the QA span head on the host.
/// No QA benchmark backs a SUPPORTED cell. Reranking remains unavailable.
#[test]
fn extractive_qa_is_experimental_and_rerank_is_refused() {
    let rt = Rt::new();
    let Some(d) = npu_device(&rt, "extractive_qa_is_experimental_and_rerank_is_refused") else { return };
    let cap = |task, p| {
        let mut c: turbo_capability = unsafe { std::mem::zeroed() };
        c.struct_size = size_of::<turbo_capability>() as u32;
        assert_eq!(unsafe { turbo_runtime_capability(rt.0, d, task, p, &mut c, ptr::null_mut()) }, 0);
        c
    };
    for (p, label) in PRECISIONS {
        let qa = cap(TURBO_TASK_EXTRACTIVE_QA, p);
        assert_eq!(qa.status, backend::TURBO_CAP_EXPERIMENTAL, "{label}: {}", field(&qa.reason));
        assert_eq!(qa.dtype, TURBO_DTYPE_F16);
        assert!(field(&qa.benchmark).is_empty());
        let rerank = cap(TURBO_TASK_RERANK, p);
        assert_eq!(rerank.status, backend::TURBO_CAP_UNSUPPORTED, "{label}: {}", field(&rerank.reason));
        assert_eq!((rerank.dtype, rerank.options_honored), (0, 0));
        assert!(field(&rerank.reason).contains("rerank has run on"));
    }
    let exact = cap(TURBO_TASK_EXTRACTIVE_QA, TURBO_PRECISION_EXACT);
    assert_eq!((exact.status, exact.dtype, exact.options_honored), (backend::TURBO_CAP_UNSUPPORTED, 0, 0));
    assert!(field(&exact.reason).contains("EXACT"));
}

/// A buffer is driver-allocated host memory and exports as its host
/// address; any other placement is refused.
#[test]
fn buffers_are_host_memory_the_device_reads() {
    let rt = Rt::new();
    let Some(d) = npu_device(&rt, "buffers_are_host_memory_the_device_reads") else { return };
    let ctx = Ctx::create(&rt, d);
    let buf = ctx.alloc(TURBO_PLACE_HOST, 4096).unwrap();
    let mut host = ptr::null_mut();
    assert_eq!(unsafe { turbo_buffer_host_ptr(buf, &mut host, ptr::null_mut()) }, 0);
    assert_eq!(host as usize % 64, 0, "aligned to a cache line");
    unsafe { std::ptr::write_bytes(host as *mut u8, 0xab, 4096) };
    let mut h: turbo_native_handle = unsafe { std::mem::zeroed() };
    h.struct_size = size_of::<turbo_native_handle>() as u32;
    assert_eq!(unsafe { turbo_buffer_export(buf, TURBO_HANDLE_HOST_PTR, &mut h, ptr::null_mut()) }, 0);
    assert_eq!((h.kind, h.handle as usize), (TURBO_HANDLE_HOST_PTR, host as usize));
    let mut err = new_error();
    let rc = unsafe { turbo_buffer_export(buf, TURBO_HANDLE_DMABUF_FD, &mut h, &mut err) };
    assert_eq!(failure(rc, &err).code, UNSUPPORTED);
    unsafe { turbo_buffer_release(buf) };
    for p in [TURBO_PLACE_PINNED, TURBO_PLACE_DEVICE, TURBO_PLACE_SHARED] {
        let f = ctx.alloc(p, 4096).unwrap_err();
        assert!(f.is(UNSUPPORTED, "TURBO_PLACE_HOST only"), "placement {p}: {f:?}");
    }
}

/// Contexts made and released from several threads at once.
#[test]
fn contexts_come_and_go_from_many_threads() {
    let rt = Rt::new();
    let Some(d) = npu_device(&rt, "contexts_come_and_go_from_many_threads") else { return };
    let rt = std::sync::Arc::new(rt);
    let threads: Vec<_> = (0..4)
        .map(|_| {
            let rt = rt.clone();
            std::thread::spawn(move || {
                for _ in 0..10 {
                    let c = Ctx::create(&rt, d);
                    drop(c);
                }
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
}

/// A bundle of raw weights has nothing the npu backend loads: it takes
/// FORMAT_OPENVINO_IR alone, and never falls back to another device.
#[test]
fn raw_weights_are_not_an_artifact_for_npu() {
    let rt = Rt::new();
    let Some(_) = npu_device(&rt, "raw_weights_are_not_an_artifact_for_npu") else { return };
    drop(rt);
    let f = Loaded::load_on(&tiny_bundle(), |rt| first_of(rt, "npu").unwrap()).err().expect("no artifact");
    assert!(f.is(BUNDLE_NO_ARTIFACT, "npu"), "{f:?}");
}

#[path = "npu/sessions.rs"]
mod sessions;
