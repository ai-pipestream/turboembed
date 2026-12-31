//! Sessions of a model with shorter frames, on a backend that compiles
//! nothing: its vectors say which frame gave them.

use std::cell::{Cell, RefCell};
use std::path::Path;
use std::ptr::{null, null_mut};

use serde_json::{Value, json};
use turbo_scratch::Scratch;

use super::*;
use crate::backend::{TURBO_FORMAT_OPENVINO_IR, format_bit, turbo_backend_model, turbo_backend_session_desc};

thread_local! {
    /// Models and sessions made and not released, on this test's thread.
    static LIVE: Cell<[i32; 2]> = const { Cell::new([0; 2]) };
    /// The frames of the released models, in order.
    static GONE: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
    /// The frame a session is refused on; 0 for none.
    static REFUSED: Cell<u32> = const { Cell::new(0) };
    /// The frame the device has no room for; 0 for none.
    static FULL: Cell<u32> = const { Cell::new(0) };
    /// The frame that computes in F32 and not in F16; 0 for none.
    static OTHER: Cell<u32> = const { Cell::new(0) };
}

fn live(kind: usize, by: i32) {
    let mut n = LIVE.get();
    n[kind] += by;
    LIVE.set(n);
}

/// A model is its frame's length.
unsafe extern "C" fn model_load(
    _: *mut c_void,
    m: *const turbo_backend_model,
    out: *mut *mut c_void,
    err: *mut turbo_error,
) -> i32 {
    let frame = unsafe { (*m).fixed_seq };
    if FULL.get() == frame {
        return unsafe { backend::refuse(err, crate::status::OUT_OF_MEMORY, "full") };
    }
    live(0, 1);
    unsafe { *out = Box::into_raw(Box::new(frame)).cast() };
    0
}

unsafe extern "C" fn model_release(m: *mut c_void) {
    assert_eq!(LIVE.get()[1], 0, "a session outlives its model");
    live(0, -1);
    let frame = unsafe { Box::from_raw(m.cast::<u32>()) };
    GONE.with_borrow_mut(|gone| gone.push(*frame));
}

struct Fake {
    frame: u32,
    max_seq: u32,
    max_ranges: u32,
    out: Vec<f32>,
}

unsafe extern "C" fn session_open(
    m: *mut c_void,
    d: *const turbo_backend_session_desc,
    _: *mut backend::turbo_backend_tuning,
    dtype: *mut u32,
    out: *mut *mut c_void,
    err: *mut turbo_error,
) -> i32 {
    let (frame, d) = unsafe { (*m.cast::<u32>(), &*d) };
    assert!(d.max_seq <= frame && d.max_ranges <= d.max_batch * d.max_seq);
    if REFUSED.get() == frame {
        return unsafe { backend::refuse(err, crate::status::RUNTIME, "refused") };
    }
    live(1, 1);
    let s = Fake { frame, max_seq: d.max_seq, max_ranges: d.max_ranges, out: Vec::new() };
    let computes = if OTHER.get() == frame { TURBO_DTYPE_F32 } else { TURBO_DTYPE_F16 };
    unsafe { (*dtype, *out) = (computes, Box::into_raw(Box::new(s)).cast()) };
    0
}

unsafe extern "C" fn session_release(s: *mut c_void) {
    live(1, -1);
    drop(unsafe { Box::from_raw(s.cast::<Fake>()) });
}

unsafe extern "C" fn embed_write(s: *mut c_void, r: *const turbo_backend_embed_rows, _: *mut turbo_error) -> i32 {
    let (s, r) = unsafe { (&mut *s.cast::<Fake>(), &*r) };
    assert!(r.seq <= s.max_seq);
    s.out = vec![s.frame as f32; (r.batch * r.output_dim) as usize];
    0
}

unsafe extern "C" fn embed_write_ranges(
    s: *mut c_void,
    r: *const turbo_backend_embed_rows,
    _: *const turbo_token_range,
    count: u32,
    _: *mut turbo_error,
) -> i32 {
    let (s, r) = unsafe { (&mut *s.cast::<Fake>(), &*r) };
    assert!(r.seq <= s.max_seq && count <= s.max_ranges);
    s.out = vec![s.frame as f32; (count * r.output_dim) as usize];
    0
}

unsafe extern "C" fn session_run(s: *mut c_void, r: *mut turbo_backend_run, _: *mut turbo_error) -> i32 {
    let (raw, s, r) = unsafe { (s, &mut *s.cast::<Fake>(), &mut *r) };
    r.placement = TURBO_PLACE_HOST;
    (r.output, r.host) = (raw, s.out.as_mut_ptr().cast());
    0
}

static COMPILED: turbo_backend = turbo_backend {
    // The one name whose backend takes a DeBERTa-v2 IR.
    name: c"npu".as_ptr(),
    formats: format_bit(TURBO_FORMAT_OPENVINO_IR),
    model_load: Some(model_load),
    model_release: Some(model_release),
    session_open: Some(session_open),
    session_release: Some(session_release),
    session_run: Some(session_run),
    embed_write: Some(embed_write),
    embed_write_ranges: Some(embed_write_ranges),
    ..crate::cpu::BACKEND
};

/// The tiny DeBERTa bundle with an IR at each of `frames`, in that order.
fn bundle(tag: &str, frames: &[u32]) -> Scratch {
    let from = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/tiny-deberta-bundle");
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-frames-{tag}-{}", std::process::id())));
    let mut manifest: Value = serde_json::from_slice(&std::fs::read(from.join("manifest.json")).unwrap()).unwrap();
    for f in manifest["files"].as_array().unwrap() {
        let path = f["path"].as_str().unwrap();
        std::fs::create_dir_all(dir.join(path).parent().unwrap()).unwrap();
        std::fs::copy(from.join(path), dir.join(path)).unwrap();
    }
    for seq in frames {
        let files = ["model.xml", "model.bin"].map(|name| format!("s{seq}/{name}"));
        std::fs::create_dir(dir.join(format!("s{seq}"))).unwrap();
        for file in &files {
            std::fs::write(dir.join(file), file).unwrap();
            let sha256 = crate::bundle::sha256_hex(file.as_bytes());
            let listed = json!({"path": file, "size": file.len(), "sha256": sha256});
            manifest["files"].as_array_mut().unwrap().push(listed);
        }
        manifest["artifacts"].as_array_mut().unwrap().push(json!({
            "name": format!("ir-s{seq}"), "format": "FORMAT_OPENVINO_IR", "files": files, "backends": ["npu"],
            "target": "arl-npu", "fixed_seq": seq, "fixed_batch": 1, "compute_dtype": "DTYPE_F16",
            "graph_input": "INPUT_TOKEN_IDS", "graph_output": "OUTPUT_HIDDEN_STATES",
        }));
    }
    std::fs::write(dir.join("manifest.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();
    dir
}

/// A context on the backend above, as turbo_context_create makes one.
fn context() -> turbo_context {
    let mut info: turbo_device_info = unsafe { std::mem::zeroed() };
    info.kind = TURBO_DEVICE_NPU;
    write_str(&mut info.arch, "arl-npu");
    let devices = vec![Device { backend: &COMPILED, ordinal: 0, info }];
    let (probe_failures, tune_cache) = (Vec::new(), tuning::Cache::default());
    let runtime = Arc::new(Runtime { log: None, log_user_data: 0, devices, probe_failures, tune_cache });
    let mut raw = null_mut();
    let make = COMPILED.context_create.unwrap();
    assert_eq!(unsafe { make(0, None, null_mut(), &mut raw, null_mut()) }, 0);
    let release = COMPILED.context_release.unwrap();
    turbo_context {
        magic: CONTEXT_MAGIC,
        inner: Arc::new(Context { runtime, device: 0, backend: &COMPILED, raw, release }),
    }
}

fn ok(rc: i32, err: &turbo_error) {
    assert_eq!(rc, 0, "{}", backend::cstr(&err.message));
}

fn try_load(dir: &Path) -> std::result::Result<*mut turbo_model, (i32, String)> {
    let (mut ctx, mut m, mut err) = (context(), null_mut(), new_error());
    let path = dir.to_str().unwrap();
    let path = turbo_text { ptr: path.as_ptr().cast(), len: path.len() as u64 };
    match unsafe { turbo_model_load(&mut ctx, path, &mut m, &mut err) } {
        0 => Ok(m),
        rc => Err((rc, backend::cstr(&err.message))),
    }
}

fn load(dir: &Path) -> *mut turbo_model {
    try_load(dir).unwrap()
}

/// A session of 2 rows of `max_seq` tokens and `max_ranges` ranges.
fn open(m: *mut turbo_model, max_seq: u32, max_ranges: u32) -> std::result::Result<*mut turbo_session, String> {
    let mut d: turbo_session_desc = unsafe { std::mem::zeroed() };
    d.struct_size = size_of::<turbo_session_desc>() as u32;
    (d.max_batch, d.max_seq, d.max_ranges) = (2, max_seq, max_ranges);
    let (mut s, mut err) = (null_mut(), new_error());
    match unsafe { turbo_session_create(m, &d, &mut s, &mut err) } {
        0 => Ok(s),
        _ => Err(backend::cstr(&err.message)),
    }
}

/// The frame that ran what was written, by its vectors and by the hash the
/// result names.
fn ran(s: *mut turbo_session, dir: &Path) -> u32 {
    let (mut r, mut err) = (null_mut(), new_error());
    ok(unsafe { turbo_session_run(s, &mut r, &mut err) }, &err);
    let mut info: turbo_result_info = unsafe { std::mem::zeroed() };
    info.struct_size = size_of::<turbo_result_info>() as u32;
    ok(unsafe { turbo_result_get_info(r, &mut info, &mut err) }, &err);
    let mut v = vec![0f32; (info.batch * info.dim) as usize];
    ok(unsafe { turbo_result_read(r, v.as_mut_ptr().cast(), info.bytes, null_mut(), &mut err) }, &err);
    unsafe { turbo_result_release(r) };
    assert!(v.iter().all(|x| *x == v[0]));
    let m = crate::bundle::Bundle::open(dir).unwrap().manifest;
    let named = m.artifacts.iter().find(|a| a.fixed_seq == v[0] as u32).unwrap();
    assert_eq!(backend::cstr(&info.artifact_sha256), crate::model::artifact_sha256(&m, named));
    v[0] as u32
}

fn write(s: *mut turbo_session, lengths: [usize; 2], ranges: u32) {
    let seq = lengths[0].max(lengths[1]);
    let ids = vec![7; 2 * seq];
    let mask: Vec<i32> = lengths.iter().flat_map(|&n| (0..seq).map(move |i| (i < n) as i32)).collect();
    let batch = turbo_token_batch {
        struct_size: size_of::<turbo_token_batch>() as u32,
        batch: 2,
        seq: seq as u32,
        row_stride: 0,
        ids: ids.as_ptr(),
        mask: mask.as_ptr(),
        types: null(),
    };
    let mut err = new_error();
    let rc = match vec![turbo_token_range { row: 1, start: 0, end: 1 }; ranges as usize] {
        r if r.is_empty() => unsafe { turbo_embed_write_tokens(s, &batch, null(), &mut err) },
        r => unsafe { turbo_embed_write_ranges(s, &batch, r.as_ptr(), ranges, null(), &mut err) },
    };
    ok(rc, &err);
}

#[test]
fn a_write_runs_in_the_shortest_frame_its_rows_fit() {
    let dir = bundle("fit", &[128, 32, 64]);
    let m = load(&dir);
    assert_eq!(LIVE.get(), [3, 0]);
    let s = open(m, 0, 100).unwrap();
    assert_eq!(LIVE.get(), [3, 3]);
    assert_eq!(unsafe { session_frames(s) }.unwrap(), [32, 64, 128]);
    for (lengths, ranges, want) in [
        ([3, 5], 0, 32),
        ([3, 32], 0, 32),
        ([33, 5], 0, 64),
        ([64, 1], 7, 64),
        ([65, 1], 7, 128),
        ([128, 128], 0, 128),
        // The count of ranges needs a frame too: at most one a token.
        ([4, 4], 64, 32),
        ([4, 4], 65, 64),
        ([4, 4], 100, 64),
        ([3, 5], 0, 32),
    ] {
        write(s, lengths, ranges);
        assert_eq!(ran(s, &dir), want, "{lengths:?}, {ranges} ranges");
    }
    for (words, want) in [(4, 32), (40, 64), (90, 128)] {
        let text = "the ".repeat(words);
        let text = turbo_text { ptr: text.as_ptr().cast(), len: text.len() as u64 };
        let mut err = new_error();
        ok(unsafe { turbo_embed_write_text(s, &text, 1, null(), &mut err) }, &err);
        assert_eq!(ran(s, &dir), want, "{words} words");
    }

    // Everything is released, the sessions before their models.
    unsafe { turbo_model_release(m) };
    assert_eq!(LIVE.get(), [3, 3], "the session holds the model");
    unsafe { turbo_session_release(s) };
    assert_eq!(LIVE.get(), [0, 0]);
    // The model's own frame last: its context goes with it.
    assert_eq!(GONE.take().last(), Some(&128));
}

/// A session takes no frame its rows never need, and the model's length and
/// limits stay those of the artifact rule 6 chose.
#[test]
fn a_session_opens_the_frames_its_length_needs() {
    let dir = bundle("length", &[128, 96, 64, 32]);
    let m = load(&dir);
    let mut info: turbo_model_info = unsafe { std::mem::zeroed() };
    info.struct_size = size_of::<turbo_model_info>() as u32;
    let mut err = new_error();
    ok(unsafe { turbo_model_get_info(m, &mut info, &mut err) }, &err);
    assert_eq!(info.max_seq, 128);

    let s = open(m, 48, 0).unwrap();
    assert_eq!(LIVE.get(), [4, 3], "the model's own, 32 and 64");
    assert_eq!(unsafe { session_frames(s) }.unwrap(), [32, 48], "of 64 the session has 48");
    write(s, [48, 2], 0);
    assert_eq!(ran(s, &dir), 64);
    unsafe { turbo_session_release(s) };

    // A frame that cannot be opened fails the session, and leaves nothing.
    REFUSED.set(64);
    let why = open(m, 0, 0).unwrap_err();
    assert!(why.contains("npu backend, session_open: refused"), "{why}");
    assert_eq!(LIVE.get(), [4, 0]);
    unsafe { turbo_model_release(m) };
    assert_eq!(LIVE.get(), [0, 0]);
}

/// A device without room for every frame refuses the model, and a frame
/// that computes in another type its session. Neither leaves anything.
#[test]
fn a_frame_that_fails_takes_the_others_with_it() {
    let dir = bundle("fails", &[128, 64, 32]);
    FULL.set(64);
    let (rc, why) = try_load(&dir).unwrap_err();
    assert_eq!(rc, crate::status::OUT_OF_MEMORY, "{why}");
    assert!(why.contains("npu backend, model_load: full"), "{why}");
    assert_eq!(LIVE.get(), [0, 0]);

    FULL.set(0);
    let m = load(&dir);
    OTHER.set(64);
    let why = open(m, 0, 0).unwrap_err();
    assert!(why.contains("a frame of 64 tokens computes in dtype"), "{why}");
    assert_eq!(LIVE.get(), [3, 0]);
    unsafe { turbo_model_release(m) };
    assert_eq!(LIVE.get(), [0, 0]);
}

/// The manifest's first artifact is the model; a longer one after it is
/// not used, and one that is another graph is not its frame.
#[test]
fn a_shorter_frame_is_the_same_graph() {
    let dir = bundle("graph", &[64, 128, 32, 16]);
    let mut m = crate::bundle::Bundle::open(&dir).unwrap().manifest;
    let frames = |m: &crate::manifest::Manifest, at| crate::model::shorter_frames(m, at);
    assert_eq!(frames(&m, 1), [4, 3]);
    assert_eq!(frames(&m, 0), [0; 0], "raw weights take any length");
    m.artifacts[4].fixed_seq = 32;
    assert_eq!(frames(&m, 1), [3], "of two at one length the first");
    type Change = fn(&mut crate::manifest::Artifact);
    let changes: [Change; 6] = [
        |a| a.target = "lnl-npu".into(),
        |a| a.backends = vec!["other".into()],
        |a| a.compute_dtype = Some(crate::manifest::Dtype::F32),
        |a| a.graph_input = crate::manifest::GraphInput::Embeddings,
        |a| a.fixed_batch = 2,
        |a| a.format = crate::manifest::Format::Hef,
    ];
    for (i, change) in changes.iter().enumerate() {
        let mut m = crate::bundle::Bundle::open(&dir).unwrap().manifest;
        change(&mut m.artifacts[3]);
        assert_eq!(frames(&m, 1), [4], "change {i}");
    }
}
