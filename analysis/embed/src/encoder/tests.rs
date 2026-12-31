use super::*;

fn info(batch: u32, dim: u32) -> turbo_result_info {
    let mut i: turbo_result_info = unsafe { std::mem::zeroed() };
    i.batch = batch;
    i.dim = dim;
    i
}

#[test]
fn a_result_of_another_shape_is_refused() {
    assert!(result_shape(&info(3, 32), 3, 32).is_ok());
    let e = result_shape(&info(2, 32), 3, 32).unwrap_err();
    assert_eq!(e.code, INTERNAL);
    assert_eq!(e.message, "a result of 2 vectors of 32, for 3 vectors of 32");
    assert!(result_shape(&info(3, 16), 3, 32).is_err());
    assert!(result_shape(&info(4, 32), 3, 32).is_err());
}

/// The core's two refusals of a range write, as the core words them
/// (core/src/session/ and core/src/backend/), name the backend and the write the
/// vector steps need; other errors pass through.
#[test]
fn a_backend_without_the_range_write_is_named() {
    let session = Error::field(UNSUPPORTED_OPTION, 7, "max_ranges 128: the hailo backend pools no ranges");
    let write = Error::new(UNSUPPORTED, "the hailo backend does not offer embed_write_ranges");
    for e in [session, write] {
        let m = needs_range_write(e, "hailo");
        assert_eq!(m.code, UNSUPPORTED);
        assert!(m.message.starts_with("the hailo backend pools no ranges: sentence and chunk vectors need"), "{m}");
        assert!(m.message.contains("(embed_write_ranges)"), "{m}");
    }
    let other = Error::field(UNSUPPORTED_OPTION, 7, "max_ranges 900 is over max_batch 8 times max_seq 64, 512");
    assert_eq!(needs_range_write(other.clone(), "cpu"), other);
    let other = Error::new(UNSUPPORTED, "the x backend does not offer embed_write_tokens");
    assert_eq!(needs_range_write(other.clone(), "x"), other);
}

/// A caller that may put a range on every token gets one a token of the
/// window it runs in, the loaded artifact's when it asks for none: a HEF's
/// is shorter than its bundle's, and the core refuses ranges past it.
#[test]
fn a_range_a_token_follows_the_window() {
    let mut model: turbo_model_info = unsafe { std::mem::zeroed() };
    model.task = TURBO_TASK_EMBED;
    (model.max_batch, model.max_seq) = (1, 64);
    let ranges = |max_batch, max_seq, max_ranges| {
        let o = EncoderOptions { max_batch, max_seq, max_ranges, ..Default::default() };
        let (ranges, desc) = session_desc_for(&model, &o).unwrap();
        assert_eq!(desc.max_ranges, ranges);
        ranges
    };
    assert_eq!(ranges(0, 0, RANGE_PER_TOKEN), 64);
    assert_eq!(ranges(3, 0, RANGE_PER_TOKEN), 192);
    assert_eq!(ranges(2, 32, RANGE_PER_TOKEN), 64);
    assert_eq!(ranges(2, 32, 5), 5);
    assert_eq!(ranges(2, 32, 0), 32);
}

#[test]
fn zero_stride_rows_are_refused() {
    assert!(std::panic::catch_unwind(|| Rows::new(0, 0)).is_err());
}

/// A warming pass runs once in each frame that holds its row, and the
/// width a row is counted over changes nothing it gives.
#[test]
fn a_warming_pass_has_a_width_for_every_frame() {
    let frames = [64, 128, 192, 256];
    for (seq, want) in [(3, &[3, 128, 192, 256][..]), (64, &[64, 128, 192, 256]), (65, &[65, 192, 256]), (256, &[256])]
    {
        assert_eq!(super::run::widths(&frames, seq), want, "{seq} tokens");
    }
    assert_eq!(super::run::widths(&[256], 3), [3]);
    assert_eq!(super::run::widths(&[], 3), [3]);

    let bundle = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-deberta-bundle");
    let mut e = Encoder::open(&bundle, &EncoderOptions { cpu_threads: 1, ..Default::default() }).unwrap();
    let max_seq = e.info().max_seq;
    assert_eq!(e.warm_widths(4).unwrap(), [4], "one length");
    let mut rows = Rows::new(max_seq, 0);
    rows.push(&[&[101, 2023, 2003, 102]]);
    let at = [turbo_token_range { row: 0, start: 0, end: 1 }, turbo_token_range { row: 0, start: 2, end: 3 }];
    let (mut own, mut wide) = (Vec::new(), Vec::new());
    e.run_ranges(&rows, &at, &mut own).unwrap();
    rows.widen(max_seq);
    assert_eq!(rows.seq(), max_seq);
    e.run_ranges(&rows, &at, &mut wide).unwrap();
    assert!(own.len() == wide.len() && own.iter().zip(&wide).all(|(a, b)| (a - b).abs() < 1e-5));
    assert!(std::panic::catch_unwind(move || rows.widen(max_seq + 1)).is_err());
}

#[test]
fn pooled_placement_keeps_runtime_index_distinct_from_backend_ordinal() {
    struct UnusedPool;
    impl SessionSource for UnusedPool {
        fn acquire(&self, _: u32) -> Result<Box<dyn PooledSession + '_>, Error> {
            panic!("constructing a pooled encoder must not take a session")
        }
    }

    let mut model: turbo_model_info = unsafe { std::mem::zeroed() };
    model.task = TURBO_TASK_EMBED;
    model.max_batch = 1;
    model.max_seq = 32;
    let session = unsafe { std::mem::zeroed() };
    let device = unsafe { std::mem::zeroed() };
    let encoder =
        Encoder::from_pool(std::sync::Arc::new(UnusedPool), model, session, device, 3, &Default::default()).unwrap();
    assert_eq!(encoder.info().placement.device_index, 3);
    assert_eq!(encoder.info().placement.ordinal, 0);
}

/// A sibling is a second session on the one loaded model (#2915): it
/// reads what the first reads, runs at the same time on another thread,
/// and keeps the model loaded after the first encoder is dropped.
#[test]
fn a_sibling_is_another_session_on_the_loaded_model() {
    let bundle = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-deberta-bundle");
    let o = EncoderOptions { max_batch: 2, cpu_threads: 1, ..Default::default() };
    let mut first = Encoder::open(&bundle, &o).unwrap();
    let mut second = first.sibling().unwrap();
    assert_eq!(second.info().max_batch, 2);
    assert_eq!(second.info().placement, first.info().placement);
    assert_eq!(field(&second.model_info().manifest_sha256), field(&first.model_info().manifest_sha256));

    let mut rows = Rows::new(first.info().max_seq, 0);
    rows.push(&[&[101, 2023, 2003, 102]]);
    rows.push(&[&[101, 7592, 102]]);
    let (mut a, mut b) = (Vec::new(), Vec::new());
    std::thread::scope(|scope| {
        scope.spawn(|| first.run_rows(&rows, false, &mut a).unwrap());
        scope.spawn(|| second.run_rows(&rows, false, &mut b).unwrap());
    });
    assert_eq!(a.len(), 2 * first.info().dim as usize);
    assert_eq!(a, b);

    drop(first);
    let mut again = Vec::new();
    second.run_rows(&rows, false, &mut again).unwrap();
    assert_eq!(again, a, "the model outlives the encoder that opened it");
    let mut third = second.sibling().unwrap();
    drop(second);
    third.run_rows(&rows, false, &mut again).unwrap();
    assert_eq!(again, a);
}

/// A pooled encoder's sessions are its pool's: it has no model to make
/// one on.
#[test]
fn a_pooled_encoder_has_no_sibling() {
    struct UnusedPool;
    impl SessionSource for UnusedPool {
        fn acquire(&self, _: u32) -> Result<Box<dyn PooledSession + '_>, Error> {
            panic!("a refused sibling must not take a session")
        }
    }
    let mut model: turbo_model_info = unsafe { std::mem::zeroed() };
    model.task = TURBO_TASK_EMBED;
    (model.max_batch, model.max_seq) = (1, 32);
    let (session, device) = unsafe { (std::mem::zeroed(), std::mem::zeroed()) };
    let pooled =
        Encoder::from_pool(std::sync::Arc::new(UnusedPool), model, session, device, 0, &Default::default()).unwrap();
    let e = pooled.sibling().err().expect("no sibling");
    assert_eq!(e.code, UNSUPPORTED);
    assert!(e.message.contains("takes its sessions from its pool"), "{e}");
}

/// A pooled encoder tells the session it was lent, once a pass, that the pass
/// has ended, and nothing of a write that was refused: no pass follows it.
/// That a pass which failed is told as one is the server's test, which has a
/// device that fails (`server/src/state/down_tests.rs`).
#[test]
fn a_lent_session_hears_of_each_pass_on_it() {
    struct Lending {
        session: *mut turbo_session,
        heard: std::sync::Mutex<Vec<bool>>,
    }
    // SAFETY: one encoder on one thread uses the session.
    unsafe impl Send for Lending {}
    unsafe impl Sync for Lending {}
    struct Lent<'a>(&'a Lending);
    impl PooledSession for Lent<'_> {
        fn as_ptr(&self) -> *mut turbo_session {
            self.0.session
        }

        fn ran(&self, ok: bool) {
            self.0.heard.lock().unwrap().push(ok);
        }
    }
    impl SessionSource for Lending {
        fn acquire(&self, _: u32) -> Result<Box<dyn PooledSession + '_>, Error> {
            Ok(Box::new(Lent(self)))
        }
    }

    let bundle = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle");
    let o = EncoderOptions { max_batch: 2, cpu_threads: 1, ..Default::default() };
    let own = Encoder::open(&bundle, &o).unwrap();
    let mut session: turbo_session_info = unsafe { std::mem::zeroed() };
    session.struct_size = size_of::<turbo_session_info>() as u32;
    let mut err = turbo_error::empty();
    check(unsafe { turbo_session_get_info(own.session, &mut session, &mut err) }, &err).unwrap();
    let lending = std::sync::Arc::new(Lending { session: own.session, heard: Default::default() });
    let mut pooled = Encoder::from_pool(lending.clone(), own.model_info, session, own.device.clone(), 0, &o).unwrap();
    let heard = || std::mem::take(&mut *lending.heard.lock().unwrap());

    let mut rows = Rows::new(pooled.info().max_seq, 0);
    rows.push(&[&[101, 2023, 2003, 102]]);
    let (inside, past) =
        ([turbo_token_range { row: 0, start: 1, end: 3 }], [turbo_token_range { row: 0, start: 1, end: 9 }]);
    let mut out = Vec::new();
    pooled.run_rows(&rows, false, &mut out).unwrap();
    pooled.run_ranges(&rows, &inside, &mut out).unwrap();
    pooled.run_layer_ranges(&rows, &inside, 2, &mut out).unwrap();
    assert_eq!(heard(), [true; 3]);
    pooled.run_layer_alone(&rows, &inside, 2, &mut out).unwrap();
    assert_eq!(heard(), [true], "one pass, whether the device reads one layer alone or every layer");
    pooled.run_ranges(&rows, &past, &mut out).unwrap_err();
    assert_eq!(heard(), [false; 0], "a refused write");
}
