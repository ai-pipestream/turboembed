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
