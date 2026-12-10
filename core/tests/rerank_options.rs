mod common;
#[path = "rerank/common.rs"]
mod fixture;
#[path = "rerank/held.rs"]
mod held;

use common::{Loaded, Session, new_error, session_desc, text};
use std::{path::Path, ptr};
use turbo::*;

#[test]
fn default_pair_options_use_the_session_sequence_limit() {
    let f = fixture::Fixture::new(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap());
    let loaded = Loaded::load(&f.dir).unwrap();
    let desc = session_desc(1, 16, TURBO_PRECISION_EXACT);
    let session = Session::create(loaded.m, Some(&desc)).unwrap();
    assert!(session.info().max_seq < loaded.info().max_seq);
    let pair = turbo_text_pair { query: text("hello"), passage: text("world") };
    let defaults = turbo_rerank_options { struct_size: size_of::<turbo_rerank_options>() as u32, ..Default::default() };
    for options in [ptr::null(), &defaults] {
        let mut error = new_error();
        let code = unsafe { turbo_rerank_write_pairs(session.0, &pair, 1, options, &mut error) };
        assert_eq!(code, 0, "field {}", error.field);
        let mut result = ptr::null_mut();
        assert_eq!(unsafe { turbo_session_run(session.0, &mut result, &mut error) }, 0);
        unsafe { turbo_result_release(result) };
    }
    for (query_tokens, max_tokens, stride, field) in [(0, 17, 0, 2), (0, 4, 0, 2), (13, 16, 0, 1), (0, 16, 99, 3)] {
        let options = turbo_rerank_options { query_tokens, max_tokens, stride, ..defaults };
        let mut error = new_error();
        assert_ne!(unsafe { turbo_rerank_write_pairs(session.0, &pair, 1, &options, &mut error) }, 0);
        assert_eq!(error.field, field);
    }
}

#[test]
fn tokenizer_pair_option_errors_name_the_field() {
    let f = fixture::Fixture::new(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap());
    let bundle = turbo::bundle::Bundle::open(&f.dir).unwrap();
    let tokenizer = turbo::tokenizer::Tokenizer::load(&bundle).unwrap();
    for (query, max, stride, field) in [(29, 32, 0, 1), (8, 4, 0, 2), (8, 33, 0, 2), (8, 32, 99, 3)] {
        assert_eq!(tokenizer.encode_pair("hello", "world", query, max, stride).unwrap_err().field, field);
    }
}

/// On the CPU the scores are in the backend's own output, which exports.
#[test]
fn held_rerank_scores_export_their_host_pointer_on_the_cpu() {
    let f = fixture::Fixture::new(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap());
    let loaded = Loaded::load(&f.dir).unwrap();
    held::held_scores(&loaded, TURBO_STAGE_HOST, TURBO_HANDLE_CUDA_PTR);
}

#[test]
fn rerank_transfers_add_up_over_window_batches_on_the_cpu() {
    let f = fixture::Fixture::new(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap());
    held::transfers_add_up_over_window_batches(&Loaded::load(&f.dir).unwrap(), &f.dir, false);
}

/// What `turbo_session_pair_tokens` answers after a pair write, or the
/// failure it answers.
fn pair_tokens(s: &Session, capacity: u32) -> Result<Vec<u64>, common::Failure> {
    let mut out = vec![u64::MAX; capacity as usize];
    let (mut n, mut error) = (0u32, new_error());
    let rc = unsafe { turbo_session_pair_tokens(s.0, out.as_mut_ptr(), capacity, &mut n, &mut error) };
    if rc != 0 {
        return Err(common::failure(rc, &error));
    }
    out.truncate(n as usize);
    Ok(out)
}

/// One pair write: the query, its token budget, the stride, the two
/// passages and their counts worked out by hand.
struct PairCase<'a> {
    query: &'a str,
    budget: u32,
    stride: u32,
    passages: [&'a str; 2],
    want: [u64; 2],
}

/// Each pair's count is every window the encoder runs for it (#3693):
/// the pair template's three specials and the kept query once per
/// window, plus the passage tokens of each window. "query" and
/// "passage" are one token each in the tiny vocabulary, so the counts
/// are worked out by hand here and held to the windows the tokenizer
/// makes as well.
#[test]
fn pair_tokens_count_every_window_the_encoder_runs() {
    let f = fixture::Fixture::new(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap());
    let loaded = Loaded::load(&f.dir).unwrap();
    let session = Session::create(loaded.m, Some(&session_desc(4, 32, TURBO_PRECISION_EXACT))).unwrap();
    let tokenizer = turbo::tokenizer::Tokenizer::load(&turbo::bundle::Bundle::open(&f.dir).unwrap()).unwrap();
    let (short, long, long_query) = ("passage passage", "passage ".repeat(45), "query ".repeat(20));
    let base = turbo_rerank_options { struct_size: size_of::<turbo_rerank_options>() as u32, ..Default::default() };
    // Three query tokens leave 26 of 32 for the passage: 2 tokens is one
    // window of 3 + 3 + 2; 45 tokens is 0..26 and 26..45, 32 + 25. A
    // stride of 13 adds the window 13..39. A query of 20 tokens kept to 4
    // leaves 25: 0..25 and 25..45, 32 + 27.
    let cases = [
        PairCase { query: "query query query", budget: 8, stride: 0, passages: [short, &long], want: [8, 57] },
        PairCase { query: "query query query", budget: 8, stride: 13, passages: [short, &long], want: [8, 89] },
        PairCase { query: &long_query, budget: 4, stride: 0, passages: [&long, short], want: [59, 9] },
    ];
    for PairCase { query, budget, stride, passages, want } in cases {
        let options = turbo_rerank_options { query_tokens: budget, max_tokens: 32, stride, ..base };
        let pairs: Vec<turbo_text_pair> =
            passages.iter().map(|p| turbo_text_pair { query: text(query), passage: text(p) }).collect();
        let mut error = new_error();
        let rc = unsafe { turbo_rerank_write_pairs(session.0, pairs.as_ptr(), 2, &options, &mut error) };
        assert_eq!(rc, 0, "{:?}", common::failure(rc, &error));
        assert_eq!(pair_tokens(&session, 2).unwrap(), want, "query budget {budget}, stride {stride}");
        let windows: Vec<u64> = passages
            .iter()
            .map(|p| {
                let w = tokenizer.encode_pair(query, p, budget, 32, stride).unwrap();
                w.iter().map(|w| w.ids.len() as u64).sum()
            })
            .collect();
        assert_eq!(windows, want, "the tokenizer's own windows");
        // The counts stay readable across the run, as the query counts do.
        let mut result = ptr::null_mut();
        assert_eq!(unsafe { turbo_session_run(session.0, &mut result, &mut error) }, 0);
        unsafe { turbo_result_release(result) };
        assert_eq!(pair_tokens(&session, 4).unwrap(), want);
    }

    // Under the pairs written is a capacity refusal; NULL out is refused.
    assert_eq!(pair_tokens(&session, 1).unwrap_err().code, status::CAPACITY);
    let (mut n, mut error) = (0u32, new_error());
    let rc = unsafe { turbo_session_pair_tokens(session.0, ptr::null_mut(), 2, &mut n, &mut error) };
    assert_eq!(rc, status::INVALID_ARGUMENT);

    // A write that fails leaves no counts behind, and neither does a
    // session that has had no write.
    let pair = turbo_text_pair { query: text("query"), passage: text(short) };
    let refused = turbo_rerank_options { max_tokens: 33, ..base };
    assert_ne!(unsafe { turbo_rerank_write_pairs(session.0, &pair, 1, &refused, &mut error) }, 0);
    assert_eq!(pair_tokens(&session, 4).unwrap_err().code, status::INVALID_STATE);
    let fresh = Session::create(loaded.m, Some(&session_desc(4, 32, TURBO_PRECISION_EXACT))).unwrap();
    assert_eq!(pair_tokens(&fresh, 4).unwrap_err().code, status::INVALID_STATE);
}

/// One count per pair, in pair order: an empty passage, an empty query,
/// one pair, and a batch. A short buffer is `TURBO_E_CAPACITY` and writes
/// nothing. NULL and a session whose last write was not a successful pair
/// write are refused, including after a row write and after a pair write
/// that fails part way.
#[test]
fn pair_tokens_are_one_per_pair_and_a_short_read_writes_nothing() {
    let f = fixture::Fixture::new(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap());
    let loaded = Loaded::load(&f.dir).unwrap();
    let session = Session::create(loaded.m, Some(&session_desc(4, 32, TURBO_PRECISION_EXACT))).unwrap();
    let tokenizer = turbo::tokenizer::Tokenizer::load(&turbo::bundle::Bundle::open(&f.dir).unwrap()).unwrap();
    let base = turbo_rerank_options { struct_size: size_of::<turbo_rerank_options>() as u32, ..Default::default() };
    let options = turbo_rerank_options { query_tokens: 8, max_tokens: 32, stride: 0, ..base };
    let short = "passage passage";
    let long = "passage ".repeat(45);
    // PAIR_BERT has three specials, and each of these words is one token.
    // Empty passage: 3 + 3 + 0. Short passage: 3 + 3 + 2. Empty query: 3 + 0 + 2.
    let batch = [("query query query", ""), ("query query query", short), ("", short)];
    let want = [6u64, 8, 5];
    let from_tokenizer: Vec<u64> = batch
        .iter()
        .map(|(q, p)| tokenizer.encode_pair(q, p, 8, 32, 0).unwrap().iter().map(|w| w.ids.len() as u64).sum())
        .collect();
    assert_eq!(from_tokenizer, want, "specials and the kept query, once per window, plus each slice");
    let pairs: Vec<turbo_text_pair> =
        batch.iter().map(|(q, p)| turbo_text_pair { query: text(q), passage: text(p) }).collect();
    let mut error = new_error();
    let rc = unsafe { turbo_rerank_write_pairs(session.0, pairs.as_ptr(), pairs.len() as u32, &options, &mut error) };
    assert_eq!(rc, 0, "{:?}", common::failure(rc, &error));
    assert_eq!(pair_tokens(&session, 3).unwrap(), want, "pair order, including the empty passage and the empty query");

    // Capacity under the pairs written writes neither a prefix nor a count.
    let mut out = [u64::MAX; 4];
    let mut n = 77u32;
    let rc = unsafe { turbo_session_pair_tokens(session.0, out.as_mut_ptr(), 2, &mut n, &mut error) };
    assert_eq!(rc, status::CAPACITY);
    assert_eq!(out, [u64::MAX; 4], "a short buffer is left untouched");
    assert_eq!(n, 77, "a short buffer does not publish a count");
    let rc = unsafe { turbo_session_pair_tokens(session.0, ptr::null_mut(), 3, &mut n, &mut error) };
    assert_eq!(rc, status::INVALID_ARGUMENT);
    assert_eq!(n, 77);
    let rc = unsafe { turbo_session_pair_tokens(session.0, out.as_mut_ptr(), 3, ptr::null_mut(), &mut error) };
    assert_eq!(rc, status::INVALID_ARGUMENT);
    assert_eq!(out, [u64::MAX; 4], "NULL count writes no pairs");
    let rc = unsafe { turbo_session_pair_tokens(ptr::null_mut(), out.as_mut_ptr(), 3, &mut n, &mut error) };
    assert_eq!(rc, status::INVALID_HANDLE);
    assert_eq!((out, n), ([u64::MAX; 4], 77));

    // One pair replaces the batch. Two windows are one sum, not the first
    // window (32) and not the uncut passage (45).
    let one = [turbo_text_pair { query: text("query query query"), passage: text(&long) }];
    let rc = unsafe { turbo_rerank_write_pairs(session.0, one.as_ptr(), 1, &options, &mut error) };
    assert_eq!(rc, 0, "{:?}", common::failure(rc, &error));
    let windows = tokenizer.encode_pair("query query query", &long, 8, 32, 0).unwrap();
    assert!(windows.len() >= 2, "{:?}", windows.iter().map(|w| w.ids.len()).collect::<Vec<_>>());
    let summed: u64 = windows.iter().map(|w| w.ids.len() as u64).sum();
    assert_eq!((windows[0].ids.len() as u64, summed), (32, 57));
    assert_eq!(pair_tokens(&session, 1).unwrap(), [57]);

    // Both ends empty: the three specials the encoder still runs.
    let bare = [turbo_text_pair { query: text(""), passage: text("") }];
    let rc = unsafe { turbo_rerank_write_pairs(session.0, bare.as_ptr(), 1, &options, &mut error) };
    assert_eq!(rc, 0, "{:?}", common::failure(rc, &error));
    assert_eq!(tokenizer.encode_pair("", "", 8, 32, 0).unwrap().iter().map(|w| w.ids.len() as u64).sum::<u64>(), 3);
    assert_eq!(pair_tokens(&session, 1).unwrap(), [3]);

    // A pair write that fails on the second pair leaves no partial counts.
    let bad = [0xffu8, 0xfe];
    let broken = [
        turbo_text_pair { query: text("query"), passage: text(short) },
        turbo_text_pair { query: text("query"), passage: turbo_text { ptr: bad.as_ptr().cast(), len: 2 } },
    ];
    let rc = unsafe { turbo_rerank_write_pairs(session.0, broken.as_ptr(), 2, &options, &mut error) };
    assert_eq!(rc, status::INVALID_UTF8);
    assert!(common::failure(rc, &error).message.contains("pairs[1]"), "{}", common::failure(rc, &error).message);
    assert_eq!(pair_tokens(&session, 4).unwrap_err().code, status::INVALID_STATE);

    // The counts survive the run, and a held result makes the read busy.
    let rc = unsafe { turbo_rerank_write_pairs(session.0, one.as_ptr(), 1, &options, &mut error) };
    assert_eq!(rc, 0, "{:?}", common::failure(rc, &error));
    let mut result = ptr::null_mut();
    assert_eq!(unsafe { turbo_session_run(session.0, &mut result, &mut error) }, 0);
    assert_eq!(pair_tokens(&session, 4).unwrap_err().code, status::BUSY);
    unsafe { turbo_result_release(result) };
    assert_eq!(pair_tokens(&session, 1).unwrap(), [57]);

    // A row write is not a pair write. On a rerank session it is refused
    // and clears the pair counts; on an embed session it succeeds and the
    // pair read is still invalid.
    let row = session.write_text(&["hello"], None).unwrap_err();
    assert_eq!(row.code, status::UNSUPPORTED_TASK);
    assert_eq!(pair_tokens(&session, 4).unwrap_err().code, status::INVALID_STATE);
    let embed = common::tiny();
    let embed_session = Session::create(embed.m, Some(&session_desc(2, 32, TURBO_PRECISION_EXACT))).unwrap();
    embed_session.write_text(&["hello"], None).unwrap();
    assert_eq!(pair_tokens(&embed_session, 4).unwrap_err().code, status::INVALID_STATE);
}
