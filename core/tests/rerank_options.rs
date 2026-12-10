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
