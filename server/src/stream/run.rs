//! One micro-batch on one held session (issue #722): the same write,
//! run and read the single-document call makes, over the batch's texts,
//! then the result's rows handed back one per document. A batch whose
//! write or run fails comes back whole so the scheduler can isolate the
//! failing document by running each one alone, exactly as the
//! single-document call would answer it.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tokio::sync::OwnedSemaphorePermit;
use turbo::{
    TURBO_DTYPE_F32, TURBO_DTYPE_I8, TURBO_DTYPE_U8, TURBO_PLACE_HOST, TURBO_PLACE_PINNED, TURBO_PLACE_SHARED,
    turbo_embed_options, turbo_text,
};

use crate::api::{Failure, Output, Result, TURBO_E_INTERNAL, TURBO_E_INVALID_STATE, TURBO_E_INVALID_UTF8};
use crate::offsets::OffsetMode;
use crate::proto::result::analyze_stream_response::Outcome as ProtoOutcome;
use crate::proto::result::{AnalyzeOutput, AnalyzeVectors, InputBinding, InputTokens, VectorCodesResult};
use crate::results::disclosure::Disclosure;
use crate::results::document::export_document_response;
use crate::results::multires::MultiResRequestOptions;
use crate::state::{Held, Loaded};
use crate::stream::{BatchKey, Room, Shared};
use crate::vocabulary::ResolvedVocabulary;

/// One admitted, queued document: everything a batch run needs, the
/// model load held alive by its Arc from admission through the run, so
/// an unload mid-stream never drops a session from under it, and the
/// queue room it holds until its answer is sent or the stream dies.
pub(crate) struct Doc {
    pub(crate) seq: u64,
    pub(crate) id: String,
    /// The caller's binding of the input, echoed on the answer (#1939).
    pub(crate) binding: Option<InputBinding>,
    pub(crate) text: Vec<u8>,
    pub(crate) opts: turbo_embed_options,
    /// The caller's int8 table, checked against the width; the run points
    /// opts.int8_ranges at it.
    pub(crate) int8_ranges: Option<Arc<[f32]>>,
    pub(crate) output: AnalyzeOutput,
    pub(crate) offsets: OffsetMode,
    pub(crate) sparse_top_k: u32,
    pub(crate) sparse_floor: f32,
    pub(crate) multires: MultiResRequestOptions,
    pub(crate) token_stride: u32,
    pub(crate) vocabulary: ResolvedVocabulary,
    pub(crate) loaded: Option<Arc<Loaded>>,
    pub(crate) model: String,
    pub(crate) version: String,
    pub(crate) batch_limit: u32,
    pub(crate) room: Room,
    /// When this attempt began waiting for a session: admission for the
    /// first attempt, or requeue after a whole-batch failure (#3240).
    pub(crate) queued_at: tokio::time::Instant,
}

/// The computed payload for one document in a batch: its vector or
/// codes with what the tokenizer made of its text (#2511), or an
/// outcome already whole.
pub(crate) enum RowPayload {
    Vector(prost::bytes::Bytes, Option<InputTokens>),
    Codes(prost::bytes::Bytes, Option<InputTokens>),
    Outcome(Box<ProtoOutcome>),
}

impl RowPayload {
    /// The document's outcome: a vector or its codes under the batch's
    /// model, version, width and quantization.
    pub(crate) fn outcome(self, model: &str, version: &str, dim: u32, quantization: u32) -> ProtoOutcome {
        let (model, version) = (model.to_owned(), version.to_owned());
        match self {
            RowPayload::Vector(data, tokens) => {
                ProtoOutcome::Vectors(AnalyzeVectors { model, version, dim, data, quantization, tokens })
            }
            RowPayload::Codes(data, tokens) => {
                ProtoOutcome::VectorCodes(VectorCodesResult { model, version, dim, data, quantization, tokens })
            }
            RowPayload::Outcome(outcome) => *outcome,
        }
    }
}

/// One document's answer: its row or its failure, with the queue room
/// and the window permit the document still holds; both free where the
/// answer frees, on the stream's cancellation too.
pub(crate) struct Row {
    pub(crate) seq: u64,
    pub(crate) id: String,
    pub(crate) binding: Option<InputBinding>,
    pub(crate) payload: RowPayload,
    pub(crate) room: Room,
    pub(crate) window: OwnedSemaphorePermit,
}

/// A batch that failed whole, to be retried one document at a time: the
/// documents with their rooms, and their window permits.
pub(crate) struct Whole {
    pub(crate) failure: Failure,
    pub(crate) docs: Vec<Doc>,
    pub(crate) permits: Vec<OwnedSemaphorePermit>,
}

/// A batch's answer: the metadata once, then one row per document, in
/// the batch's order.
pub(crate) struct Outcome {
    pub(crate) model: String,
    pub(crate) version: String,
    pub(crate) dim: u32,
    /// TURBO_QUANTIZE_* of each row, as the documents asked.
    pub(crate) quantization: u32,
    pub(crate) rows: std::result::Result<Vec<Row>, Whole>,
}

/// The grouping key: the same load, output kind, offset mode, and options.
/// The load's identity, not the served name: an unload and a reload under
/// one name are different loads and never batch together.
pub(crate) fn key(d: &Doc) -> BatchKey {
    let o = &d.opts;
    let (offsets, top_k, floor, stride) = match d.output {
        AnalyzeOutput::Vectors | AnalyzeOutput::VectorCodes => (0, 0, 0, 0),
        AnalyzeOutput::SparseTerms => (d.offsets.to_proto(), d.sparse_top_k, d.sparse_floor.to_bits(), 0),
        AnalyzeOutput::TokenVectors => (d.offsets.to_proto(), 0, 0, d.token_stride),
        AnalyzeOutput::DocumentGraph | AnalyzeOutput::MultiresVectors => (d.offsets.to_proto(), 0, 0, 0),
    };
    let ranges = d.int8_ranges.as_ref().map(|r| r.iter().map(|v| v.to_bits()).collect()).unwrap_or_default();
    let vocab_key = d.vocabulary.batch_key();
    let load_ptr = d.loaded.as_ref().map_or(0, |l| Arc::as_ptr(l) as usize);
    let multires_key = if d.output == AnalyzeOutput::MultiresVectors { d.multires.batch_key() } else { Vec::new() };
    (
        (
            load_ptr,
            d.output as i32,
            offsets,
            o.truncate,
            o.max_tokens,
            o.prompt_role,
            o.normalize,
            o.pooling,
            o.output_dim,
            top_k,
            floor,
            stride,
        ),
        (o.quantization, ranges, vocab_key, multires_key),
    )
}

/// Runs one batch on the held session, one write, one run and one read.
/// Counts the model execution just before the run; a batch aborted
/// before it starts never counts.
pub(crate) fn run(
    shared: &Shared,
    dead: &AtomicBool,
    held: Held,
    docs: Vec<Doc>,
    opts: &turbo_embed_options,
    permits: Vec<OwnedSemaphorePermit>,
) -> Outcome {
    let (model, version) = (docs[0].model.clone(), docs[0].version.clone());
    let output = docs[0].output;
    if !matches!(output, AnalyzeOutput::Vectors | AnalyzeOutput::VectorCodes) {
        return run_structured(shared, dead, held, docs, opts, permits, model, version);
    }
    let quantization = opts.quantization;
    // The batch shares one table (the key holds it); it lives in docs[0]
    // through the write.
    let ranges = docs[0].int8_ranges.clone();
    let opts = &turbo_embed_options { int8_ranges: ranges.as_ref().map_or(std::ptr::null(), |r| r.as_ptr()), ..*opts };
    let fail = |failure, docs, permits| Outcome {
        model: model.clone(),
        version: version.clone(),
        dim: 0,
        quantization,
        rows: Err(Whole { failure, docs, permits }),
    };
    if dead.load(Ordering::Acquire) {
        return fail(Failure::new(TURBO_E_INVALID_STATE, 0, "the client cancelled the stream"), docs, permits);
    }
    let texts: Vec<turbo_text> =
        docs.iter().map(|d| turbo_text { ptr: d.text.as_ptr().cast(), len: d.text.len() as u64 }).collect();
    let slot = held.slot();
    if let Err(f) = slot.session.write_text(&texts, opts) {
        return fail(f, docs, permits);
    }
    // What each text came to against the limit, told beside its row.
    let tokens = match slot.session.row_tokens(docs.len()).and_then(|t| batch_input_tokens(&t, docs.len())) {
        Ok(t) => t,
        Err(f) => return fail(f, docs, permits),
    };
    if dead.load(Ordering::Acquire) {
        return fail(Failure::new(TURBO_E_INVALID_STATE, 0, "the client cancelled the stream"), docs, permits);
    }
    shared.runs.fetch_add(1, Ordering::Relaxed);
    let result = match slot.run(docs.len()) {
        Ok(r) => r,
        Err(f) => return fail(f, docs, permits),
    };
    if dead.load(Ordering::Acquire) {
        return fail(Failure::new(TURBO_E_INVALID_STATE, 0, "the client cancelled the stream"), docs, permits);
    }
    drop(texts);
    let (dim, dtype, data) = match read(&result, docs.len()) {
        Ok(v) => v,
        Err(f) => return fail(f, docs, permits),
    };
    drop(ranges);
    // One copy out of the result, which frees the session for the next
    // batch; each document's vector is a slice of it.
    let slices = match split(data, docs.len(), dtype, dim) {
        Ok(s) => s,
        Err(f) => return fail(f, docs, permits),
    };
    let mut permits = permits.into_iter();
    let rows: Vec<Row> = slices
        .into_iter()
        .zip(docs)
        .zip(tokens)
        .map(|((c, d), tokens)| Row {
            seq: d.seq,
            id: d.id,
            binding: d.binding,
            payload: if output == AnalyzeOutput::VectorCodes {
                RowPayload::Codes(c, Some(tokens))
            } else {
                RowPayload::Vector(c, Some(tokens))
            },
            room: d.room,
            window: permits.next().expect("one window permit per document"),
        })
        .collect();
    Outcome { model, version, dim, quantization, rows: Ok(rows) }
}

/// Validates one `turbo_row_tokens` entry against the `turbo.h` contract and
/// converts it to wire `InputTokens`.
pub(crate) fn input_tokens(t: &turbo::turbo_row_tokens) -> Result<InputTokens> {
    let (seen, truncated) = match (t.seen_known, t.truncated) {
        (0, 1) if t.seen == 0 => (None, true),
        (1, 0) if t.kept == t.seen => (Some(t.seen), false),
        (1, 1) if t.kept < t.seen => (Some(t.seen), true),
        _ => return Err(Failure::new(TURBO_E_INTERNAL, 0, "row token counts disagree")),
    };
    Ok(InputTokens { kept: t.kept, seen, truncated })
}

/// Validates that `rows` carries one canonical `turbo_row_tokens` entry per
/// text and converts each to wire `InputTokens`.
fn batch_input_tokens(rows: &[turbo::turbo_row_tokens], want: usize) -> Result<Vec<InputTokens>> {
    if rows.len() != want {
        return Err(Failure::new(TURBO_E_INTERNAL, 0, format!("{} row token counts for {want} texts", rows.len())));
    }
    rows.iter().map(input_tokens).collect()
}

#[allow(clippy::too_many_arguments)]
fn run_structured(
    shared: &Shared,
    dead: &AtomicBool,
    held: Held,
    docs: Vec<Doc>,
    opts: &turbo_embed_options,
    permits: Vec<OwnedSemaphorePermit>,
    model: String,
    version: String,
) -> Outcome {
    let fail = |failure, docs, permits| Outcome {
        model: model.clone(),
        version: version.clone(),
        dim: 0,
        quantization: 0,
        rows: Err(Whole { failure, docs, permits }),
    };
    let loaded = docs[0].loaded.clone().expect("model required for structured embed outputs");
    let embed = match loaded.embed() {
        Ok(e) => e,
        Err(f) => return fail(f, docs, permits),
    };
    if let Err(f) = held.reserve_token_ranges() {
        return fail(f, docs, permits);
    }
    let mut texts: Vec<&str> = Vec::with_capacity(docs.len());
    for d in &docs {
        match std::str::from_utf8(&d.text) {
            Ok(s) => texts.push(s),
            Err(_) => {
                return fail(Failure::new(TURBO_E_INVALID_UTF8, 0, "document text is not valid UTF-8"), docs, permits);
            }
        }
    }
    let slot = held.slot();
    let offsets = docs[0].offsets;
    let computed = match docs[0].output {
        AnalyzeOutput::SparseTerms => {
            let cut = turbo::sparse::SparseOptions { top_k: docs[0].sparse_top_k, floor: docs[0].sparse_floor };
            embed.run_sparse_batch(shared, dead, slot, &texts, opts, offsets, cut)
        }
        AnalyzeOutput::TokenVectors => {
            embed.run_token_vectors_batch(shared, dead, slot, &texts, opts, offsets, docs[0].token_stride)
        }
        AnalyzeOutput::MultiresVectors => {
            embed.run_multires_batch(shared, dead, slot, &texts, opts, offsets, &docs[0].multires)
        }
        AnalyzeOutput::Vectors | AnalyzeOutput::VectorCodes | AnalyzeOutput::DocumentGraph => unreachable!(),
    };
    drop(texts);
    let outcomes = match computed {
        Ok(o) => o,
        Err(f) => return fail(f, docs, permits),
    };
    let mut permits = permits.into_iter();
    let rows = outcomes
        .into_iter()
        .zip(docs)
        .map(|(out, d)| Row {
            seq: d.seq,
            id: d.id,
            binding: d.binding,
            payload: RowPayload::Outcome(Box::new(out)),
            room: d.room,
            window: permits.next().expect("one window permit per document"),
        })
        .collect();
    Outcome { model, version, dim: 0, quantization: 0, rows: Ok(rows) }
}

/// Runs one batch of `ANALYZE_OUTPUT_DOCUMENT_GRAPH` documents through the
/// CPU progressive analysis pipeline, applying the batch's resolved
/// vocabulary bindings (`#2013`).
pub(crate) fn run_document_graph(
    shared: &Shared,
    dead: &AtomicBool,
    docs: Vec<Doc>,
    permits: Vec<OwnedSemaphorePermit>,
) -> Outcome {
    let (model, version) = (docs[0].model.clone(), docs[0].version.clone());
    let fail = |failure, docs, permits| Outcome {
        model: model.clone(),
        version: version.clone(),
        dim: 0,
        quantization: 0,
        rows: Err(Whole { failure, docs, permits }),
    };
    if dead.load(Ordering::Acquire) {
        return fail(Failure::new(TURBO_E_INVALID_STATE, 0, "the client cancelled the stream"), docs, permits);
    }
    let mut graph_docs = Vec::with_capacity(docs.len());
    for d in &docs {
        let Ok(text) = std::str::from_utf8(&d.text) else {
            return fail(Failure::new(TURBO_E_INVALID_UTF8, 0, "document text is not valid UTF-8"), docs, permits);
        };
        graph_docs.push(turbo_analysis::Document::new(text));
    }
    let analyzer = match crate::progressive::compile_pipeline(
        &graph_docs[0],
        crate::progressive::DEFAULT_STEPS,
        None,
        "",
        None,
        &docs[0].vocabulary,
    ) {
        Ok(a) => a,
        Err(failure) => return fail(failure, docs, permits),
    };
    shared.metrics.record_batch_size(docs.len());
    shared.runs.fetch_add(1, Ordering::Relaxed);
    for res in analyzer.run(&mut graph_docs) {
        if let Err(e) = res {
            return fail(Failure::new(TURBO_E_INTERNAL, 0, e.to_string()), docs, permits);
        }
    }
    let mut exported = Vec::with_capacity(graph_docs.len());
    for gdoc in &graph_docs {
        match export_document_response(gdoc, &Disclosure::FULL) {
            Ok(r) => exported.push(r),
            Err(f) => return fail(f, docs, permits),
        }
    }
    let rows = exported
        .into_iter()
        .zip(docs)
        .zip(permits)
        .map(|((mut resp, d), permit)| {
            resp.findings = resp.findings.map(|f| crate::results::typed::identity::bound(f, d.binding.as_ref()));
            Row {
                seq: d.seq,
                id: d.id,
                binding: d.binding,
                payload: RowPayload::Outcome(Box::new(ProtoOutcome::DocumentGraph(resp))),
                room: d.room,
                window: permit,
            }
        })
        .collect();
    Outcome { model, version, dim: 0, quantization: 0, rows: Ok(rows) }
}

/// The result's whole bytes and dim, read the way the single-document
/// call reads them, whatever placement the backend produced.
pub(crate) fn read_output(result: &Output, want_rows: usize) -> Result<(u32, u32, Vec<u8>)> {
    read(result, want_rows)
}

fn read(result: &Output, want_rows: usize) -> Result<(u32, u32, Vec<u8>)> {
    let first = result.info()?;
    let data = match first.placement {
        TURBO_PLACE_HOST | TURBO_PLACE_PINNED | TURBO_PLACE_SHARED => {
            let buffer = result.buffer()?;
            let ptr = buffer.host_ptr()?;
            let bytes = first.bytes as usize;
            if bytes == 0 {
                Vec::new()
            } else {
                let v = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), bytes) }.to_vec();
                drop(buffer);
                v
            }
        }
        _ => result.read(first.bytes)?,
    };
    let info = result.info()?;
    if info.batch as usize != want_rows {
        return Err(Failure::new(
            TURBO_E_INTERNAL,
            0,
            format!("the result carries {} rows for {} documents", info.batch, want_rows),
        ));
    }
    Ok((info.dim, info.dtype, data))
}

/// `data` as `n` rows of a result of `dtype` and `dim`, one slice each:
/// f32 rows of `dim * 4` bytes, int8 of `dim`, packed bits of
/// `ceil(dim / 8)`. A result that does not hold exactly that is refused.
fn split(data: Vec<u8>, n: usize, dtype: u32, dim: u32) -> Result<Vec<prost::bytes::Bytes>> {
    let dim = dim as usize;
    let row = match dtype {
        TURBO_DTYPE_F32 => dim * 4,
        TURBO_DTYPE_I8 => dim,
        TURBO_DTYPE_U8 => dim.div_ceil(8),
        d => return Err(Failure::new(TURBO_E_INTERNAL, 0, format!("a result of dtype {d} is not vectors"))),
    };
    if data.len() != n * row {
        return Err(Failure::new(TURBO_E_INTERNAL, 0, format!("{} bytes for {n} rows of {row}", data.len())));
    }
    let data = prost::bytes::Bytes::from(data);
    Ok((0..n).map(|i| data.slice(i * row..(i + 1) * row)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_the_dtypes_width_and_a_result_of_another_length_is_refused() {
        let rows = |dtype, dim, len: usize| split((0..len as u8).collect(), 2, dtype, dim);
        let ok = rows(TURBO_DTYPE_U8, 12, 4).unwrap();
        assert_eq!(ok.iter().map(|b| b.to_vec()).collect::<Vec<_>>(), [vec![0, 1], vec![2, 3]]);
        assert_eq!(rows(TURBO_DTYPE_I8, 3, 6).unwrap()[1].as_ref(), [3, 4, 5]);
        assert_eq!(rows(TURBO_DTYPE_F32, 1, 8).unwrap()[1].as_ref(), [4, 5, 6, 7]);
        // One byte short, or one over, of two 2-byte rows of 12 bits.
        for len in [3, 5] {
            let e = rows(TURBO_DTYPE_U8, 12, len).unwrap_err();
            assert_eq!(e.code, TURBO_E_INTERNAL, "{len} bytes");
            assert!(e.message.contains(&format!("{len} bytes for 2 rows of 2")), "{}", e.message);
        }
        assert!(rows(TURBO_DTYPE_F32, 1, 7).is_err());
        assert!(rows(9, 1, 8).is_err());
    }

    #[test]
    fn row_token_counts_require_canonical_fields_and_matching_batch_len() {
        let row = |kept, seen, seen_known, truncated| turbo::turbo_row_tokens { kept, seen, seen_known, truncated };
        assert_eq!(input_tokens(&row(0, 0, 1, 0)).unwrap(), InputTokens { kept: 0, seen: Some(0), truncated: false });
        assert_eq!(input_tokens(&row(4, 4, 1, 0)).unwrap(), InputTokens { kept: 4, seen: Some(4), truncated: false });
        assert_eq!(input_tokens(&row(4, 20, 1, 1)).unwrap(), InputTokens { kept: 4, seen: Some(20), truncated: true });
        assert_eq!(input_tokens(&row(4, 0, 0, 1)).unwrap(), InputTokens { kept: 4, seen: None, truncated: true });
        let bad = [(4, 4, 2, 0), (4, 0, 0, 2), (4, 8, 1, 2), (4, 8, 0, 1), (4, 0, 0, 0)];
        let mismatch = [(4, 3, 1, 0), (5, 4, 1, 1), (4, 4, 1, 1), (4, 20, 1, 0)];
        for (k, s, sk, tr) in bad.into_iter().chain(mismatch) {
            let r = row(k, s, sk, tr);
            assert_eq!(input_tokens(&r).unwrap_err().code, TURBO_E_INTERNAL, "{r:?}");
            assert!(batch_input_tokens(&[row(4, 4, 1, 0), r], 2).is_err(), "{r:?}");
        }
        assert_eq!(batch_input_tokens(&[row(4, 4, 1, 0), row(4, 0, 0, 1)], 2).unwrap().len(), 2);
        for wrong in [0, 1, 3] {
            let e = batch_input_tokens(&vec![row(4, 4, 1, 0); wrong], 2).unwrap_err();
            assert_eq!(e.code, TURBO_E_INTERNAL);
            assert!(e.message.contains(&format!("{wrong} row token counts for 2 texts")), "{}", e.message);
        }
    }
}
