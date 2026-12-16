//! Serving `TASK_RERANK` bundles over KServe v2.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use turbo::{
    TURBO_DTYPE_F32, TURBO_PLACE_HOST, TURBO_PLACE_PINNED, TURBO_PLACE_SHARED, turbo_rerank_options, turbo_text,
    turbo_text_pair,
};

use crate::api::{Failure, Result, TURBO_E_CAPACITY, TURBO_E_INTERNAL, TURBO_E_INVALID_ARGUMENT};
use crate::deadline::Deadline;
use crate::infer::{EMPTY, bad, bad_shape, has_contents, kind, only, shape, split_bytes, view};
use crate::kserve::{Data, Vectors, result_parameters};
use crate::priority::{Held, check_before_exec};
use crate::proto::infer_parameter::ParameterChoice;
use crate::proto::model_infer_response::InferOutputTensor;
use crate::proto::result::InputTokens;
use crate::proto::{InferParameter, ModelInferRequest, ModelInferResponse};
use crate::results::{MAX_RERANK_ITEMS, f32s};
use crate::state::{Loaded, Served, Slot};
use crate::status::RERANK_OPTIONS;
use crate::stream::output::{input_tokens, read_output};

/// Executes a `TASK_RERANK` `ModelInfer` call.
pub(crate) fn infer_rerank(
    served: &Arc<Served>,
    loaded: &Arc<Loaded>,
    req: ModelInferRequest,
    held: Held,
    deadline: &Deadline,
    parent_span: Option<&crate::otel::SpanParent>,
) -> Result<ModelInferResponse> {
    let (pairs, opts) = rerank_request(&req)?;
    let max_batch = loaded.slots[0].info.max_batch as usize;
    if pairs.len() > max_batch {
        return Err(Failure::new(
            TURBO_E_CAPACITY,
            0,
            format!("batch of {} exceeds max_batch {max_batch}", pairs.len()),
        ));
    }

    let _docs = loaded.metrics.track_docs(pairs.len().max(1), Some(loaded.device_label));
    check_before_exec(deadline, &loaded.metrics)?;
    let slot = held.slot();
    let tok = parent_span.map(|p| p.child("tokenization"));
    slot.session.write_pairs(&pairs, &opts)?;
    let query = check_query_tokens(&slot.session.row_tokens(pairs.len())?, pairs.len())?;
    let tokens = pair_tokens(&slot.session.pair_tokens(pairs.len())?, pairs.len())?;
    drop(tok);
    check_before_exec(deadline, &loaded.metrics)?;
    let mut exec = parent_span.map(|p| p.child("device_execution"));
    if let Some(span) = &mut exec {
        span.attr_str("device.backend", loaded.device_label.backend);
        span.attr_str("device.name", loaded.device_label.device.to_string());
        span.attr_int("batch.size", pairs.len() as i64);
    }
    let result = slot.run(pairs.len())?;
    drop(exec);
    deadline.check_alive()?;
    let first = result.info()?;
    let data = match first.placement {
        TURBO_PLACE_HOST | TURBO_PLACE_PINNED | TURBO_PLACE_SHARED => {
            let buffer = result.buffer()?;
            let ptr = buffer.host_ptr()?;
            Data::Mapped { ptr, len: first.bytes as usize, _buffer: buffer }
        }
        _ => Data::Read(result.read(first.bytes)?),
    };
    let info = result.info()?;
    let vectors = Vectors { data, _result: result, _held: held };
    let enc = parent_span.map(|p| p.child("result_encoding"));
    let out = scores_response(served, loaded, req.id, &info, &query, tokens, Bytes::from_owner(vectors));
    drop(enc);
    out
}

/// What a rerank request asks for: its requested output checked, its
/// pairs pointing into the request, and its options.
pub(crate) fn rerank_request(req: &ModelInferRequest) -> Result<(Vec<turbo_text_pair>, turbo_rerank_options)> {
    for o in &req.outputs {
        if o.name != "scores" {
            return Err(bad(format!("requested output `{}`: the rerank model's output is `scores`", o.name)));
        }
        if !o.parameters.is_empty() {
            return Err(bad(format!("requested output `{}` has parameters; none are defined", o.name)));
        }
    }
    if req.outputs.len() > 1 {
        return Err(bad("requested output is named more than once"));
    }
    Ok((rerank_pairs(req)?, rerank_options(&req.parameters)?))
}

/// A rerank answer: `data` holds `info.batch` rows of scores, `query`
/// each pair's query token counts, and `tokens` the sum of the pairs'
/// `turbo_session_pair_tokens`, answered as `input_tokens`.
pub(crate) fn scores_response(
    served: &Served,
    loaded: &Loaded,
    id: String,
    info: &turbo::turbo_result_info,
    query: &[InputTokens],
    tokens: u64,
    data: Bytes,
) -> Result<ModelInferResponse> {
    let dt = crate::kserve::respond::datatype_of(info)?;
    let mut parameters = result_parameters(info);
    query_parameters(query, &mut parameters);
    parameters.insert("input_tokens".into(), crate::kserve::int(tokens));
    Ok(ModelInferResponse {
        model_name: served.name.clone(),
        model_version: loaded.revision.clone(),
        id,
        parameters,
        outputs: vec![InferOutputTensor {
            name: "scores".to_string(),
            datatype: dt.to_string(),
            shape: vec![info.batch as i64, info.dim as i64],
            parameters: HashMap::new(),
            contents: None,
        }],
        raw_output_contents: vec![data],
    })
}

/// Validates that `turbo_session_row_tokens` returned one canonical query-count
/// row per scored pair.
pub(crate) fn check_query_tokens(rows: &[turbo::turbo_row_tokens], pairs_len: usize) -> Result<Vec<InputTokens>> {
    if rows.len() != pairs_len {
        return Err(Failure::new(
            TURBO_E_INTERNAL,
            0,
            format!("rerank write returned {} query token counts for {pairs_len} pairs", rows.len()),
        ));
    }
    if rows.is_empty() {
        return Err(Failure::new(TURBO_E_INTERNAL, 0, "rerank write returned no query token counts".to_string()));
    }
    rows.iter().map(input_tokens).collect()
}

/// Request-level query counts. Pairs may carry different queries, so
/// `query_tokens` and `query_tokens_seen` are sent only when every pair's
/// query came to the same counts; `truncated_query` is true when any
/// pair's query was cut.
fn query_parameters(tokens: &[InputTokens], parameters: &mut HashMap<String, InferParameter>) {
    let first = (tokens[0].kept, tokens[0].seen);
    if tokens.iter().all(|t| (t.kept, t.seen) == first) {
        parameters.insert("query_tokens".into(), crate::kserve::int(first.0 as u64));
        if let Some(seen) = first.1 {
            parameters.insert("query_tokens_seen".into(), crate::kserve::int(seen as u64));
        }
    }
    let truncated = tokens.iter().any(|t| t.truncated);
    parameters.insert(
        "truncated_query".into(),
        InferParameter { parameter_choice: Some(ParameterChoice::BoolParam(truncated)) },
    );
}

fn rerank_pairs(req: &ModelInferRequest) -> Result<Vec<turbo_text_pair>> {
    for i in &req.inputs {
        if !i.parameters.is_empty() {
            return Err(bad(format!("input `{}` has parameters; none are defined", i.name)));
        }
        if i.datatype != "BYTES" {
            return Err(bad(format!("input `{}` is {}; it takes BYTES", i.name, i.datatype)));
        }
    }
    let find = |name: &str| -> Result<Option<usize>> {
        let mut at = req.inputs.iter().enumerate().filter(|(_, i)| i.name == name).map(|(k, _)| k);
        let first = at.next();
        if at.next().is_some() {
            return Err(bad(format!("input `{name}` is given more than once")));
        }
        Ok(first)
    };
    for i in &req.inputs {
        if !matches!(i.name.as_str(), "query" | "passages" | "passage" | "pairs") {
            return Err(bad(format!(
                "input `{}`: rerank inputs are `query` + `passages` (or `passage`), or `pairs`",
                i.name
            )));
        }
    }
    let (query, passages, passage, pairs) = (find("query")?, find("passages")?, find("passage")?, find("pairs")?);
    let pass_idx = match (passages, passage) {
        (Some(_), Some(_)) => return Err(bad("give `passages` or `passage`, not both")),
        (Some(k), None) | (None, Some(k)) => Some(k),
        (None, None) => None,
    };

    let raw = !req.raw_input_contents.is_empty();
    if raw && req.inputs.iter().filter_map(|i| i.contents.as_ref()).any(has_contents) {
        return Err(bad("the request has both raw_input_contents and typed contents"));
    }
    if raw && req.raw_input_contents.len() != req.inputs.len() {
        return Err(bad(format!(
            "{} raw_input_contents entries for {} inputs",
            req.raw_input_contents.len(),
            req.inputs.len()
        )));
    }
    let extract = |k: usize| -> Result<Vec<turbo_text>> {
        if raw {
            split_bytes(&req.raw_input_contents[k])
        } else {
            let c = req.inputs[k].contents.as_ref().unwrap_or(&EMPTY);
            only(&req.inputs[k], c, "bytes_contents")?;
            Ok(c.bytes_contents.iter().map(|b| view(b)).collect())
        }
    };

    match (query, pass_idx, pairs) {
        (None, None, Some(k)) => {
            let ext = shape(&req.inputs[k], 2)?;
            if ext[1] != 2 {
                return Err(bad_shape(format!("input `pairs` has shape {:?}; second dimension must be 2", ext)));
            }
            let batch = ext[0] as usize;
            let views = extract(k)?;
            if views.len() != batch * 2 {
                return Err(bad_shape(format!(
                    "input `pairs` is shaped [{batch}, 2] and has {} elements",
                    views.len()
                )));
            }
            Ok(views.as_chunks::<2>().0.iter().map(|&[query, passage]| turbo_text_pair { query, passage }).collect())
        }
        (Some(qk), Some(pk), None) => {
            let q_ext = shape(&req.inputs[qk], 1)?;
            let p_ext = shape(&req.inputs[pk], 1)?;
            let q_views = extract(qk)?;
            let p_views = extract(pk)?;
            if q_views.len() != q_ext[0] as usize {
                return Err(bad_shape(format!(
                    "input `query` is shaped [{}] and has {} elements",
                    q_ext[0],
                    q_views.len()
                )));
            }
            if p_views.len() != p_ext[0] as usize {
                return Err(bad_shape(format!(
                    "input `{}` is shaped [{}] and has {} elements",
                    req.inputs[pk].name,
                    p_ext[0],
                    p_views.len()
                )));
            }
            if q_views.len() == p_views.len() {
                Ok(q_views
                    .into_iter()
                    .zip(p_views)
                    .map(|(query, passage)| turbo_text_pair { query, passage })
                    .collect())
            } else if q_views.len() == 1 && !p_views.is_empty() {
                let query = q_views[0];
                Ok(p_views.into_iter().map(|passage| turbo_text_pair { query, passage }).collect())
            } else {
                Err(bad_shape(format!(
                    "input `query` has {} rows and `{}` has {}; `query` must have 1 row or match passages",
                    q_views.len(),
                    req.inputs[pk].name,
                    p_views.len()
                )))
            }
        }
        _ => Err(bad("rerank request requires `query` + `passages` (or `passage`), or `pairs` alone")),
    }
}

pub fn rerank_options(params: &HashMap<String, InferParameter>) -> Result<turbo_rerank_options> {
    let mut unknown: Vec<&String> = params.keys().filter(|k| !RERANK_OPTIONS.contains(&k.as_str())).collect();
    unknown.sort();
    if let Some(name) = unknown.first() {
        return Err(bad(format!("parameter `{name}` is not a field of turbo_rerank_options")));
    }
    let mut v = [0u32; 3];
    for (k, name) in RERANK_OPTIONS.iter().enumerate() {
        let Some(p) = params.get(*name) else { continue };
        let field = k as u32 + 1;
        match p.parameter_choice.as_ref() {
            Some(ParameterChoice::Int64Param(n)) => {
                v[k] = u32::try_from(*n).map_err(|_| {
                    Failure::new(
                        TURBO_E_INVALID_ARGUMENT,
                        field,
                        format!("parameter {name}: {n} is outside 0 to 4294967295"),
                    )
                })?;
            }
            other => {
                return Err(Failure::new(
                    TURBO_E_INVALID_ARGUMENT,
                    field,
                    format!("parameter {name} takes an int64_param, not {}", kind(other)),
                ));
            }
        }
    }
    Ok(turbo_rerank_options {
        struct_size: size_of::<turbo_rerank_options>() as u32,
        query_tokens: v[0],
        max_tokens: v[1],
        stride: v[2],
    })
}

/// What [`score_rerank_batches`] answers.
pub(crate) struct Scored {
    /// One raw logit per candidate, in input order.
    pub(crate) logits: Vec<f32>,
    /// The tokens the pairs gave the rerank model: every window of every
    /// pair, special tokens and the query once per window
    /// (turbo_session_pair_tokens, #3693).
    pub(crate) tokens: u64,
}

/// Scores `(query, passage)` pairs across `max_batch`-sized chunks on `slot`,
/// checking `deadline` before each write and run, counting each run in
/// `runs` (the server's model executions), and returning one raw logit
/// per candidate in input order (`#2609`), with the tokens the writes
/// counted.
pub(crate) fn score_rerank_batches<P: AsRef<str>>(
    runs: &std::sync::atomic::AtomicU64,
    loaded: &Loaded,
    slot: &Slot,
    query: &str,
    passages: &[P],
    opts: &turbo_rerank_options,
    deadline: &Deadline,
) -> Result<Scored> {
    let max_batch = (slot.info.max_batch as usize).max(1);
    if max_batch > MAX_RERANK_ITEMS as usize {
        return Err(Failure::new(TURBO_E_CAPACITY, 0, "invalid session max_batch"));
    }
    let q_view = turbo_text { ptr: query.as_ptr().cast(), len: query.len() as u64 };
    let mut logits = Vec::with_capacity(passages.len());
    let mut tokens = 0u64;
    for chunk in passages.chunks(max_batch) {
        check_before_exec(deadline, &loaded.metrics)?;
        let pairs: Vec<turbo_text_pair> = chunk
            .iter()
            .map(|p| {
                let text = p.as_ref();
                turbo_text_pair {
                    query: q_view,
                    passage: turbo_text { ptr: text.as_ptr().cast(), len: text.len() as u64 },
                }
            })
            .collect();
        slot.session.write_pairs(&pairs, opts)?;
        tokens = tokens
            .checked_add(pair_tokens(&slot.session.pair_tokens(pairs.len())?, pairs.len())?)
            .ok_or_else(|| Failure::new(TURBO_E_INTERNAL, 0, "rerank token total overflows".to_string()))?;
        check_before_exec(deadline, &loaded.metrics)?;
        runs.fetch_add(1, Ordering::Relaxed);
        let output = slot.run(pairs.len())?;
        let (dim, dtype, bytes) = read_output(&output, pairs.len())?;
        drop(output);
        if dtype != TURBO_DTYPE_F32 || (dim != 1 && dim != 2) {
            return Err(Failure::new(
                TURBO_E_INTERNAL,
                0,
                format!("unexpected rerank output shape: dim={dim}, dtype={dtype}"),
            ));
        }
        let vals = f32s(&bytes);
        if dim == 1 {
            logits.extend_from_slice(&vals);
        } else {
            for &[neg, pos] in vals.as_chunks::<2>().0 {
                logits.push(pos - neg);
            }
        }
    }
    Ok(Scored { logits, tokens })
}

/// The sum of one write's per-pair counts, which must be one per pair.
pub(crate) fn pair_tokens(counts: &[u64], pairs_len: usize) -> Result<u64> {
    if counts.len() != pairs_len {
        return Err(Failure::new(
            TURBO_E_INTERNAL,
            0,
            format!("rerank write returned {} pair token counts for {pairs_len} pairs", counts.len()),
        ));
    }
    counts
        .iter()
        .try_fold(0u64, |sum, &n| sum.checked_add(n))
        .ok_or_else(|| Failure::new(TURBO_E_INTERNAL, 0, "rerank pair token counts overflow".to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(kept: u32, seen: u32, seen_known: u32, truncated: u32) -> turbo::turbo_row_tokens {
        turbo::turbo_row_tokens { kept, seen, seen_known, truncated }
    }

    #[test]
    fn check_query_tokens_enforces_pair_count_and_canonical_rows() {
        let e = check_query_tokens(&[], 0).unwrap_err();
        assert_eq!(e.code, TURBO_E_INTERNAL);
        assert!(e.message.contains("no query token counts"), "{}", e.message);

        for got in [0, 1, 3] {
            let e = check_query_tokens(&vec![row(4, 4, 1, 0); got], 2).unwrap_err();
            assert_eq!(e.code, TURBO_E_INTERNAL);
            assert!(e.message.contains(&format!("{got} query token counts for 2 pairs")), "{}", e.message);
        }

        for bad in [
            row(4, 4, 2, 0),
            row(4, 0, 0, 2),
            row(4, 8, 0, 1),
            row(4, 0, 0, 0),
            row(4, 3, 1, 0),
            row(4, 4, 1, 1),
            row(4, 20, 1, 0),
        ] {
            let e = check_query_tokens(&[row(4, 4, 1, 0), bad], 2).unwrap_err();
            assert_eq!(e.code, TURBO_E_INTERNAL, "{bad:?}");
        }

        let ok = check_query_tokens(&[row(4, 4, 1, 0), row(4, 20, 1, 1)], 2).unwrap();
        assert_eq!(
            ok,
            [
                InputTokens { kept: 4, seen: Some(4), truncated: false },
                InputTokens { kept: 4, seen: Some(20), truncated: true },
            ]
        );
    }

    #[test]
    fn pair_tokens_take_one_count_per_pair_and_sum_them() {
        assert_eq!(pair_tokens(&[8, 57], 2).unwrap(), 65);
        let e = pair_tokens(&[u64::MAX, 1], 2).unwrap_err();
        assert_eq!(e.code, TURBO_E_INTERNAL, "an overflowing sum is refused, never saturated");
        for got in [0, 1, 3] {
            let e = pair_tokens(&vec![8; got], 2).unwrap_err();
            assert_eq!(e.code, TURBO_E_INTERNAL);
            assert!(e.message.contains(&format!("{got} pair token counts for 2 pairs")), "{}", e.message);
        }
    }

    #[test]
    fn query_parameters_emit_totals_only_when_every_pair_agrees() {
        let run = |rows: &[turbo::turbo_row_tokens]| {
            let tokens = check_query_tokens(rows, rows.len()).unwrap();
            let mut params = HashMap::new();
            query_parameters(&tokens, &mut params);
            params
        };
        let int = |n| InferParameter { parameter_choice: Some(ParameterChoice::Int64Param(n)) };
        let flag = |b| InferParameter { parameter_choice: Some(ParameterChoice::BoolParam(b)) };

        let known = run(&[row(4, 4, 1, 0), row(4, 4, 1, 0)]);
        assert_eq!(known.get("query_tokens"), Some(&int(4)));
        assert_eq!(known.get("query_tokens_seen"), Some(&int(4)));
        assert_eq!(known.get("truncated_query"), Some(&flag(false)));

        let unknown_seen = run(&[row(4, 0, 0, 1), row(4, 0, 0, 1)]);
        assert_eq!(unknown_seen.get("query_tokens"), Some(&int(4)));
        assert!(!unknown_seen.contains_key("query_tokens_seen"));
        assert_eq!(unknown_seen.get("truncated_query"), Some(&flag(true)));

        let diff_kept = run(&[row(3, 3, 1, 0), row(4, 4, 1, 0)]);
        assert!(!diff_kept.contains_key("query_tokens"));
        assert!(!diff_kept.contains_key("query_tokens_seen"));
        assert_eq!(diff_kept.get("truncated_query"), Some(&flag(false)));

        for mixed_seen in [[row(4, 4, 1, 0), row(4, 10, 1, 1)], [row(4, 0, 0, 1), row(4, 10, 1, 1)]] {
            let got = run(&mixed_seen);
            assert!(!got.contains_key("query_tokens"), "{mixed_seen:?}");
            assert!(!got.contains_key("query_tokens_seen"), "{mixed_seen:?}");
            assert_eq!(got.get("truncated_query"), Some(&flag(true)), "{mixed_seen:?}");
        }
    }
}
