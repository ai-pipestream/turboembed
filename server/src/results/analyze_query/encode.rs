//! Query-prompted dense/Matryoshka + SPLADE sparse target execution for
//! `AnalyzeQuery` (`#2339`).

use std::sync::Arc;
use std::sync::atomic::Ordering;

use turbo::sparse::{SparseOptions as Cut, SparseTerm};
use turbo::{
    TURBO_DTYPE_F32, TURBO_NORMALIZE_L2, TURBO_NORMALIZE_MODEL, TURBO_NORMALIZE_NONE, TURBO_PROMPT_QUERY,
    TURBO_TASK_EMBED, turbo_embed_options, turbo_text,
};
use turbo_analysis::ModelRef;
use turbo_analysis_embed::{
    ImpactBits, ImpactQuantizer, VectorTier, build_tier_from_unnormalized, format_vocab_term_key,
    normalize_matryoshka_dims, validate_turboquant_options,
};
use turbo_query::OnePassQueryPlan;

use crate::api::{Failure, Result, TURBO_E_INTERNAL, TURBO_E_INVALID_ARGUMENT, TURBO_E_UNSUPPORTED_OPTION, field};
use crate::deadline::Deadline;
use crate::offsets::OffsetMode;
use crate::priority::{Priority, check_before_exec};
use crate::proto::result::analyze_stream_response::Outcome as ProtoOutcome;
use crate::proto::result::{
    QueryDenseResultProto, QueryDenseTargetProto, QuerySpladeResultProto, QuerySpladeTargetProto, QueryVectorSliceProto,
};
use crate::results::{f32_bytes, f32s, model_to_proto};
use crate::state::State;
use crate::stream::run::read_output;

/// Saturation ceiling (`w_max`) used when a SPLADE target asks for impacts
/// and leaves `impact_clip_max` at 0. Query impacts only score correctly
/// against document impacts quantized with the same bit width and `w_max`.
const DEFAULT_IMPACT_W_MAX: f32 = 6.0;

/// Quantizes the query's kept terms with the same [`ImpactQuantizer`] the
/// document side uses (`#2343`), so both sides share one scale and rounding
/// rule. Returns the impacts in the order of `term` and the certificate.
fn quantize_query_impacts(
    bits: ImpactBits,
    w_max: f32,
    term: &[u32],
    weight: &[f32],
) -> Result<(Vec<u32>, turbo_analysis_embed::ImpactErrorCertificate)> {
    let bad = |e: turbo::status::Error| Failure::new(TURBO_E_INVALID_ARGUMENT, 0, e.message);
    let quantizer = ImpactQuantizer::new(bits, w_max).map_err(bad)?;
    let terms: Vec<SparseTerm> = term.iter().zip(weight).map(|(&term, &weight)| SparseTerm { term, weight }).collect();
    let quantized = quantizer.quantize_query_terms(&terms, None).map_err(bad)?;
    let sorted = quantized.impacts();
    let impacts = term
        .iter()
        .map(|&id| {
            sorted.binary_search_by_key(&id, |&(tid, _)| tid).map(|at| u32::from(sorted[at].1)).map_err(|_| {
                Failure::new(TURBO_E_INTERNAL, 0, format!("SPLADE term {id} has no positive weight to quantize"))
            })
        })
        .collect::<Result<Vec<u32>>>()?;
    Ok((impacts, *quantized.certificate()))
}

fn default_query_opts(normalize: u32) -> turbo_embed_options {
    turbo_embed_options {
        struct_size: std::mem::size_of::<turbo_embed_options>() as u32,
        truncate: 0,
        max_tokens: 0,
        prompt_role: TURBO_PROMPT_QUERY,
        normalize,
        pooling: 0,
        output_dim: 0,
        quantization: 0,
        int8_ranges: std::ptr::null(),
        layers: 0,
        layer_alone: 0,
    }
}

pub(super) fn tier_to_slice_proto(tier: &VectorTier) -> QueryVectorSliceProto {
    QueryVectorSliceProto {
        dim: tier.dim,
        data: f32_bytes(&tier.data),
        inv_norm: tier.inv_norm.first().copied().unwrap_or(0.0),
        sha256: tier.row_sha256.first().map_or_else(|| tier.content_sha256.to_vec(), |d| d.to_vec()),
        turboquant_bits: u32::from(tier.turboquant_bits),
        turboquant_calibrate: tier.turboquant_calibrate,
        turboquant_codes: tier.turboquant_compact.clone(),
    }
}

/// Selects `turbo_embed_options.normalize` so the encoder emits unnormalized
/// vectors for [`build_tier_from_unnormalized`]: `TURBO_NORMALIZE_MODEL` (`0`)
/// when the bundle itself is unnormalized (avoiding requiring `options_honored`
/// bit 3), or `TURBO_NORMALIZE_NONE` without fallback when the bundle defaults
/// to L2 normalization.
fn dense_query_normalize_opt(model_normalize: u32) -> u32 {
    if model_normalize == TURBO_NORMALIZE_NONE { TURBO_NORMALIZE_MODEL } else { TURBO_NORMALIZE_NONE }
}

pub(super) fn write_dense_query_with<F>(model_normalize: u32, mut write: F) -> Result<()>
where
    F: FnMut(&turbo_embed_options) -> Result<()>,
{
    let opts = default_query_opts(dense_query_normalize_opt(model_normalize));
    write(&opts)
}

pub(super) async fn encode_dense_targets(
    state: &Arc<State>,
    targets: &[QueryDenseTargetProto],
    plan: &OnePassQueryPlan,
    priority: Priority,
    deadline: &Deadline,
) -> Result<Vec<QueryDenseResultProto>> {
    let mut out = Vec::with_capacity(targets.len());
    for t in targets {
        let model_name = t.model.trim();
        if model_name.is_empty() {
            return Err(Failure::new(TURBO_E_INVALID_ARGUMENT, 0, "dense_targets[].model must be non-empty"));
        }
        let (_, loaded) = state.ready(model_name, "")?;
        if loaded.task != TURBO_TASK_EMBED {
            return Err(Failure::new(
                TURBO_E_UNSUPPORTED_OPTION,
                0,
                format!("model {model_name} is not a TASK_EMBED bundle"),
            ));
        }
        let mi = loaded.model.info()?;
        let full_dim = mi.dim;
        let n_out = (mi.output_dims_count as usize).min(mi.output_dims.len());
        let declared_dims = &mi.output_dims[..n_out];
        let prefixes = normalize_matryoshka_dims("analyze_query", &t.matryoshka_dims, full_dim, declared_dims)
            .map_err(|e| Failure::new(TURBO_E_UNSUPPORTED_OPTION, 0, e.to_string()))?;
        let tq = match t.turboquant_bits {
            0 => {
                if t.turboquant_calibrate {
                    return Err(Failure::new(
                        TURBO_E_INVALID_ARGUMENT,
                        0,
                        "turboquant_calibrate requires turboquant_bits in 2..=4",
                    ));
                }
                None
            }
            2..=4 => Some((t.turboquant_bits as u8, t.turboquant_calibrate)),
            other => {
                return Err(Failure::new(
                    TURBO_E_UNSUPPORTED_OPTION,
                    0,
                    format!("turboquant_bits {other}: supported values are 0, 2, 3, or 4"),
                ));
            }
        };
        validate_turboquant_options("analyze_query", full_dim, tq)
            .map_err(|e| Failure::new(TURBO_E_UNSUPPORTED_OPTION, 0, e.to_string()))?;

        let text =
            if t.use_residual_text && !plan.free_text.is_empty() { plan.free_text.clone() } else { plan.query.clone() };
        let target_id = if t.target_id.is_empty() { model_name.to_owned() } else { t.target_id.clone() };
        let held = loaded.acquire_async(priority, deadline).await?;
        let state_c = Arc::clone(state);
        let deadline_c = deadline.clone();
        let res = tokio::task::spawn_blocking(move || {
            let slot = held.slot();
            let raw_text = [turbo_text { ptr: text.as_ptr().cast(), len: text.len() as u64 }];
            write_dense_query_with(mi.normalize, |opts| slot.session.write_text(&raw_text, opts))?;
            check_before_exec(&deadline_c, &loaded.metrics)?;
            state_c.stream.metrics.record_batch_size(1);
            state_c.stream.runs.fetch_add(1, Ordering::Relaxed);
            let result = slot.session.run()?;
            let (dim, dtype, bytes) = read_output(&result, 1)?;
            drop(result);
            drop(held);
            if dtype != TURBO_DTYPE_F32 || dim != full_dim || bytes.len() != full_dim as usize * 4 {
                return Err(Failure::new(
                    TURBO_E_INTERNAL,
                    0,
                    format!("unexpected dense query output shape: dim={dim}, dtype={dtype}, bytes={}", bytes.len()),
                ));
            }
            let raw_vec = f32s(&bytes);
            let empty: &[u32] = if raw_vec.iter().all(|&v| v == 0.0) { &[0] } else { &[] };
            let mref =
                ModelRef { id: field(&mi.model_id), revision: field(&mi.revision), sha256: field(&mi.manifest_sha256) };
            let l2 = mi.normalize == TURBO_NORMALIZE_L2;
            let full_tier = build_tier_from_unnormalized(
                "analyze_query",
                &mref,
                &raw_vec,
                full_dim as usize,
                full_dim,
                l2,
                empty,
                true,
                tq,
            )
            .map_err(|e| Failure::new(TURBO_E_INTERNAL, 0, e.to_string()))?;
            let mut matryoshka = Vec::with_capacity(prefixes.len());
            for m_dim in prefixes {
                let mtier = build_tier_from_unnormalized(
                    "analyze_query",
                    &mref,
                    &raw_vec,
                    full_dim as usize,
                    m_dim,
                    true,
                    empty,
                    true,
                    None,
                )
                .map_err(|e| Failure::new(TURBO_E_INTERNAL, 0, e.to_string()))?;
                matryoshka.push(tier_to_slice_proto(&mtier));
            }
            Ok(QueryDenseResultProto {
                target_id,
                model: Some(model_to_proto(&mref)),
                full: Some(tier_to_slice_proto(&full_tier)),
                matryoshka,
            })
        })
        .await
        .map_err(|e| Failure::new(TURBO_E_INTERNAL, 0, format!("encode_dense_targets task failed: {e}")))??;
        out.push(res);
    }
    Ok(out)
}

pub(super) async fn encode_splade_targets(
    state: &Arc<State>,
    targets: &[QuerySpladeTargetProto],
    plan: &OnePassQueryPlan,
    offsets: OffsetMode,
    priority: Priority,
    deadline: &Deadline,
) -> Result<Vec<QuerySpladeResultProto>> {
    let mut out = Vec::with_capacity(targets.len());
    for t in targets {
        let model_name = t.model.trim();
        if model_name.is_empty() {
            return Err(Failure::new(TURBO_E_INVALID_ARGUMENT, 0, "splade_targets[].model must be non-empty"));
        }
        let (_, loaded) = state.ready(model_name, "")?;
        let _ = loaded.embed()?;
        let bits = match t.impact_bits {
            0 => None,
            8 => Some(ImpactBits::U8),
            16 => Some(ImpactBits::U16),
            b => {
                return Err(Failure::new(
                    TURBO_E_INVALID_ARGUMENT,
                    0,
                    format!("splade_targets[].impact_bits {b}: must be 0, 8, or 16"),
                ));
            }
        };
        if bits.is_none() && t.impact_clip_max != 0.0 {
            return Err(Failure::new(
                TURBO_E_INVALID_ARGUMENT,
                0,
                "splade_targets[].impact_clip_max requires impact_bits to be 8 or 16",
            ));
        }
        let clip_max = if t.impact_clip_max == 0.0 {
            DEFAULT_IMPACT_W_MAX
        } else if !t.impact_clip_max.is_finite() || t.impact_clip_max <= 0.0 {
            return Err(Failure::new(
                TURBO_E_INVALID_ARGUMENT,
                0,
                format!("splade_targets[].impact_clip_max {}: must be finite and > 0", t.impact_clip_max),
            ));
        } else {
            t.impact_clip_max
        };
        let use_residual = t.use_residual_text && !plan.free_text.is_empty();
        let text = if use_residual { plan.free_text.clone() } else { plan.query.clone() };
        let run_offsets = if use_residual { OffsetMode::Utf8 } else { offsets };
        let target_id = if t.target_id.is_empty() { model_name.to_owned() } else { t.target_id.clone() };
        let (top_k, floor, emit_term_keys) = (t.top_k, t.floor, t.emit_term_keys);
        let held = loaded.acquire_async(priority, deadline).await?;
        let state_c = Arc::clone(state);
        let deadline_c = deadline.clone();
        let res = tokio::task::spawn_blocking(move || {
            let embed = loaded.embed()?;
            check_before_exec(&deadline_c, &loaded.metrics)?;
            held.reserve_token_ranges()?;
            let opts = default_query_opts(0);
            let cut = Cut { top_k, floor };
            let outcomes = embed.run_sparse_batch(
                &state_c.stream,
                deadline_c.cancel_flag(),
                held.slot(),
                &[text.as_str()],
                &opts,
                run_offsets,
                cut,
            )?;
            drop(held);
            let Some(ProtoOutcome::SparseTerms(st)) = outcomes.into_iter().next() else {
                return Err(Failure::new(TURBO_E_INTERNAL, 0, "expected SparseTerms outcome from SPLADE query batch"));
            };
            let (has_span, span_start, span_end) = if use_residual {
                (Vec::new(), Vec::new(), Vec::new())
            } else {
                (st.has_span, st.span_start, st.span_end)
            };
            let (impact_bits, impact, impact_scale, impact_clip_max, l1_rounding_bound, dot_slack_bound) =
                if let Some(b) = bits {
                    let (impacts, cert) = quantize_query_impacts(b, clip_max, &st.term, &st.weight)?;
                    let (l1, dot) = (f64::from(cert.l1_rounding_bound), f64::from(cert.dot_error_bound));
                    (b.bits(), impacts, cert.scale, cert.w_max, l1, dot)
                } else {
                    (0, Vec::new(), 0.0, 0.0, 0.0, 0.0)
                };
            let term_keys = if emit_term_keys {
                st.term.iter().map(|&id| format_vocab_term_key(id, Some(&embed.tokenizer))).collect()
            } else {
                Vec::new()
            };
            Ok(QuerySpladeResultProto {
                target_id,
                model: st.model,
                term_id: st.term,
                weight: st.weight,
                has_span,
                span_start,
                span_end,
                impact_bits,
                impact,
                impact_scale,
                impact_clip_max,
                l1_rounding_bound,
                dot_slack_bound,
                term_keys,
            })
        })
        .await
        .map_err(|e| Failure::new(TURBO_E_INTERNAL, 0, format!("encode_splade_targets task failed: {e}")))??;
        out.push(res);
    }
    Ok(out)
}
