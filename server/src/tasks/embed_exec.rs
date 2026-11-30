//! Slot range-pooling execution and post-processing helpers for
//! `ANALYZE_OUTPUT_SPARSE_TERMS` and `ANALYZE_OUTPUT_TOKEN_VECTORS` (`#917`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use turbo::device::mlm::MlmHead as DeviceMlmHead;
use turbo::head::ProjectionHead;
use turbo::sparse::{MaxLogPool, SparseTerm};
use turbo::{
    TURBO_DTYPE_F32, TURBO_NORMALIZE_L2, TURBO_NORMALIZE_NONE, TURBO_POOLING_MEAN, TURBO_TASK_EMBED,
    turbo_embed_options, turbo_text, turbo_token_range,
};
use turbo_analysis::{Ix, Span, View};
use turbo_analysis_embed::window::Placed;
use turbo_analysis_embed::{Rows, normalize};
use turbo_analysis_layers::{SparseTerms, Subwords};

use crate::api::{
    Failure, Result, TURBO_E_INTERNAL, TURBO_E_INVALID_STATE, TURBO_E_UNSUPPORTED, TURBO_E_UNSUPPORTED_OPTION,
};
use crate::deadline::Deadline;
use crate::priority::check_before_exec;
use crate::results::f32s;
use crate::state::{Held, Loaded, Slot, State};
use crate::stream::Shared;
use crate::stream::run::read_output;

impl Loaded {
    /// Lazily loads the companion tokenizer and optional MLM / projection heads
    /// when a structured `TASK_EMBED` output (`SparseTerms` or `TokenVectors`)
    /// is requested, so plain `AnalyzeVectors` never pays for or fails on
    /// companion head files.
    pub(crate) fn embed(&self) -> Result<&super::EmbedModel> {
        if self.task != TURBO_TASK_EMBED {
            return Err(Failure::new(TURBO_E_UNSUPPORTED_OPTION, 0, "the model has no embed companion"));
        }
        let prec = self.slots.first().map_or(0, |s| s.desc.precision);
        self.embed
            .get_or_init(|| super::EmbedModel::load(&self.bundle, &self.model_info, &self.device_info, prec))
            .as_ref()
            .map_err(Clone::clone)
    }
}

impl Held {
    /// Ensures this slot's session reserves `max_batch * max_seq` output rows
    /// for per-token structured outputs (`SparseTerms` or `TokenVectors`),
    /// upgrading the session on first structured use just as
    /// `Encoder::reserve_token_ranges` does.
    pub(crate) fn reserve_token_ranges(&self) -> Result<()> {
        let slot = self.slot();
        self.reserve_ranges_inner(slot.info.max_batch.saturating_mul(slot.info.max_seq), true)
    }

    /// Ensures this slot's session can accept `min_ranges` range vectors,
    /// upgrading once to `max_batch * max_seq` when larger than the current
    /// capacity.
    pub(crate) fn reserve_ranges(&self, min_ranges: u32) -> Result<()> {
        let slot = self.slot();
        if min_ranges <= slot.max_ranges() {
            return Ok(());
        }
        let target = slot.info.max_batch.saturating_mul(slot.info.max_seq).max(min_ranges);
        self.reserve_ranges_inner(target, false)
    }

    fn reserve_ranges_inner(&self, needed: u32, ignore_no_ranges: bool) -> Result<()> {
        let slot = self.slot();
        if slot.max_ranges() >= needed {
            return Ok(());
        }
        let mut desc = slot.desc;
        desc.max_ranges = needed;
        match self.loaded.model.session(&desc) {
            Ok(s) => {
                slot.session.replace(s);
                slot.max_ranges.store(needed, Ordering::Release);
                Ok(())
            }
            Err(f) if ignore_no_ranges && f.code == TURBO_E_UNSUPPORTED_OPTION && f.field == 7 => Ok(()),
            Err(f) => Err(f),
        }
    }
}

pub(crate) fn check_alive(dead: &AtomicBool) -> Result<()> {
    if dead.load(Ordering::Acquire) {
        return Err(Failure::new(TURBO_E_INVALID_STATE, 0, "the client cancelled the stream"));
    }
    Ok(())
}

pub(super) fn fill_sparse_terms(out: &mut SparseTerms<View>, sub: &Subwords, selected: &[SparseTerm]) {
    let mut spans: HashMap<i32, (Span, Vec<Span>)> = HashMap::new();
    for k in 0..sub.ids.len() {
        let s = sub.spans.get(Ix::new(k as u32));
        spans
            .entry(sub.ids[k])
            .and_modify(|(hull, occ)| {
                hull.start = hull.start.min(s.start);
                hull.end = hull.end.max(s.end);
                occ.push(s);
            })
            .or_insert((s, vec![s]));
    }
    for t in selected {
        match spans.get(&(t.term as i32)) {
            Some((hull, occ)) => {
                out.push(t.term, t.weight, Some(*hull));
                out.push_occurrences(occ);
            }
            None => {
                out.push(t.term, t.weight, None);
                out.push_occurrences(&[]);
            }
        }
    }
    out.unit();
}

pub(super) struct SparseRunBufs {
    pub(super) rows: Rows,
    pub(super) ranges: Vec<turbo_token_range>,
    pub(super) owners: Vec<(u32, u32)>,
    spans: Vec<(usize, usize)>,
    docs: Vec<usize>,
    states: Vec<f32>,
}

impl SparseRunBufs {
    pub(super) fn new(max_seq: u32, fill: i32) -> Self {
        Self {
            rows: Rows::new(max_seq, fill),
            ranges: Vec::new(),
            owners: Vec::new(),
            spans: Vec::new(),
            docs: Vec::new(),
            states: Vec::new(),
        }
    }

    pub(super) fn flush(
        &mut self,
        shared: &Shared,
        dead: &AtomicBool,
        slot: &Slot,
        mlm: &DeviceMlmHead,
        pools: &mut [Option<MaxLogPool>],
    ) -> Result<()> {
        if self.rows.is_empty() {
            return Ok(());
        }
        run_ranges_on_slot(shared, dead, slot, &self.rows, &self.ranges, mlm.hidden() as u32, &mut self.states)?;
        self.spans.clear();
        self.docs.clear();
        let mut at = 0usize;
        while at < self.owners.len() {
            let d = self.owners[at].0;
            let end = self.owners[at..].iter().position(|&(x, _)| x != d).map_or(self.owners.len(), |k| at + k);
            self.spans.push((at, end));
            self.docs.push(d as usize);
            at = end;
        }
        let mut refs: Vec<&mut MaxLogPool> = Vec::with_capacity(self.docs.len());
        let mut k = 0usize;
        for (d, entry) in pools.iter_mut().enumerate() {
            if k < self.docs.len() && self.docs[k] == d {
                refs.push(entry.as_mut().expect("a document with rows has a pool"));
                k += 1;
            }
        }
        debug_assert_eq!(k, self.docs.len());
        let mut work = slot.mlm_work.lock().unwrap_or_else(|e| e.into_inner());
        mlm.relu_peaks_into(&self.states, &self.spans, &mut refs, &mut work)
            .map_err(|e| Failure::new(e.code, e.field, e.message))?;
        drop(work);
        self.rows.clear();
        self.ranges.clear();
        self.owners.clear();
        Ok(())
    }
}

pub(super) struct TokenRunBufs {
    pub(super) rows: Rows,
    pub(super) ranges: Vec<turbo_token_range>,
    pub(super) targets: Vec<u32>,
    flat: Vec<f32>,
}

impl TokenRunBufs {
    pub(super) fn new(max_seq: u32, fill: i32) -> Self {
        Self { rows: Rows::new(max_seq, fill), ranges: Vec::new(), targets: Vec::new(), flat: Vec::new() }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn flush(
        &mut self,
        shared: &Shared,
        dead: &AtomicBool,
        slot: &Slot,
        hidden_dim: usize,
        out_dim: usize,
        projection: Option<&ProjectionHead>,
        l2: bool,
        placed: &[Placed],
        out: &mut [Vec<f32>],
    ) -> Result<()> {
        run_ranges_on_slot(shared, dead, slot, &self.rows, &self.ranges, hidden_dim as u32, &mut self.flat)?;
        for (v, &t) in self.flat.chunks_exact(hidden_dim).zip(self.targets.iter()) {
            let x = placed[t as usize];
            let idx = x.target.item as usize;
            let dst = &mut out[x.target.doc as usize][idx * out_dim..(idx + 1) * out_dim];
            if let Some(proj) = projection {
                proj.project_into(v, l2, dst).map_err(|e| Failure::new(e.code, e.field, e.message))?;
            } else {
                dst.copy_from_slice(&v[..out_dim]);
                if l2 {
                    normalize(dst);
                }
            }
        }
        self.rows.clear();
        self.ranges.clear();
        self.targets.clear();
        Ok(())
    }
}

pub(crate) fn run_ranges_on_slot(
    shared: &Shared,
    dead: &AtomicBool,
    slot: &Slot,
    rows: &Rows,
    ranges: &[turbo_token_range],
    dim: u32,
    out: &mut Vec<f32>,
) -> Result<()> {
    check_alive(dead)?;
    let opts = turbo_embed_options {
        struct_size: size_of::<turbo_embed_options>() as u32,
        truncate: 0,
        max_tokens: 0,
        prompt_role: 0,
        normalize: TURBO_NORMALIZE_NONE,
        pooling: TURBO_POOLING_MEAN,
        output_dim: 0,
        quantization: 0,
        int8_ranges: std::ptr::null(),
        layers: 0,
        layer_alone: 0,
    };
    slot.session.write_ranges(&rows.batch(), ranges, &opts).map_err(|f| {
        if f.code == TURBO_E_UNSUPPORTED && f.message.contains("does not offer embed_write_ranges") {
            let msg = format!("the backend does not offer range pooling (embed_write_ranges): {}", f.message);
            Failure::new(TURBO_E_UNSUPPORTED, f.field, msg)
        } else {
            f
        }
    })?;
    check_alive(dead)?;
    shared.metrics.record_batch_size(rows.len() as usize);
    shared.runs.fetch_add(1, Ordering::Relaxed);
    let result = slot.session.run()?;
    check_alive(dead)?;
    let info = result.info()?;
    if info.dtype != TURBO_DTYPE_F32 {
        return Err(Failure::new(TURBO_E_UNSUPPORTED_OPTION, 0, "range result is not f32"));
    }
    if info.batch != ranges.len() as u32 || info.dim != dim {
        let msg = format!("range result has [{}, {}], expected [{}, {dim}]", info.batch, info.dim, ranges.len());
        return Err(Failure::new(TURBO_E_INTERNAL, 0, msg));
    }
    let bytes = result.read(info.bytes)?;
    out.clear();
    out.reserve(ranges.len() * dim as usize);
    for chunk in bytes.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    Ok(())
}

/// Builds `turbo_embed_options` for query or document embedding into a target
/// vector space (`#2609`).
pub(crate) fn prompt_embed_options(
    prompt_role: u32,
    unit: bool,
    model_dim: u32,
    target_dim: u32,
) -> turbo_embed_options {
    turbo_embed_options {
        struct_size: size_of::<turbo_embed_options>() as u32,
        truncate: 0,
        max_tokens: 0,
        prompt_role,
        normalize: if unit { TURBO_NORMALIZE_L2 } else { TURBO_NORMALIZE_NONE },
        pooling: 0,
        output_dim: if target_dim != model_dim { target_dim } else { 0 },
        quantization: 0,
        int8_ranges: std::ptr::null(),
        layers: 0,
        layer_alone: 0,
    }
}

/// Embeds `texts` across `max_batch`-sized chunks on `slot`, checking `deadline`
/// before each write and run and returning one `f32` vector per input row.
pub(crate) fn embed_f32_batches<S: AsRef<str>>(
    state: &State,
    loaded: &Loaded,
    slot: &Slot,
    texts: &[S],
    opts: &turbo_embed_options,
    deadline: &Deadline,
) -> Result<Vec<Vec<f32>>> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    let max_batch = (slot.info.max_batch as usize).max(1);
    let mut out = Vec::with_capacity(texts.len());
    for batch in texts.chunks(max_batch) {
        check_before_exec(deadline, &loaded.metrics)?;
        let views: Vec<turbo_text> = batch
            .iter()
            .map(|t| {
                let s = t.as_ref();
                turbo_text { ptr: s.as_ptr().cast(), len: s.len() as u64 }
            })
            .collect();
        slot.session.write_text(&views, opts)?;
        check_before_exec(deadline, &loaded.metrics)?;
        loaded.metrics.record_batch_size(views.len());
        state.stream.runs.fetch_add(1, Ordering::Relaxed);
        let result = slot.session.run()?;
        let (dim, dtype, bytes) = read_output(&result, views.len())?;
        drop(result);
        let dim = dim as usize;
        if dtype != TURBO_DTYPE_F32 || dim == 0 || bytes.len() != views.len() * dim * 4 {
            return Err(Failure::new(
                TURBO_E_INTERNAL,
                0,
                format!("unexpected embed output shape: dim={dim}, dtype={dtype}, bytes={}", bytes.len()),
            ));
        }
        let flat = f32s(&bytes);
        out.extend(flat.chunks_exact(dim).map(<[f32]>::to_vec));
    }
    Ok(out)
}
