//! GLiNER2 `count_lstm_v2` query generator and factored `SpanMarkerV0` span
//! scorer on an accelerator [`Device`].

use super::Device;
use super::span_common::{LinearWeights, check_finite_slice, checked_add_i32, checked_mul_i32, to_i32};
#[cfg(any(feature = "cuda", feature = "levelzero"))]
use super::span_common::{split_two_columns, transpose_f32};
use crate::status::{Error, INVALID_SHAPE, Result, UNSUPPORTED};

const ATTENTION_HEADS: usize = 4;

/// Borrowed weights of one post-norm GLiNER2 query transformer layer.
#[derive(Clone, Copy, Debug)]
pub struct TransformerLayerWeights<'a> {
    pub in_proj: LinearWeights<'a>,
    pub out_proj: LinearWeights<'a>,
    pub linear1: LinearWeights<'a>,
    pub linear2: LinearWeights<'a>,
    pub norm1_weight: &'a [f32],
    pub norm1_bias: &'a [f32],
    pub norm2_weight: &'a [f32],
    pub norm2_bias: &'a [f32],
}

/// Complete borrowed weights for [`Gliner2Head::new`].
#[derive(Clone, Copy, Debug)]
pub struct Gliner2Weights<'a> {
    pub width: usize,
    pub max_width: usize,
    pub count_pred: [LinearWeights<'a>; 2],
    pub positions: &'a [f32],
    pub gru_ih: LinearWeights<'a>,
    pub gru_hh: LinearWeights<'a>,
    pub in_projector: LinearWeights<'a>,
    pub layers: [TransformerLayerWeights<'a>; 2],
    pub out_projector: [LinearWeights<'a>; 3],
    pub start: [LinearWeights<'a>; 2],
    pub end: [LinearWeights<'a>; 2],
    pub span_first: LinearWeights<'a>,
    pub span_last: LinearWeights<'a>,
}

/// One span task's marker rows for [`Gliner2Head::run`]: `[P]` (`[width]`) and
/// `n_fields` field markers (`[n_fields * width]`), capped at `max_instances`
/// (`1` for entity tasks, `usize::MAX` for multi-instance relations/records).
#[derive(Clone, Copy, Debug)]
pub struct TaskSpec<'a> {
    pub p_row: &'a [f32],
    pub fields: &'a [f32],
    pub n_fields: usize,
    pub max_instances: usize,
}

/// Device-computed instance count and `[instances][n_fields][n_words][max_width]`
/// span logits for one [`TaskSpec`].
#[derive(Clone, Debug, PartialEq)]
pub struct TaskOutput {
    pub count: usize,
    pub instances: usize,
    pub logits: Vec<f32>,
}

#[cfg(any(feature = "cuda", feature = "levelzero"))]
enum Inner {
    #[cfg(feature = "cuda")]
    Cuda(super::cuda_gliner2::Gliner2Head),
    #[cfg(feature = "levelzero")]
    LevelZero(Box<crate::levelzero::heads::gliner2::Gliner2Head>),
}

/// Validated GLiNER2 head pipeline placed on a GPU [`Device`].
pub struct Gliner2Head {
    device: Device,
    width: usize,
    max_width: usize,
    max_pos: usize,
    #[cfg(any(feature = "cuda", feature = "levelzero"))]
    inner: Inner,
}

/// Reusable device stream/queue state and scratch storage across calls.
#[derive(Default)]
pub struct Work {
    #[cfg(feature = "cuda")]
    cuda: super::cuda_gliner2::Work,
    #[cfg(feature = "levelzero")]
    levelzero: crate::levelzero::heads::gliner2::Work,
    #[cfg(any(feature = "cuda", feature = "levelzero"))]
    p_rows: Vec<f32>,
    #[cfg(any(feature = "cuda", feature = "levelzero"))]
    field_rows: Vec<f32>,
    #[cfg(any(feature = "cuda", feature = "levelzero"))]
    field_counts: Vec<i32>,
    #[cfg(any(feature = "cuda", feature = "levelzero"))]
    instance_caps: Vec<i32>,
    #[cfg(any(feature = "cuda", feature = "levelzero"))]
    counts: Vec<i32>,
    #[cfg(any(feature = "cuda", feature = "levelzero"))]
    instances: Vec<i32>,
    #[cfg(any(feature = "cuda", feature = "levelzero"))]
    logits: Vec<f32>,
}

impl Gliner2Weights<'_> {
    fn validate(&self) -> Result<usize> {
        let (d, w) = (self.width, self.max_width);
        if d == 0 || d > 6144 || w == 0 {
            return Err(Error::new(INVALID_SHAPE, format!("gliner2 head: invalid width={d} max_width={w}")));
        }
        let _ = to_i32("gliner2", "width", d)?;
        let _ = to_i32("gliner2", "max_width", w)?;
        if self.positions.is_empty() || !self.positions.len().is_multiple_of(d) {
            return Err(Error::new(INVALID_SHAPE, "gliner2 head: positions must be non-empty rows of width"));
        }
        let max_pos = self.positions.len() / d;
        let _ = to_i32("gliner2", "max_pos", max_pos)?;
        let _ = checked_mul_i32("gliner2", "max_pos * 3 * width", max_pos, 3 * d)?;
        check_finite_slice("gliner2 positions", self.positions)?;
        self.count_pred[0].validate("gliner2 count_pred.0", None, Some(d))?;
        self.count_pred[1].validate("gliner2 count_pred.2", None, Some(self.count_pred[0].out_dim))?;
        self.gru_ih.validate("gliner2 gru_ih", Some(3 * d), Some(d))?;
        self.gru_hh.validate("gliner2 gru_hh", Some(3 * d), Some(d))?;
        self.in_projector.validate("gliner2 in_projector", None, Some(d))?;
        let m = self.in_projector.out_dim;
        if !m.is_multiple_of(ATTENTION_HEADS) {
            return Err(Error::new(INVALID_SHAPE, "gliner2 head: transformer width not divisible by 4 heads"));
        }
        let _ = checked_mul_i32("gliner2", "3 * tr_width", 3, m)?;
        let _ = checked_add_i32("gliner2", "tr_width + width", m, d)?;
        let ffn = self.layers[0].linear1.out_dim;
        for (i, l) in self.layers.iter().enumerate() {
            l.in_proj.validate(&format!("gliner2 layer {i} in_proj"), Some(3 * m), Some(m))?;
            l.out_proj.validate(&format!("gliner2 layer {i} out_proj"), Some(m), Some(m))?;
            l.linear1.validate(&format!("gliner2 layer {i} linear1"), Some(ffn), Some(m))?;
            l.linear2.validate(&format!("gliner2 layer {i} linear2"), Some(m), Some(ffn))?;
            for (n_w, n_b) in [(l.norm1_weight, l.norm1_bias), (l.norm2_weight, l.norm2_bias)] {
                if n_w.len() != m || n_b.len() != m {
                    return Err(Error::new(INVALID_SHAPE, "gliner2 head: LayerNorm width mismatch"));
                }
                check_finite_slice("gliner2 norm", n_w)?;
                check_finite_slice("gliner2 norm", n_b)?;
            }
        }
        self.out_projector[0].validate("gliner2 out_projector.0", None, Some(m + d))?;
        self.out_projector[1].validate("gliner2 out_projector.2", None, Some(self.out_projector[0].out_dim))?;
        self.out_projector[2].validate("gliner2 out_projector.4", Some(d), Some(self.out_projector[1].out_dim))?;
        for (name, mlp) in [("gliner2 start", &self.start), ("gliner2 end", &self.end)] {
            mlp[0].validate(name, None, Some(d))?;
            mlp[1].validate(name, Some(d), Some(mlp[0].out_dim))?;
        }
        self.span_first.validate("gliner2 span_first", None, Some(2 * d))?;
        self.span_last.validate("gliner2 span_last", Some(d), Some(self.span_first.out_dim))?;
        Ok(max_pos)
    }
}

#[cfg(any(feature = "cuda", feature = "levelzero"))]
fn preproject_positions(positions: &[f32], max_pos: usize, d: usize, gru_ih: &LinearWeights<'_>) -> Vec<f32> {
    let mut out = vec![0.0f32; max_pos * 3 * d];
    for t in 0..max_pos {
        let p = &positions[t * d..(t + 1) * d];
        for r in 0..3 * d {
            let w_row = &gru_ih.weight[r * d..(r + 1) * d];
            let sum: f64 = w_row.iter().zip(p).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
            out[t * 3 * d + r] = (sum + f64::from(gru_ih.bias[r])) as f32;
        }
    }
    out
}

impl Gliner2Head {
    /// Uploads `weights` onto `device` after validating shapes and finiteness.
    pub fn new(device: Device, weights: &Gliner2Weights<'_>) -> Result<Self> {
        let max_pos = weights.validate()?;
        let _ = max_pos;
        match device {
            #[cfg(feature = "cuda")]
            Device::Cuda(ordinal) => Self::new_cuda(device, ordinal, max_pos, weights),
            #[cfg(feature = "levelzero")]
            Device::LevelZero(ordinal) => Self::new_levelzero(device, ordinal, max_pos, weights),
            _ => Err(Error::new(UNSUPPORTED, format!("gliner2 head: device {device:?} is not supported"))),
        }
    }

    #[cfg(feature = "levelzero")]
    fn new_levelzero(device: Device, ordinal: u32, max_pos: usize, w: &Gliner2Weights<'_>) -> Result<Self> {
        let d = w.width;
        let pos_gi = preproject_positions(w.positions, max_pos, d, &w.gru_ih);
        let (fs_w, fe_w) = split_two_columns(w.span_first.weight, w.span_first.out_dim, d);
        let fold_w = transpose_f32(w.span_last.weight, d, w.span_first.out_dim);
        let lz =
            crate::levelzero::heads::gliner2::Gliner2Head::new(ordinal, max_pos, w, &pos_gi, &fs_w, &fe_w, &fold_w)?;
        Ok(Self { device, width: d, max_width: w.max_width, max_pos, inner: Inner::LevelZero(Box::new(lz)) })
    }

    #[cfg(feature = "cuda")]
    fn new_cuda(device: Device, ordinal: u32, max_pos: usize, w: &Gliner2Weights<'_>) -> Result<Self> {
        use super::cuda_gliner2::{Gliner2Head as CudaHead, RawGliner2Desc, RawGliner2LayerDesc};
        use super::cuda_heads::to_i32;

        let d = w.width;
        let pos_gi = preproject_positions(w.positions, max_pos, d, &w.gru_ih);
        let (fs_w, fe_w) = split_two_columns(w.span_first.weight, w.span_first.out_dim, d);
        let fold_w = transpose_f32(w.span_last.weight, d, w.span_first.out_dim);
        let raw_layer = |l: &TransformerLayerWeights<'_>| RawGliner2LayerDesc {
            in_proj_w: l.in_proj.weight.as_ptr(),
            in_proj_b: l.in_proj.bias.as_ptr(),
            out_proj_w: l.out_proj.weight.as_ptr(),
            out_proj_b: l.out_proj.bias.as_ptr(),
            linear1_w: l.linear1.weight.as_ptr(),
            linear1_b: l.linear1.bias.as_ptr(),
            linear2_w: l.linear2.weight.as_ptr(),
            linear2_b: l.linear2.bias.as_ptr(),
            norm1_w: l.norm1_weight.as_ptr(),
            norm1_b: l.norm1_bias.as_ptr(),
            norm2_w: l.norm2_weight.as_ptr(),
            norm2_b: l.norm2_bias.as_ptr(),
        };

        let desc = RawGliner2Desc {
            count_w0: w.count_pred[0].weight.as_ptr(),
            count_b0: w.count_pred[0].bias.as_ptr(),
            count_w1: w.count_pred[1].weight.as_ptr(),
            count_b1: w.count_pred[1].bias.as_ptr(),
            pos_gi: pos_gi.as_ptr(),
            gru_hh_w: w.gru_hh.weight.as_ptr(),
            gru_hh_b: w.gru_hh.bias.as_ptr(),
            tr_in_w: w.in_projector.weight.as_ptr(),
            tr_in_b: w.in_projector.bias.as_ptr(),
            layers: [raw_layer(&w.layers[0]), raw_layer(&w.layers[1])],
            out_w0: w.out_projector[0].weight.as_ptr(),
            out_b0: w.out_projector[0].bias.as_ptr(),
            out_w1: w.out_projector[1].weight.as_ptr(),
            out_b1: w.out_projector[1].bias.as_ptr(),
            out_w2: w.out_projector[2].weight.as_ptr(),
            out_b2: w.out_projector[2].bias.as_ptr(),
            start_w0: w.start[0].weight.as_ptr(),
            start_b0: w.start[0].bias.as_ptr(),
            start_w1: w.start[1].weight.as_ptr(),
            start_b1: w.start[1].bias.as_ptr(),
            end_w0: w.end[0].weight.as_ptr(),
            end_b0: w.end[0].bias.as_ptr(),
            end_w1: w.end[1].weight.as_ptr(),
            end_b1: w.end[1].bias.as_ptr(),
            first_start_w: fs_w.as_ptr(),
            first_end_w: fe_w.as_ptr(),
            first_bias: w.span_first.bias.as_ptr(),
            fold_w: fold_w.as_ptr(),
            last_b: w.span_last.bias.as_ptr(),
            ordinal: 0,
            width: to_i32("gliner2", "width", d)?,
            max_width: to_i32("gliner2", "max_width", w.max_width)?,
            count_inter: to_i32("gliner2", "count_inter", w.count_pred[0].out_dim)?,
            count_classes: to_i32("gliner2", "count_classes", w.count_pred[1].out_dim)?,
            max_pos: to_i32("gliner2", "max_pos", max_pos)?,
            tr_width: to_i32("gliner2", "tr_width", w.in_projector.out_dim)?,
            tr_ffn: to_i32("gliner2", "tr_ffn", w.layers[0].linear1.out_dim)?,
            out_inter0: to_i32("gliner2", "out_inter0", w.out_projector[0].out_dim)?,
            out_inter1: to_i32("gliner2", "out_inter1", w.out_projector[1].out_dim)?,
            start_inter: to_i32("gliner2", "start_inter", w.start[0].out_dim)?,
            end_inter: to_i32("gliner2", "end_inter", w.end[0].out_dim)?,
            span_inter: to_i32("gliner2", "span_inter", w.span_first.out_dim)?,
        };
        let cuda = CudaHead::from_raw_desc(ordinal, desc)?;
        Ok(Self { device, width: d, max_width: w.max_width, max_pos, inner: Inner::Cuda(cuda) })
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn max_width(&self) -> usize {
        self.max_width
    }

    /// Runs `count_pred`, `count_lstm_v2` query generation, word boundary MLPs,
    /// and factored span scoring across all `tasks` in one batched device call.
    pub fn run(
        &self,
        words: &[f32],
        n_words: usize,
        tasks: &[TaskSpec<'_>],
        work: &mut Work,
    ) -> Result<Vec<TaskOutput>> {
        let checked = check_gliner2_run(self.width, self.max_width, self.max_pos, words, n_words, tasks)?;
        if tasks.is_empty() {
            return Ok(Vec::new());
        }
        #[cfg(any(feature = "cuda", feature = "levelzero"))]
        {
            work.p_rows.clear();
            work.field_rows.clear();
            work.field_counts.clear();
            work.instance_caps.clear();
            for t in tasks {
                work.p_rows.extend_from_slice(t.p_row);
                work.field_rows.extend_from_slice(t.fields);
                work.field_counts.push(to_i32("gliner2", "n_fields", t.n_fields)?);
                let cap = t.max_instances.min(self.max_pos);
                work.instance_caps.push(to_i32("gliner2", "max_instances", cap)?);
            }
            let (num_spans, max_floats) = (checked.num_spans, checked.max_floats);
            work.counts.resize(tasks.len(), 0);
            work.instances.resize(tasks.len(), 0);
            if work.logits.len() < max_floats {
                work.logits.resize(max_floats, 0.0);
            }
            match &self.inner {
                #[cfg(feature = "cuda")]
                Inner::Cuda(cuda) => cuda.run(
                    super::cuda_gliner2::RunReq {
                        words,
                        n_words,
                        total_fields: checked.total_fields,
                        max_queries: checked.max_queries,
                        p_rows: &work.p_rows,
                        field_rows: &work.field_rows,
                        task_field_counts: &work.field_counts,
                        task_instance_caps: &work.instance_caps,
                        out_counts: &mut work.counts,
                        out_instances: &mut work.instances,
                        out_logits: &mut work.logits[..max_floats],
                    },
                    &mut work.cuda,
                )?,
                #[cfg(feature = "levelzero")]
                Inner::LevelZero(lz) => lz.run(
                    crate::levelzero::heads::gliner2::RunReq {
                        words,
                        n_words,
                        total_fields: checked.total_fields,
                        p_rows: &work.p_rows,
                        field_rows: &work.field_rows,
                        task_field_counts: &work.field_counts,
                        task_instance_caps: &work.instance_caps,
                        out_counts: &mut work.counts,
                        out_instances: &mut work.instances,
                        out_logits: &mut work.logits[..max_floats],
                    },
                    &mut work.levelzero,
                )?,
            }

            let mut out = Vec::with_capacity(tasks.len());
            let mut cursor = 0usize;
            for (idx, t) in tasks.iter().enumerate() {
                let count = usize::try_from(work.counts[idx])
                    .map_err(|_| Error::new(INVALID_SHAPE, "gliner2 head: negative count"))?;
                let instances = usize::try_from(work.instances[idx])
                    .map_err(|_| Error::new(INVALID_SHAPE, "gliner2 head: negative instances"))?;
                let len = instances
                    .checked_mul(t.n_fields)
                    .and_then(|q| q.checked_mul(num_spans))
                    .ok_or_else(|| Error::new(INVALID_SHAPE, "gliner2 head: task output length overflows"))?;
                let logits = if len == 0 { Vec::new() } else { work.logits[cursor..cursor + len].to_vec() };
                cursor += len;
                out.push(TaskOutput { count, instances, logits });
            }
            Ok(out)
        }
        #[cfg(not(any(feature = "cuda", feature = "levelzero")))]
        {
            let CheckedGliner2Run { num_spans, total_fields, max_queries, max_floats } = checked;
            let _ = (num_spans, total_fields, max_queries, max_floats, work);
            unreachable!("no GPU Gliner2Head backend exists")
        }
    }
}

#[derive(Debug)]
struct CheckedGliner2Run {
    num_spans: usize,
    total_fields: usize,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    max_queries: usize,
    max_floats: usize,
}

fn check_gliner2_run(
    width: usize,
    max_width: usize,
    max_pos: usize,
    words: &[f32],
    n_words: usize,
    tasks: &[TaskSpec<'_>],
) -> Result<CheckedGliner2Run> {
    let _ = to_i32("gliner2", "words", n_words)?;
    let (num_spans, _) = checked_mul_i32("gliner2", "words * max_width", n_words, max_width)?;
    if Some(words.len()) != n_words.checked_mul(width) {
        return Err(Error::new(INVALID_SHAPE, "gliner2 head: words length does not match n_words * width"));
    }
    let _ = to_i32("gliner2", "tasks", tasks.len())?;
    let _ = tasks
        .len()
        .checked_mul(width)
        .ok_or_else(|| Error::new(INVALID_SHAPE, "gliner2 head: p_rows length overflows"))?;
    let (mut total_fields, mut max_queries) = (0usize, 0usize);
    for t in tasks {
        let _ = to_i32("gliner2", "n_fields", t.n_fields)?;
        if t.p_row.len() != width || Some(t.fields.len()) != t.n_fields.checked_mul(width) {
            return Err(Error::new(INVALID_SHAPE, "gliner2 head: task p_row or fields width mismatch"));
        }
        let cap = t.max_instances.min(max_pos);
        let _ = to_i32("gliner2", "max_instances", cap)?;
        (total_fields, _) = checked_add_i32("gliner2", "total_fields", total_fields, t.n_fields)?;
        let (task_q, _) = checked_mul_i32("gliner2", "task_queries", cap, t.n_fields)?;
        (max_queries, _) = checked_add_i32("gliner2", "max_queries", max_queries, task_q)?;
    }
    let _ = total_fields
        .checked_mul(width)
        .ok_or_else(|| Error::new(INVALID_SHAPE, "gliner2 head: field_rows length overflows"))?;
    let (max_floats, _) = checked_mul_i32("gliner2", "queries * spans", max_queries, num_spans)?;
    Ok(CheckedGliner2Run { num_spans, total_fields, max_queries, max_floats })
}

#[cfg(test)]
mod tests {
    use super::{TaskSpec, check_gliner2_run};
    use crate::status::INVALID_SHAPE;

    #[test]
    fn run_validation_rejects_span_field_and_query_overflows() {
        let words_30k = vec![0.0f32; 30_000];
        let zero_q_inst = [TaskSpec { p_row: &[0.0], fields: &[0.0], n_fields: 1, max_instances: 0 }];
        let zero_q_fields = [TaskSpec { p_row: &[0.0], fields: &[], n_fields: 0, max_instances: 4 }];
        for tasks in [&[][..], &zero_q_inst[..], &zero_q_fields[..]] {
            let err = check_gliner2_run(1, 100_000, 6, &words_30k, 30_000, tasks).unwrap_err();
            assert_eq!(err.code, INVALID_SHAPE, "n_words * max_width > i32::MAX: {err}");
        }

        let fields_30k = vec![0.0f32; 30_000];
        let over_q = [TaskSpec { p_row: &[0.0], fields: &fields_30k, n_fields: 30_000, max_instances: 100_000 }];
        assert_eq!(check_gliner2_run(1, 4, 100_000, &[], 0, &over_q).unwrap_err().code, INVALID_SHAPE);

        let two_half_q = [
            TaskSpec { p_row: &[0.0], fields: &fields_30k, n_fields: 30_000, max_instances: 50_000 },
            TaskSpec { p_row: &[0.0], fields: &fields_30k, n_fields: 30_000, max_instances: 50_000 },
        ];
        assert_eq!(check_gliner2_run(1, 4, 100_000, &[], 0, &two_half_q).unwrap_err().code, INVALID_SHAPE);

        let mul_overflow =
            [TaskSpec { p_row: &[0.0], fields: &fields_30k, n_fields: 30_000, max_instances: usize::MAX }];
        assert_eq!(check_gliner2_run(1, 4, usize::MAX, &[], 0, &mul_overflow).unwrap_err().code, INVALID_SHAPE);

        let shared_fields = vec![0.0f32; 32_000];
        let many_fields: Vec<TaskSpec<'_>> =
            vec![TaskSpec { p_row: &[0.0], fields: &shared_fields, n_fields: 32_000, max_instances: 0 }; 70_000];
        assert_eq!(check_gliner2_run(1, 4, 6, &[], 0, &many_fields).unwrap_err().code, INVALID_SHAPE);
    }
}
