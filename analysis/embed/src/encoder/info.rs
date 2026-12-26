use turbo::backend::cstr as field;
use turbo::status::Error;
use turbo::*;
use turbo_analysis::Execution;

use super::default_ranges;

/// The device a model runs on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Device {
    /// The host's processors, through the cpu backend.
    Cpu,
    /// The first device the backend of this name lists: "cuda", "metal",
    /// "levelzero" and so on, as `turbo_device_info.backend` names it.
    Backend(String),
    /// A device by its index in the runtime's list.
    Index(u32),
    /// The device `turbo_runtime_select` picks for embedding, which is
    /// never a CPU.
    Select,
}

/// The session's precision tier, `TURBO_PRECISION_*`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Precision {
    Model,
    Fastest,
    Exact,
}

impl Precision {
    fn code(self) -> u32 {
        match self {
            Precision::Model => TURBO_PRECISION_MODEL,
            Precision::Fastest => TURBO_PRECISION_FASTEST,
            Precision::Exact => TURBO_PRECISION_EXACT,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Precision::Model => "model",
            Precision::Fastest => "fastest",
            Precision::Exact => "exact",
        }
    }
}

/// [`EncoderOptions::max_ranges`] for a caller that may put a range on
/// every token of a run: the session's rows times the tokens of a row,
/// whatever window the loaded artifact has.
pub const RANGE_PER_TOKEN: u32 = u32::MAX;

/// Where and how the model runs. A 0 is the default the field names.
#[derive(Clone, Debug)]
pub struct EncoderOptions {
    pub device: Device,
    pub precision: Precision,
    /// Rows per run; 0 is the model's max_batch.
    pub max_batch: u32,
    /// Tokens per row, special tokens included; 0 is the model's max_seq.
    pub max_seq: u32,
    /// Ranges per run; 0 is 16 per row, at most one per token, and
    /// [`RANGE_PER_TOKEN`] is one per token. The session holds memory for
    /// this many vectors.
    pub max_ranges: u32,
    /// The threads a CPU session computes on; 0 is the core's default
    /// (`TURBO_CPU_THREADS`, else one per processor). Another device
    /// takes 0 alone.
    pub cpu_threads: u32,
    /// Encoder layers from the end to tap on range writes (`run_ranges`):
    /// 0 or 1 for the final layer alone, or K to write `[K, ranges, dim]`.
    pub layers: u32,
}

impl Default for EncoderOptions {
    fn default() -> Self {
        EncoderOptions {
            device: Device::Cpu,
            precision: Precision::Model,
            max_batch: 0,
            max_seq: 0,
            max_ranges: 0,
            cpu_threads: 0,
            layers: 0,
        }
    }
}

/// Runtime-probed placement and session parameters read back from
/// `turbo_runtime_device_info` and `turbo_session_get_info` after load.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionPlacement {
    pub device_index: u32,
    pub backend: String,
    pub kind: u32,
    pub ordinal: u32,
    pub device_name: String,
    pub precision: u32,
    pub compute_dtype: u32,
    pub max_seq: u32,
}

/// What a session resolved its options to, and the model's facts the
/// annotator needs.
#[derive(Clone, Debug)]
pub struct EncoderInfo {
    /// Values per vector.
    pub dim: u32,
    pub max_batch: u32,
    /// Model/bundle declared `turbo_model_info.max_seq`.
    pub model_max_seq: u32,
    /// Session `turbo_session_info.max_seq`.
    pub max_seq: u32,
    pub max_ranges: u32,
    /// The bundle's pooling, `TURBO_POOLING_*`.
    pub pooling: u32,
    /// Whether the bundle normalizes its vectors to unit length.
    pub l2: bool,
    /// The dtype the session computes in, `TURBO_DTYPE_*`.
    pub compute_dtype: u32,
    /// Backend, device and precision, for provenance. The precision is
    /// the dtype the session computes in, then the tier asked for:
    /// "f32 (model)", "f16 (fastest)".
    pub execution: Execution,
    /// Exact runtime and session placement read back after session creation.
    pub placement: SessionPlacement,
}

pub(super) fn dtype_name(dtype: u32) -> String {
    match dtype {
        TURBO_DTYPE_F32 => "f32".into(),
        TURBO_DTYPE_F16 => "f16".into(),
        TURBO_DTYPE_BF16 => "bf16".into(),
        TURBO_DTYPE_I8 => "i8".into(),
        TURBO_DTYPE_F64 => "f64".into(),
        d => format!("dtype {d}"),
    }
}

pub(super) fn session_desc_for(m: &turbo_model_info, o: &EncoderOptions) -> Result<(u32, turbo_session_desc), Error> {
    if m.task != TURBO_TASK_EMBED {
        return Err(Error::new(turbo::status::UNSUPPORTED_TASK, "embedding Encoder requires TASK_EMBED"));
    }
    let max_batch = if o.max_batch == 0 { m.max_batch } else { o.max_batch };
    let max_seq = if o.max_seq == 0 { m.max_seq } else { o.max_seq };
    let max_ranges = match o.max_ranges {
        0 => default_ranges(max_batch, max_seq).saturating_mul(o.layers.max(1)).min(max_batch.saturating_mul(max_seq)),
        RANGE_PER_TOKEN => max_batch.saturating_mul(max_seq),
        n => n,
    };
    let desc = turbo_session_desc {
        struct_size: size_of::<turbo_session_desc>() as u32,
        max_batch,
        max_seq,
        precision: o.precision.code(),
        tuning: TURBO_AUTOTUNE_RUNTIME,
        tuning_budget_ms: 0,
        cpu_threads: o.cpu_threads,
        max_ranges,
    };
    Ok((max_ranges, desc))
}

pub(super) fn build_encoder_info(
    m: &turbo_model_info,
    s: &turbo_session_info,
    device_index: u32,
    device: &turbo_device_info,
    max_ranges: u32,
    precision: Precision,
) -> EncoderInfo {
    let backend = field(&device.backend);
    let device_name = field(&device.name);
    EncoderInfo {
        dim: m.dim,
        max_batch: s.max_batch,
        model_max_seq: m.max_seq,
        max_seq: s.max_seq,
        max_ranges,
        pooling: m.pooling,
        l2: m.normalize == TURBO_NORMALIZE_L2,
        compute_dtype: s.compute_dtype,
        execution: Execution {
            backend: backend.clone(),
            device: device_name.clone(),
            precision: format!("{} ({})", dtype_name(s.compute_dtype), precision.name()),
        },
        placement: SessionPlacement {
            device_index,
            backend,
            kind: device.kind,
            ordinal: device.ordinal,
            device_name,
            precision: s.precision,
            compute_dtype: s.compute_dtype,
            max_seq: s.max_seq,
        },
    }
}
