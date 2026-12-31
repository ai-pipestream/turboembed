//! The core's runtime, model and session behind one small safe type,
//! driven through the C interface as any other caller drives it: rows of
//! token ids in, and a mean-pooled vector per range of their tokens out
//! (`turbo_embed_write_ranges`).

use std::path::Path;
use std::ptr;

use turbo::status::{
    BUNDLE_NO_ARTIFACT, DEVICE_NOT_FOUND, Error, INTERNAL, INVALID_ARGUMENT, UNSUPPORTED, UNSUPPORTED_OPTION,
};
use turbo::*;
use turbo_analysis::Execution;

mod failure;
mod info;
mod session_run;
#[cfg(feature = "_test-frames")]
pub mod test_frames;
pub use failure::{RunFailure, run_error};
pub use info::{Device, EncoderInfo, EncoderOptions, Precision, RANGE_PER_TOKEN, SessionPlacement};
use info::{build_encoder_info, dtype_name, session_desc_for};
pub use session_run::{Admitted, RunGate, SessionRun, SessionRunStatus, SessionRuns};

/// A borrowed `turbo_session` handle returned to its pool when dropped.
pub trait PooledSession {
    /// Raw session handle valid for the lifetime of this guard.
    fn as_ptr(&self) -> *mut turbo_session;

    /// A forward pass on this session has ended, and succeeded or not: with
    /// it a host can tell a device that no longer answers. Nothing by
    /// default.
    fn ran(&self, _ok: bool) {}
}

/// Source of pooled `turbo_session` handles on an already-loaded `turbo_model`.
pub trait SessionSource: Send + Sync {
    /// Acquires one session prepared to accept up to `min_ranges` ranges.
    fn acquire(&self, min_ranges: u32) -> Result<Box<dyn PooledSession + '_>, Error>;
}

/// The runtime, context and model that an opened encoder and its
/// [`siblings`](Encoder::sibling) run on, released once when the last of
/// them is dropped.
struct Loaded {
    rt: *mut turbo_runtime,
    ctx: *mut turbo_context,
    model: *mut turbo_model,
}

// SAFETY: the C interface lets the runtime, context and model be used
// from any thread and by several sessions at once; only a session has one
// owner at a time, and no session is held here.
unsafe impl Send for Loaded {}
unsafe impl Sync for Loaded {}

impl Drop for Loaded {
    fn drop(&mut self) {
        unsafe {
            turbo_model_release(self.model);
            turbo_context_release(self.ctx);
            turbo_runtime_release(self.rt);
        }
    }
}

/// A loaded model and one session on it, or a pooled session source over a
/// pre-loaded model. A session has one owner at a time, as the C interface
/// says; `&mut self` or the leased [`PooledSession`] holds it to that.
pub struct Encoder {
    rt: *mut turbo_runtime,
    ctx: *mut turbo_context,
    model: *mut turbo_model,
    session: *mut turbo_session,
    /// Set once the encoder is open: the model is then shared with its
    /// siblings and released by the last of them. While it is None the
    /// pointers above are this encoder's alone (a half-made encoder), or
    /// NULL (a pooled one).
    loaded: Option<std::sync::Arc<Loaded>>,
    pool: Option<std::sync::Arc<dyn SessionSource>>,
    info: EncoderInfo,
    device: turbo_device_info,
    model_info: turbo_model_info,
    desc: turbo_session_desc,
    layers: u32,
    /// The device named field 10 when asked for one layer alone
    /// (`run_layer_alone`): its writes are of every layer from then on.
    every_layer: bool,
    #[cfg(test)]
    runs: (usize, usize),
}

// SAFETY: the runtime, context and model may be used from any thread, by
// one encoder or by several siblings at once, and the session from one
// owner at a time, which `&mut self` on every call that uses it makes so.
unsafe impl Send for Encoder {}

impl Drop for Encoder {
    fn drop(&mut self) {
        // The session goes before its model. Each release takes NULL, so a
        // half-made encoder drops too.
        unsafe { turbo_session_release(self.session) };
        if self.loaded.is_none() {
            unsafe {
                turbo_model_release(self.model);
                turbo_context_release(self.ctx);
                turbo_runtime_release(self.rt);
            }
        }
    }
}

/// A fixed-size C string field as a String.
pub(crate) use turbo::backend::cstr as field;

/// A status from the C interface as the core's error, with its message.
fn check(rc: i32, err: &turbo_error) -> Result<(), Error> {
    if rc == 0 { Ok(()) } else { Err(Error::field(rc, err.field, field(&err.message))) }
}

impl Encoder {
    fn blank(layers: u32, pool: Option<std::sync::Arc<dyn SessionSource>>) -> Encoder {
        Encoder {
            rt: ptr::null_mut(),
            ctx: ptr::null_mut(),
            model: ptr::null_mut(),
            session: ptr::null_mut(),
            loaded: None,
            pool,
            info: EncoderInfo {
                dim: 0,
                max_batch: 0,
                model_max_seq: 0,
                max_seq: 0,
                max_ranges: 0,
                pooling: 0,
                l2: false,
                compute_dtype: 0,
                execution: Execution { backend: String::new(), device: String::new(), precision: String::new() },
                placement: SessionPlacement {
                    device_index: 0,
                    backend: String::new(),
                    kind: 0,
                    ordinal: 0,
                    device_name: String::new(),
                    precision: 0,
                    compute_dtype: 0,
                    max_seq: 0,
                },
            },
            // SAFETY: plain C data structs, for which all zeros is a valid value.
            device: unsafe { std::mem::zeroed() },
            model_info: unsafe { std::mem::zeroed() },
            desc: unsafe { std::mem::zeroed() },
            layers,
            every_layer: false,
            #[cfg(test)]
            runs: (0, 0),
        }
    }

    /// Builds an [`Encoder`] driving sessions leased from `pool` on an
    /// already-loaded `TASK_EMBED` model without reloading weights from disk.
    pub fn from_pool(
        pool: std::sync::Arc<dyn SessionSource>,
        model_info: turbo_model_info,
        session_info: turbo_session_info,
        device: turbo_device_info,
        device_index: u32,
        o: &EncoderOptions,
    ) -> Result<Encoder, Error> {
        let (max_ranges, desc) = session_desc_for(&model_info, o)?;
        let mut e = Self::blank(o.layers, Some(pool));
        e.info = build_encoder_info(&model_info, &session_info, device_index, &device, max_ranges, o.precision);
        e.device = device;
        e.model_info = model_info;
        e.desc = desc;
        Ok(e)
    }

    /// The bundle at `dir` on the device `o` names, and a session on it.
    pub fn open(dir: &Path, o: &EncoderOptions) -> Result<Encoder, Error> {
        Self::open_with_verified(package::Source::Path(dir), o, None)
    }

    fn open_with_verified(
        source: package::Source<'_>,
        o: &EncoderOptions,
        verified: Option<bundle::VerifiedWeights>,
    ) -> Result<Encoder, Error> {
        let source = source.to_model_source()?;
        let mut err = turbo_error::empty();
        let mut e = Self::blank(o.layers, None);
        check(unsafe { turbo_runtime_create(ptr::null(), &mut e.rt, &mut err) }, &err)?;
        let index = e.device_index(&o.device)?;
        let device = e.device_info_at(index)?;
        check(unsafe { turbo_context_create(e.rt, index, &mut e.ctx, &mut err) }, &err)?;
        check(unsafe { model_load_with_verified(e.ctx, source, &mut e.model, &mut err, verified) }, &err)?;

        let mut m: turbo_model_info = unsafe { std::mem::zeroed() };
        m.struct_size = size_of::<turbo_model_info>() as u32;
        check(unsafe { turbo_model_get_info(e.model, &mut m, &mut err) }, &err)?;
        let (max_ranges, desc) = session_desc_for(&m, o)?;
        e.desc = desc;
        let backend = field(&device.backend);
        check(unsafe { turbo_session_create(e.model, &desc, &mut e.session, &mut err) }, &err)
            .map_err(|x| needs_range_write(x, &backend))?;
        let mut s: turbo_session_info = unsafe { std::mem::zeroed() };
        s.struct_size = size_of::<turbo_session_info>() as u32;
        check(unsafe { turbo_session_get_info(e.session, &mut s, &mut err) }, &err)?;

        e.info = build_encoder_info(&m, &s, index, &device, max_ranges, o.precision);
        e.device = device;
        e.model_info = m;
        e.loaded = Some(std::sync::Arc::new(Loaded { rt: e.rt, ctx: e.ctx, model: e.model }));
        Ok(e)
    }

    /// Another session on this encoder's loaded model, made as this one's
    /// was: the same device, limits and precision, and the weights loaded
    /// once. The two run at the same time, each with its own owner. A
    /// pooled encoder has no model of its own to make one on.
    pub fn sibling(&self) -> Result<Encoder, Error> {
        let Some(loaded) = &self.loaded else {
            return Err(Error::new(UNSUPPORTED, "a pooled encoder takes its sessions from its pool"));
        };
        let mut e = Self::blank(self.layers, None);
        let mut err = turbo_error::empty();
        check(unsafe { turbo_session_create(self.model, &self.desc, &mut e.session, &mut err) }, &err)?;
        let mut s: turbo_session_info = unsafe { std::mem::zeroed() };
        s.struct_size = size_of::<turbo_session_info>() as u32;
        check(unsafe { turbo_session_get_info(e.session, &mut s, &mut err) }, &err)?;
        let i = &self.info;
        if (s.max_batch, s.max_seq, s.compute_dtype) != (i.max_batch, i.max_seq, i.compute_dtype) {
            return Err(Error::new(
                INTERNAL,
                format!(
                    "a second session of {} rows of {} tokens at {}, for {} of {} at {}",
                    s.max_batch,
                    s.max_seq,
                    dtype_name(s.compute_dtype),
                    i.max_batch,
                    i.max_seq,
                    dtype_name(i.compute_dtype)
                ),
            ));
        }
        (e.rt, e.ctx, e.model) = (self.rt, self.ctx, self.model);
        e.loaded = Some(std::sync::Arc::clone(loaded));
        e.info = self.info.clone();
        e.device = self.device.clone();
        e.model_info = self.model_info;
        e.desc = self.desc;
        e.every_layer = self.every_layer;
        Ok(e)
    }

    pub fn info(&self) -> &EncoderInfo {
        &self.info
    }

    /// The device the session runs on, as the runtime lists it.
    pub fn device_info(&self) -> &turbo_device_info {
        &self.device
    }

    /// Where a [`turbo::device`] op beside this session runs, and at what
    /// precision: on this session's CUDA, Level Zero or Metal GPU (with F16
    /// weights at FASTEST on CUDA, F32 elsewhere), or on the CPU for the
    /// CPU backend and fixed-graph accelerators that have no `turbo::device`
    /// backend.
    pub fn device_lstm_target(&self) -> (turbo::device::Device, turbo::device::Precision) {
        match (self.info.execution.backend.as_str(), self.desc.precision) {
            ("cuda", TURBO_PRECISION_FASTEST) => {
                (turbo::device::Device::Cuda(self.device.ordinal), turbo::device::Precision::Fastest)
            }
            ("cuda", _) => (turbo::device::Device::Cuda(self.device.ordinal), turbo::device::Precision::Model),
            ("levelzero", _) => {
                (turbo::device::Device::LevelZero(self.device.ordinal), turbo::device::Precision::Model)
            }
            ("metal", _) => (turbo::device::Device::Metal(self.device.ordinal), turbo::device::Precision::Model),
            _ => (turbo::device::Device::Cpu, turbo::device::Precision::Model),
        }
    }

    /// Where [`turbo::device::mlm::MlmHead`] runs beside this session: on
    /// CUDA (with F16 weights at FASTEST, F32 otherwise), or on the CPU for
    /// backends that have no device MLM kernel.
    pub(crate) fn device_mlm_target(&self) -> (turbo::device::Device, turbo::device::Precision) {
        match (self.info.execution.backend.as_str(), self.desc.precision) {
            ("cuda", TURBO_PRECISION_FASTEST) => {
                (turbo::device::Device::Cuda(self.device.ordinal), turbo::device::Precision::Fastest)
            }
            ("cuda", _) => (turbo::device::Device::Cuda(self.device.ordinal), turbo::device::Precision::Model),
            _ => (turbo::device::Device::Cpu, turbo::device::Precision::Model),
        }
    }

    /// Where the F32 span and relation head ops (`turbo::device::{gliner,
    /// gliner2, glirel}`) run beside this session: on CUDA or Level Zero when
    /// this session runs on one of them, or on the CPU for backends without
    /// device head kernels.
    pub fn device_heads_target(&self) -> turbo::device::Device {
        match self.info.execution.backend.as_str() {
            "cuda" => turbo::device::Device::Cuda(self.device.ordinal),
            "levelzero" => turbo::device::Device::LevelZero(self.device.ordinal),
            _ => turbo::device::Device::Cpu,
        }
    }

    /// The loaded model as `turbo_model_get_info` reports it: its id,
    /// revision and hashes among the rest.
    pub fn model_info(&self) -> &turbo_model_info {
        &self.model_info
    }

    /// The first CPU device the runtime lists, which names the host
    /// processor; None when this build lists none.
    pub fn host_cpu(&self) -> Result<Option<turbo_device_info>, Error> {
        if self.rt.is_null() {
            return Ok((self.device.kind == TURBO_DEVICE_CPU).then_some(self.device.clone()));
        }
        for i in 0..self.device_count()? {
            let d = self.device_info_at(i)?;
            if d.kind == TURBO_DEVICE_CPU {
                return Ok(Some(d));
            }
        }
        Ok(None)
    }

    fn device_count(&self) -> Result<u32, Error> {
        let (mut n, mut err) = (0, turbo_error::empty());
        check(unsafe { turbo_runtime_device_count(self.rt, &mut n, &mut err) }, &err)?;
        Ok(n)
    }

    fn device_info_at(&self, index: u32) -> Result<turbo_device_info, Error> {
        let mut info: turbo_device_info = unsafe { std::mem::zeroed() };
        info.struct_size = size_of::<turbo_device_info>() as u32;
        let mut err = turbo_error::empty();
        check(unsafe { turbo_runtime_device_info(self.rt, index, &mut info, &mut err) }, &err)?;
        Ok(info)
    }

    /// The runtime's index of the device `d` names.
    fn device_index(&self, d: &Device) -> Result<u32, Error> {
        let n = self.device_count()?;
        let find = |what: &str, f: &dyn Fn(&turbo_device_info) -> bool| -> Result<u32, Error> {
            for i in 0..n {
                if f(&self.device_info_at(i)?) {
                    return Ok(i);
                }
            }
            Err(Error::new(DEVICE_NOT_FOUND, format!("no {what} device is listed among {n}")))
        };
        match d {
            Device::Cpu => find("cpu", &|i| i.kind == TURBO_DEVICE_CPU),
            Device::Backend(name) => unsafe { turbo::runtime_backend_device(self.rt, name) },
            Device::Index(i) if *i < n => Ok(*i),
            Device::Index(i) => Err(Error::new(DEVICE_NOT_FOUND, format!("device {i}: the runtime lists {n}"))),
            Device::Select => {
                let (mut out, mut err) = (0, turbo_error::empty());
                let rc =
                    unsafe { turbo_runtime_select(self.rt, TURBO_TASK_EMBED, &mut out, ptr::null_mut(), 0, &mut err) };
                check(rc, &err)?;
                Ok(out)
            }
        }
    }
}

/// The ranges a session holds when `EncoderOptions::max_ranges` is 0: 16
/// a row, at most one a token.
pub fn default_ranges(max_batch: u32, max_seq: u32) -> u32 {
    max_batch.saturating_mul(16).min(max_batch.saturating_mul(max_seq))
}

/// A result of `batch` vectors of `dim` values, as the run was written,
/// or why it is not.
fn result_shape(info: &turbo_result_info, batch: u32, dim: u32) -> Result<(), Error> {
    if info.batch != batch || info.dim != dim {
        return Err(Error::new(
            INTERNAL,
            format!("a result of {} vectors of {}, for {batch} vectors of {dim}", info.batch, info.dim),
        ));
    }
    Ok(())
}

/// The core's refusal of a range write, from a backend that pools no
/// ranges, as what the vector steps need; any other error as it is. The
/// core refuses at the session, when max_ranges is other than max_batch
/// (`UNSUPPORTED_OPTION` on field 7), and at the write, when the backend
/// does not offer `embed_write_ranges` (`UNSUPPORTED`).
fn needs_range_write(e: Error, backend: &str) -> Error {
    let at_session = e.code == UNSUPPORTED_OPTION && e.field == 7 && e.message.contains("pools no ranges");
    let at_write = e.code == UNSUPPORTED && e.message.contains("does not offer embed_write_ranges");
    if !(at_session || at_write) {
        return e;
    }
    Error::new(
        UNSUPPORTED,
        format!(
            "the {backend} backend pools no ranges: sentence and chunk vectors need a backend with the range write \
             (embed_write_ranges); {}",
            e.message
        ),
    )
}

fn options(pooling: u32, normalize: u32) -> turbo_embed_options {
    turbo_embed_options {
        struct_size: size_of::<turbo_embed_options>() as u32,
        truncate: 0,
        max_tokens: 0,
        prompt_role: 0,
        normalize,
        pooling,
        output_dim: 0,
        quantization: 0,
        int8_ranges: std::ptr::null(),
        layers: 0,
        layer_alone: 0,
    }
}

mod package;
mod rows;
mod run;
pub use rows::Rows;
pub use run::{forwarded_rows, normalize};
#[cfg(test)]
mod tests;
