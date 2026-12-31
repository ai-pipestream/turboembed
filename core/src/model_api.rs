//! Model loading, metadata, and feature-gated inspection entrypoints.

use super::*;

const MODEL_MAGIC: u64 = 0x7475_7262_6f6d_6431; // "turbomd1"

/// A bundle loaded on a context's device. It holds its context, so the
/// backend's model is released before the backend's context.
pub(super) struct Model {
    pub(super) context: Arc<Context>,
    /// The same encoder compiled at shorter frames, shortest first; empty
    /// for raw weights and for a bundle with one frame.
    pub(super) shorter: Vec<ShorterFrame>,
    pub(super) raw: *mut c_void,
    pub(super) release: unsafe extern "C" fn(*mut c_void),
    /// The core's one verified host copy of the weights, and of a compiled
    /// artifact's bytes. A backend with its own memory copied them there at
    /// load; the CPU backend reads them here, in place, so they live exactly
    /// as long as the backend's model.
    pub(super) weights: model::Weights,
    /// The bundle's tokenizer, checked against its reference at load, for
    /// turbo_embed_write_text.
    pub(super) tokenizer: Tokenizer,
    pub(super) info: turbo_model_info,
    source: manifest::Source,
    /// The widths embed.output_dims allows besides dim.
    pub(super) output_dims: Vec<u32>,
    pub(super) rerank_head: Option<head::Head>,
    /// An extractive QA model's span head, on a backend that applies it
    /// as it pools ranges; it holds the tensors model_load was handed.
    pub(super) span_head: Option<head::Head>,
}

// As for Context: the backend's model may be used from any thread.
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

impl Drop for Model {
    fn drop(&mut self) {
        // The weights and the context are dropped after this, with the
        // struct's fields.
        self.shorter.clear();
        unsafe { (self.release)(self.raw) };
    }
}

/// The model's encoder at a shorter frame, on the model's context, which it
/// is released before.
pub(super) struct ShorterFrame {
    pub(super) raw: *mut c_void,
    release: unsafe extern "C" fn(*mut c_void),
    /// The tokens a row of the frame holds.
    pub(super) seq: u32,
    pub(super) artifact_sha256: [c_char; 72],
    /// What `raw` was loaded from, which stays until it is released.
    _weights: model::Weights,
}

impl ShorterFrame {
    /// Rules 7 and 8 for artifact `index`, then the backend's load.
    fn load(c: &Context, bundle: &bundle::Bundle, index: usize) -> Result<ShorterFrame> {
        let b = c.backend;
        let load = backend::offered!(b, model_load)?;
        let release = backend::offered!(b, model_release)?;
        let weights = model::Weights::load(bundle, index)?;
        let tensors = weights.tensors();
        let desc = weights.desc(&tensors);
        let mut raw = std::ptr::null_mut();
        backend::check(b, "model_load", |err| unsafe { load(c.raw, &desc, &mut raw, err) })?;
        let art = &bundle.manifest.artifacts[index];
        let mut artifact_sha256 = [0; 72];
        write_str(&mut artifact_sha256, &model::artifact_sha256(&bundle.manifest, art));
        Ok(ShorterFrame { raw, release, seq: art.fixed_seq, artifact_sha256, _weights: weights })
    }
}

impl Drop for ShorterFrame {
    fn drop(&mut self) {
        unsafe { (self.release)(self.raw) };
    }
}

pub struct turbo_model {
    pub(super) magic: u64,
    pub(super) inner: Arc<Model>,
}

impl turbo_model {
    /// The upstream checkpoint from the manifest validated at load time.
    pub fn source(&self) -> &manifest::Source {
        &self.inner.source
    }
}

pub(super) unsafe fn model_handle<'a>(m: *mut turbo_model) -> Result<&'a turbo_model> {
    match unsafe { m.as_ref() } {
        Some(r) if r.magic == MODEL_MAGIC => Ok(r),
        _ => Err(Error::new(INVALID_HANDLE, "not a turbo_model")),
    }
}

/// The variable that names the npu artifact to load by its graph input,
/// for a load whose turbo_model_desc.graph_input is 0.
const NPU_GRAPH_INPUT: &str = "TURBO_NPU_GRAPH_INPUT";

/// turbo_model_desc.graph_input, or for 0 on the npu backend what
/// TURBO_NPU_GRAPH_INPUT names. None takes the first artifact.
fn selected_input(backend: &str, field: u32) -> Result<Option<manifest::GraphInput>> {
    match field {
        TURBO_GRAPH_INPUT_DEFAULT if backend == "npu" => match std::env::var(NPU_GRAPH_INPUT) {
            Ok(v) => named_input(&v).map(Some),
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(e) => Err(Error::new(INVALID_ARGUMENT, format!("{NPU_GRAPH_INPUT}: {e}"))),
        },
        TURBO_GRAPH_INPUT_DEFAULT => Ok(None),
        TURBO_GRAPH_INPUT_TOKEN_IDS => Ok(Some(manifest::GraphInput::TokenIds)),
        TURBO_GRAPH_INPUT_EMBEDDINGS => Ok(Some(manifest::GraphInput::Embeddings)),
        other => Err(Error::field(INVALID_ARGUMENT, 1, format!("graph_input {other} is not a TURBO_GRAPH_INPUT_*"))),
    }
}

/// The graph input TURBO_NPU_GRAPH_INPUT names, by the manifest's names.
fn named_input(value: &str) -> Result<manifest::GraphInput> {
    [manifest::GraphInput::TokenIds, manifest::GraphInput::Embeddings]
        .into_iter()
        .find(|i| i.name() == value)
        .ok_or_else(|| {
            Error::new(
                INVALID_ARGUMENT,
                format!("{NPU_GRAPH_INPUT}={value:?} is not INPUT_TOKEN_IDS or INPUT_EMBEDDINGS"),
            )
        })
}

/// Load a validated bundle on the context's device.
fn load_model(
    ctx: &turbo_context,
    bundle: &bundle::Bundle,
    verified: Option<bundle::VerifiedWeights>,
    graph_input: u32,
) -> Result<Model> {
    let c = &ctx.inner;
    let b = c.backend;
    let graph_input = selected_input(b.name(), graph_input)?;
    let load = backend::offered!(b, model_load)?;
    let release = backend::offered!(b, model_release)?;
    if bundle.manifest.rerank.is_some() && !b.runs_rerank() {
        return Err(Error::new(
            status::UNSUPPORTED_TASK,
            format!("rerank has run on the CPU, CUDA, Level Zero and Metal only, not the {} backend", b.name()),
        ));
    }
    if bundle.manifest.qa.is_some() && backend::offered!(b, embed_write_ranges).is_err() {
        return Err(Error::new(
            status::UNSUPPORTED_TASK,
            format!("extractive QA needs range writes, which the {} backend does not offer", b.name()),
        ));
    }
    let tokenizer = Tokenizer::load(bundle)?; // rule 5
    let m = &bundle.manifest;
    let arch = cstr(&c.runtime.devices[c.device as usize].info.arch);
    // Rule 6 skips an artifact whose backend has no encoder for the family
    // or no attention for the band, so nothing is hashed for a model the
    // device cannot run.
    let index = model::choose_input(m, b.name(), b.formats(), &arch, graph_input)?; // rule 6
    let weights = model::Weights::load_with_verified(bundle, index, verified)?; // rules 7 and 8
    let art = &m.artifacts[index];

    let e = m.encoder();
    let mut info: turbo_model_info = unsafe { std::mem::zeroed() };
    info.struct_size = size_of::<turbo_model_info>() as u32;
    info.task = if m.rerank.is_some() {
        TURBO_TASK_RERANK
    } else if m.qa.is_some() {
        TURBO_TASK_EXTRACTIVE_QA
    } else {
        TURBO_TASK_EMBED
    };
    info.dim = e.dim;
    info.pooling = match e.pooling {
        manifest::Pooling::Mean => TURBO_POOLING_MEAN,
        manifest::Pooling::Cls => TURBO_POOLING_CLS,
        manifest::Pooling::Last => TURBO_POOLING_LAST,
    };
    info.normalize = match e.normalize {
        manifest::Normalize::None => TURBO_NORMALIZE_NONE,
        manifest::Normalize::L2 => TURBO_NORMALIZE_L2,
    };
    // A fixed-shape artifact reports the smaller of its sequence and the
    // model's. Its fixed_batch is the frame the backend runs, and a backend
    // runs as many frames as a batch needs, so the model's max_batch stands.
    info.max_seq = if art.fixed_seq == 0 { e.max_seq } else { e.max_seq.min(art.fixed_seq) };
    info.max_batch = e.max_batch;
    // A compiled artifact's compute_dtype, else the dtype raw weights are
    // stored in: raw weights fix none (the manifest refuses one).
    info.dtype = weights.info_dtype();
    // The manifest's strings were checked against these buffers when it
    // was parsed (rule 2), and a hash is 64 hex digits: nothing is cut.
    write_str(&mut info.model_id, &m.model.id);
    write_str(&mut info.revision, &m.model.revision);
    write_str(&mut info.manifest_sha256, &bundle.manifest_sha256);
    write_str(&mut info.artifact_sha256, &model::artifact_sha256(m, art));
    write_str(&mut info.tokenizer_sha256, &tokenizer.sha256);
    write_str(&mut info.prefix_query, &e.prefix_query);
    write_str(&mut info.prefix_document, &e.prefix_document);
    write_str(&mut info.license, &m.model.license);
    info.license_class = license_class(m.license_tier());
    // The manifest refuses more than TURBO_OUTPUT_DIMS_MAX (rule 2).
    let mut dims = e.output_dims.clone();
    dims.sort_unstable();
    info.output_dims_count = dims.len() as u32;
    info.output_dims[..dims.len()].copy_from_slice(&dims);

    if let Some(r) = &m.rerank {
        info.rerank_query_tokens = r.query_tokens;
        info.rerank_pair_template = match r.pair_template {
            manifest::PairTemplate::Bert => TURBO_PAIR_BERT,
            manifest::PairTemplate::Roberta => TURBO_PAIR_ROBERTA,
        };
    }
    let rerank_head = m.rerank.as_ref().map(|_| head::Head::load_artifact(bundle, index)).transpose()?;
    // A backend that applies token heads is given the span head, in F32,
    // and pools QA ranges into logits (turbo_backend.h, token_head).
    let span_head = (m.qa.is_some() && b.token_head()).then(|| head::Head::load_artifact(bundle, index)).transpose()?;
    let tensors = weights.tensors();
    let mut desc = weights.desc(&tensors);
    let head_tensors = span_head.as_ref().map(|h| head_tensors(&h.classifier));
    if let (Some(h), Some(t)) = (&span_head, &head_tensors) {
        desc.head = t.as_ptr();
        desc.head_out = h.classifier.out_dim as u32;
    }
    let mut raw = std::ptr::null_mut();
    backend::check(b, "model_load", |err| unsafe { load(c.raw, &desc, &mut raw, err) })?; // rule 9
    let output_dims = e.output_dims.clone();
    let source =
        manifest::Source { repository: m.model.source.repository.clone(), commit: m.model.source.commit.clone() };
    let mut model = Model {
        context: c.clone(),
        shorter: Vec::new(),
        raw,
        release,
        weights,
        tokenizer,
        info,
        source,
        output_dims,
        rerank_head,
        span_head,
    };
    // A failure drops the model, and with it the frames loaded so far. The
    // core makes the sessions on them through session_open.
    if backend::offered!(b, session_open).is_ok() {
        for i in model::shorter_frames(m, index) {
            model.shorter.push(ShorterFrame::load(c, bundle, i)?);
        }
    }
    Ok(model)
}

/// A linear layer as turbo_backend_model.head takes it: the weight, then
/// the bias, both F32, pointing into `l`.
fn head_tensors(l: &head::Linear) -> [backend::turbo_backend_tensor; 2] {
    let f32_tensor =
        |name: &'static std::ffi::CStr, data: &[f32], shape: [u64; 2], ndim: u32| backend::turbo_backend_tensor {
            name: name.as_ptr(),
            data: data.as_ptr().cast(),
            shape,
            ndim,
            dtype: TURBO_DTYPE_F32,
            bytes: size_of_val(data) as u64,
        };
    let (out, hidden) = (l.out_dim as u64, l.in_dim as u64);
    [
        f32_tensor(c"classifier_weight", l.weight(), [out, hidden], 2),
        f32_tensor(c"classifier_bias", l.bias(), [out, 0], 1),
    ]
}

/// # Safety
/// Pointers are NULL or valid for the call, as turbo.h says.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn turbo_model_load(
    ctx: *mut turbo_context,
    bundle_path: turbo_text,
    out: *mut *mut turbo_model,
    err: *mut turbo_error,
) -> i32 {
    unsafe { model_load_with_verified(ctx, ModelSource::Path(bundle_path), out, err, None) }
}

/// # Safety
/// Pointers are NULL or valid for the call, as turbo.h says.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn turbo_model_load_desc(
    ctx: *mut turbo_context,
    bundle_path: turbo_text,
    desc: *const turbo_model_desc,
    out: *mut *mut turbo_model,
    err: *mut turbo_error,
) -> i32 {
    unsafe {
        call(err, || {
            let graph_input = match desc.as_ref() {
                Some(d) => {
                    sized(d.struct_size, size_of::<turbo_model_desc>(), "turbo_model_desc")?;
                    d.graph_input
                }
                None => TURBO_GRAPH_INPUT_DEFAULT,
            };
            open_model(ctx, ModelSource::Path(bundle_path), out, None, graph_input)
        })
    }
}

/// The source of the model's bundle manifest and directory.
pub enum ModelSource<'a> {
    /// A UTF-8 directory path, read on load.
    Path(turbo_text),
    /// A validated manifest and its directory, captured before the load.
    Snapshot(&'a bundle::BundleSnapshot),
}

/// Open a model with optional retained weights. Other files are verified
/// against the selected manifest when they are read.
/// Device selection and validation follow the normal model loader.
///
/// # Safety
/// The pointer requirements are the same as for `turbo_model_load`, including
/// the path bytes when `source` is `ModelSource::Path`.
pub unsafe fn model_load_with_verified(
    ctx: *mut turbo_context,
    source: ModelSource<'_>,
    out: *mut *mut turbo_model,
    err: *mut turbo_error,
    verified: Option<bundle::VerifiedWeights>,
) -> i32 {
    unsafe { call(err, || open_model(ctx, source, out, verified, TURBO_GRAPH_INPUT_DEFAULT)) }
}

/// Open the bundle and load it, writing the handle to `out`.
unsafe fn open_model(
    ctx: *mut turbo_context,
    source: ModelSource<'_>,
    out: *mut *mut turbo_model,
    verified: Option<bundle::VerifiedWeights>,
    graph_input: u32,
) -> Result<()> {
    unsafe {
        let ctx = context(ctx)?;
        let out = out_ptr(out, "out")?;
        let opened;
        let bundle = match source {
            ModelSource::Snapshot(snapshot) => snapshot.bundle(),
            ModelSource::Path(path) => {
                let path = text(path, "bundle_path")?;
                opened = bundle::Bundle::open(Path::new(path))?; // rules 1 to 4
                &opened
            }
        };
        let inner = load_model(ctx, bundle, verified, graph_input)?;
        *out = Box::into_raw(Box::new(turbo_model { magic: MODEL_MAGIC, inner: Arc::new(inner) }));
    }
    Ok(())
}

/// # Safety
/// `m` is NULL or a handle from turbo_model_load, released once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn turbo_model_release(m: *mut turbo_model) {
    if unsafe { model_handle(m) }.is_ok() {
        let mut b = unsafe { Box::from_raw(m) };
        b.magic = 0;
    }
}

/// turbo.h's TURBO_LICENSE_CLASS_* for the bundle's licence tier.
fn license_class(tier: Option<manifest::LicenseClass>) -> u32 {
    match tier {
        None => TURBO_LICENSE_CLASS_UNSTATED,
        Some(manifest::LicenseClass::Permissive) => TURBO_LICENSE_CLASS_PERMISSIVE,
        Some(manifest::LicenseClass::Lgpl) => TURBO_LICENSE_CLASS_LGPL,
        Some(manifest::LicenseClass::ShareAlike) => TURBO_LICENSE_CLASS_SHARE_ALIKE,
        Some(manifest::LicenseClass::Gpl) => TURBO_LICENSE_CLASS_GPL,
        Some(manifest::LicenseClass::LocalOnly) => TURBO_LICENSE_CLASS_LOCAL_ONLY,
    }
}

/// # Safety
/// Pointers are NULL or valid for the call, as turbo.h says.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn turbo_model_get_info(
    m: *mut turbo_model,
    out: *mut turbo_model_info,
    err: *mut turbo_error,
) -> i32 {
    unsafe {
        call(err, || {
            let m = model_handle(m)?;
            if out.is_null() {
                return Err(Error::new(INVALID_ARGUMENT, "out is NULL"));
            }
            // A caller built against the struct before output_dims_count
            // has only that much memory: it is read and written through
            // the raw pointer, never as the whole struct.
            let size = (out as *const u32).read();
            let want = size_of::<turbo_model_info>();
            if ![TURBO_MODEL_INFO_SIZE_V1, TURBO_MODEL_INFO_SIZE_V2, TURBO_MODEL_INFO_SIZE_V3]
                .contains(&(size as usize))
            {
                sized(size, want, "turbo_model_info")?;
            }
            let mut info = m.inner.info;
            // turbo.h: the fields marked embed are 0 for another task. A
            // rerank row is one score, so its dim is 0 too; an extractive
            // QA row is a token's hidden state, and its dim stays.
            if info.task != TURBO_TASK_EMBED {
                info.pooling = 0;
                info.normalize = 0;
            }
            if info.task == TURBO_TASK_RERANK {
                info.dim = 0;
            }
            std::ptr::copy_nonoverlapping(
                (&info as *const turbo_model_info).cast::<u8>().add(4),
                out.cast::<u8>().add(4),
                size as usize - 4,
            );
            Ok(())
        })
    }
}

/// Where a model's weights are, for the tests that check the CPU backend
/// holds no copy of its own. Not part of the C interface, and built only
/// with the `internals` feature.
#[cfg(feature = "internals")]
pub struct ModelWeights<'a> {
    /// The core's verified bytes of each weights file.
    pub files: Vec<&'a [u8]>,
    /// On the CPU backend, the address of each tensor the backend keeps.
    pub held: Option<Vec<*const c_void>>,
}

/// # Safety
/// `m` is a live handle from turbo_model_load, and outlives what is returned.
#[cfg(feature = "internals")]
pub unsafe fn model_weights<'a>(m: *mut turbo_model) -> Option<ModelWeights<'a>> {
    let m = &unsafe { model_handle(m) }.ok()?.inner;
    #[cfg(feature = "cpu")]
    let held = std::ptr::eq(m.context.backend, &cpu::BACKEND).then(|| unsafe { cpu::tensor_data(m.raw) });
    #[cfg(not(feature = "cpu"))]
    let held = None;
    Some(ModelWeights { files: m.weights.files(), held })
}

/// Where the CPU backend's F32 copy of an F16 or BF16 model's weights is,
/// once a session has made it; for a GPU backend, where each copy of the
/// weights in another dtype than the stored one is. Built only with the
/// `internals` feature.
///
/// # Safety
/// As for model_weights.
#[cfg(feature = "internals")]
pub unsafe fn model_converted_weights(m: *mut turbo_model) -> Option<Vec<*const c_void>> {
    let m = &unsafe { model_handle(m) }.ok()?.inner;
    #[cfg(feature = "cpu")]
    if std::ptr::eq(m.context.backend, &cpu::BACKEND) {
        return unsafe { cpu::converted_data(m.raw) };
    }
    // The CUDA backend widens every tensor into one device allocation, and
    // narrows the GEMM weights to F16 into another: each address stands
    // for its copy, the F32 one first.
    #[cfg(feature = "cuda")]
    if std::ptr::eq(m.context.backend, cuda::backend()) {
        let copies: Vec<_> = unsafe { [cuda::widened(m.raw), cuda::narrowed(m.raw)] }.into_iter().flatten().collect();
        return (!copies.is_empty()).then_some(copies);
    }
    // So does the levelzero backend.
    #[cfg(feature = "levelzero")]
    if std::ptr::eq(m.context.backend, &levelzero::BACKEND) {
        return unsafe { levelzero::widened(m.raw) }.map(|p| vec![p]);
    }
    // So does the Metal backend, into one Metal buffer.
    #[cfg(feature = "metal")]
    if std::ptr::eq(m.context.backend, metal::backend()) {
        return unsafe { metal::widened(m.raw) }.map(|p| vec![p]);
    }
    None
}

/// Whether the Metal backend reads the model's weights where the core
/// holds them. Built only with the `internals` feature.
///
/// # Safety
/// As for model_weights.
#[cfg(all(feature = "internals", feature = "metal"))]
pub unsafe fn model_metal_in_place(m: *mut turbo_model) -> Option<bool> {
    let m = &unsafe { model_handle(m) }.ok()?.inner;
    std::ptr::eq(m.context.backend, metal::backend()).then(|| unsafe { metal::in_place(m.raw) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::GraphInput;

    /// TURBO_NPU_GRAPH_INPUT takes the manifest's own two names and
    /// nothing near them: a misspelled one fails the load.
    #[test]
    fn the_graph_input_variable_takes_the_manifests_names_alone() {
        assert_eq!(named_input("INPUT_TOKEN_IDS").unwrap(), GraphInput::TokenIds);
        assert_eq!(named_input("INPUT_EMBEDDINGS").unwrap(), GraphInput::Embeddings);
        for bad in ["", "input_embeddings", " INPUT_EMBEDDINGS", "EMBEDDINGS", "2"] {
            let e = named_input(bad).unwrap_err();
            assert_eq!(e.code, INVALID_ARGUMENT, "{bad:?}");
            assert!(e.message.contains(&format!("TURBO_NPU_GRAPH_INPUT={bad:?}")), "{}", e.message);
        }
    }

    /// The description's own field decides before the variable is read.
    #[test]
    fn a_named_graph_input_is_the_one_selected_on_every_backend() {
        for b in ["npu", "hailo", "cpu"] {
            assert_eq!(selected_input(b, TURBO_GRAPH_INPUT_TOKEN_IDS).unwrap(), Some(GraphInput::TokenIds));
            assert_eq!(selected_input(b, TURBO_GRAPH_INPUT_EMBEDDINGS).unwrap(), Some(GraphInput::Embeddings));
            assert_eq!(selected_input(b, 3).unwrap_err().field, 1);
        }
        assert_eq!(selected_input("cpu", TURBO_GRAPH_INPUT_DEFAULT).unwrap(), None);
    }
}
