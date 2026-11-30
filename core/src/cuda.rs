//! The CUDA backend: NVIDIA GPUs through the CUDA runtime. It
//! is written in C++ and CUDA in core/cuda/, compiled by build.rs into a
//! static library, and reached only through its turbo_backend table, like
//! any other backend. docs/cuda.md says how to build and test it.

use crate::backend::turbo_backend;

unsafe extern "C" {
    /// The table core/cuda/backend.cpp fills.
    pub(crate) static turbo_cuda_backend: turbo_backend;
}

/// The backend's table.
pub fn backend() -> &'static turbo_backend {
    // A table the C++ side fills at compile time and never writes.
    unsafe { &turbo_cuda_backend }
}

#[cfg(feature = "internals")]
mod deberta;
#[cfg(feature = "internals")]
pub use deberta::{last_attention, tiled_rows, tiled_shared_memory, use_general_attention};

#[cfg(feature = "internals")]
unsafe extern "C" {
    fn turbo_cuda_allocations(host: *mut u64, device: *mut u64);
    fn turbo_cuda_arch_label(name: *const std::ffi::c_char, out: *mut std::ffi::c_char, len: usize);
    fn turbo_cuda_widened(model: *mut std::ffi::c_void) -> *const std::ffi::c_void;
    fn turbo_cuda_narrowed(model: *mut std::ffi::c_void) -> *const std::ffi::c_void;
    fn turbo_cuda_gemm_check(
        ordinal: u32,
        m: i32,
        n: i32,
        k: i32,
        epilogue: i32,
        half: i32,
        tensor_cores: i32,
        tile: i32,
        blocks: i32,
        heads: i32,
        max_diff: *mut f64,
        max_ref: *mut f64,
    ) -> i32;
    fn turbo_cuda_quantize(
        ordinal: u32,
        quantization: u32,
        x: *const f32,
        ranges: *const f32,
        rows: i32,
        dim: i32,
        out: *mut u8,
    ) -> i32;
    fn turbo_cuda_use_cublas(gemms: i32);
    fn turbo_cuda_has_cublas() -> i32;
    fn turbo_cuda_use_tile(tile: i32);
    fn turbo_cuda_use_sk_steps(steps: i32);
    fn turbo_cuda_use_choices(choices: *const std::ffi::c_char);
    fn turbo_cuda_fail_variant(name: *const std::ffi::c_char);
    fn turbo_cuda_variants(ordinal: u32, precision: u32, out: *mut std::ffi::c_char, len: usize) -> i32;
    fn turbo_cuda_use_split_attention(split: i32);
    fn turbo_cuda_use_narrow_tiles(narrow: i32);
    fn turbo_cuda_use_wide_attention(wide: i32);
    fn turbo_cuda_use_exact_attention(exact: i32);
    fn turbo_cuda_use_fa32_attention(fa32: i32);
    fn turbo_cuda_use_acc32_attention(acc32: i32);
    fn turbo_cuda_use_separate_layer_norm(separate: i32);
    fn turbo_cuda_use_column_pool(columns: i32);
    fn turbo_cuda_use_tf32(tf32: i32);
    fn turbo_cuda_use_f16_accumulate(f16: i32);
    fn turbo_cuda_use_gelu(kind: i32);
    fn turbo_cuda_use_residual16(f16: i32);
    fn turbo_cuda_use_product16(f16: i32);
}

/// The epilogues of the backend's own GEMMs, as [`gemm_check`] names them.
#[cfg(feature = "internals")]
#[derive(Clone, Copy, Debug)]
pub enum Epilogue {
    /// + bias, written head-major for attention.
    Qkv = 0,
    /// + bias, then GELU with the error function (from a fit at an F16 output).
    Gelu = 1,
    /// The bare product, F32.
    Plain = 2,
    /// GELU with erff at an F16 output too (TURBO_CUDA_GELU=erf; `Gelu`
    /// takes the fit there, TURBO_CUDA_GELU=poly).
    GeluErf = 4,
    /// The product plus its bias, written F16 (F16 operands on the tensor
    /// cores only; the plain product elsewhere).
    Bias = 5,
    /// GELU's tanh form on the hardware tanh at an F16 output, the default.
    GeluTanh = 6,
}

/// FASTEST's GELU at an F16 output, as TURBO_CUDA_GELU names it.
#[cfg(feature = "internals")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gelu {
    /// The tanh form on the hardware tanh, the default.
    Tanh = 0,
    /// erff.
    Erf = 1,
    /// erf from the fit.
    Poly = 2,
}

/// The GEMMs' tiles, rows by columns, as TURBO_CUDA_TILE names them.
#[cfg(feature = "internals")]
#[derive(Clone, Copy, Debug)]
pub enum Tile {
    /// The backend's own choice.
    Default = 0,
    /// 64 x 64.
    T64x64 = 1,
    /// 128 x 64.
    T128x64 = 2,
    /// 128 x 128.
    T128x128 = 3,
    /// 128 x 128 with 16 x 8 outputs to a thread for the FMA kernel;
    /// 128 x 128 on the tensor cores.
    T128x128Thread16x8 = 4,
    /// On the tensor cores 128 x 128 over four warps of 64 x 64; 128 x 64
    /// for the FMA kernel.
    T128x128Warps4 = 5,
    /// On the tensor cores 256 x 128 over eight warps of 64 x 64 (128 x 128
    /// over four for an F32 output); 128 x 64 for the FMA kernel.
    T256x128 = 6,
    /// The tensor cores' eight-warp tiles, FASTEST's default: 128 x 128
    /// for QKV and GELU, 128 x 64 for the others.
    EightWarps = 7,
    /// The eight-warp tiles with F16 accumulators over each 64 terms of
    /// k, added into F32 ones; F16 operands only.
    EightWarpsF16Accumulate = 8,
    /// F16 operands on the swizzled kernel (stage rows of 64 bytes, loads
    /// running ahead across tiles, the epilogue from registers): 128 x 128
    /// over four warps of 64 x 64, two blocks to an SM.
    Swizzled = 9,
    /// The swizzled kernel at the eight-warp mix's shapes.
    SwizzledEightWarps = 10,
    /// `Swizzled`, but 256 x 128 over eight warps for GELU.
    Swizzled256x128 = 11,
    /// `SwizzledEightWarps` with F16 accumulators over each 64 terms of k.
    SwizzledEightWarpsF16Accumulate = 12,
    /// `SwizzledEightWarps`, but the attention output and second
    /// feed-forward GEMMs 64 x 384, whole rows, with the residual and the
    /// LayerNorm in their epilogue (hidden widths up to 384, F16).
    SwizzledRows = 13,
    /// F16 accumulators over the whole of k, no F32 sums: 128 x 128 over
    /// four warps of 64 x 64, four stages, one block to an SM.
    F16WholeK = 14,
    /// `F16WholeK` at three stages, two blocks to an SM.
    F16WholeK3 = 15,
    /// `F16WholeK3`, but the attention output and second feed-forward
    /// GEMMs as `SwizzledRows` takes them: 64 x 384, whole rows, with the
    /// residual and the LayerNorm in their epilogue (hidden widths up to
    /// 384).
    F16WholeKRows = 16,
    /// `F16WholeK3`, but QKV and GELU 256 x 128 over eight warps of
    /// 64 x 64, one block to an SM.
    F16WholeK256 = 17,
    /// CUTLASS's sm80 mainloop in a kernel of our own: 128 x 128 x 32 at
    /// three stages over four warps of 64 x 64, two blocks to an SM, F32
    /// sums.
    Ct = 18,
    /// `Ct` with F16 sums over the whole of a block's k.
    CtK = 19,
    /// F32 operands on CUTLASS's SIMT mainloop: 256 x 128 x 8 at three
    /// stages over eight warps of 64 x 64; the FMA kernel's 128 x 64 for
    /// F16 operands or below sm_80.
    Cs = 20,
    /// F32 operands with FMAs, transposed into shared memory: 128 x 128 x
    /// 16 at two stages over eight warps of 32 x 64; the FMA kernel's
    /// 128 x 64 for F16 operands.
    Kt = 21,
}

/// int8 or ubinary codes of host F32 rows on device `ordinal`, bit for bit
/// with [`crate::quantize`]. `quantization` is `TURBO_QUANTIZE_INT8` or
/// `TURBO_QUANTIZE_UBINARY`; `ranges` is `[2, dim]` for int8. Built only
/// with `internals`.
#[cfg(feature = "internals")]
pub fn quantize(
    ordinal: u32,
    quantization: u32,
    x: &[f32],
    ranges: &[f32],
    rows: i32,
    dim: i32,
    out: &mut [u8],
) -> Result<(), i32> {
    crate::quantize::check_device_call(quantization, x.len(), ranges.len(), rows, dim, out.len())
        .map_err(|_| crate::status::INVALID_ARGUMENT)?;
    let ranges_ptr = if quantization == crate::TURBO_QUANTIZE_INT8 { ranges.as_ptr() } else { std::ptr::null() };
    let rc = unsafe { turbo_cuda_quantize(ordinal, quantization, x.as_ptr(), ranges_ptr, rows, dim, out.as_mut_ptr()) };
    if rc == 0 { Ok(()) } else { Err(rc) }
}

/// One GEMM of the CUDA backend's own, `[m, k]` by `[n, k]`, on random
/// operands on CUDA device `ordinal`, against cuBLAS's product with the
/// epilogue done on the host: the largest absolute difference and the
/// largest reference value. `half` takes F16 operands; `tensor_cores`
/// computes on tensor cores (F16 or TF32), else with FMAs. `tile` selects
/// the GEMM tile. `blocks` sets the launch's block count (0 for as many as
/// the device holds at once). Pass positive `heads` (use 1 outside QKV).
/// QKV requires positive `n` equal to three times a hidden width divisible
/// by `heads`. Invalid layouts return `INVALID_ARGUMENT`. The GEMM runs twice
/// and must repeat its bits. Built only with `internals`.
#[cfg(feature = "internals")]
#[allow(clippy::too_many_arguments)]
pub fn gemm_check(
    ordinal: u32,
    m: i32,
    n: i32,
    k: i32,
    epilogue: Epilogue,
    half: bool,
    tensor_cores: bool,
    tile: Tile,
    blocks: i32,
    heads: i32,
) -> Result<(f64, f64), i32> {
    let (mut diff, mut reference) = (0.0, 0.0);
    let rc = unsafe {
        turbo_cuda_gemm_check(
            ordinal,
            m,
            n,
            k,
            epilogue as i32,
            i32::from(half),
            i32::from(tensor_cores),
            tile as i32,
            blocks,
            heads,
            &mut diff,
            &mut reference,
        )
    };
    if rc == 0 { Ok((diff, reference)) } else { Err(rc) }
}

/// The GEMMs sessions made from now on compute with cuBLAS, as
/// TURBO_CUDA_CUBLAS names them (1 QKV, 2 attention output, 4 feed-forward
/// input, 8 feed-forward output), or `None` to read the variable again.
/// Built only with `internals`.
#[cfg(feature = "internals")]
pub fn use_cublas(gemms: Option<u32>) {
    unsafe { turbo_cuda_use_cublas(gemms.map_or(-1, |g| g as i32)) };
}

/// Whether this build links cuBLAS (the `cuda-cublas` feature): without
/// it a session naming a GEMM for cuBLAS and [`gemm_check`] are refused
/// with `TURBO_E_UNSUPPORTED`. Built only with `internals`.
#[cfg(feature = "internals")]
pub fn has_cublas() -> bool {
    unsafe { turbo_cuda_has_cublas() != 0 }
}

/// Every allocation the CUDA backend has made in this process, host and
/// device, counted where it makes them. Built only with `internals`.
#[cfg(feature = "internals")]
pub fn allocations() -> (u64, u64) {
    let (mut host, mut device) = (0, 0);
    unsafe { turbo_cuda_allocations(&mut host, &mut device) };
    (host, device)
}

/// The arch label a device of this name is listed with. Built only with
/// `internals`.
#[cfg(feature = "internals")]
pub fn arch_label(name: &str) -> String {
    let name = std::ffi::CString::new(name).unwrap();
    let mut out = [0 as std::ffi::c_char; 32];
    unsafe { turbo_cuda_arch_label(name.as_ptr(), out.as_mut_ptr(), out.len()) };
    crate::backend::cstr(&out)
}

/// The device address of the F32 copy of an F16 or BF16 model's weights,
/// once a session made it.
///
/// # Safety
/// `model` is one this backend's model_load returned, not yet released.
#[cfg(feature = "internals")]
pub(crate) unsafe fn widened(model: *mut std::ffi::c_void) -> Option<*const std::ffi::c_void> {
    let p = unsafe { turbo_cuda_widened(model) };
    (!p.is_null()).then_some(p)
}

/// The device address of the F16 copy of an F32 or BF16 model's GEMM
/// weights, once an F16 session made it.
///
/// # Safety
/// `model` is one this backend's model_load returned, not yet released.
#[cfg(feature = "internals")]
pub(crate) unsafe fn narrowed(model: *mut std::ffi::c_void) -> Option<*const std::ffi::c_void> {
    let p = unsafe { turbo_cuda_narrowed(model) };
    (!p.is_null()).then_some(p)
}

/// The GEMMs' tile in sessions made from now on, as TURBO_CUDA_TILE names
/// it, or `None` to read the variable again. Built only with `internals`.
#[cfg(feature = "internals")]
pub fn use_tile(tile: Option<Tile>) {
    unsafe { turbo_cuda_use_tile(tile.map_or(-1, |t| t as i32)) };
}

/// How the GEMMs of a session share out their work, as TURBO_CUDA_SK_STEPS
/// names it.
#[cfg(feature = "internals")]
#[derive(Clone, Copy, Debug)]
pub enum StreamK {
    /// Stream-K with the kernels' own fewest k steps to a block.
    Default,
    /// Stream-K with at least this many k steps to a block, 1 to 64.
    Steps(u32),
    /// Whole tiles to a block: no tile split between blocks.
    Tiles,
}

/// The GEMMs' stream-K in sessions made from now on, or `None` to read
/// TURBO_CUDA_SK_STEPS again. Built only with `internals`.
#[cfg(feature = "internals")]
pub fn use_stream_k(sk: Option<StreamK>) {
    let v = match sk {
        None => -1,
        Some(StreamK::Default) => 0,
        Some(StreamK::Steps(n)) => n as i32,
        Some(StreamK::Tiles) => -2,
    };
    unsafe { turbo_cuda_use_sk_steps(v) };
}

/// The FMA attention of sessions made from now on: `Some(true)` the
/// kernel that splits each query's keys among four warps, as
/// TURBO_CUDA_ATTENTION=split picks it, `Some(false)` the default, `None`
/// to read the variable again. Built only with `internals`.
#[cfg(feature = "internals")]
pub fn use_split_attention(split: Option<bool>) {
    unsafe { turbo_cuda_use_split_attention(split.map_or(-1, i32::from)) };
}

/// The FMA attention of register tiles from now on: `Some(true)` 32 queries
/// to a block (TURBO_CUDA_ATTENTION=tiled32), `Some(false)` the default's 64.
#[cfg(feature = "internals")]
pub fn use_narrow_tiles(narrow: Option<bool>) {
    unsafe { turbo_cuda_use_narrow_tiles(narrow.map_or(-1, i32::from)) };
}

/// FASTEST's attention on the tensor cores in sessions made from now on:
/// `Some(true)` the kernel of 128 queries to a block, keys and values
/// through cp.async 64 at a time, the default, `Some(false)` the kernel
/// of 64 that TURBO_CUDA_ATTENTION=64 picks, `None` to read the variable
/// again. Built only with `internals`.
#[cfg(feature = "internals")]
pub fn use_wide_attention(wide: Option<bool>) {
    unsafe { turbo_cuda_use_wide_attention(wide.map_or(-1, i32::from)) };
}

/// The softmax of the attention of 128 queries in sessions made from now
/// on: `Some(true)` exp2f on scores scaled before the largest is taken,
/// the earlier arithmetic TURBO_CUDA_ATTENTION=exact keeps, `Some(false)`
/// the default's ex2.approx with the scale in the exponent's multiply-add,
/// `None` to read the variable again. Built only with `internals`.
#[cfg(feature = "internals")]
pub fn use_exact_attention(exact: Option<bool>) {
    unsafe { turbo_cuda_use_exact_attention(exact.map_or(-1, i32::from)) };
}

/// The attention of 128 queries at heads of 32 in sessions made from now
/// on: `Some(true)` 32 queries to each of four warps, as
/// TURBO_CUDA_ATTENTION=fa32 picks it, `Some(false)` the default of 16 to
/// each of eight, `None` to read the variable again. Built only with
/// `internals`.
#[cfg(feature = "internals")]
pub fn use_fa32_attention(fa32: Option<bool>) {
    unsafe { turbo_cuda_use_fa32_attention(fa32.map_or(-1, i32::from)) };
}

/// The sums of the attention of 128 queries in sessions made from now
/// on: `Some(true)` F32 sums of the scores and the output, as
/// TURBO_CUDA_ATTENTION=acc32 picks them, `Some(false)` the default's F16
/// sums within a chunk, `None` to read the variable again. Built only
/// with `internals`.
#[cfg(feature = "internals")]
pub fn use_acc32_attention(acc32: Option<bool>) {
    unsafe { turbo_cuda_use_acc32_attention(acc32.map_or(-1, i32::from)) };
}

/// The LayerNorms of sessions made from now on: `Some(true)` a kernel of
/// their own after each GEMM (the default), `Some(false)` inside the GEMM,
/// as TURBO_CUDA_LAYER_NORM=fused picks it, `None` to read the variable
/// again. Built only with `internals`.
#[cfg(feature = "internals")]
pub fn use_separate_layer_norm(separate: Option<bool>) {
    unsafe { turbo_cuda_use_separate_layer_norm(separate.map_or(-1, i32::from)) };
}

/// The pooling of sessions made from now on: `Some(true)` the kernel of
/// a thread per column, as TURBO_CUDA_POOL=columns picks it, `Some(false)`
/// the default, `None` to read the variable again. Built only with
/// `internals`.
#[cfg(feature = "internals")]
pub fn use_column_pool(columns: Option<bool>) {
    unsafe { turbo_cuda_use_column_pool(columns.map_or(-1, i32::from)) };
}

/// The F32 GEMMs of MODEL sessions made from now on: `Some(true)` TF32 on
/// the tensor cores (sm_80 and newer), as TURBO_CUDA_TF32=1 picks it,
/// `Some(false)` the FMA kernels, the default, `None` to read the
/// variable again. Built only with `internals`.
#[cfg(feature = "internals")]
pub fn use_tf32(tf32: Option<bool>) {
    unsafe { turbo_cuda_use_tf32(tf32.map_or(-1, i32::from)) };
}

/// The F16 GEMMs of FASTEST sessions made from now on: `Some(true)` F16
/// accumulators over each 64 terms of k, added into F32 ones, as
/// TURBO_CUDA_F16_ACCUMULATE=1 picks it, `Some(false)` F32 accumulators
/// throughout, the default, `None` to read the variable again. Built only
/// with `internals`.
#[cfg(feature = "internals")]
pub fn use_f16_accumulate(f16: Option<bool>) {
    unsafe { turbo_cuda_use_f16_accumulate(f16.map_or(-1, i32::from)) };
}

/// The GELU of FASTEST sessions made from now on, as TURBO_CUDA_GELU picks
/// it, or `None` to read the variable again. Built only with `internals`.
#[cfg(feature = "internals")]
pub fn use_gelu(kind: Option<Gelu>) {
    unsafe { turbo_cuda_use_gelu(kind.map_or(-1, |k| k as i32)) };
}

/// The residual stream of FASTEST sessions made from now on: `Some(true)`
/// F16 alone between the LayerNorms, the default, `Some(false)` F32 as
/// well, as TURBO_CUDA_RESIDUAL=f32 keeps it, `None` to read the variable
/// again. Built only with `internals`.
#[cfg(feature = "internals")]
pub fn use_residual16(f16: Option<bool>) {
    unsafe { turbo_cuda_use_residual16(f16.map_or(-1, i32::from)) };
}

/// The product of the attention output and second feed-forward GEMMs of
/// FASTEST sessions made from now on: `Some(true)` F16 with the bias in
/// it, the default, `Some(false)` F32 with the bias added by the
/// LayerNorm kernel, as TURBO_CUDA_PRODUCT=f32 keeps it, `None` to read
/// the variable again. Built only with `internals`.
#[cfg(feature = "internals")]
pub fn use_product16(f16: Option<bool>) {
    unsafe { turbo_cuda_use_product16(f16.map_or(-1, i32::from)) };
}

/// The kernel choices of sessions made from now on, as TURBO_CUDA_CHOICES
/// names them, or `None` to read the variable again. Built only with
/// `internals`.
#[cfg(feature = "internals")]
pub fn use_choices(choices: Option<&str>) {
    let c = choices.map(|c| std::ffi::CString::new(c).unwrap());
    unsafe { turbo_cuda_use_choices(c.as_ref().map_or(std::ptr::null(), |c| c.as_ptr())) };
}

/// Makes the GEMM variant `name` (as [`variants`] names it) fail to
/// launch in the sessions made next, as on a device that cannot take it:
/// the tuner skips it and a session that forces it is refused. `None` for
/// none. Built only with `internals`.
#[cfg(feature = "internals")]
pub fn fail_variant(name: Option<&str>) {
    let c = name.map(|c| std::ffi::CString::new(c).unwrap());
    unsafe { turbo_cuda_fail_variant(c.as_ref().map_or(std::ptr::null(), |c| c.as_ptr())) };
}

/// A GEMM kernel variant a session may force: its name as a choices
/// string spells a GEMM's kernel, the TURBO_NUMERIC_* class it computes
/// in, and whether the tuner times it.
#[cfg(feature = "internals")]
#[derive(Clone, Debug, PartialEq)]
pub struct Variant {
    pub name: String,
    pub numeric: u32,
    pub candidate: bool,
}

/// The GEMM kernel variants of a session at `precision` on CUDA device
/// `ordinal` (FASTEST taken as F16 operands). Built only with
/// `internals`.
#[cfg(feature = "internals")]
pub fn variants(ordinal: u32, precision: u32) -> Result<Vec<Variant>, i32> {
    let mut out = vec![0 as std::ffi::c_char; 4096];
    let rc = unsafe { turbo_cuda_variants(ordinal, precision, out.as_mut_ptr(), out.len()) };
    if rc != 0 {
        return Err(rc);
    }
    Ok(crate::backend::cstr(&out)
        .lines()
        .map(|l| {
            let f: Vec<&str> = l.split(' ').collect();
            Variant { name: f[0].to_owned(), numeric: f[1].parse().unwrap(), candidate: f[2] == "1" }
        })
        .collect())
}
