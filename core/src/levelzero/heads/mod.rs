//! Shared Level Zero context, module, grow-only device memory, and kernel
//! launch helpers for `turbo::device::{gliner, gliner2, glirel}` (#2924).
//!
//! All kernels live in `core/levelzero/heads.cl`, compiled to SPIR-V by
//! `core/build.rs` into `OUT_DIR/levelzero_heads.spv`.

pub(crate) mod gliner;
pub(crate) mod gliner2;
mod gliner2_types;
mod gliner_types;
pub(crate) mod glirel;

use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

use super::gpu::{self, Arg, Context, Fail, Kernel};
use crate::status::{DEVICE_NOT_FOUND, DEVICE_UNAVAILABLE, Error, INVALID_ARGUMENT, Result};
use crate::ze::Handle;

/// The head kernels, compiled from `core/levelzero/heads.cl`.
static HEADS_SPIRV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/levelzero_heads.spv"));

pub(super) const BAD_INPUT: u32 = 1 << 0;
pub(super) const BAD_ACTIVATION: u32 = 1 << 1;
pub(super) const BAD_RECURRENT: u32 = 1 << 2;
pub(super) const BAD_SCORE: u32 = 1 << 3;

pub(super) fn error(f: Fail) -> Error {
    Error::new(f.code, f.message)
}

pub(super) fn bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

pub(super) fn to_i32(what: &str, name: &str, v: usize) -> Result<i32> {
    i32::try_from(v).map_err(|_| Error::new(INVALID_ARGUMENT, format!("{what} on levelzero: {name}={v} exceeds i32")))
}

/// Shared Level Zero context and compiled `heads.cl` module for one GPU ordinal.
pub(super) struct HeadCtx {
    pub c: ManuallyDrop<Box<Context>>,
    module: Handle,
    ordinal: u32,
    /// Set if a queue wait fails; leaked instead of freed while GPU may run.
    pub lost: AtomicBool,
}

// SAFETY: `Context` methods synchronize queue use via `c.lock_queue()`, and
// `module` is read-only after creation until `Drop`.
unsafe impl Send for HeadCtx {}
unsafe impl Sync for HeadCtx {}

impl Drop for HeadCtx {
    fn drop(&mut self) {
        if !self.lost.load(Ordering::Relaxed) {
            self.c.destroy_module(self.module);
            unsafe { ManuallyDrop::drop(&mut self.c) };
        }
    }
}

static CONTEXTS: Mutex<Vec<Weak<HeadCtx>>> = Mutex::new(Vec::new());

/// Returns the shared [`HeadCtx`] for listed Level Zero device `ordinal`.
pub(super) fn context(ordinal: u32) -> Result<Arc<HeadCtx>> {
    let mut all = CONTEXTS.lock().unwrap_or_else(|p| p.into_inner());
    all.retain(|w| w.strong_count() > 0);
    if let Some(c) = all.iter().filter_map(Weak::upgrade).find(|c| c.ordinal == ordinal) {
        return Ok(c);
    }
    let d = match super::driver() {
        Ok(Some(d)) => d,
        Ok(None) => return Err(Error::new(DEVICE_NOT_FOUND, "heads: no levelzero device is listed")),
        Err(m) => return Err(Error::new(DEVICE_UNAVAILABLE, format!("heads: {m}"))),
    };
    let Some(dev) = d.devices.get(ordinal as usize) else {
        return Err(Error::new(
            DEVICE_NOT_FOUND,
            format!("heads: levelzero device {ordinal}: {} are listed", d.devices.len()),
        ));
    };
    let mut raw = std::ptr::null_mut();
    unsafe { gpu::create(d, dev, ordinal, None, std::ptr::null_mut(), &mut raw) }.map_err(error)?;
    let c = ManuallyDrop::new(unsafe { Box::from_raw(raw as *mut Context) });
    let module = match c.build_spirv(HEADS_SPIRV, "head") {
        Ok(m) => m,
        Err(msg) => {
            let mut c = c;
            unsafe { ManuallyDrop::drop(&mut c) };
            return Err(Error::new(crate::status::RUNTIME, msg));
        }
    };
    let ctx = Arc::new(HeadCtx { c, module, ordinal, lost: AtomicBool::new(false) });
    all.push(Arc::downgrade(&ctx));
    Ok(ctx)
}

/// Device or pinned-host memory owned by one [`HeadCtx`].
pub(super) struct Mem {
    ctx: Arc<HeadCtx>,
    pub ptr: *mut c_void,
    pub bytes: usize,
    pinned: bool,
}

unsafe impl Send for Mem {}
unsafe impl Sync for Mem {}

impl Mem {
    pub fn new(ctx: &Arc<HeadCtx>, bytes: usize, pinned: bool) -> Result<Self> {
        let alloc = bytes.max(4);
        let ptr = if pinned { ctx.c.alloc_pinned(alloc) } else { ctx.c.alloc_device(alloc) }.map_err(error)?;
        Ok(Self { ctx: ctx.clone(), ptr, bytes: alloc, pinned })
    }

    pub fn upload_sync(ctx: &Arc<HeadCtx>, data: &[u8]) -> Result<Self> {
        let mem = Self::new(ctx, data.len(), false)?;
        if !data.is_empty() {
            let stage = Self::new(ctx, data.len(), true)?;
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), stage.ptr as *mut u8, data.len()) };
            let mut q = ctx.c.lock_queue().map_err(error)?;
            let r = unsafe { ctx.c.copy(&mut q, mem.ptr, stage.ptr, data.len()) }
                .and_then(|()| ctx.c.sync(&mut q))
                .map_err(error);
            settle(ctx, &mut q, r)?;
        }
        Ok(mem)
    }
}

impl Drop for Mem {
    fn drop(&mut self) {
        if !self.ctx.lost.load(Ordering::Relaxed) {
            self.ctx.c.free(self.ptr, if self.pinned { "head staging" } else { "head device memory" });
        }
    }
}

/// Grow-only reusable buffer bound to one [`HeadCtx`].
#[derive(Default)]
pub(super) struct Grown(Option<Mem>);

impl Grown {
    pub fn fit(&mut self, ctx: &Arc<HeadCtx>, bytes: usize, pinned: bool) -> Result<*mut c_void> {
        let want = bytes.max(4);
        if self.0.as_ref().is_none_or(|m| m.bytes < want || !Arc::ptr_eq(&m.ctx, ctx)) {
            self.0 = None;
            self.0 = Some(Mem::new(ctx, want, pinned)?);
        }
        Ok(self.0.as_ref().expect("fitted").ptr)
    }

    pub fn ptr(&self) -> *mut c_void {
        self.0.as_ref().map_or(std::ptr::null_mut(), |m| m.ptr)
    }

    pub fn addr(&self) -> Arg {
        Arg::Ptr(self.ptr() as u64)
    }
}

pub(super) fn settle<T>(ctx: &HeadCtx, q: &mut gpu::Queue, r: Result<T>) -> Result<T> {
    super::lstm::settle_queue(&ctx.c, &ctx.lost, q, r)
}

/// Copies host bytes into pinned staging at `*at`, appends H2D copy to `dst`.
///
/// # Safety
/// `stage` must have room for `data.len()` bytes starting at `*at`, and `dst`
/// must stay valid until `q` synchronizes.
pub(super) unsafe fn copy_h2d_staged(
    ctx: &HeadCtx,
    q: &mut gpu::Queue,
    stage: *mut u8,
    at: &mut usize,
    dst: *mut c_void,
    data: &[u8],
) -> Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), stage.add(*at), data.len());
        ctx.c.copy(q, dst, stage.add(*at) as *const c_void, data.len()).map_err(error)?;
    }
    *at += data.len().next_multiple_of(64);
    Ok(())
}

/// The module that owns a head's kernels. Tests can fail a load without a GPU.
trait KernelSource {
    type Kernel;

    fn create(&self, name: &str, group: [u32; 3]) -> Result<Self::Kernel>;
    fn lost(&self) -> bool;
}

impl KernelSource for HeadCtx {
    type Kernel = Kernel;

    fn create(&self, name: &str, group: [u32; 3]) -> Result<Kernel> {
        self.c.kernel_in(self.module, name, group).map_err(error)
    }

    fn lost(&self) -> bool {
        self.lost.load(Ordering::Relaxed)
    }
}

/// Own each handle from the moment it loads, including while later kernels
/// or weights are still being acquired. Keep the module alive until release.
struct HeadKernel<C: KernelSource = HeadCtx> {
    kernel: Option<C::Kernel>,
    ctx: Arc<C>,
}

fn load_kernel<C: KernelSource>(ctx: &Arc<C>, name: &str, group: [u32; 3]) -> Result<HeadKernel<C>> {
    Ok(HeadKernel { kernel: Some(ctx.create(name, group)?), ctx: ctx.clone() })
}

impl std::ops::Deref for HeadKernel {
    type Target = Kernel;

    fn deref(&self) -> &Kernel {
        self.kernel.as_ref().expect("kernel is present until drop")
    }
}

impl<C: KernelSource> Drop for HeadKernel<C> {
    fn drop(&mut self) {
        // A failed queue wait can leave a kernel in flight. Otherwise the
        // kernel field drops normally, before the reference to its module.
        if self.ctx.lost() {
            std::mem::forget(self.kernel.take());
        }
    }
}

/// Core reusable kernels shared by GLiNER, GLiNER2, and GLiREL heads.
struct CommonKernels<C: KernelSource = HeadCtx> {
    zero_u32: HeadKernel<C>,
    check_finite: HeadKernel<C>,
    gemm: HeadKernel<C>,
    score_factored: HeadKernel<C>,
    bilstm_step: HeadKernel<C>,
}

impl<C: KernelSource> CommonKernels<C> {
    fn load(ctx: &Arc<C>) -> Result<Self> {
        Ok(Self {
            zero_u32: load_kernel(ctx, "head_zero_u32", [128, 1, 1])?,
            check_finite: load_kernel(ctx, "head_check_finite", [256, 1, 1])?,
            gemm: load_kernel(ctx, "head_gemm_nt_f32", [16, 16, 1])?,
            score_factored: load_kernel(ctx, "head_score_factored_pairs", [16, 16, 1])?,
            bilstm_step: load_kernel(ctx, "head_bilstm_step", [16, 8, 1])?,
        })
    }
}

impl CommonKernels {
    pub fn zero_u32(&self, ctx: &HeadCtx, q: &mut gpu::Queue, dst: u64, count: u64) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let groups = count.div_ceil(128).min(1024) as u32;
        self.zero_u32
            .launch(&ctx.c, q, "head_zero_u32", &[Arg::Ptr(dst), Arg::U64(count)], [groups, 1, 1])
            .map_err(error)
    }

    pub fn check_finite(&self, ctx: &HeadCtx, q: &mut gpu::Queue, data: u64, n: u64, bad: u64, bit: u32) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let groups = n.div_ceil(256).min(1024) as u32;
        self.check_finite
            .launch(
                &ctx.c,
                q,
                "head_check_finite",
                &[Arg::Ptr(data), Arg::U64(n), Arg::Ptr(bad), Arg::I32(bit as i32)],
                [groups, 1, 1],
            )
            .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nt(
        &self,
        ctx: &HeadCtx,
        q: &mut gpu::Queue,
        a: u64,
        b: u64,
        bias: Option<u64>,
        c: u64,
        m: i32,
        n: i32,
        k: i32,
        relu: bool,
        bad: u64,
        bad_bit: u32,
    ) -> Result<()> {
        if m <= 0 || n <= 0 {
            return Ok(());
        }
        let gx = (n as u32).div_ceil(64);
        let gy = (m as u32).div_ceil(64);
        self.gemm
            .launch(
                &ctx.c,
                q,
                "head_gemm_nt_f32",
                &[
                    Arg::Ptr(a),
                    Arg::Ptr(b),
                    Arg::Ptr(bias.unwrap_or(0)),
                    Arg::Ptr(c),
                    Arg::I32(m),
                    Arg::I32(n),
                    Arg::I32(k),
                    Arg::I32(i32::from(bias.is_some())),
                    Arg::I32(i32::from(relu)),
                    Arg::Ptr(bad),
                    Arg::I32(bad_bit as i32),
                ],
                [gx, gy, 1],
            )
            .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn score_factored(
        &self,
        ctx: &HeadCtx,
        q: &mut gpu::Queue,
        left: u64,
        right: u64,
        pair_bias: Option<u64>,
        pairs: u64,
        num_pairs: i32,
        queries: u64,
        query_bias: Option<u64>,
        num_queries: i32,
        f_dim: i32,
        apply_relu: bool,
        write_scores: bool,
        query_major: bool,
        out_logits: u64,
        out_scores: u64,
        bad: u64,
        bad_bit: u32,
    ) -> Result<()> {
        if num_pairs <= 0 || num_queries <= 0 {
            return Ok(());
        }
        let gx = (num_queries as u32).div_ceil(32);
        let gy = (num_pairs as u32).div_ceil(32);
        self.score_factored
            .launch(
                &ctx.c,
                q,
                "head_score_factored_pairs",
                &[
                    Arg::Ptr(left),
                    Arg::Ptr(right),
                    Arg::Ptr(pair_bias.unwrap_or(0)),
                    Arg::Ptr(pairs),
                    Arg::I32(num_pairs),
                    Arg::Ptr(queries),
                    Arg::Ptr(query_bias.unwrap_or(0)),
                    Arg::I32(num_queries),
                    Arg::I32(f_dim),
                    Arg::I32(i32::from(pair_bias.is_some())),
                    Arg::I32(i32::from(query_bias.is_some())),
                    Arg::I32(i32::from(apply_relu)),
                    Arg::I32(i32::from(write_scores)),
                    Arg::I32(i32::from(query_major)),
                    Arg::Ptr(out_logits),
                    Arg::Ptr(out_scores),
                    Arg::Ptr(bad),
                    Arg::I32(bad_bit as i32),
                ],
                [gx, gy, 1],
            )
            .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bilstm_seq(
        &self,
        ctx: &HeadCtx,
        q: &mut gpu::Queue,
        x: u64,
        w_ih: u64,
        u_hh: u64,
        bias: u64,
        proj_scratch: u64,
        state_scratch: u64,
        out: u64,
        n: i32,
        h: i32,
        bad: u64,
        bad_bit: u32,
    ) -> Result<()> {
        if n <= 0 {
            return Ok(());
        }
        self.gemm_nt(ctx, q, x, w_ih, Some(bias), proj_scratch, n, 8 * h, 2 * h, false, bad, bad_bit)?;
        self.zero_u32(ctx, q, state_scratch, (6 * h) as u64)?;
        let st0 = state_scratch;
        let st1 = st0 + (2 * h as u64) * 4;
        let cell = st1 + (2 * h as u64) * 4;
        let gx = (h as u32).div_ceil(8);
        let local_bytes = ((h as usize).next_multiple_of(4)) * 4;
        for step in 0..n {
            let (s_in, s_out) = if step & 1 == 1 { (st1, st0) } else { (st0, st1) };
            self.bilstm_step
                .launch(
                    &ctx.c,
                    q,
                    "head_bilstm_step",
                    &[
                        Arg::Ptr(proj_scratch),
                        Arg::Ptr(u_hh),
                        Arg::Ptr(s_in),
                        Arg::Ptr(s_out),
                        Arg::Ptr(cell),
                        Arg::Ptr(out),
                        Arg::I32(n),
                        Arg::I32(h),
                        Arg::I32(step),
                        Arg::Ptr(bad),
                        Arg::I32(bad_bit as i32),
                        Arg::Local(local_bytes),
                    ],
                    [gx, 2, 1],
                )
                .map_err(error)?;
        }
        Ok(())
    }

    pub fn check_bad_flag(flag: u32, what: &str) -> Result<()> {
        if flag != 0 {
            return Err(Error::new(INVALID_ARGUMENT, format!("{what} (mask 0x{flag:x})")));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    struct CountedKernel<'a>(&'a AtomicUsize);

    impl Drop for CountedKernel<'_> {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    struct Source<'a> {
        released: &'a AtomicUsize,
        fail_on: &'static str,
        lost: AtomicBool,
    }

    impl<'a> KernelSource for Source<'a> {
        type Kernel = CountedKernel<'a>;

        fn create(&self, name: &str, _: [u32; 3]) -> Result<Self::Kernel> {
            if name == self.fail_on {
                return Err(Error::new(DEVICE_UNAVAILABLE, "injected kernel load failure"));
            }
            Ok(CountedKernel(self.released))
        }

        fn lost(&self) -> bool {
            self.lost.load(Ordering::Relaxed)
        }
    }

    #[test]
    fn partial_common_load_releases_each_acquired_kernel() {
        let released = AtomicUsize::new(0);
        let ctx = Arc::new(Source { released: &released, fail_on: "head_bilstm_step", lost: AtomicBool::new(false) });
        assert!(CommonKernels::load(&ctx).is_err());
        assert_eq!(released.load(Ordering::Relaxed), 4);
        assert_eq!(Arc::strong_count(&ctx), 1);
    }

    #[test]
    fn later_head_load_failure_releases_common_and_private_kernels() {
        fn build(ctx: &Arc<Source<'_>>) -> Result<()> {
            let _common = CommonKernels::load(ctx)?;
            let _first = load_kernel(ctx, "head_build_token_features", [256, 1, 1])?;
            let _second = load_kernel(ctx, "head_reduce_token_spans", [256, 1, 1])?;
            Ok(())
        }
        let released = AtomicUsize::new(0);
        let ctx =
            Arc::new(Source { released: &released, fail_on: "head_reduce_token_spans", lost: AtomicBool::new(false) });
        for attempt in 1..=2 {
            assert!(build(&ctx).is_err());
            assert_eq!(released.load(Ordering::Relaxed), 6 * attempt);
            assert_eq!(Arc::strong_count(&ctx), 1);
        }
    }

    #[test]
    fn lost_queue_retains_potentially_in_flight_kernels() {
        let released = AtomicUsize::new(0);
        let ctx = Arc::new(Source { released: &released, fail_on: "", lost: AtomicBool::new(false) });
        let common = CommonKernels::load(&ctx).unwrap();
        let private = load_kernel(&ctx, "head_compact_candidates", [256, 1, 1]).unwrap();
        ctx.lost.store(true, Ordering::Relaxed);
        drop((common, private));
        assert_eq!(released.load(Ordering::Relaxed), 0);
        assert_eq!(Arc::strong_count(&ctx), 1);
    }
}
