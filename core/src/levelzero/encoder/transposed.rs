//! Transposed linear weights on the device: F16 (with overflow detection)
//! for FASTEST on XMX, and F32 for linear_sgemm.

use std::ffi::c_void;

use super::model::{Model, Weights};
use super::*;
use crate::backend::{TURBO_BERT_LAYER_TENSORS, turbo_backend_model};
use crate::levelzero::gpu::{Arg, LOG_WARNING, Res};

/// Each layer's linear weights transposed to [n_in, n_out] for the 2D
/// block reads, in F16 for the matrix engines or in F32, in one
/// allocation: the fused Q, K and V, the attention output, and the
/// feed-forward input and output.
#[derive(Clone)]
pub(super) struct Transposed {
    pub(super) layers: Vec<[u64; 4]>,
    pub(super) alloc: *mut c_void,
    /// With oneDNN (levelzero-onednn): each layer's four weights packed in
    /// oneDNN's layout, in one allocation; empty without it.
    #[cfg_attr(not(feature = "levelzero-onednn"), allow(dead_code))]
    pub(super) packed: Vec<[u64; 4]>,
    #[cfg_attr(not(feature = "levelzero-onednn"), allow(dead_code))]
    pub(super) packed_alloc: *mut c_void,
}

/// Result of attempting to narrow a model's linear weights to F16.
#[derive(Default)]
pub(super) enum F16Weights {
    #[default]
    Untried,
    /// At least one finite linear weight overflows F16; FASTEST sessions compute in F32.
    Overflow,
    Ready(Transposed),
}

fn linear_parts(d: &turbo_backend_model, w: &Weights) -> Vec<(u64, u64, u64)> {
    let (h, i) = (d.hidden as u64, d.intermediate as u64);
    let base = deberta::layer_base(d);
    let t = |l: u32, r: u32| w.tensors[(base + l * TURBO_BERT_LAYER_TENSORS + r) as usize];
    if super::rotary::is(d.family) {
        super::rotary::parts(d, w)
    } else {
        (0..d.layers)
            .flat_map(|l| {
                [(w.qkv[l as usize].0, 3 * h, h), (t(l, ATTN_OUT_WEIGHT), h, h)]
                    .into_iter()
                    .chain([(t(l, FFN_IN_WEIGHT), i, h), (t(l, FFN_OUT_WEIGHT), h, i)])
            })
            .collect()
    }
}

fn layout_parts(parts: &[(u64, u64, u64)], bytes: u64) -> (Vec<u64>, usize) {
    let mut at = Vec::with_capacity(parts.len());
    let mut total = 0usize;
    for &(_, n_out, n_in) in parts {
        at.push(total as u64);
        total += round_up((n_out * n_in * bytes) as usize, DEVICE_ALIGN);
    }
    (at, total)
}

impl Model {
    /// The linear layers' weights in F16, made on first need from the F32
    /// ones, and packed for oneDNN where it runs. Returns `None` with a
    /// warning when any linear weight overflows F16 so the session computes in F32.
    pub(super) fn f16_weights(&self, w: &Weights) -> Res<Option<Transposed>> {
        let mut slot = self.f16.lock().unwrap_or_else(|p| p.into_inner());
        match &*slot {
            F16Weights::Ready(t) => {
                let t = t.clone();
                #[cfg(feature = "levelzero-onednn")]
                if t.packed.is_empty() && !super::rotary::is(self.desc.family) {
                    return Ok(Some(self.packed_for_onednn(t, &mut slot)?));
                }
                return Ok(Some(t));
            }
            F16Weights::Overflow => return Ok(None),
            F16Weights::Untried => {}
        }
        let c = self.ctx();
        let parts = linear_parts(&self.desc, w);
        let (at, total) = layout_parts(&parts, 2);
        // Reserve one aligned slot after the tensors for the overflow flag.
        let alloc = c.alloc_device(total + DEVICE_ALIGN)?;
        let flag_addr = alloc as u64 + total as u64;
        let zero: i32 = 0;
        let mut overflow: i32 = 0;
        let narrowed = (|| {
            let k = c.kernel("narrow_f16_transposed", [WIDE, 1, 1])?;
            let mut q = c.lock_queue()?;
            let appended = (|| {
                unsafe { c.copy(&mut q, flag_addr as *mut c_void, (&raw const zero).cast(), size_of::<i32>()) }?;
                for (p, &(src, n_out, n_in)) in parts.iter().enumerate() {
                    let args = [
                        Arg::Ptr(src),
                        Arg::I32(n_out as i32),
                        Arg::I32(n_in as i32),
                        Arg::Ptr(alloc as u64 + at[p]),
                        Arg::Ptr(flag_addr),
                    ];
                    k.launch(c, &mut q, "narrow_f16_transposed", &args, [elementwise_groups(n_out * n_in), 1, 1])?;
                }
                unsafe { c.copy(&mut q, (&raw mut overflow).cast(), flag_addr as *const c_void, size_of::<i32>()) }
            })();
            let synced = c.sync(&mut q);
            appended?;
            synced
        })();
        if let Err(e) = narrowed {
            c.free(alloc, "the F16 weights");
            return Err(e);
        }
        if overflow != 0 {
            c.free(alloc, "the F16 weights");
            *slot = F16Weights::Overflow;
            c.say(
                LOG_WARNING,
                &format!(
                    "levelzero device {}: a linear weight of this {} model rounds to F16 infinity; FASTEST computes it in F32",
                    c.ordinal,
                    dtype_name(self.desc.dtype)
                ),
            );
            return Ok(None);
        }
        let layers = at.chunks(4).map(|a| [0, 1, 2, 3].map(|j| alloc as u64 + a[j])).collect();
        let t = Transposed { layers, alloc, packed: Vec::new(), packed_alloc: std::ptr::null_mut() };
        // Store the allocation before optional oneDNN packing so Model::drop owns it if packing fails.
        *slot = F16Weights::Ready(t.clone());
        #[cfg(feature = "levelzero-onednn")]
        if t.packed.is_empty() && !super::rotary::is(self.desc.family) {
            return Ok(Some(self.packed_for_onednn(t, &mut slot)?));
        }
        Ok(Some(t))
    }

    /// The F16 weights packed in oneDNN's layout as well, kept in `slot`;
    /// the Transposed without them where oneDNN is not open.
    #[cfg(feature = "levelzero-onednn")]
    pub(super) fn packed_for_onednn(&self, t: Transposed, slot: &mut F16Weights) -> Res<Transposed> {
        let c = self.ctx();
        let Some(dn) = c.dnnl() else { return Ok(t) };
        let d = &self.desc;
        let (h, i) = (d.hidden, d.intermediate);
        let shapes = [(h, 3 * h), (h, h), (h, i), (i, h)];
        let mut at = Vec::with_capacity(t.layers.len() * 4);
        let mut total = 0usize;
        for _ in &t.layers {
            for &(k, n) in &shapes {
                at.push(total as u64);
                total += round_up(dn.weights_bytes(k, n)?, DEVICE_ALIGN);
            }
        }
        let alloc = c.alloc_device(total)?;
        let packed = (|| {
            let _q = c.lock_queue()?;
            for (l, layer) in t.layers.iter().enumerate() {
                for (j, &(k, n)) in shapes.iter().enumerate() {
                    dn.pack(layer[j], k, n, alloc as u64 + at[l * 4 + j])?;
                }
            }
            Ok(())
        })();
        if let Err(e) = packed {
            c.free(alloc, "the packed F16 weights");
            return Err(e);
        }
        let packed = at.chunks(4).map(|a| [0, 1, 2, 3].map(|j| alloc as u64 + a[j])).collect();
        let done = Transposed { layers: t.layers, alloc: t.alloc, packed, packed_alloc: alloc };
        *slot = F16Weights::Ready(done.clone());
        Ok(done)
    }

    /// The linear layers' weights in F32 transposed, made on first need,
    /// for linear_sgemm.
    pub(super) fn f32_transposed(&self, w: &Weights) -> Res<Transposed> {
        let mut slot = self.f32t.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(h) = slot.as_ref() {
            return Ok(h.clone());
        }
        let c = self.ctx();
        let parts = linear_parts(&self.desc, w);
        let (at, total) = layout_parts(&parts, 4);
        let alloc = c.alloc_device(total)?;
        let transposed = (|| {
            let k = c.kernel("transpose_f32", [WIDE, 1, 1])?;
            let mut q = c.lock_queue()?;
            let appended = (|| {
                for (p, &(src, n_out, n_in)) in parts.iter().enumerate() {
                    let args =
                        [Arg::Ptr(src), Arg::I32(n_out as i32), Arg::I32(n_in as i32), Arg::Ptr(alloc as u64 + at[p])];
                    k.launch(c, &mut q, "transpose_f32", &args, [elementwise_groups(n_out * n_in), 1, 1])?;
                }
                Ok(())
            })();
            let synced = c.sync(&mut q);
            appended?;
            synced
        })();
        if let Err(e) = transposed {
            c.free(alloc, "the transposed F32 weights");
            return Err(e);
        }
        let layers = at.chunks(4).map(|a| [0, 1, 2, 3].map(|j| alloc as u64 + a[j])).collect();
        let done = Transposed { layers, alloc, packed: Vec::new(), packed_alloc: std::ptr::null_mut() };
        *slot = Some(done.clone());
        Ok(done)
    }
}
