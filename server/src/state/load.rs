//! Loading one model registration into [`State`]: either a GLiNER / relation
//! package (`full` build) or a C-runtime inference bundle with its sessions
//! and token buffers.

use std::sync::atomic::AtomicU32;
use std::sync::{Arc, Mutex, OnceLock};

use turbo::{
    TURBO_DTYPE_I32, TURBO_PLACE_HOST, TURBO_PLACE_PINNED, TURBO_TASK_EMBED, TURBO_TASK_EXTRACTIVE_QA,
    TURBO_TASK_RERANK, turbo_session_desc,
};

#[cfg(feature = "full")]
use super::gliner;
use super::{LoadError, Loaded, Served, Slot, State};
use crate::api::{self, Failure, TURBO_E_UNSUPPORTED_TASK};
use crate::priority::SessionPool;
use crate::status::SESSION_DESC;

impl State {
    pub(super) fn load_model_inner(&self, m: &Arc<Served>) -> std::result::Result<(), LoadError> {
        #[cfg(feature = "full")]
        if gliner::load(self, m)? {
            return Ok(());
        }
        #[cfg(not(feature = "full"))]
        super::gliner::refuse(m)?;
        let fail = |call: &'static str, fields: &'static [&'static str]| {
            let model = m.name.clone();
            move |failure: Failure| LoadError { model, call, failure, fields }
        };
        // Startup loads (`m.load_user.is_none()`) compose `--catalog-user`
        // and `--accept-terms` against `self.catalog`: `--catalog-user` names
        // whose recorded acceptances count; when `--accept-terms` is set,
        // missing acceptable terms are recorded for `--catalog-user` (falling
        // back to `$USER` / `$USERNAME` when `--catalog-user` is omitted).
        // Without `--accept-terms`, an omitted `--catalog-user` checks an
        // empty user so ambient `$USER` never satisfies the startup gate.
        // `LoadBundle` RPCs (`m.load_user.is_some()`) are checked ahead of
        // load against the request's `user` and never use `--accept-terms`.
        if let Some(catalog) = &self.catalog
            && m.load_user.is_none()
        {
            let startup_user = self.startup_catalog_user();
            let user = startup_user.as_deref().unwrap_or("");
            crate::catalog::check_load(catalog, &m.config.bundle, user, 0, self.accept_terms)
                .map_err(fail("turbo_model_load", &[]))?;
        }
        let rt = self.runtime().map_err(fail("turbo_runtime_create", &[]))?;
        let c = &m.config;
        let select_task = crate::tasks::peek_task(&c.bundle).map_err(fail("turbo_model_load", &[]))?;
        let call =
            if c.device == crate::config::Device::Select { "turbo_runtime_select" } else { "turbo_context_create" };
        let device = crate::device::resolve(rt, c.device, select_task).map_err(fail(call, &[]))?;
        let ctx = {
            let mut contexts = self.contexts.lock().unwrap_or_else(|e| e.into_inner());
            if !contexts.iter().any(|(d, _)| *d == device) {
                let ctx = rt.context(device).map_err(fail("turbo_context_create", &[]))?;
                contexts.push((device, Arc::new(ctx)));
            }
            contexts.iter().find(|(d, _)| *d == device).unwrap().1.clone()
        };
        let model = ctx.load(&c.bundle).map_err(fail("turbo_model_load", &[]))?;
        let info = model.info().map_err(fail("turbo_model_get_info", &[]))?;
        let device_info = rt.device_info(device).map_err(fail("turbo_runtime_device_info", &[]))?;
        if !matches!(info.task, TURBO_TASK_EMBED | TURBO_TASK_RERANK | TURBO_TASK_EXTRACTIVE_QA) {
            let f = Failure::new(TURBO_E_UNSUPPORTED_TASK, 0, format!("unsupported task {}", info.task));
            return Err(fail("turbo_model_get_info", &[])(f));
        }
        let qa = if info.task == TURBO_TASK_EXTRACTIVE_QA {
            Some(crate::tasks::QaModel::load(&c.bundle).map_err(fail("turbo_model_load", &[]))?)
        } else {
            None
        };
        let max_ranges = if info.task == TURBO_TASK_EXTRACTIVE_QA {
            let mb = if c.max_batch == 0 { info.max_batch } else { c.max_batch };
            let ms = if c.max_seq == 0 { info.max_seq } else { c.max_seq };
            mb.saturating_mul(ms)
        } else {
            0
        };
        let desc = turbo_session_desc {
            struct_size: size_of::<turbo_session_desc>() as u32,
            max_batch: c.max_batch,
            max_seq: c.max_seq,
            precision: c.precision,
            tuning: 0,
            tuning_budget_ms: 0,
            cpu_threads: 0,
            max_ranges,
        };
        let input_placement = token_input_placement(&api::field(&device_info.backend));
        // A reload's replacement keeps the series of the load it replaces.
        let series = m.staged.as_ref().and_then(|s| s.series.clone()).unwrap_or_default();
        let mut slots = Vec::new();
        for _ in 0..c.sessions {
            let session = model.session(&desc).map_err(fail("turbo_session_create", &SESSION_DESC))?;
            let si = session.info().map_err(fail("turbo_session_get_info", &[]))?;
            let slot_ranges = if desc.max_ranges == 0 { si.max_batch } else { desc.max_ranges };
            let alloc = || {
                let b = ctx
                    .alloc(input_placement, TURBO_DTYPE_I32, si.max_batch, si.max_seq)
                    .map_err(fail("turbo_buffer_alloc", &[]))?;
                Ok::<_, LoadError>((b.host_ptr().map_err(fail("turbo_buffer_host_ptr", &[]))?, b))
            };
            let ((a, ids), (b, mask), (t, types)) = (alloc()?, alloc()?, alloc()?);
            slots.push(Slot {
                mlm_work: Mutex::new(turbo::device::mlm::Work::default()),
                _buffers: [ids, mask, types],
                ptrs: [a, b, t],
                info: si,
                desc,
                max_ranges: AtomicU32::new(slot_ranges),
                series: Arc::clone(&series),
                session,
            });
        }
        #[cfg(feature = "full")]
        let head_steps = crate::progressive::heads::available(&c.bundle).map_err(fail("turbo_model_load", &[]))?;
        let truncate_limit = crate::tasks::truncate_seq(&c.bundle, &info).map_err(fail("turbo_model_load", &[]))?;
        #[cfg(feature = "full")]
        let rerank_calibration =
            crate::results::rerank_highlight::BundleCalibration::load_for_task(info.task, &c.bundle, &info);
        let placement = crate::capabilities::Placement::from_runtime(
            device,
            &device_info,
            slots[0].info.precision,
            slots[0].info.compute_dtype,
        )
        .map_err(fail("turbo_session_get_info", &[]))?;
        let device_label = placement.label;
        let pool = SessionPool::new(slots.len());
        let all = self.batching.read().unwrap_or_else(|e| e.into_inner());
        let batching = match &m.staged {
            Some(s) => s.batching.as_ref(),
            None => crate::config::BatchingConfig::for_model(&all, &m.name),
        };
        let batcher = crate::batching::Batcher::new(batching, slots[0].info.max_batch);
        drop(all);
        let loaded = Loaded {
            slots,
            bundle: c.bundle.clone(),
            model_info: info,
            embed: OnceLock::new(),
            qa,
            #[cfg(feature = "full")]
            rerank_calibration,
            model,
            task: info.task,
            device,
            device_label,
            device_info,
            revision: api::field(&info.revision),
            truncate_limit,
            #[cfg(feature = "full")]
            head_steps,
            vocabulary: m.vocabulary.clone(),
            pool,
            metrics: Arc::clone(&self.metrics),
            series,
            batcher,
        };
        // The caller holds the loading mutex: no other load can have set
        // this entry's load.
        let _ = m.placement.set(placement);
        let _ = m.loaded.set(Arc::new(loaded));
        self.notify_health();
        Ok(())
    }
}

/// The placement of a session's raw token buffers. The Intel NPU and
/// Hailo allocators take TURBO_PLACE_HOST only; every other backend gets
/// pinned host memory.
pub(super) fn token_input_placement(backend: &str) -> u32 {
    if matches!(backend, "npu" | "hailo") { TURBO_PLACE_HOST } else { TURBO_PLACE_PINNED }
}
