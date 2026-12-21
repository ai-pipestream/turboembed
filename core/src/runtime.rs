//! Device enumeration and capability resolution for a runtime.

use super::*;

/// A backend enumeration or device probe failure recorded when a runtime is
/// created so device lookups report why that backend listed nothing.
pub(crate) struct ProbeFailure {
    pub(crate) backend: &'static str,
    // None means the count failed before any ordinal could be probed.
    ordinal: Option<u32>,
    pub(crate) error: Error,
}

impl Runtime {
    pub(super) fn log(&self, level: u32, message: &str) {
        if let Some(f) = self.log {
            let t = turbo_text { ptr: message.as_ptr() as *const c_char, len: message.len() as u64 };
            unsafe { f(self.log_user_data as *mut c_void, level, t) };
        }
    }

    pub(super) fn device(&self, index: u32) -> Result<&Device> {
        self.devices.get(index as usize).ok_or_else(|| {
            Error::new(INVALID_ARGUMENT, format!("device {index}: the runtime has {} devices", self.devices.len()))
        })
    }

    /// Every device each linked backend lists. A backend whose probe fails
    /// lists nothing, the failure is recorded and logged, and a table of the
    /// wrong size fails the runtime.
    pub(super) fn enumerate(&mut self) -> Result<()> {
        self.enumerate_backends(backend::linked())
    }

    pub(crate) fn enumerate_backends(&mut self, backends: &[&'static backend::turbo_backend]) -> Result<()> {
        for &b in backends {
            backend::check_table(b)?;
            let mut n = 0u32;
            if let Err(e) = backend::check(b, "device_count", |err| unsafe { (b.device_count)(&mut n, err) }) {
                self.log(LOG_WARNING, &e.message);
                self.probe_failures.push(ProbeFailure { backend: b.name(), ordinal: None, error: e });
                continue;
            }
            let before = self.devices.len();
            for ordinal in 0..n {
                match probe(b, ordinal) {
                    Ok(info) => self.devices.push(Device { backend: b, ordinal, info }),
                    Err(e) => {
                        self.log(LOG_WARNING, &e.message);
                        self.probe_failures.push(ProbeFailure { backend: b.name(), ordinal: Some(ordinal), error: e });
                    }
                }
            }
            // Said for every linked backend, so a log shows where each
            // device index came from and which backend gave none (#2512).
            let listed = self.devices.len() - before;
            let unit = if listed == 1 { "device" } else { "devices" };
            self.log(LOG_INFO, &format!("the {} backend lists {listed} {unit}", b.name()));
        }
        Ok(())
    }

    /// Recorded enumeration or probe failure messages for `backend`, if any.
    pub(crate) fn probe_failure(&self, backend: &str) -> Option<String> {
        let msgs: Vec<&str> =
            self.probe_failures.iter().filter(|f| f.backend == backend).map(|f| f.error.message.as_str()).collect();
        (!msgs.is_empty()).then(|| msgs.join("; "))
    }

    pub(crate) fn device_probe_failure(&self, backend: &str, ordinal: u32) -> Option<&str> {
        self.probe_failures
            .iter()
            .find(|f| f.backend == backend && (f.ordinal.is_none() || f.ordinal == Some(ordinal)))
            .map(|f| f.error.message.as_str())
    }

    /// First runtime device index whose backend is `backend`, or `DEVICE_UNAVAILABLE`
    /// with the backend's recorded probe failure if it listed nothing because probing failed.
    pub(crate) fn backend_device(&self, backend: &str) -> Result<u32> {
        if let Some(i) = self.devices.iter().position(|d| d.backend.name() == backend) {
            return Ok(i as u32);
        }
        let n = self.devices.len();
        if let Some(why) = self.probe_failure(backend) {
            return Err(Error::new(
                status::DEVICE_UNAVAILABLE,
                format!("no {backend} device is listed among {n}: {why}"),
            ));
        }
        Err(Error::new(status::DEVICE_NOT_FOUND, format!("no {backend} device is listed among {n}")))
    }

    /// A bare backend picks its first listed device. An explicit ordinal
    /// must match even when a failed probe left a gap in the listing.
    pub(crate) fn named_device(&self, name: &str) -> Result<u32> {
        let Some((backend, number)) = name.split_once(':') else {
            return self.backend_device(name);
        };
        let invalid = || Error::new(INVALID_ARGUMENT, format!("expected backend:ordinal, got {name:?}"));
        if backend.is_empty() || !number.bytes().all(|b| b.is_ascii_digit()) {
            return Err(invalid());
        }
        let ordinal = number.parse::<u32>().map_err(|_| invalid())?;
        if let Some(i) = self.devices.iter().position(|d| d.backend.name() == backend && d.ordinal == ordinal) {
            return Ok(i as u32);
        }
        if let Some(why) = self.device_probe_failure(backend, ordinal) {
            return Err(Error::new(status::DEVICE_UNAVAILABLE, format!("{name} is unavailable: {why}")));
        }
        Err(Error::new(status::DEVICE_NOT_FOUND, format!("no device named {name} is listed")))
    }

    /// The (device, task, precision) cell. The backend says what it has
    /// built; SUPPORTED needs a benchmark record compiled into this build
    /// that backs it (record.rs, docs/benchmarks.md), and then its numbers
    /// are the record's.
    pub(super) fn capability(&self, index: u32, task: u32, precision: u32) -> Result<turbo_capability> {
        let d = self.device(index)?;
        if task != TURBO_TASK_EMBED && task != TURBO_TASK_RERANK && task != TURBO_TASK_EXTRACTIVE_QA {
            return Err(Error::new(INVALID_ENUM, format!("task: {task} is not a TURBO_TASK_* value")));
        }
        if precision > TURBO_PRECISION_EXACT {
            return Err(Error::new(INVALID_ENUM, format!("precision: {precision} is not a TURBO_PRECISION_* value")));
        }
        let mut cap: turbo_capability = unsafe { std::mem::zeroed() };
        cap.struct_size = size_of::<turbo_capability>() as u32;
        let b = d.backend;
        // Both score tasks run through the embedding encoder. Its availability
        // and dtype apply to them, but its benchmark and cosine do not.
        backend::check(b, "capability", |err| unsafe {
            (b.capability)(
                d.ordinal,
                TURBO_TASK_EMBED,
                precision,
                &mut cap.status,
                &mut cap.dtype,
                &mut cap.options_honored,
                cap.reason.as_mut_ptr(),
                cap.reason.len() as u32,
                err,
            )
        })?;
        match cap.status {
            backend::TURBO_CAP_UNSUPPORTED => {
                // A cell that does not run computes in nothing.
                cap.dtype = 0;
                cap.options_honored = 0;
            }
            backend::TURBO_CAP_EXPERIMENTAL => {
                // The options the core applies before a backend sees the rows.
                cap.options_honored |= session::CORE_HONORED;
                let missing = match task {
                    TURBO_TASK_RERANK if !b.runs_rerank() => {
                        Some("rerank has run on the CPU, CUDA, Level Zero and Metal only")
                    }
                    // Capability is per device. Rule 6 still requires an
                    // actual IR in the selected QA bundle for the NPU.
                    TURBO_TASK_EXTRACTIVE_QA
                        if b.formats() & backend::format_bit(backend::TURBO_FORMAT_SAFETENSORS) == 0
                            && !(b.name() == "npu"
                                && b.formats() & backend::format_bit(backend::TURBO_FORMAT_OPENVINO_IR) != 0) =>
                    {
                        Some("extractive QA needs raw safetensors weights or an NPU OpenVINO IR encoder")
                    }
                    TURBO_TASK_EXTRACTIVE_QA
                        if b.name() != "cpu" && backend::offered!(b, embed_write_ranges).is_err() =>
                    {
                        Some("extractive QA needs range writes, which this backend does not offer")
                    }
                    _ => None,
                };
                if let Some(reason) = missing {
                    cap.status = backend::TURBO_CAP_UNSUPPORTED;
                    cap.dtype = 0;
                    cap.options_honored = 0;
                    write_str(&mut cap.reason, reason);
                    return Ok(cap);
                }
                if task == TURBO_TASK_RERANK {
                    cap.options_honored = 0b111;
                }
                let graph_format = cell_graph_format(b.name(), d.ordinal);
                let cell = record::Cell {
                    arch: &cstr(&d.info.arch),
                    name: &cstr(&d.info.name),
                    cpu: d.info.kind == TURBO_DEVICE_CPU,
                    backend: b.name(),
                    task,
                    precision,
                    dtype: cap.dtype,
                    version: record::library_version(),
                    os: std::env::consts::OS,
                    graph_format,
                };
                match record::decide_embedded(&cell) {
                    record::Verdict::Supported { benchmark, cosine_floor, speed_ratio } => {
                        cap.status = backend::TURBO_CAP_SUPPORTED;
                        cap.cosine_floor = cosine_floor as f32;
                        cap.speed_ratio = speed_ratio as f32;
                        write_str(&mut cap.benchmark, &benchmark);
                        write_str(&mut cap.reason, "");
                    }
                    record::Verdict::Not(why) => write_str(&mut cap.reason, &why),
                }
            }
            s => {
                return Err(Error::new(
                    status::INTERNAL,
                    format!(
                        "{} backend reported status {s}; only EXPERIMENTAL or UNSUPPORTED are its to report",
                        b.name()
                    ),
                ));
            }
        }
        Ok(cap)
    }
}

/// The graph format an npu device loads, so a NGRAPH_LITE record and a
/// NATIVE record are different cells. None for every other backend.
pub(super) fn cell_graph_format(backend: &str, ordinal: u32) -> Option<&'static str> {
    #[cfg(feature = "npu")]
    if backend == "npu" {
        return crate::npu::load_format(ordinal);
    }
    let _ = (backend, ordinal);
    None
}

/// Ask a backend about one of its devices, now.
pub(super) fn probe(b: &'static backend::turbo_backend, ordinal: u32) -> Result<turbo_device_info> {
    let mut info: turbo_device_info = unsafe { std::mem::zeroed() };
    info.struct_size = size_of::<turbo_device_info>() as u32;
    backend::check(b, "device_info", |err| unsafe { (b.device_info)(ordinal, &mut info, err) })?;
    info.struct_size = size_of::<turbo_device_info>() as u32;
    write_str(&mut info.backend, b.name());
    Ok(info)
}

const MAX_RUNTIME_WARNINGS: usize = 64;

/// Warning and error messages collected from a `turbo_runtime`'s log callback
/// for a safe Rust session wrapper (`ExtractiveQa`, `Reranker`).
///
/// Declare this field after the raw C handles on the owning struct and
/// release `turbo_runtime` in the owner's `Drop::drop` impl so every handle
/// referencing `log_user_data` is released before this allocation drops.
pub(crate) struct RuntimeWarnings(*mut std::sync::Mutex<Vec<String>>);

// SAFETY: the pointee is `Mutex<Vec<String>>`, which is `Send + Sync`.
unsafe impl Send for RuntimeWarnings {}

impl RuntimeWarnings {
    pub(crate) fn new() -> Self {
        Self(Box::into_raw(Box::new(std::sync::Mutex::new(Vec::new()))))
    }

    pub(crate) fn runtime_desc(&self) -> turbo_runtime_desc {
        turbo_runtime_desc {
            struct_size: size_of::<turbo_runtime_desc>() as u32,
            reserved: 0,
            log: Some(collect_runtime_warning),
            log_user_data: self.0.cast(),
        }
    }

    pub(crate) fn snapshot(&self) -> Vec<String> {
        let lock = unsafe { &*self.0 };
        lock.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }
}

impl Drop for RuntimeWarnings {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { drop(Box::from_raw(self.0)) };
        }
    }
}

pub(crate) unsafe extern "C" fn collect_runtime_warning(user_data: *mut c_void, level: u32, message: turbo_text) {
    if level > LOG_WARNING || user_data.is_null() {
        return;
    }
    let bytes = if message.len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(message.ptr.cast::<u8>(), message.len as usize) }
    };
    let lock = unsafe { &*(user_data as *const std::sync::Mutex<Vec<String>>) };
    let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
    if guard.len() < MAX_RUNTIME_WARNINGS {
        guard.push(String::from_utf8_lossy(bytes).into_owned());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    #[test]
    fn runtime_warnings_collects_errors_and_warnings_only() {
        let warnings = RuntimeWarnings::new();
        let desc = warnings.runtime_desc();
        let cb = desc.log.expect("log callback installed");
        let send = |level: u32, s: &str| {
            let t = turbo_text { ptr: s.as_ptr().cast(), len: s.len() as u64 };
            unsafe { cb(desc.log_user_data, level, t) };
        };
        send(0, "error zero");
        send(LOG_WARNING, "levelzero device 0: oneDNN not used");
        send(LOG_INFO, "info ignored");
        send(3, "debug ignored");
        unsafe { cb(desc.log_user_data, LOG_WARNING, turbo_text { ptr: ptr::null(), len: 0 }) };
        assert_eq!(
            warnings.snapshot(),
            vec!["error zero".to_owned(), "levelzero device 0: oneDNN not used".to_owned(), String::new(),]
        );
    }

    #[test]
    fn runtime_warnings_caps_stored_messages() {
        let warnings = RuntimeWarnings::new();
        let desc = warnings.runtime_desc();
        let cb = desc.log.expect("log callback installed");
        for i in 0..(MAX_RUNTIME_WARNINGS + 10) {
            let msg = format!("warning {i}");
            let t = turbo_text { ptr: msg.as_ptr().cast(), len: msg.len() as u64 };
            unsafe { cb(desc.log_user_data, LOG_WARNING, t) };
        }
        let snap = warnings.snapshot();
        assert_eq!(snap.len(), MAX_RUNTIME_WARNINGS);
        assert_eq!(snap.first().map(String::as_str), Some("warning 0"));
        assert_eq!(snap.last().map(String::as_str), Some(format!("warning {}", MAX_RUNTIME_WARNINGS - 1).as_str()));
    }
}

#[cfg(all(test, feature = "cpu"))]
mod task_capability_tests;

#[cfg(all(test, feature = "cpu"))]
#[path = "runtime/probe_failure_tests.rs"]
mod probe_failure_tests;
