//! Runtime-probed execution facts (`#2515`): typed proto `BundleExecution`,
//! Prometheus [`DeviceLabel`], and the one-line placement log emitted per
//! loaded model.

use std::io::Write as _;

use turbo::{
    TURBO_DEVICE_CPU, TURBO_DEVICE_GPU, TURBO_DEVICE_IGPU, TURBO_DEVICE_NPU, TURBO_DTYPE_BF16, TURBO_DTYPE_F16,
    TURBO_DTYPE_F32, TURBO_DTYPE_F64, TURBO_DTYPE_I8, TURBO_DTYPE_I32, TURBO_DTYPE_I64, TURBO_DTYPE_U8,
    TURBO_PRECISION_EXACT, TURBO_PRECISION_FASTEST, TURBO_PRECISION_MODEL, turbo_device_info,
};

use crate::api::{self, Failure, TURBO_E_INTERNAL};
use crate::metrics::DeviceLabel;
use crate::proto::result::{BundleExecution, DeviceBackend, DeviceKind, Dtype, Precision};

/// Validated placement facts read back from the runtime and session at load.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Placement {
    pub(crate) label: DeviceLabel,
    pub(crate) execution: BundleExecution,
}

fn backend_from_name(raw: &str) -> api::Result<(DeviceBackend, &'static str)> {
    match raw {
        "cpu" => Ok((DeviceBackend::Cpu, "cpu")),
        "cuda" => Ok((DeviceBackend::Cuda, "cuda")),
        "levelzero" => Ok((DeviceBackend::Levelzero, "levelzero")),
        "metal" => Ok((DeviceBackend::Metal, "metal")),
        "hailo" => Ok((DeviceBackend::Hailo, "hailo")),
        "npu" => Ok((DeviceBackend::Npu, "npu")),
        other => Err(Failure::new(TURBO_E_INTERNAL, 0, format!("unknown runtime device backend {other:?}"))),
    }
}

fn kind_from_c(raw: u32) -> api::Result<(DeviceKind, &'static str)> {
    match raw {
        TURBO_DEVICE_CPU => Ok((DeviceKind::Cpu, "cpu")),
        TURBO_DEVICE_GPU => Ok((DeviceKind::Gpu, "gpu")),
        TURBO_DEVICE_IGPU => Ok((DeviceKind::Igpu, "igpu")),
        TURBO_DEVICE_NPU => Ok((DeviceKind::Npu, "npu")),
        other => Err(Failure::new(TURBO_E_INTERNAL, 0, format!("unknown runtime device kind {other}"))),
    }
}

fn dtype_from_c(raw: u32) -> api::Result<Dtype> {
    match raw {
        TURBO_DTYPE_I8 => Ok(Dtype::I8),
        TURBO_DTYPE_U8 => Ok(Dtype::U8),
        TURBO_DTYPE_I32 => Ok(Dtype::I32),
        TURBO_DTYPE_I64 => Ok(Dtype::I64),
        TURBO_DTYPE_F16 => Ok(Dtype::F16),
        TURBO_DTYPE_BF16 => Ok(Dtype::Bf16),
        TURBO_DTYPE_F32 => Ok(Dtype::F32),
        TURBO_DTYPE_F64 => Ok(Dtype::F64),
        other => Err(Failure::new(TURBO_E_INTERNAL, 0, format!("unknown session compute dtype {other}"))),
    }
}

fn precision_from_c(raw: u32) -> api::Result<Precision> {
    match raw {
        TURBO_PRECISION_MODEL => Ok(Precision::Model),
        TURBO_PRECISION_FASTEST => Ok(Precision::Fastest),
        TURBO_PRECISION_EXACT => Ok(Precision::Exact),
        other => Err(Failure::new(TURBO_E_INTERNAL, 0, format!("unknown session precision {other}"))),
    }
}

fn sanitize(s: &str) -> String {
    s.chars().map(|c| if c.is_control() { ' ' } else { c }).collect()
}

impl Placement {
    /// Builds [`Placement`] from `turbo_runtime_device_info` and
    /// `turbo_session_get_info` values.
    pub(crate) fn from_runtime(
        device: u32,
        di: &turbo_device_info,
        precision: u32,
        compute_dtype: u32,
    ) -> api::Result<Self> {
        let backend_raw = api::field(&di.backend);
        let (backend_proto, backend) = backend_from_name(&backend_raw)?;
        let (kind_proto, kind) = kind_from_c(di.kind)?;
        let dtype_proto = dtype_from_c(compute_dtype)?;
        let precision_proto = precision_from_c(precision)?;
        Ok(Self {
            label: DeviceLabel { device, backend, kind },
            execution: BundleExecution {
                backend: backend_proto as i32,
                kind: kind_proto as i32,
                device_name: api::field(&di.name),
                ordinal: di.ordinal,
                compute_dtype: dtype_proto as i32,
                precision: precision_proto as i32,
            },
        })
    }

    /// Formats the one-line placement summary logged when `model_name` loads.
    pub(crate) fn format_log(&self, model_name: &str) -> String {
        let precision = Precision::try_from(self.execution.precision).unwrap_or(Precision::Unspecified).as_str_name();
        let dtype = Dtype::try_from(self.execution.compute_dtype).unwrap_or(Dtype::Unspecified).as_str_name();
        format!(
            "turbo-kserve: model {}: backend={} kind={} ordinal={} precision={} dtype={} device={}",
            sanitize(model_name),
            self.label.backend,
            self.label.kind,
            self.execution.ordinal,
            precision,
            dtype,
            sanitize(&self.execution.device_name),
        )
    }

    /// Writes [`Self::format_log`] to stderr without panicking if stderr is closed.
    pub(crate) fn log_stderr(&self, model_name: &str) {
        let _ = writeln!(std::io::stderr(), "{}", self.format_log(model_name));
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::c_char;

    use super::*;

    fn write_c<const N: usize>(buf: &mut [c_char; N], s: &str) {
        buf.fill(0);
        for (dst, &b) in buf.iter_mut().take(N - 1).zip(s.as_bytes()) {
            *dst = c_char::from_ne_bytes(b.to_ne_bytes());
        }
    }

    fn info(backend: &str, kind: u32, ordinal: u32, name: &str) -> turbo_device_info {
        let mut di: turbo_device_info = unsafe { std::mem::zeroed() };
        di.struct_size = size_of::<turbo_device_info>() as u32;
        di.kind = kind;
        di.ordinal = ordinal;
        write_c(&mut di.backend, backend);
        write_c(&mut di.name, name);
        di
    }

    #[test]
    fn maps_every_backend_kind_dtype_and_precision() {
        let backends = [
            ("cpu", DeviceBackend::Cpu, "cpu"),
            ("cuda", DeviceBackend::Cuda, "cuda"),
            ("levelzero", DeviceBackend::Levelzero, "levelzero"),
            ("metal", DeviceBackend::Metal, "metal"),
            ("hailo", DeviceBackend::Hailo, "hailo"),
            ("npu", DeviceBackend::Npu, "npu"),
        ];
        for (raw, want_proto, want_label) in backends {
            let di = info(raw, TURBO_DEVICE_GPU, 2, "Test Accelerator");
            let p = Placement::from_runtime(5, &di, TURBO_PRECISION_FASTEST, TURBO_DTYPE_F16).unwrap();
            assert_eq!(p.label, DeviceLabel { device: 5, backend: want_label, kind: "gpu" });
            assert_eq!(p.execution.backend, want_proto as i32);
            assert_eq!(p.execution.kind, DeviceKind::Gpu as i32);
            assert_eq!(p.execution.ordinal, 2);
            assert_eq!(p.execution.device_name, "Test Accelerator");
            assert_eq!(p.execution.precision, Precision::Fastest as i32);
            assert_eq!(p.execution.compute_dtype, Dtype::F16 as i32);
        }

        let kinds = [
            (TURBO_DEVICE_CPU, DeviceKind::Cpu, "cpu"),
            (TURBO_DEVICE_GPU, DeviceKind::Gpu, "gpu"),
            (TURBO_DEVICE_IGPU, DeviceKind::Igpu, "igpu"),
            (TURBO_DEVICE_NPU, DeviceKind::Npu, "npu"),
        ];
        for (raw, want_proto, want_label) in kinds {
            let di = info("cpu", raw, 0, "Dev");
            let p = Placement::from_runtime(0, &di, TURBO_PRECISION_MODEL, TURBO_DTYPE_F32).unwrap();
            assert_eq!(p.label.kind, want_label);
            assert_eq!(p.execution.kind, want_proto as i32);
        }

        let dtypes = [
            (TURBO_DTYPE_I8, Dtype::I8),
            (TURBO_DTYPE_U8, Dtype::U8),
            (TURBO_DTYPE_I32, Dtype::I32),
            (TURBO_DTYPE_I64, Dtype::I64),
            (TURBO_DTYPE_F16, Dtype::F16),
            (TURBO_DTYPE_BF16, Dtype::Bf16),
            (TURBO_DTYPE_F32, Dtype::F32),
            (TURBO_DTYPE_F64, Dtype::F64),
        ];
        for (raw, want) in dtypes {
            let di = info("cpu", TURBO_DEVICE_CPU, 0, "CPU");
            let p = Placement::from_runtime(0, &di, TURBO_PRECISION_EXACT, raw).unwrap();
            assert_eq!(p.execution.compute_dtype, want as i32);
            assert_eq!(p.execution.precision, Precision::Exact as i32);
        }
    }

    #[test]
    fn refuses_unknown_runtime_enums_and_formats_log_line_cleanly() {
        let bad_backend = info("vulkan", TURBO_DEVICE_GPU, 0, "GPU");
        assert_eq!(Placement::from_runtime(0, &bad_backend, 0, TURBO_DTYPE_F32).unwrap_err().code, TURBO_E_INTERNAL);

        let bad_kind = info("cpu", 99, 0, "CPU");
        assert_eq!(Placement::from_runtime(0, &bad_kind, 0, TURBO_DTYPE_F32).unwrap_err().code, TURBO_E_INTERNAL);

        let ok = info("cuda", TURBO_DEVICE_GPU, 1, "GPU\nWith\rControls");
        assert_eq!(Placement::from_runtime(0, &ok, 99, TURBO_DTYPE_F32).unwrap_err().code, TURBO_E_INTERNAL);
        assert_eq!(Placement::from_runtime(0, &ok, 0, 99).unwrap_err().code, TURBO_E_INTERNAL);

        let p = Placement::from_runtime(0, &ok, TURBO_PRECISION_MODEL, TURBO_DTYPE_F32).unwrap();
        assert_eq!(
            p.format_log("my\nmodel"),
            "turbo-kserve: model my model: backend=cuda kind=gpu ordinal=1 precision=PRECISION_MODEL dtype=DTYPE_F32 device=GPU With Controls"
        );
    }
}
