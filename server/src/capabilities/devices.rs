//! What the machine holds: the devices the runtime found and the
//! backends this binary links (`CapabilitiesResponse.devices` and
//! `.backends`, docs/grpc-analysis.md). A client reads them to offer a
//! device before anything is loaded on it.

use std::sync::OnceLock;

use super::execution::{backend_from_name, kind_from_c};
use crate::api::{self, Runtime};
use crate::device::BACKENDS;
use crate::proto::result::{BackendStatus, DetectedDevice, DeviceKind};
use crate::state::State;

/// The devices found and the state of every backend.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Detected {
    pub(crate) devices: Vec<DetectedDevice>,
    pub(crate) backends: Vec<BackendStatus>,
}

/// The first listing this process read. Every runtime of a process sees
/// one machine through one build, so one listing serves them all.
static FOUND: OnceLock<Detected> = OnceLock::new();

/// What the machine holds, read once and kept. The first call creates
/// the server's runtime when no load has yet. A runtime that cannot be
/// created or cannot list its devices gives an empty listing, which is
/// not kept, and the failure is on stderr; the next call reads again.
pub(crate) fn detected(state: &State) -> Detected {
    if let Some(found) = FOUND.get() {
        return found.clone();
    }
    match state.runtime().and_then(detect) {
        Ok(found) => FOUND.get_or_init(|| found).clone(),
        Err(failure) => {
            eprintln!("turbo-kserve: the devices of this machine could not be listed: {}", failure.message);
            Detected::default()
        }
    }
}

/// Reads the runtime's device list and each backend's state.
pub(crate) fn detect(rt: &Runtime) -> api::Result<Detected> {
    let mut devices = Vec::new();
    for index in 0..rt.device_count()? {
        let (backend, ordinal) = rt.device_identity(index)?;
        // A description that cannot be read still leaves the device
        // listed by its name; the runtime logged why.
        devices.push(device(backend, ordinal, rt.device_info(index).ok().as_ref())?);
    }
    let linked = crate::device::linked();
    let failure = |backend: &str| rt.device_probe_failure(backend, 0).ok().flatten();
    Ok(Detected { backends: backends(&linked, &devices, failure)?, devices })
}

fn device(backend: &str, ordinal: u32, info: Option<&turbo::turbo_device_info>) -> api::Result<DetectedDevice> {
    let mut found = DetectedDevice { backend: backend_from_name(backend)?.0 as i32, ordinal, ..Default::default() };
    if let Some(info) = info {
        found.kind = kind_from_c(info.kind).map_or(DeviceKind::Unspecified, |(kind, _)| kind) as i32;
        found.device_name = api::field(&info.name);
        found.arch = api::field(&info.arch);
        found.vendor = api::field(&info.vendor);
        found.memory_total = info.memory_total;
    }
    Ok(found)
}

/// One entry per backend of [`BACKENDS`]: the `linked` ones in their
/// device order, then the rest. `failure` gives why a backend's probe
/// failed, and is asked only for a linked backend with no device.
fn backends(
    linked: &[String],
    devices: &[DetectedDevice],
    failure: impl Fn(&str) -> Option<String>,
) -> api::Result<Vec<BackendStatus>> {
    let absent = BACKENDS.iter().filter(|name| !linked.iter().any(|l| l == *name));
    let mut out = Vec::new();
    for name in linked.iter().map(String::as_str).chain(absent.copied()) {
        let backend = backend_from_name(name)?.0 as i32;
        let is_linked = linked.iter().any(|l| l == name);
        let count = devices.iter().filter(|d| d.backend == backend).count() as u32;
        let probe_failure = if is_linked && count == 0 { failure(name).unwrap_or_default() } else { String::new() };
        out.push(BackendStatus { backend, linked: is_linked, devices: count, probe_failure });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proto::result::DeviceBackend;

    fn found(backend: DeviceBackend, ordinal: u32) -> DetectedDevice {
        DetectedDevice { backend: backend as i32, ordinal, ..Default::default() }
    }

    fn names(linked: &[&str]) -> Vec<String> {
        linked.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn every_backend_is_listed_once_linked_ones_first_in_device_order() {
        let devices =
            [found(DeviceBackend::Levelzero, 0), found(DeviceBackend::Levelzero, 1), found(DeviceBackend::Cpu, 0)];
        let failure = |backend: &str| (backend == "cuda").then(|| "the driver is older than the runtime".to_owned());
        let listed = backends(&names(&["cuda", "levelzero", "cpu"]), &devices, failure).unwrap();
        let row = |b: DeviceBackend, linked: bool, devices: u32, why: &str| BackendStatus {
            backend: b as i32,
            linked,
            devices,
            probe_failure: why.into(),
        };
        assert_eq!(
            listed,
            [
                row(DeviceBackend::Cuda, true, 0, "the driver is older than the runtime"),
                row(DeviceBackend::Levelzero, true, 2, ""),
                row(DeviceBackend::Cpu, true, 1, ""),
                row(DeviceBackend::Metal, false, 0, ""),
                row(DeviceBackend::Hailo, false, 0, ""),
                row(DeviceBackend::Npu, false, 0, ""),
            ]
        );
    }

    /// A failure is reported only where it explains an empty backend:
    /// never for a backend that is not linked, nor for one with devices.
    #[test]
    fn a_probe_failure_is_shown_only_for_a_linked_backend_with_no_device() {
        let devices = [found(DeviceBackend::Cuda, 0), found(DeviceBackend::Cpu, 0)];
        let listed = backends(&names(&["cuda", "cpu"]), &devices, |_| Some("busy".into())).unwrap();
        assert!(listed.iter().all(|b| b.probe_failure.is_empty()), "{listed:?}");
        let listed = backends(&names(&["cuda", "cpu"]), &devices[1..], |_| Some("busy".into())).unwrap();
        assert_eq!(listed[0].probe_failure, "busy");
        assert!(listed[1..].iter().all(|b| b.probe_failure.is_empty()), "{listed:?}");
    }

    #[test]
    fn a_device_whose_description_cannot_be_read_is_still_listed() {
        let d = device("cuda", 1, None).unwrap();
        assert_eq!((d.backend, d.ordinal, d.kind), (DeviceBackend::Cuda as i32, 1, DeviceKind::Unspecified as i32));
        assert!(d.device_name.is_empty() && d.arch.is_empty());
    }

    /// The runtime of this machine, whatever it holds: the CPU is there,
    /// each device's backend is linked, and the counts agree.
    #[test]
    fn the_runtime_of_this_machine_lists_its_cpu_and_agrees_with_its_backends() {
        let rt = Runtime::create().unwrap();
        let Detected { devices, backends } = detect(&rt).unwrap();
        let cpu = devices.last().expect("the CPU is always listed");
        assert_eq!((cpu.backend, cpu.ordinal, cpu.kind), (DeviceBackend::Cpu as i32, 0, DeviceKind::Cpu as i32));
        assert!(!cpu.device_name.is_empty() && !cpu.arch.is_empty(), "{cpu:?}");
        assert!(cpu.memory_total > 0, "{cpu:?}");
        assert_eq!(backends.len(), BACKENDS.len());
        let linked: Vec<&str> =
            backends.iter().filter(|b| b.linked).map(|b| super::super::backend_str(b.backend)).collect();
        assert_eq!(linked, crate::device::linked());
        for b in &backends {
            let count = devices.iter().filter(|d| d.backend == b.backend).count() as u32;
            assert_eq!(b.devices, count, "{b:?}");
            assert!(b.linked || count == 0, "{b:?}");
        }
    }
}
