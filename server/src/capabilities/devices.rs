//! What the machine holds: the devices the runtime found and the
//! backends this binary links (`CapabilitiesResponse.devices` and
//! `.backends`, docs/grpc-analysis.md). A client reads them to offer a
//! device before anything is loaded on it.

use std::sync::{Mutex, OnceLock};

use super::execution::{backend_from_name, kind_from_c};
use crate::api::{self, Runtime};
use crate::device::BACKENDS;
use crate::proto::result::{BackendStatus, DetectedDevice, DeviceBackend, DeviceKind};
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

/// Held while a listing is read, so polls that arrive together while
/// nothing is kept wait for one read instead of each asking the devices.
static READING: Mutex<()> = Mutex::new(());

/// What the machine holds, read once and kept. Every server creates
/// its own runtime here when no load has yet, so what its probes logged
/// is in its own `runtime_warnings`; the listing itself is asked of the
/// first runtime only. A runtime that cannot be created or cannot list
/// its devices gives an empty listing, which is not kept, and the
/// failure is on stderr; the next call reads again.
pub(crate) fn detected(state: &State) -> Detected {
    let read = state.runtime().and_then(|rt| kept(&FOUND, || detect(rt)));
    read.unwrap_or_else(|failure| {
        eprintln!("turbo-kserve: the devices of this machine could not be listed: {}", failure.message);
        Detected::default()
    })
}

/// Whether [`detected`] has nothing left to create or read for `state`,
/// so it answers at once.
pub(crate) fn ready(state: &State) -> bool {
    state.runtime.get().is_some() && FOUND.get().is_some()
}

/// The listing in `cell`, read with `read` only while there is none: a
/// client polls `Capabilities`, and no poll asks the devices again.
/// One read runs at a time; a caller that waited finds the listing kept.
fn kept(cell: &OnceLock<Detected>, read: impl FnOnce() -> api::Result<Detected>) -> api::Result<Detected> {
    if let Some(found) = cell.get() {
        return Ok(found.clone());
    }
    // A read that panicked left nothing kept, so the lock is still good.
    let _reading = READING.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(found) = cell.get() {
        return Ok(found.clone());
    }
    let found = read()?;
    Ok(cell.get_or_init(|| found).clone())
}

/// Reads the runtime's device list and each backend's state.
pub(crate) fn detect(rt: &Runtime) -> api::Result<Detected> {
    let mut devices = Vec::new();
    for index in 0..rt.device_count()? {
        let (backend, ordinal) = rt.device_identity(index)?;
        // A description that cannot be read still leaves the device
        // listed by its name; the runtime logged why.
        devices.push(device(backend, ordinal, rt.device_info(index).ok().as_ref()));
    }
    let linked = crate::device::linked();
    // Every failure the backend recorded, joined: a backend that lists
    // one device may have failed to probe another.
    let failure = |backend: &str| rt.probe_failure(backend).ok().flatten();
    Ok(Detected { backends: backends(&linked, &devices, failure), devices })
}

/// One device. A backend name this build has no wire value for (a
/// newer runtime) leaves the device listed with no backend.
fn device(backend: &str, ordinal: u32, info: Option<&turbo::turbo_device_info>) -> DetectedDevice {
    let backend = backend_from_name(backend).map_or(DeviceBackend::Unspecified, |(b, _)| b) as i32;
    let mut found = DetectedDevice { backend, ordinal, ..Default::default() };
    if let Some(info) = info {
        found.kind = kind_from_c(info.kind).map_or(DeviceKind::Unspecified, |(kind, _)| kind) as i32;
        found.device_name = api::field(&info.name);
        found.arch = api::field(&info.arch);
        found.vendor = api::field(&info.vendor);
        found.memory_total = info.memory_total;
    }
    found
}

/// One entry per backend of [`BACKENDS`]: the `linked` ones in their
/// device order, then the rest. `failure` gives what a backend's probes
/// failed with, and is asked of every linked backend: one that lists a
/// device may still have lost another. A linked name this build cannot
/// put on the wire has no entry; its devices are listed with no backend.
fn backends(
    linked: &[String],
    devices: &[DetectedDevice],
    failure: impl Fn(&str) -> Option<String>,
) -> Vec<BackendStatus> {
    let absent = BACKENDS.iter().filter(|name| !linked.iter().any(|l| l == *name));
    let mut out = Vec::new();
    for name in linked.iter().map(String::as_str).chain(absent.copied()) {
        let Ok((backend, _)) = backend_from_name(name) else { continue };
        let backend = backend as i32;
        let is_linked = linked.iter().any(|l| l == name);
        let count = devices.iter().filter(|d| d.backend == backend).count() as u32;
        let probe_failure = if is_linked { failure(name).unwrap_or_default() } else { String::new() };
        out.push(BackendStatus { backend, linked: is_linked, devices: count, probe_failure });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let listed = backends(&names(&["cuda", "levelzero", "cpu"]), &devices, failure);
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

    /// A failure is reported for a linked backend whether or not it
    /// lists a device: of two GPUs, one may have failed its probe. A
    /// backend that is not linked is never asked.
    #[test]
    fn a_probe_failure_is_shown_for_a_linked_backend_that_also_lists_a_device() {
        let devices = [found(DeviceBackend::Cuda, 0), found(DeviceBackend::Cpu, 0)];
        let failure = |backend: &str| match backend {
            "cuda" => Some("device 1: busy".to_owned()),
            "cpu" => None,
            other => panic!("{other} is not linked and was asked"),
        };
        let listed = backends(&names(&["cuda", "cpu"]), &devices, failure);
        assert_eq!((listed[0].devices, listed[0].probe_failure.as_str()), (1, "device 1: busy"));
        assert!(listed[1..].iter().all(|b| b.probe_failure.is_empty()), "{listed:?}");
        let listed = backends(&names(&["cuda", "cpu"]), &devices[1..], failure);
        assert_eq!((listed[0].devices, listed[0].probe_failure.as_str()), (0, "device 1: busy"));
    }

    /// Each server of a process creates its own runtime on its first
    /// listing, though the listing itself is shared: its warnings are
    /// then its own, and a later load finds the runtime there.
    #[test]
    fn every_server_creates_its_runtime_on_its_first_listing() {
        let (first, second, third) = (
            State::new(Vec::new(), Vec::new()),
            State::new(Vec::new(), Vec::new()),
            State::new(Vec::new(), Vec::new()),
        );
        let listing = detected(&first);
        assert!(listing.devices.iter().any(|d| d.backend == DeviceBackend::Cpu as i32), "{listing:?}");
        assert!(ready(&first) && !ready(&second), "the listing is kept, and the second server has no runtime yet");
        assert_eq!(detected(&second), listing);
        assert!(second.runtime.get().is_some() && ready(&second));
        assert!(third.runtime.get().is_none() && !ready(&third));
    }

    /// A poll does not ask the devices again, and a read that failed is
    /// not kept.
    #[test]
    fn the_listing_is_read_until_one_read_succeeds_and_never_after() {
        let (cell, reads) = (OnceLock::new(), std::cell::Cell::new(0));
        let listing = Detected { devices: vec![found(DeviceBackend::Cpu, 0)], backends: Vec::new() };
        let read = || {
            reads.set(reads.get() + 1);
            if reads.get() == 1 { Err(api::Failure::new(13, 0, "no driver")) } else { Ok(listing.clone()) }
        };
        assert_eq!(kept(&cell, read).unwrap_err().message, "no driver");
        assert_eq!(kept(&cell, read).unwrap(), listing);
        assert_eq!((kept(&cell, read).unwrap(), reads.get()), (listing.clone(), 2));
    }

    /// A runtime newer than this build may name a backend the wire has
    /// no value for: its devices are listed with no backend, and the
    /// rest of the listing stands.
    #[test]
    fn a_backend_this_build_cannot_name_leaves_the_rest_listed() {
        let d = device("vulkan", 0, None);
        assert_eq!((d.backend, d.ordinal), (DeviceBackend::Unspecified as i32, 0));
        let devices = [d, found(DeviceBackend::Cpu, 0)];
        let listed = backends(&names(&["vulkan", "cpu"]), &devices, |_| None);
        assert_eq!(listed.len(), BACKENDS.len(), "{listed:?}");
        assert!(listed.iter().all(|b| b.backend != DeviceBackend::Unspecified as i32), "{listed:?}");
        assert_eq!((listed[0].backend, listed[0].linked, listed[0].devices), (DeviceBackend::Cpu as i32, true, 1));
    }

    /// Clients that poll at once while nothing is kept ask the devices
    /// once between them: a listing can take seconds on a GPU host.
    #[test]
    fn concurrent_first_reads_ask_the_devices_once() {
        let cell = OnceLock::new();
        let reads = std::sync::atomic::AtomicU32::new(0);
        let start = std::sync::Barrier::new(4);
        let listing = Detected { devices: vec![found(DeviceBackend::Cpu, 0)], backends: Vec::new() };
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    start.wait();
                    let got = kept(&cell, || {
                        reads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(100));
                        Ok(listing.clone())
                    });
                    assert_eq!(got.unwrap(), listing);
                });
            }
        });
        assert_eq!(reads.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[test]
    fn a_device_whose_description_cannot_be_read_is_still_listed() {
        let d = device("cuda", 1, None);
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
