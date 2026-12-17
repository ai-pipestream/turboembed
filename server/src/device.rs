//! Which runtime device a model loads on.
//!
//! A runtime index is a position: every device of each linked backend,
//! in the order `turbo_version()` lists the backends, the CPU last. When
//! a linked backend lists no device (no driver, no device node, a driver
//! older than the runtime), every later device moves up, so `device=0`
//! that meant a GPU names the next backend's device or the CPU. A device
//! named by its backend and its ordinal there (`cuda:0`, `cpu`) names
//! one device or none, and none is a refusal, never another device. A
//! typed index is refused when a backend linked ahead of its device
//! lists none, as the number then names a different device than on a
//! host where every backend lists its devices. A backend that lists fewer
//! devices than another host's is not seen here: name the device.

use crate::api::{Failure, Runtime, TURBO_E_DEVICE_NOT_FOUND, TURBO_E_DEVICE_UNAVAILABLE};
use crate::config::Device;

/// The backends a device can be named by, as `turbo_device_info.backend`
/// and `turbo_version()` spell them.
pub const BACKENDS: [&str; 6] = ["cpu", "cuda", "levelzero", "metal", "hailo", "npu"];

/// A device named by its backend and its ordinal within that backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Named {
    /// One of [`BACKENDS`].
    pub backend: &'static str,
    pub ordinal: u32,
}

impl std::fmt::Display for Named {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.backend == "cpu" && self.ordinal == 0 {
            return f.write_str("cpu");
        }
        write!(f, "{}:{}", self.backend, self.ordinal)
    }
}

impl Named {
    /// `cpu`, a backend's name (its device 0) or `backend:N`; None for
    /// anything else, `cpu:N` included, as there is one CPU device.
    pub fn parse(s: &str) -> Option<Named> {
        let (name, ordinal) = match s.split_once(':') {
            None => (s, 0),
            Some(("cpu", _)) => return None,
            Some((name, n)) if !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()) => (name, n.parse().ok()?),
            Some(_) => return None,
        };
        let backend = BACKENDS.into_iter().find(|b| *b == name)?;
        Some(Named { backend, ordinal })
    }
}

/// The text a refused device setting names as what is accepted.
pub const ACCEPTED: &str = "select, cpu, cuda[:N], levelzero[:N], metal[:N], hailo[:N], npu[:N] or a runtime index";

/// One listed device: its runtime index, backend and ordinal there.
struct Listed {
    index: u32,
    backend: &'static str,
    ordinal: u32,
}

/// Every device the runtime lists.
fn listed(rt: &Runtime) -> Result<Vec<Listed>, Failure> {
    let mut out = Vec::new();
    for index in 0..rt.device_count()? {
        let (backend, ordinal) = rt.device_identity(index)?;
        out.push(Listed { index, backend, ordinal });
    }
    Ok(out)
}

/// The backends linked into this build, in device order.
pub(crate) fn linked() -> Vec<String> {
    crate::api::version().split_whitespace().skip(1).map(str::to_owned).collect()
}

/// What the runtime lists, as `cuda:0, cpu`, for a refusal's message.
fn listing(devices: &[Listed]) -> String {
    let names: Vec<String> = devices
        .iter()
        .map(|d| if d.backend == "cpu" { "cpu".into() } else { format!("{}:{}", d.backend, d.ordinal) })
        .collect();
    if names.is_empty() { "no device".into() } else { names.join(", ") }
}

fn not_found(message: String) -> Failure {
    Failure::new(TURBO_E_DEVICE_NOT_FOUND, 0, message)
}

/// The runtime index `device` names; `task` is what `select` picks for.
/// A failure probing the named device is DEVICE_UNAVAILABLE. Other missing
/// named devices are DEVICE_NOT_FOUND, as is a typed position the runtime does not list, or one where a backend
/// linked ahead of its device lists none, as its number has moved.
pub fn resolve(rt: &Runtime, device: Device, task: u32) -> Result<u32, Failure> {
    match device {
        Device::Index(i) => Ok(i),
        Device::Select => rt.select(task),
        Device::Named(n) => {
            named(&listed(rt)?, &linked(), n, rt.device_probe_failure(n.backend, n.ordinal)?.as_deref())
        }
        Device::Position(i) => position(&listed(rt)?, &linked(), i),
    }
}

/// [`resolve`] for a named device, given what the runtime lists, the
/// backends linked in device order, and the probe failure applicable to `n`.
fn named(devices: &[Listed], linked: &[String], n: Named, probe_failure: Option<&str>) -> Result<u32, Failure> {
    if let Some(d) = devices.iter().find(|d| d.backend == n.backend && d.ordinal == n.ordinal) {
        return Ok(d.index);
    }
    if !linked.iter().any(|b| b == n.backend) {
        let msg = format!("device {n}: the {} backend is not in this build (linked: {})", n.backend, linked.join(" "));
        return Err(not_found(msg));
    }
    if let Some(why) = probe_failure {
        let msg = format!(
            "device {n}: the {} backend lists no such device ({why}); the runtime lists {}",
            n.backend,
            listing(devices)
        );
        return Err(Failure::new(TURBO_E_DEVICE_UNAVAILABLE, 0, msg));
    }
    let msg =
        format!("device {n}: the {} backend lists no such device; the runtime lists {}", n.backend, listing(devices));
    Err(not_found(msg))
}

/// [`resolve`] for a typed position, as [`named`] is for a name.
fn position(devices: &[Listed], linked: &[String], i: u32) -> Result<u32, Failure> {
    // Only an empty backend linked before index i's own backend
    // moves i; past the end of the list, any empty one may have.
    let own = devices.iter().find(|d| d.index == i).map(|d| d.backend);
    let before = own.and_then(|b| linked.iter().position(|l| l == b)).unwrap_or(linked.len());
    let empty: Vec<&str> =
        linked[..before].iter().filter(|b| !devices.iter().any(|d| d.backend == **b)).map(String::as_str).collect();
    if !empty.is_empty() {
        let msg = format!(
            "device {i}: the {} backend lists no device, so the runtime's device numbers have moved \
             (it lists {}); name the device instead, as cpu or backend:N",
            empty.join(" and "),
            listing(devices)
        );
        return Err(not_found(msg));
    }
    if own.is_none() {
        return Err(not_found(format!("device {i}: the runtime lists no such device (it lists {})", listing(devices))));
    }
    Ok(i)
}

#[cfg(test)]
mod tests {
    use super::{Listed, Named, named, position};
    use crate::api::{TURBO_E_DEVICE_NOT_FOUND, TURBO_E_DEVICE_UNAVAILABLE};

    /// A runtime listing, in index order, from `backend:ordinal` names.
    fn listing(names: &[(&'static str, u32)]) -> Vec<Listed> {
        let at = |(i, &(backend, ordinal)): (usize, &(&'static str, u32))| Listed { index: i as u32, backend, ordinal };
        names.iter().enumerate().map(at).collect()
    }

    fn linked(names: &[&str]) -> Vec<String> {
        names.iter().map(|s| s.to_string()).collect()
    }

    fn refused(r: Result<u32, crate::api::Failure>) -> String {
        let f = r.unwrap_err();
        assert_eq!(f.code, TURBO_E_DEVICE_NOT_FOUND, "{}", f.message);
        f.message
    }

    #[test]
    fn a_named_device_is_found_by_backend_and_ordinal() {
        let gpus = listing(&[("levelzero", 0), ("levelzero", 1), ("cpu", 0)]);
        let l = linked(&["levelzero", "cpu"]);
        let name = |s| Named::parse(s).unwrap();
        assert_eq!(named(&gpus, &l, name("levelzero:1"), None).unwrap(), 1);
        assert_eq!(named(&gpus, &l, name("levelzero"), None).unwrap(), 0);
        assert_eq!(named(&gpus, &l, name("cpu"), None).unwrap(), 2);
        let m = refused(named(&gpus, &l, name("levelzero:2"), None));
        assert!(m.contains("lists no such device; the runtime lists levelzero:0, levelzero:1, cpu"), "{m}");
        let m = refused(named(&gpus, &l, name("cuda:0"), None));
        assert!(m.contains("the cuda backend is not in this build (linked: levelzero cpu)"), "{m}");
    }

    #[test]
    fn a_probe_failure_turns_not_listed_into_device_unavailable_with_the_reason() {
        let gpus = listing(&[("cpu", 0)]);
        let l = linked(&["cuda", "cpu"]);
        let name = |s| Named::parse(s).unwrap();
        let why = "cuda backend, device_info: cudaMemGetInfo: cudaErrorMemoryAllocation: out of memory";
        let f = named(&gpus, &l, name("cuda:0"), Some(why)).unwrap_err();
        assert_eq!(f.code, TURBO_E_DEVICE_UNAVAILABLE, "{}", f.message);
        assert!(f.message.contains("device cuda:0"), "{}", f.message);
        assert!(f.message.contains(why), "{}", f.message);
        assert!(f.message.contains("the runtime lists cpu"), "{}", f.message);
    }

    #[test]
    fn a_working_sibling_does_not_hide_the_requested_devices_failure() {
        let devices = listing(&[("cuda", 0), ("cpu", 0)]);
        let linked = linked(&["cuda", "cpu"]);
        let target = Named::parse("cuda:1").unwrap();
        let e = named(&devices, &linked, target, Some("ordinal 1 probe failed")).unwrap_err();
        assert_eq!(e.code, TURBO_E_DEVICE_UNAVAILABLE);
        assert!(e.message.contains("ordinal 1 probe failed"));
    }

    #[test]
    fn a_position_moves_only_behind_an_empty_backend() {
        // levelzero lists its GPU, npu lists nothing: the GPU keeps 0, the
        // CPU moved from 2 to 1.
        let devices = listing(&[("levelzero", 0), ("cpu", 0)]);
        let l = linked(&["levelzero", "npu", "cpu"]);
        assert_eq!(position(&devices, &l, 0).unwrap(), 0);
        let m = refused(position(&devices, &l, 1));
        assert!(m.contains("the npu backend lists no device, so the runtime's device numbers have moved"), "{m}");
        let m = refused(position(&devices, &l, 7));
        assert!(m.contains("numbers have moved"), "{m}");
        // Every backend lists a device: an index loads where it names.
        let full = listing(&[("cuda", 0), ("cpu", 0)]);
        assert_eq!(position(&full, &linked(&["cuda", "cpu"]), 1).unwrap(), 1);
    }

    #[test]
    fn a_position_past_the_listing_is_refused_naming_what_is_listed() {
        let cpu = listing(&[("cpu", 0)]);
        let m = refused(position(&cpu, &linked(&["cpu"]), 9999));
        assert!(m.contains("device 9999: the runtime lists no such device (it lists cpu)"), "{m}");
    }

    #[test]
    fn names_parse() {
        let n = |backend, ordinal| Some(Named { backend, ordinal });
        assert_eq!(Named::parse("cpu"), n("cpu", 0));
        assert_eq!(Named::parse("cuda"), n("cuda", 0));
        assert_eq!(Named::parse("cuda:3"), n("cuda", 3));
        assert_eq!(Named::parse("levelzero:1"), n("levelzero", 1));
        assert_eq!(Named::parse("metal"), n("metal", 0));
        assert_eq!(Named::parse("hailo:0"), n("hailo", 0));
        assert_eq!(Named::parse("npu:2"), n("npu", 2));
        for bad in ["", "0", "gpu", "cuda:", "cuda:x", "cuda:-1", "cuda:+1", "cpu:0", "CUDA:0", "cuda:0:1"] {
            assert_eq!(Named::parse(bad), None, "{bad:?} parsed");
        }
        assert_eq!(Named::parse("cuda:3").unwrap().to_string(), "cuda:3");
        assert_eq!(Named::parse("cpu").unwrap().to_string(), "cpu");
        // Only built, never parsed; a refusal must name what was asked.
        assert_eq!(Named { backend: "cpu", ordinal: 7 }.to_string(), "cpu:7");
    }
}

#[cfg(all(test, feature = "npu"))]
#[path = "device_probe_tests.rs"]
mod probe_tests;
