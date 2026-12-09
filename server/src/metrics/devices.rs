//! The per-device series: queue depth, sessions by what they are doing,
//! and the device's memory as its backend reports it at the scrape
//! (issue #3240).

use std::collections::BTreeMap;

use super::DeviceLabel;
use super::expo::{Expo, Kind};
use crate::state::State;

#[derive(Default)]
pub(super) struct DeviceStats {
    pub(super) depth: usize,
    pub(super) active: usize,
    pub(super) idle: usize,
    poisoned: usize,
}

impl DeviceStats {
    pub(super) fn record_package_session(&mut self, status: turbo_analysis_embed::encoder::SessionRunStatus) {
        self.active += usize::from(status.active);
        self.idle += usize::from(!status.active);
        self.poisoned += usize::from(status.poisoned);
    }
}

fn labels(dev: &DeviceLabel) -> String {
    format!("device=\"{}\",backend=\"{}\",kind=\"{}\"", dev.device, dev.backend, dev.kind)
}

/// What a device's memory came to: used bytes are total less free, and
/// are known only when the backend reports what is free (0 means it does
/// not, as `turbo_device_info` says).
pub(super) fn memory(total: u64, free: u64) -> (Option<u64>, Option<u64>) {
    let total = (total > 0).then_some(total);
    let used = total.filter(|_| free > 0).map(|t| t.saturating_sub(free));
    (total, used)
}

/// A per-device gauge: its name, its help, and its reading.
type Gauge = (&'static str, &'static str, fn(&DeviceStats) -> usize);

pub(super) fn render(out: &mut Expo, state: &State, device_stats: &BTreeMap<DeviceLabel, DeviceStats>) {
    let gauges: [Gauge; 4] = [
        ("turbo_kserve_device_queue_depth", "Number of documents queued or executing per runtime device.", |s| s.depth),
        (
            "turbo_kserve_device_active_sessions",
            "Number of held sessions currently executing per runtime device.",
            |s| s.active,
        ),
        ("turbo_kserve_device_idle_sessions", "Number of idle sessions available per runtime device.", |s| s.idle),
        (
            "turbo_kserve_device_poisoned_package_sessions",
            "Loaded package encoder sessions with a poisoned run mutex per runtime device.",
            |s| s.poisoned,
        ),
    ];
    for (name, help, value) in gauges {
        out.family(name, Kind::Gauge, help);
        for (dev, stats) in device_stats {
            out.sample(name, &labels(dev), value(stats));
        }
    }

    // Probed at the scrape, so the reading is the device's now. A probe
    // that fails leaves the device out of this scrape.
    let readings: Vec<(String, Option<u64>, Option<u64>)> = match state.runtime.get() {
        Some(rt) => device_stats
            .keys()
            .filter_map(|dev| {
                let info = rt.device_info(dev.device).ok()?;
                let (total, used) = memory(info.memory_total, info.memory_free);
                Some((labels(dev), total, used))
            })
            .collect(),
        None => Vec::new(),
    };
    out.family(
        "turbo_kserve_device_memory_total_bytes",
        Kind::Gauge,
        "Memory of a runtime device in bytes; host memory for a CPU or a device that shares it.",
    );
    for (labels, total, _) in &readings {
        if let Some(total) = total {
            out.sample("turbo_kserve_device_memory_total_bytes", labels, total);
        }
    }
    out.family(
        "turbo_kserve_device_memory_used_bytes",
        Kind::Gauge,
        "Memory of a runtime device in use at the scrape, by every process, in bytes; absent where the backend does not report free memory.",
    );
    for (labels, _, used) in &readings {
        if let Some(used) = used {
            out.sample("turbo_kserve_device_memory_used_bytes", labels, used);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An unknown total or an unknown free reading is no sample, never 0.
    #[test]
    fn unknown_memory_readings_are_left_out() {
        assert_eq!(memory(0, 0), (None, None));
        assert_eq!(memory(0, 5), (None, None));
        assert_eq!(memory(16, 0), (Some(16), None));
        assert_eq!(memory(16, 6), (Some(16), Some(10)));
        assert_eq!(memory(16, 20), (Some(16), Some(0)));
    }
}
