//! The device queue-depth charge of a GLiNER or GLiNER2 package: the
//! documents a package step is computing count on the package's device
//! in `turbo_kserve_device_queue_depth` until the step's guard drops.

use std::sync::Arc;

use super::{DeviceLabel, Metrics};
use crate::state::{Served, State};

#[derive(Clone)]
pub(crate) struct DeviceQueue {
    metrics: Arc<Metrics>,
    label: DeviceLabel,
}

impl DeviceQueue {
    pub(crate) fn for_package(state: &State, served: &Served) -> Option<Self> {
        served.placement.get().map(|p| Self { metrics: Arc::clone(&state.metrics), label: p.label })
    }

    pub(crate) fn enter(&self, count: usize) -> DeviceQueueGuard<'_> {
        self.metrics.add_device_queue(self.label, count);
        DeviceQueueGuard { queue: self, count }
    }
}

pub(crate) struct DeviceQueueGuard<'a> {
    queue: &'a DeviceQueue,
    count: usize,
}

impl Drop for DeviceQueueGuard<'_> {
    fn drop(&mut self) {
        self.queue.metrics.sub_device_queue(self.queue.label, self.count);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlapping_package_work_releases_its_own_queue_charge_on_error() {
        let metrics = Arc::new(Metrics::default());
        let label = DeviceLabel { device: 0, backend: "cpu", kind: "cpu" };
        let queue = DeviceQueue { metrics: Arc::clone(&metrics), label };
        let depth = || metrics.device_queued.lock().unwrap().get(&label).copied().unwrap_or(0);
        {
            let _first = queue.enter(2);
            let fail = || -> Result<(), ()> {
                let _second = queue.enter(1);
                assert_eq!(depth(), 3);
                Err(())
            };
            assert!(fail().is_err());
            assert_eq!(depth(), 2);
        }
        assert_eq!(depth(), 0);
    }
}
