//! The two histogram shapes the registry keeps: seconds and row counts.

use super::expo::Expo;

pub(super) const LATENCY_BUCKETS: [f64; 14] =
    [0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0];

pub(super) const BATCH_BUCKETS: [f64; 9] = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0];

/// Durations in seconds.
#[derive(Default)]
pub(super) struct LatencyHist {
    buckets: [u64; LATENCY_BUCKETS.len()],
    sum: f64,
    pub(super) count: u64,
}

impl LatencyHist {
    pub(super) fn observe(&mut self, secs: f64) {
        for (b, &bound) in self.buckets.iter_mut().zip(&LATENCY_BUCKETS) {
            if secs <= bound {
                *b += 1;
            }
        }
        self.sum += secs;
        self.count += 1;
    }

    pub(super) fn render(&self, out: &mut Expo, name: &str, labels: &str) {
        out.histogram(name, labels, &LATENCY_BUCKETS, &self.buckets, format_args!("{:.6}", self.sum), self.count);
    }
}

/// Rows per forward pass.
#[derive(Default)]
pub(super) struct BatchHist {
    buckets: [u64; BATCH_BUCKETS.len()],
    sum: u64,
    pub(super) count: u64,
}

impl BatchHist {
    pub(super) fn observe(&mut self, n: usize) {
        let v = n as u64;
        for (b, &bound) in self.buckets.iter_mut().zip(&BATCH_BUCKETS) {
            if v as f64 <= bound {
                *b += 1;
            }
        }
        self.sum += v;
        self.count += 1;
    }

    pub(super) fn render(&self, out: &mut Expo, name: &str, labels: &str) {
        out.histogram(name, labels, &BATCH_BUCKETS, &self.buckets, self.sum, self.count);
    }
}
