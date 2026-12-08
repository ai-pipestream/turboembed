//! The process and build series every Prometheus client library serves
//! (issue #3240): `process_cpu_seconds_total`,
//! `process_resident_memory_bytes`, `process_start_time_seconds` and
//! `turbo_kserve_build_info`. CPU time is read with `getrusage` on Unix
//! and resident memory from `/proc/self/statm` on Linux; where the host
//! gives neither, the series is left out, never served as 0.

use std::time::{SystemTime, UNIX_EPOCH};

use super::expo::{Expo, Kind, escaped};

/// The commit the binary was built from: `TURBO_KSERVE_BUILD_COMMIT` at
/// build time, else `unknown`.
const BUILD_COMMIT: &str = match option_env!("TURBO_KSERVE_BUILD_COMMIT") {
    Some(c) => c,
    None => "unknown",
};

/// When the registry was made, which is when the server started.
pub(super) struct Started(f64);

impl Default for Started {
    fn default() -> Self {
        Self(SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64()))
    }
}

/// User plus system CPU seconds of this process.
#[cfg(unix)]
fn cpu_seconds() -> Option<f64> {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) } != 0 {
        return None;
    }
    let secs = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
    Some(secs(usage.ru_utime) + secs(usage.ru_stime))
}

#[cfg(not(unix))]
fn cpu_seconds() -> Option<f64> {
    None
}

/// The resident pages of a `/proc/self/statm` line: its second field.
/// Linux alone reads one; the tests parse sample lines everywhere.
#[cfg(any(target_os = "linux", test))]
fn statm_resident_pages(statm: &str) -> Option<u64> {
    statm.split_ascii_whitespace().nth(1)?.parse().ok()
}

/// Resident memory of this process in bytes.
#[cfg(target_os = "linux")]
fn resident_bytes() -> Option<u64> {
    let pages = statm_resident_pages(&std::fs::read_to_string("/proc/self/statm").ok()?)?;
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    (page > 0).then(|| pages.saturating_mul(page as u64))
}

#[cfg(not(target_os = "linux"))]
fn resident_bytes() -> Option<u64> {
    None
}

pub(super) fn render(out: &mut Expo, started: &Started) {
    if let Some(cpu) = cpu_seconds() {
        out.family("process_cpu_seconds_total", Kind::Counter, "Total user and system CPU time spent in seconds.");
        out.sample("process_cpu_seconds_total", "", format_args!("{cpu:.6}"));
    }
    if let Some(bytes) = resident_bytes() {
        out.family("process_resident_memory_bytes", Kind::Gauge, "Resident memory size in bytes.");
        out.sample("process_resident_memory_bytes", "", bytes);
    }
    out.family("process_start_time_seconds", Kind::Gauge, "Start time of the server since the Unix epoch in seconds.");
    out.sample("process_start_time_seconds", "", format_args!("{:.3}", started.0));
    out.family("turbo_kserve_build_info", Kind::Info, "The server build: its crate version and source commit.");
    let labels = format!("version=\"{}\",commit=\"{}\"", env!("CARGO_PKG_VERSION"), escaped(BUILD_COMMIT));
    out.sample("turbo_kserve_build_info", &labels, 1);
}

#[cfg(test)]
mod tests {
    use super::super::expo::Format;
    use super::*;

    #[test]
    fn statm_gives_the_resident_page_count() {
        assert_eq!(statm_resident_pages("51234 2048 900 12 0 4000 0\n"), Some(2048));
        assert_eq!(statm_resident_pages("51234"), None);
        assert_eq!(statm_resident_pages("a b"), None);
    }

    /// The build and start series are always there; on Linux the CPU and
    /// memory ones are too, and are not zero for a running test.
    #[test]
    fn the_process_series_carry_real_readings() {
        let mut out = Expo::new(Format::Text);
        render(&mut out, &Started::default());
        let out = out.finish();
        let value = |name: &str| -> Option<f64> {
            let line = out.lines().find(|l| l.starts_with(name) && !l.starts_with('#'))?;
            line.rsplit(' ').next()?.parse().ok()
        };
        assert!(value("process_start_time_seconds").unwrap() > 1.7e9, "{out}");
        let build = format!("turbo_kserve_build_info{{version=\"{}\",commit=\"", env!("CARGO_PKG_VERSION"));
        assert!(out.lines().any(|l| l.starts_with(&build) && l.ends_with("\"} 1")), "{out}");
        if cfg!(target_os = "linux") {
            assert!(value("process_resident_memory_bytes").unwrap() > 1e6, "{out}");
            // Burn enough CPU that the counter cannot still read zero.
            let mut x = 0u64;
            while cpu_seconds().unwrap() == 0.0 {
                x = std::hint::black_box(x.wrapping_mul(31).wrapping_add(7));
            }
            assert!(cpu_seconds().unwrap() > 0.0);
        }
    }
}
