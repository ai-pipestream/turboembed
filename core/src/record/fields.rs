//! The text of a record's fields that every writer of a record forms
//! the same way: the time it was recorded, the kind of its device, and
//! the slugs its file name is made of. turbo-bench and turbo-eval write
//! records with these, and the tuning cache stamps its entries with the
//! same time.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::{TURBO_DEVICE_CPU, TURBO_DEVICE_GPU, TURBO_DEVICE_IGPU, TURBO_DEVICE_NPU};

/// A time as `YYYY-MM-DDTHH:MM:SSZ`, UTC: a record's `recorded_at`.
pub fn utc(t: SystemTime) -> String {
    let secs = t.duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let (days, rem) = ((secs / 86400) as i64, secs % 86400);
    // Days since 1970-01-01 to a civil date (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

/// A device's kind as a record's `device.kind` names it. Empty for a
/// kind that is no `TURBO_DEVICE_*` value, which no record may hold.
pub fn kind_name(kind: u32) -> &'static str {
    match kind {
        TURBO_DEVICE_CPU => "DEVICE_CPU",
        TURBO_DEVICE_GPU => "DEVICE_GPU",
        TURBO_DEVICE_IGPU => "DEVICE_IGPU",
        TURBO_DEVICE_NPU => "DEVICE_NPU",
        _ => "",
    }
}

/// Lower-case ASCII letters and digits, anything else one `-`, none at
/// either end.
pub fn slug(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
        } else if !out.is_empty() && !out.ends_with('-') {
            out.push('-');
        }
    }
    out.trim_end_matches('-').to_owned()
}
