//! The tuner: which kernels run a session's linear layers.

use std::ffi::c_void;
use std::time::Duration;

use super::session::*;
use super::*;
use crate::backend::{turbo_backend_embed_rows, turbo_backend_tuning};
use crate::levelzero::gpu::{LOG_INFO, Res, fail, guarded};
use crate::status::INVALID_STATE;
use crate::{
    TURBO_AUTOTUNE_ON, TURBO_AUTOTUNE_RETUNE, TURBO_NORMALIZE_NONE, TURBO_POOLING_MEAN, TURBO_TUNED_CACHE,
    TURBO_TUNED_DEFAULT, TURBO_TUNED_FORCED, TURBO_TUNED_MEASURED, turbo_error,
};

/// The tuner times a session's linear layers on rows of max_seq tokens,
/// this many tokens in all at most (fewer when the session holds fewer).
pub(super) const TUNE_TOKENS: u32 = 8192;
/// Timed runs of each variant, after an untimed one.
pub(super) const TUNE_RUNS: usize = 5;
/// A variant replaces the incumbent only when this much faster.
pub(super) const TUNE_MARGIN: f64 = 0.05;
/// Times whose median is more than this far above their least are apart:
/// the clocks still coming up, or a device shared or throttling.
pub(super) const TUNE_APART: f64 = 0.25;
/// How many times a variant whose times are apart is timed in all.
pub(super) const TUNE_TRIES: usize = 3;

/// As turbo_backend.h says for session_create_tuned: the session
/// session_create makes, then its linear layers' kernels chosen as
/// docs/levelzero.md says (Kernel choices), and the choice reported.
///
/// # Safety
/// As turbo_backend.h says for session_create_tuned.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe extern "C" fn session_create_tuned(
    model: *mut c_void,
    task: u32,
    max_batch: u32,
    max_seq: u32,
    precision: u32,
    tuning: *mut turbo_backend_tuning,
    compute_dtype: *mut u32,
    out: *mut *mut c_void,
    err: *mut turbo_error,
) -> i32 {
    let shape = Shape { task, max_batch, max_seq, precision, max_ranges: max_batch };
    unsafe { create_tuned(model, shape, tuning, compute_dtype, out, err) }
}

/// The session `create` makes, then tuned as session_create_tuned says.
pub(super) unsafe fn create_tuned(
    model: *mut c_void,
    shape: Shape,
    tuning: *mut turbo_backend_tuning,
    compute_dtype: *mut u32,
    out: *mut *mut c_void,
    err: *mut turbo_error,
) -> i32 {
    let rc = unsafe { create(model, shape, compute_dtype, out, err) };
    if rc != 0 || tuning.is_null() {
        return rc;
    }
    let rc = unsafe { guarded(err, || tune(&mut *(*out as *mut Session), &mut *tuning)) };
    if rc != 0 {
        unsafe {
            session_release(*out);
            *out = std::ptr::null_mut();
        }
    }
    rc
}

pub(super) fn write_choices(dst: &mut [std::ffi::c_char; crate::TURBO_CHOICES_LEN], text: &str) {
    dst.fill(0);
    for (d, b) in dst.iter_mut().zip(text.bytes().take(crate::TURBO_CHOICES_LEN - 1)) {
        *d = b as std::ffi::c_char;
    }
}

/// The least and the median of `times`.
pub(super) fn least_and_median(times: &[f64]) -> (f64, f64) {
    let mut t = times.to_vec();
    t.sort_by(f64::total_cmp);
    (t[0], t[t.len() / 2])
}

/// The session's linear layers chosen as the tuning struct asks, with
/// session_create's choice (forced, else the default) as the default.
pub(super) fn tune(s: &mut Session, t: &mut turbo_backend_tuning) -> Res<()> {
    t.tuned = TURBO_TUNED_DEFAULT;
    t.tune_ms = 0;
    t.numerics_used = t.numerics_allowed;
    // The context outlives its sessions.
    let c = unsafe { &*s.ctx };
    let line = |l: Linear, forced: bool| format!("linear={};forced={}", l.name(), if forced { "linear" } else { "" });
    if let Some(l) = forced_linear()? {
        write_choices(&mut t.choices, &line(l, true));
        t.tuned = TURBO_TUNED_FORCED;
        return Ok(());
    }
    // One path: nothing to choose, nothing reported.
    if !onednn_runs(c, s.half.as_ref()) {
        write_choices(&mut t.choices, "");
        return Ok(());
    }
    let default = s.linear;
    let family = unsafe { &*s.model }.desc.family;
    if !onednn_default(s.half.is_some(), family) {
        write_choices(&mut t.choices, &line(default, false));
        return Ok(());
    }
    let cached = if t.cached.is_null() {
        None
    } else {
        let text = unsafe { std::ffi::CStr::from_ptr(t.cached) }.to_string_lossy();
        parse_linear(&text).ok().flatten()
    };
    match (t.mode, cached) {
        (TURBO_AUTOTUNE_ON, Some(l)) => {
            s.linear = l;
            write_choices(&mut t.choices, &line(l, false));
            t.tuned = TURBO_TUNED_CACHE;
            return Ok(());
        }
        (TURBO_AUTOTUNE_ON | TURBO_AUTOTUNE_RETUNE, _) => {}
        _ => {
            write_choices(&mut t.choices, &line(default, false));
            return Ok(());
        }
    }
    let incumbent = cached.unwrap_or(default);
    let challenger = if incumbent == Linear::Own { Linear::Onednn } else { Linear::Own };
    let started = std::time::Instant::now();
    let measured = measure(s, [incumbent, challenger], t.budget_ms);
    // The session runs the incumbent unless the challenger was timed and
    // beat it by the margin.
    s.linear = incumbent;
    let measured = measured?;
    let tune_ms = started.elapsed().as_millis().min(u32::MAX as u128) as u32;
    let (bin, times) = match measured {
        Measured::Timed(bin, times) => (bin, times),
        Measured::Apart(l) => {
            c.say(
                LOG_INFO,
                &format!(
                    "levelzero device {}: not tuned: linear={}'s times stayed more than {:.0}% apart, so the device \
                     is shared or throttling; the next session measures again",
                    c.ordinal,
                    l.name(),
                    TUNE_APART * 100.0
                ),
            );
            write_choices(&mut t.choices, &line(incumbent, false));
            return Ok(());
        }
    };
    let least = |l: Linear| times.iter().find(|(v, _)| *v == l).map(|(_, ms)| least_and_median(ms).0);
    let (Some(inc), challenged) = (least(incumbent), least(challenger)) else {
        return Err(fail(INVALID_STATE, "levelzero: the tuner timed no incumbent"));
    };
    if let Some(ch) = challenged
        && ch < inc * (1.0 - TUNE_MARGIN)
    {
        s.linear = challenger;
    }
    let lines: Vec<String> =
        times.iter().map(|(l, ms)| format!("{bin}/linear/{}={:.4}", l.name(), least_and_median(ms).0)).collect();
    if !t.timings.is_null() && t.timings_len > 0 {
        let text = lines.join("\n");
        let n = text.len().min(t.timings_len as usize - 1);
        unsafe {
            std::ptr::copy_nonoverlapping(text.as_ptr(), t.timings as *mut u8, n);
            *t.timings.add(n) = 0;
        }
    }
    c.say(
        LOG_INFO,
        &format!(
            "levelzero device {}: linear layers chosen in {tune_ms} ms: {} ({bin}, a layer: {}{})",
            c.ordinal,
            s.linear.name(),
            times
                .iter()
                .map(|(l, ms)| format!("{} {:.3} ms", l.name(), least_and_median(ms).0))
                .collect::<Vec<_>>()
                .join(", "),
            if challenged.is_none() { "; the challenger not timed, past the budget" } else { "" }
        ),
    );
    write_choices(&mut t.choices, &line(s.linear, false));
    t.tune_ms = tune_ms;
    t.tuned = TURBO_TUNED_MEASURED;
    Ok(())
}

pub(super) enum Measured {
    /// The token bin timed at, and each variant timed with its times in
    /// ms; a variant past the budget is left out.
    Timed(&'static str, Vec<(Linear, Vec<f64>)>),
    /// This variant's times stayed apart.
    Apart(Linear),
}

/// Times one layer of the encoder with each variant's linear layers, in
/// order, on rows of max_seq tokens with ids 1 (TUNE_TOKENS in all at
/// most): one untimed run, then the timed ones `times_of` asks for while
/// the budget lasts, which the untimed runs (where a variant's kernels are
/// built) do not count against.
pub(super) fn measure(s: &mut Session, order: [Linear; 2], budget_ms: u32) -> Res<Measured> {
    let d = &s.model().desc;
    let batch = (TUNE_TOKENS / s.max_seq).clamp(1, s.max_batch);
    let n = batch as usize * s.max_seq as usize;
    let (ids, mask) = (vec![1i32; n], vec![1i32; n]);
    let rows = turbo_backend_embed_rows {
        struct_size: size_of::<turbo_backend_embed_rows>() as u32,
        batch,
        seq: s.max_seq,
        row_stride: s.max_seq,
        ids: ids.as_ptr(),
        mask: mask.as_ptr(),
        types: std::ptr::null(),
        pooling: TURBO_POOLING_MEAN,
        normalize: TURBO_NORMALIZE_NONE,
        output_dim: d.hidden,
        head: 0,
        taps: 0,
        tap_alone: 0,
    };
    let (tokens, longest, _) = unsafe { s.pack(&rows)? };
    s.has_types = false;
    s.batch = batch;
    s.ranges = 0;
    s.tokens = tokens;
    s.longest = longest;
    s.pooling = rows.pooling;
    s.normalize = rows.normalize;
    s.output_dim = rows.output_dim;
    s.written = false;
    let bin = ["le256", "le1k", "le4k", "le16k", "gt16k"][crate::tuning::tcap_bin(tokens) as usize];
    let budget = Duration::from_millis(budget_ms as u64);
    let mut spent = Duration::ZERO;
    let mut timed = Vec::new();
    for l in order {
        s.linear = l;
        s.encode_and_wait(1)?;
        let run = || {
            let t0 = std::time::Instant::now();
            s.encode_and_wait(1)?;
            Ok(t0.elapsed())
        };
        let Some(times) = times_of(run, budget, &mut spent)? else {
            return Ok(Measured::Apart(l));
        };
        if !times.is_empty() {
            timed.push((l, times));
        }
    }
    Ok(Measured::Timed(bin, timed))
}

/// One variant's times in ms: TUNE_RUNS runs, each made and timed by
/// `run`, while what they have `spent` is under the budget. Runs whose
/// times are apart are made again, TUNE_TRIES times in all; None when they
/// stayed apart, or were when the budget ran out. Empty when the budget is
/// spent before the first run.
fn times_of(mut run: impl FnMut() -> Res<Duration>, budget: Duration, spent: &mut Duration) -> Res<Option<Vec<f64>>> {
    for tried in 0..TUNE_TRIES {
        let mut times = Vec::with_capacity(TUNE_RUNS);
        while times.len() < TUNE_RUNS && *spent < budget {
            let e = run()?;
            *spent += e;
            times.push(e.as_secs_f64() * 1e3);
        }
        if times.is_empty() && tried > 0 {
            // No budget to time them again: the last try's were apart.
            break;
        }
        if times.len() < 2 {
            return Ok(Some(times));
        }
        let (least, median) = least_and_median(&times);
        if median <= least * (1.0 + TUNE_APART) {
            return Ok(Some(times));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What `times_of` makes of runs that take `us` microseconds in turn,
    /// with `spent_ms` of a budget of 150 ms, a session's without a disk
    /// cache, already spent: the times, and how many runs were made. One
    /// more run than `us` has fails the test.
    fn timed(spent_ms: u64, us: &[u64]) -> (Option<Vec<f64>>, usize) {
        let mut left = us.iter();
        let mut spent = Duration::from_millis(spent_ms);
        let run = || Ok(Duration::from_micros(*left.next().expect("a run past the last one given")));
        let Ok(times) = times_of(run, Duration::from_millis(150), &mut spent) else { panic!("no run fails here") };
        (times, us.len() - left.len())
    }

    fn ms(us: &[u64]) -> Vec<f64> {
        us.iter().map(|&n| Duration::from_micros(n).as_secs_f64() * 1e3).collect()
    }

    /// Times that are apart when the budget runs out stay apart, so the
    /// session keeps its incumbent. The next try has no budget for a run,
    /// and its lack of times must not replace the times before it: the
    /// incumbent would count as untimed and the session be refused.
    #[test]
    fn times_apart_when_the_budget_runs_out_stay_apart() {
        // One long pause, in the second run; a device slow from there on;
        // and the same pause for the challenger, after the incumbent's runs.
        for (spent_ms, us) in [(0, &[350, 170_000][..]), (0, &[350, 60_000, 60_000, 60_000]), (2, &[350, 170_000])] {
            assert_eq!(timed(spent_ms, us), (None, us.len()), "{spent_ms} ms spent, then {us:?}");
        }
    }

    /// Within the budget a variant is timed again only while its times are
    /// apart, and TUNE_TRIES times in all.
    #[test]
    fn a_variant_is_timed_again_while_its_times_are_apart() {
        let (steady, apart) = ([350, 352, 351, 420, 349], [350, 500, 510, 520, 351]);
        assert_eq!(timed(0, &steady), (Some(ms(&steady)), 5));
        assert_eq!(timed(0, &[apart, steady].concat()), (Some(ms(&steady)), 10));
        assert_eq!(timed(0, &[apart, apart, steady].concat()), (Some(ms(&steady)), 15));
        assert_eq!(timed(0, &[apart, apart, apart].concat()), (None, 15));
    }

    /// Past the budget a variant is not timed, and is left out. The runs
    /// that fit are its times, one of them too.
    #[test]
    fn a_variant_has_the_times_the_budget_leaves_it() {
        assert_eq!(timed(150, &[]), (Some(vec![]), 0));
        assert_eq!(timed(0, &[170_000]), (Some(ms(&[170_000])), 1));
        assert_eq!(timed(149, &[350, 351, 352]), (Some(ms(&[350, 351, 352])), 3));
    }
}
