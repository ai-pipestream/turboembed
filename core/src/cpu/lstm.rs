//! An LSTM over a batch of sequences of different lengths, in F32 on the
//! CPU's packed kernels, for the sequence taggers' BiLSTMs.
//!
//! The rows of every sequence lie one after another, the longest first:
//! sequence s holds rows off[s]..off[s] + len[s] of the input and the
//! output. One product computes every direction's input projections for
//! every row (the input weights of all directions stacked); then each step
//! runs one recurrent product over the sequences still running at that
//! step, which are a prefix of the batch since it is sorted longest first,
//! and one pass of the gates. Gates are (i, f, g, o), each `hidden` wide.
//! A reverse direction reads each sequence from its last row. A caller
//! that already holds the input projections (a table of distinct rows,
//! by id) runs the recurrences alone with `Lstm::run_gathered`.
//!
//! Each output is one chain of products and gates over its own sequence's
//! rows, so a sequence's states do not depend on the others in the batch.
//! That is what lets a run spread over threads and give the same bits on
//! any number of them: a task is one direction over some of the
//! sequences. The threads are the process's, one run's at a time: a run
//! that finds them taken, or too small to gain, stays on its caller's.

use std::sync::{Mutex, MutexGuard, OnceLock, TryLockError};

use super::kernels::{Isa, Matrix, Mode, lstm_gates};
use super::pool::{Pool, SPIN_BATCH};
use crate::status::{Error, INVALID_ARGUMENT, INVALID_SHAPE, OUT_OF_MEMORY, Result, invalid};

/// One direction's recurrent weights and its place in the stacked input
/// projection.
struct Direction {
    reverse: bool,
    /// U, [4 * hidden, hidden].
    recurrent: Matrix,
}

/// Checked, packed weights of one or more directions over one input.
pub struct Lstm {
    input: usize,
    hidden: usize,
    /// Every direction's W, [directions * 4 * hidden, input], and bias.
    projection: Matrix,
    bias: Vec<f32>,
    directions: Vec<Direction>,
    isa: Isa,
    /// The threads a run may use, its caller's among them.
    threads: usize,
}

/// One direction's weights as an upstream LSTM holds them: W
/// [4 * hidden, input] and U [4 * hidden, hidden] row-major, gates (i, f,
/// g, o), and the bias [4 * hidden] (the input and recurrent biases
/// summed, where a checkpoint keeps two).
#[derive(Clone, Copy, Debug)]
pub struct Weights<'a> {
    pub w: &'a [f32],
    pub u: &'a [f32],
    pub b: &'a [f32],
    pub reverse: bool,
}

/// What a run computes in, kept across runs so that a run of the same or
/// smaller shape allocates nothing.
#[derive(Default)]
pub struct Work {
    /// [rows, directions * 4 * hidden] input projections.
    projected: Vec<f32>,
    /// [directions * batch, 6 * hidden] what the tasks compute in: for a
    /// task of n sequences, the recurrent products of one step [n, 4 *
    /// hidden], then their states and their cells [n, hidden].
    scratch: Vec<f32>,
    /// Each sequence's first row.
    starts: Vec<usize>,
    /// The sequences of each part of the batch: part p holds those from
    /// parts[p] up to parts[p + 1].
    parts: Vec<usize>,
}

/// A task's work below which another thread costs more than it saves, in
/// the units of `Lstm::row_work`: tens of microseconds.
const TASK_WORK: usize = 1 << 21;

/// The sequences a part has at least, unless the batch has fewer: the
/// recurrent product computes several rows in the time of one.
const PART_SEQUENCES: usize = 4;

/// Where a refused value was found, in the order one thread meets them:
/// its direction, step and sequence.
type At = (usize, usize, usize);

/// The output rows and `Work::scratch`: a task writes its own direction's
/// columns of its own sequences' rows, and its own scratch rows.
struct Out {
    rows: *mut f32,
    scratch: *mut f32,
}

// SAFETY: each float behind the pointers is written by one task only
// (Lstm::recur), and a task runs on one thread (Pool::run).
unsafe impl Sync for Out {}

/// The process's threads for these runs, made by the first run that needs
/// them; None while another run has them.
fn pool(threads: usize) -> Option<MutexGuard<'static, Pool>> {
    static POOL: OnceLock<Mutex<Pool>> = OnceLock::new();
    match POOL.get_or_init(|| Mutex::new(Pool::with_spin(threads, SPIN_BATCH))).try_lock() {
        Ok(pool) => Some(pool),
        // A pool is between jobs whenever a caller can panic: a panic in
        // a job aborts the process.
        Err(TryLockError::Poisoned(pool)) => Some(pool.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

/// A run refused for what the caller passed; the weights are not at fault.
fn argument(message: impl Into<String>) -> Error {
    Error::new(INVALID_ARGUMENT, message)
}

/// Whether every value is finite: a branch-free fold in blocks, so the
/// check vectorizes instead of stopping at each value.
fn finite(v: &[f32]) -> bool {
    v.chunks(64).all(|c| c.iter().fold(true, |a, x| a & x.is_finite()))
}

fn grow(v: &mut Vec<f32>, n: usize) -> Result<&mut [f32]> {
    if v.len() < n {
        v.try_reserve_exact(n - v.len()).map_err(|_| Error::new(OUT_OF_MEMORY, "lstm workspace allocation failed"))?;
        v.resize(n, 0.0);
    }
    Ok(&mut v[..n])
}

impl Lstm {
    /// The directions in `dirs`, over inputs `input` wide with states
    /// `hidden` wide. Every weight must be finite and of its shape. Its
    /// runs use up to TURBO_CPU_THREADS threads, or one per processor when
    /// that is not set; a value it cannot be is refused.
    pub fn new(input: usize, hidden: usize, dirs: &[Weights<'_>]) -> Result<Lstm> {
        let gates = hidden.checked_mul(4).filter(|_| input > 0 && hidden > 0);
        let Some(gates) = gates else {
            return Err(invalid(format!("lstm: input {input} and hidden {hidden} must be positive")));
        };
        let (Some(w), Some(u)) = (gates.checked_mul(input), gates.checked_mul(hidden)) else {
            return Err(invalid(format!("lstm: input {input} and hidden {hidden} make weights past usize")));
        };
        if dirs.is_empty() {
            return Err(invalid("lstm: no direction"));
        }
        for (i, d) in dirs.iter().enumerate() {
            let shapes = [("w", d.w.len(), w), ("u", d.u.len(), u), ("b", d.b.len(), gates)];
            for (name, got, want) in shapes {
                if got != want {
                    return Err(invalid(format!("lstm direction {i}: {name} has {got} values, expected {want}")));
                }
            }
            if !d.w.iter().chain(d.u).chain(d.b).all(|v| v.is_finite()) {
                return Err(invalid(format!("lstm direction {i}: a weight is not finite")));
            }
        }
        let oom = |_| invalid("lstm weight packing allocation failed");
        let parts: Vec<&[f32]> = dirs.iter().map(|d| d.w).collect();
        let projection = Matrix::from_rows(&parts, input).map_err(oom)?;
        let mut directions = Vec::with_capacity(dirs.len());
        for d in dirs {
            directions
                .push(Direction { reverse: d.reverse, recurrent: Matrix::from_rows(&[d.u], hidden).map_err(oom)? });
        }
        let bias = dirs.iter().flat_map(|d| d.b.iter().copied()).collect();
        let threads = super::threads(0, std::env::var("TURBO_CPU_THREADS").ok().as_deref())
            .map_err(|r| Error::new(r.code, r.message))?;
        Ok(Lstm { input, hidden, projection, bias, directions, isa: Isa::detect(), threads })
    }

    pub fn input(&self) -> usize {
        self.input
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// The width of an output row: every direction's state, in the order
    /// the directions were given.
    pub fn width(&self) -> usize {
        self.directions.len() * self.hidden
    }

    /// Every direction over the sequences of `lengths` (each at least 1,
    /// the longest first), whose rows are `x` [sum, input], into `out`
    /// [sum, width]: row r's direction k state at columns k * hidden to
    /// (k + 1) * hidden.
    ///
    /// Lengths out of order are refused, not sorted: a caller holding
    /// sequences in another order sorts them longest first (a stable sort
    /// keeps equal lengths in place), lays their rows out in that order,
    /// and puts the output rows back. A sequence's states do not depend on
    /// where it sits in the batch, so the order changes nothing else.
    ///
    /// Refused: lengths of 0, out of order or overflowing, and non-finite
    /// inputs or states, with INVALID_ARGUMENT; `x` or `out` of the wrong
    /// size, with INVALID_SHAPE; a workspace that cannot grow, with
    /// OUT_OF_MEMORY.
    pub fn run(&self, x: &[f32], lengths: &[usize], out: &mut [f32], w: &mut Work) -> Result<()> {
        self.run_on(self.workers(lengths).as_deref_mut(), x, lengths, out, w)
    }

    fn run_on(
        &self,
        mut pool: Option<&mut Pool>,
        x: &[f32],
        lengths: &[usize],
        out: &mut [f32],
        w: &mut Work,
    ) -> Result<()> {
        let rows = self.rows(lengths, out)?;
        if Some(x.len()) != rows.checked_mul(self.input) {
            let message = format!("lstm: {} input values for {rows} rows of {}", x.len(), self.input);
            return Err(Error::new(INVALID_SHAPE, message));
        }
        if !finite(x) {
            return Err(argument("lstm: an input is not finite"));
        }
        if rows == 0 {
            return Ok(());
        }
        let dg = self.projected_width();
        let mut projected = std::mem::take(&mut w.projected);
        let result = grow(&mut projected, rows * dg).and_then(|p| {
            self.projection.apply_on(pool.as_deref_mut(), x, self.input, rows, Some(&self.bias), p, dg, Mode::Plain);
            let p = &*p;
            self.recur(pool, |r| &p[r * dg..][..dg], lengths, out, w)
        });
        w.projected = projected;
        result
    }

    /// The width of a row of input projections: every direction's four
    /// gates, in the order the directions were given.
    pub fn projected_width(&self) -> usize {
        self.directions.len() * 4 * self.hidden
    }

    /// [`run`](Self::run) from input projections the caller made once
    /// per distinct row: row r of the sequences reads row `index[r]` of
    /// `table` [distinct, projected_width], each row's `W x + b` of every
    /// direction, the directions in the order given (a character table
    /// read by character id, say). Nothing is copied out of the table.
    /// Refused as `run` refuses, and a non-finite table value with
    /// INVALID_ARGUMENT; a table of the wrong width, or an index of the
    /// wrong length or past the table, with INVALID_SHAPE.
    pub fn run_gathered(
        &self,
        table: &[f32],
        index: &[usize],
        lengths: &[usize],
        out: &mut [f32],
        w: &mut Work,
    ) -> Result<()> {
        self.run_gathered_on(self.workers(lengths).as_deref_mut(), table, index, lengths, out, w)
    }

    fn run_gathered_on(
        &self,
        pool: Option<&mut Pool>,
        table: &[f32],
        index: &[usize],
        lengths: &[usize],
        out: &mut [f32],
        w: &mut Work,
    ) -> Result<()> {
        let (rows, pw) = (self.rows(lengths, out)?, self.projected_width());
        let distinct = table.len() / pw;
        if !table.len().is_multiple_of(pw) || index.len() != rows || index.iter().any(|&i| i >= distinct) {
            let message =
                format!("lstm: a table of {} values and {} indices for {rows} rows of {pw}", table.len(), index.len());
            return Err(Error::new(INVALID_SHAPE, message));
        }
        if !finite(table) {
            return Err(argument("lstm: a projection is not finite"));
        }
        if rows == 0 {
            return Ok(());
        }
        self.recur(pool, |r| &table[index[r] * pw..][..pw], lengths, out, w)
    }

    /// The rows of `lengths`, checked, and `out` checked against them.
    fn rows(&self, lengths: &[usize], out: &[f32]) -> Result<usize> {
        let rows = lengths.iter().try_fold(0usize, |a, &n| a.checked_add(n));
        let rows = rows.ok_or_else(|| argument("lstm: lengths overflow"))?;
        if lengths.contains(&0) || lengths.windows(2).any(|p| p[0] < p[1]) {
            return Err(argument("lstm: lengths must be at least 1 and the longest first"));
        }
        if Some(out.len()) != rows.checked_mul(self.width()) {
            let message = format!("lstm: {} output values for {rows} rows of {}", out.len(), self.width());
            return Err(Error::new(INVALID_SHAPE, message));
        }
        Ok(rows)
    }

    /// What a row costs in one direction: its multiply-adds, and its gates
    /// at what they cost beside those.
    fn row_work(&self) -> usize {
        (4 * self.hidden).saturating_mul(self.hidden + 32)
    }

    /// The threads for a run over `lengths` (not checked yet), when it is
    /// large enough for two and no other run has them.
    fn workers(&self, lengths: &[usize]) -> Option<MutexGuard<'static, Pool>> {
        let rows = lengths.iter().fold(0usize, |a, &n| a.saturating_add(n));
        let work = rows.saturating_mul(self.row_work()).saturating_mul(self.directions.len());
        let tasks = self.directions.len().max(lengths.len().div_ceil(PART_SEQUENCES));
        (self.threads > 1 && tasks > 1 && work >= 2 * TASK_WORK).then(|| pool(self.threads)).flatten()
    }

    /// Splits the sequences of `lengths`, `rows` in all, into `parts`:
    /// consecutive runs of sequences, so each is sorted as the batch is,
    /// of about as many rows each.
    fn split(&self, threads: usize, lengths: &[usize], rows: usize, parts: &mut Vec<usize>) {
        let most = if threads > 1 { (2 * threads).div_ceil(self.directions.len()) } else { 1 };
        let gain = rows.saturating_mul(self.row_work()) / TASK_WORK;
        let count = gain.min(most).min(lengths.len().div_ceil(PART_SEQUENCES)).max(1);
        parts.clear();
        parts.push(0);
        let mut before = 0;
        for (s, &n) in lengths.iter().enumerate() {
            // `before` rows lie ahead of sequence s: a part ends there
            // once it and the parts ahead of it have their share.
            let (first, p) = (parts[parts.len() - 1], parts.len());
            if p < count && s - first >= PART_SEQUENCES && before as u128 * count as u128 >= rows as u128 * p as u128 {
                parts.push(s);
            }
            before += n;
        }
        parts.push(lengths.len());
    }

    /// The recurrences over checked, nonempty `lengths`; `projected(r)` is
    /// row r's projections of every direction. A task is one direction
    /// over one part of the batch.
    fn recur<'a>(
        &self,
        pool: Option<&mut Pool>,
        projected: impl Fn(usize) -> &'a [f32] + Sync,
        lengths: &[usize],
        out: &mut [f32],
        w: &mut Work,
    ) -> Result<()> {
        let (batch, directions) = (lengths.len(), self.directions.len());
        w.starts.clear();
        w.starts.extend(lengths.iter().scan(0, |a, &n| Some(std::mem::replace(a, *a + n))));
        let rows = w.starts[batch - 1] + lengths[batch - 1];
        self.split(pool.as_ref().map_or(1, |p| p.threads()), lengths, rows, &mut w.parts);
        let scratch = grow(&mut w.scratch, directions * batch * 6 * self.hidden)?;
        let to = Out { rows: out.as_mut_ptr(), scratch: scratch.as_mut_ptr() };
        let (starts, parts) = (&w.starts[..], &w.parts[..]);
        let refused: Mutex<Option<(At, Error)>> = Mutex::new(None);
        let task = |n: usize, _: usize| {
            let (k, p) = (n / (parts.len() - 1), n % (parts.len() - 1));
            // SAFETY: `to` holds what this function borrowed mutably, and
            // no other task has this direction and part.
            let done = unsafe { self.part(k, parts[p]..parts[p + 1], &projected, lengths, starts, &to) };
            if let Err((at, e)) = done {
                let mut first = refused.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                // The refusal one thread would meet first, on any number.
                if first.as_ref().is_none_or(|(held, _)| at < *held) {
                    *first = Some((at, e));
                }
            }
        };
        let tasks = directions * (parts.len() - 1);
        match pool {
            Some(pool) => pool.run(tasks, &task),
            None => (0..tasks).for_each(|n| task(n, 0)),
        }
        match refused.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner) {
            Some((_, e)) => Err(e),
            None => Ok(()),
        }
    }

    /// Direction `k` over the sequences `part` of the batch.
    ///
    /// # Safety
    /// `to.rows` is valid for the batch's rows of `width` floats and
    /// `to.scratch` for [directions * batch, 6 * hidden]; nothing else
    /// reads or writes direction k's columns of the part's rows, or
    /// scratch rows k * batch + part, meanwhile.
    unsafe fn part<'a>(
        &self,
        k: usize,
        part: std::ops::Range<usize>,
        projected: &impl Fn(usize) -> &'a [f32],
        lengths: &[usize],
        starts: &[usize],
        to: &Out,
    ) -> std::result::Result<(), (At, Error)> {
        let (h, g, width, d) = (self.hidden, 4 * self.hidden, self.width(), &self.directions[k]);
        let (n, first) = (part.len(), part.start);
        // SAFETY: the caller's scratch rows of this direction and part.
        let scratch =
            unsafe { std::slice::from_raw_parts_mut(to.scratch.add((k * lengths.len() + first) * 6 * h), n * 6 * h) };
        let (step, states) = scratch.split_at_mut(n * g);
        states.fill(0.0);
        let (state, cell) = states.split_at_mut(n * h);
        let (lengths, starts) = (&lengths[part.clone()], &starts[part]);
        let mut active = n;
        for t in 0..lengths[0] {
            while lengths[active - 1] <= t {
                active -= 1;
            }
            let at = |s: usize| starts[s] + if d.reverse { lengths[s] - 1 - t } else { t };
            // Each step's gates: the input projection, plus the recurrent
            // product added onto it after the first step.
            for s in 0..active {
                step[s * g..][..g].copy_from_slice(&projected(at(s))[k * g..][..g]);
            }
            if t > 0 {
                d.recurrent.apply(state, h, active, None, step, g, Mode::Residual);
            }
            for s in 0..active {
                let refuse =
                    |what| ((k, t, first + s), argument(format!("lstm: {what} is not finite at row {}", at(s))));
                let sums = &step[s * g..][..g];
                // A gate past f32's range would saturate to a finite
                // state; refuse it as a non-finite state is refused.
                if !finite(sums) {
                    return Err(refuse("a gate"));
                }
                let (state, cell) = (&mut state[s * h..][..h], &mut cell[s * h..][..h]);
                lstm_gates(self.isa, sums, state, cell);
                if !finite(state) {
                    return Err(refuse("a state"));
                }
                // SAFETY: this direction's columns of a row of this part.
                unsafe { to.rows.add(at(s) * width + k * h).copy_from_nonoverlapping(state.as_ptr(), h) };
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "lstm_tests.rs"]
mod tests;
