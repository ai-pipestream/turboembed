//! The warming pass on a core bundle: a call's input, with the rows the
//! heads read, on every session once, a failed run keeping the core's
//! status, so a model that loads but cannot run is refused with that
//! status before any call reaches it.

use std::cell::RefCell;

use turbo::deberta::Config;
use turbo::status::{Error, INTERNAL};

use super::{DebertaEncoder, EncoderStates, Run, RunFailure, Table};

impl Table {
    /// `run`'s row and ranges through its session into `out`, the run gate
    /// told how the pass ended.
    pub(super) fn encode(&self, run: &mut Run, out: &mut Vec<f32>) -> Result<(), Error> {
        let ran = self.forward(run, out);
        self.runs.ran(ran.is_ok());
        ran
    }

    fn forward(&self, run: &mut Run, out: &mut Vec<f32>) -> Result<(), Error> {
        #[cfg(any(test, feature = "_test-session-run"))]
        self.fault.next()?;
        run.encoder.run_ranges(&run.rows, &run.ranges, out)
    }
}

impl DebertaEncoder {
    /// The states of `ids` at `at` into `out`, as [`EncoderStates::states`]
    /// gives them, from a run on every session of a core bundle, each
    /// session once, a failed run keeping the core's status: what a
    /// session sets up on its first run happens here, before any call
    /// takes it. The CPU encoder holds no session and computes them once.
    pub fn warm(&self, ids: &[u32], at: &[usize], out: &mut Vec<f32>) -> Result<(), Error> {
        let t = match self {
            DebertaEncoder::Cpu(e) => {
                return EncoderStates::states(&**e, ids, at, out).map_err(|m| Error::new(INTERNAL, m.detail));
            }
            DebertaEncoder::Table(t) => t,
        };
        let max = t.config.max_sequence;
        if ids.is_empty() || ids.len() > max || at.is_empty() || at.iter().any(|&p| p >= ids.len()) {
            let msg =
                format!("DeBERTa encoder warm: {} tokens (1..={max}), {} positions inside them", ids.len(), at.len());
            return Err(Error::new(INTERNAL, msg));
        }
        t.runs.with_every_run(|run| {
            run.fill(ids, at);
            t.encode(run, out)?;
            if out.len() != at.len() * t.config.hidden {
                return Err(Error::new(INTERNAL, "DeBERTa encoder warm: the run returned the wrong number of states"));
            }
            Ok(())
        })
    }
}

/// The encoder as a warming pass reads it: each call of `states` is
/// [`DebertaEncoder::warm`], and the status of a failed one is kept for
/// the caller, which the heads' string errors would lose.
pub(crate) struct EverySession<'e> {
    encoder: &'e DebertaEncoder,
    failed: RefCell<Option<Error>>,
}

impl<'e> EverySession<'e> {
    pub(crate) fn new(encoder: &'e DebertaEncoder) -> Self {
        EverySession { encoder, failed: RefCell::new(None) }
    }

    /// The status of the run that failed, if one did.
    pub(crate) fn failed(self) -> Option<Error> {
        self.failed.into_inner()
    }
}

impl EncoderStates for EverySession<'_> {
    fn config(&self) -> &Config {
        self.encoder.config()
    }

    fn states(&self, ids: &[u32], at: &[usize], out: &mut Vec<f32>) -> Result<(), RunFailure> {
        self.encoder.warm(ids, at, out).map_err(|e| {
            let message = e.message.clone();
            self.failed.replace(Some(e));
            message.into()
        })
    }
}

/// Test only: how many more encoder runs succeed before every later one
/// fails with a status.
#[cfg(any(test, feature = "_test-session-run"))]
#[derive(Default)]
pub(super) struct Fault(std::sync::Mutex<Option<(usize, i32)>>);

#[cfg(any(test, feature = "_test-session-run"))]
impl Fault {
    pub(super) fn set(&self, fault: Option<(usize, i32)>) {
        *self.0.lock().unwrap() = fault;
    }

    fn next(&self) -> Result<(), Error> {
        match self.0.lock().unwrap().as_mut() {
            Some((0, code)) => Err(Error::new(*code, "an injected run failure")),
            Some((left, _)) => {
                *left -= 1;
                Ok(())
            }
            None => Ok(()),
        }
    }
}

#[cfg(test)]
#[path = "warm_tests.rs"]
mod tests;
