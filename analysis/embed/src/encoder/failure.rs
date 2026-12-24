//! A run that gave nothing, with "refused for now" kept apart from a
//! fault. A host that bounds the wait for a session (a [`RunGate`], a
//! [`SessionSource`]) refuses an ask with the core's `BUSY` when no more
//! may wait. An annotator passes that on as [`Error::Busy`], which says
//! the same call may be made again, instead of as a failure of its own.
//!
//! [`RunGate`]: super::RunGate
//! [`SessionSource`]: super::SessionSource

use turbo::status::{BUSY, Error as CoreError};
use turbo_analysis::Error;

/// `annotator`'s error for a core failure `e` of its encoder run: a
/// `BUSY` status is [`Error::Busy`], and any other is the annotator's
/// failure with the core's text.
pub fn run_error(annotator: &'static str, e: &CoreError) -> Error {
    match e.code {
        BUSY => Error::Busy { annotator },
        _ => Error::Annotator { annotator, detail: e.to_string() },
    }
}

/// Why a run gave no result, for code that carries its failures as text:
/// the text, and whether the run was only refused for now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunFailure {
    /// What failed, as the caller words it.
    pub detail: String,
    /// The ask for a session was refused with `BUSY`; nothing is wrong
    /// with the input or the model.
    pub busy: bool,
}

impl RunFailure {
    /// A run's core failure `e`, in the core's own words: refused for
    /// now when its status is `BUSY`.
    pub fn of(e: &CoreError) -> Self {
        Self { detail: e.to_string(), busy: e.code == BUSY }
    }

    /// A refused ask for a session, worded `{what}: no session for the
    /// run: {the refusal}`.
    pub fn refused(what: &str, e: &CoreError) -> Self {
        Self { detail: format!("{what}: no session for the run: {}", e.message), busy: e.code == BUSY }
    }

    /// `annotator`'s error for this: [`Error::Busy`] when the run was
    /// refused for now, else its failure with the text.
    pub fn into_error(self, annotator: &'static str) -> Error {
        match self.busy {
            true => Error::Busy { annotator },
            false => Error::Annotator { annotator, detail: self.detail },
        }
    }
}

impl std::fmt::Display for RunFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.detail)
    }
}

impl From<String> for RunFailure {
    fn from(detail: String) -> Self {
        Self { detail, busy: false }
    }
}

impl From<&str> for RunFailure {
    fn from(detail: &str) -> Self {
        Self { detail: detail.to_owned(), busy: false }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use turbo::status::INVALID_STATE;

    #[test]
    fn only_a_busy_status_is_refused_for_now() {
        let busy = CoreError::new(BUSY, "the bulk queue is full");
        let cancelled = CoreError::new(INVALID_STATE, "the client cancelled the stream");
        assert_eq!(run_error("turbo:vectors", &busy), Error::Busy { annotator: "turbo:vectors" });
        assert_eq!(
            run_error("turbo:vectors", &cancelled),
            Error::Annotator { annotator: "turbo:vectors", detail: cancelled.to_string() }
        );

        let refused = RunFailure::refused("gliner encoder bundle", &busy);
        assert_eq!(refused.detail, "gliner encoder bundle: no session for the run: the bulk queue is full");
        assert_eq!(refused.to_string(), refused.detail);
        assert_eq!(refused.into_error("turbo:gliner"), Error::Busy { annotator: "turbo:gliner" });
        assert_eq!(RunFailure::of(&busy), RunFailure { detail: busy.to_string(), busy: true });
        assert_eq!(RunFailure::of(&cancelled), RunFailure { detail: cancelled.to_string(), busy: false });

        // A cancelled wait is no refusal for now, and neither is text
        // that only reads like one.
        let ended = RunFailure::refused("gliner encoder bundle", &cancelled);
        assert!(!ended.busy);
        let worded = RunFailure::from(RunFailure::refused("x", &CoreError::new(BUSY, "full")).detail);
        assert_eq!(
            worded.into_error("turbo:gliner"),
            Error::Annotator { annotator: "turbo:gliner", detail: "x: no session for the run: full".into() }
        );
        assert_eq!(RunFailure::from("oom").into_error("a"), Error::Annotator { annotator: "a", detail: "oom".into() });
    }
}
