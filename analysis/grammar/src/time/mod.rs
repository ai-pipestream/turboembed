//! Time expressions: what a text states ([`spec`]), durations
//! ([`duration`]), calendar arithmetic ([`calendar`]), resolution against
//! a reference date-time ([`mod@resolve`]) and TIMEX3 values ([`timex`]).

pub mod calendar;
pub mod clock;
pub(crate) mod comparison;
pub(crate) mod day_pair;
pub mod duration;
pub(crate) mod holding;
pub(crate) mod iso;
pub(crate) mod partial;
pub(crate) mod range_tail;
pub mod resolve;
pub mod spec;
pub mod timex;
pub mod zone;

pub use crate::lang::en::time::compared::length::length_head;
pub use comparison::{
    ComparisonCue, comparison_cue, comparison_sign, comparison_suffix_len, negated_less, year_equality_prefix,
};
pub use duration::{Duration, Unit};
pub use iso::{comparison_prefix, meridiem_suffix_len};
pub use resolve::{Alternative, Instant, Resolution, Resolved, depends_on_reference, resolve};
pub use spec::TimeValue;
pub use timex::Timex;
