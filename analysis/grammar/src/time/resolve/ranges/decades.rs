//! A range with a decade that leaves out its century at a bound.

use super::*;

/// Whether a point names a decade without its century (`the eighties`).
fn short_decade(p: &Point) -> bool {
    matches!(p.date, DateSpec::Decade { year: YearRef::Short(_) })
}

/// A decade without its century at either bound reads as one does
/// alone: the start is the last such decade that starts by the
/// reference, and the end the first reading on or after the start. The
/// alternatives do not change, only which one is preferred.
pub(super) fn prefer_past(r: &Range, ms: &[Moment], resolved: &mut Resolved) {
    if let Range::Between { start, end, .. } = r
        && (short_decade(start) || short_decade(end))
        && let Some(i) =
            ms.iter().find(|m| !m.future).and_then(|m| resolved.alternatives.iter().position(|a| *a == m.alternative()))
    {
        resolved.preferred = i;
    }
}
