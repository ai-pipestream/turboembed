//! A range with a decade that leaves out its century at a bound.

use super::*;

/// Whether a point names a decade without its century (`the eighties`).
fn short_decade(p: &Point) -> bool {
    matches!(p.date, DateSpec::Decade { year: YearRef::Short(_) })
}

/// A decade without its century at either bound reads as one does
/// alone: the start is the last such decade that starts by the
/// reference, and the end the first that holds or follows it. The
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

/// The end of an end decade that starts at `e` and still holds `s`: the
/// 90s in `from 1995 to the 90s`. Such a range ends with that decade, so
/// it is not inverted. Other end periods keep their next reading. The
/// end returned already closes the decade: the caller writes it as it is.
pub(super) fn holding(ce: &Choice, ee: Edge, ge: TimeGrain, s: Date, e: Date) -> Option<Date> {
    let end = [ce.past.span, ce.future.span].into_iter().flatten().find(|&(a, _)| a == e)?.1;
    (ge == TimeGrain::Decade && ee == Edge::Start && e < s && s < end).then_some(end)
}
