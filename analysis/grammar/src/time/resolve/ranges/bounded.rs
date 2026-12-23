//! A counted stretch a sign or relation word bounds: the relation opens
//! the side the bound leaves open, as it does for a point.

use turbo_analysis_layers::Relation;

use super::super::{Moment, Span};

/// Opens the side of each reading that `relation` leaves open: `since`
/// keeps the stretch's start, `after` starts where the stretch ends, and
/// `before` and `until` keep its start and end respectively. Any other
/// relation binds nothing here.
pub(super) fn open(ms: &mut [Moment], relation: Relation) -> Option<()> {
    for m in ms.iter_mut() {
        let Some(Span::Range(start, end)) = m.span else { continue };
        let (s, e) = (start?, end?);
        m.span = Some(match relation {
            Relation::Before => Span::Range(None, Some(s)),
            Relation::Until => Span::Range(None, Some(e)),
            Relation::Since => Span::Range(Some(s), None),
            Relation::After => Span::Range(Some(e), None),
            _ => return None,
        });
    }
    Some(())
}
