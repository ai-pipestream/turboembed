//! Relation words that take `the` before their point: `before the next
//! week`, `since the 2016 release`, `any time from the 3pm`.

use super::*;

/// Whether an English relation word or sign takes `the` before `year to
/// date`. `since the year to date` is the year to date, read from `since
/// the year` and `to date` ([`b_moded_to_date`]), so the article rules
/// leave that point alone.
pub(in crate::lang) fn the_year_to_date(v: &[Value], c: &Ctx<'_>) -> bool {
    v.last().and_then(|point| date_of(c, point)) == Some(DateSpec::YearToDate)
        && (c.start..c.end).any(|i| c.word(i).eq_ignore_ascii_case("the"))
}

/// A bound that a relation word takes across `the` (`before the next
/// week`), unless the point is [`the_year_to_date`].
pub(in crate::lang) fn article_bound(v: &[Value], c: &Ctx<'_>, bound: crate::engine::Build) -> Option<Value> {
    (!the_year_to_date(v, c)).then(|| bound(v, c))?
}

/// `any time from X` stays one lower bound only while no range opens at
/// its `from` and runs past X. `any time from 3pm to 5pm` reads as the
/// range `from 3pm to 5pm` in a document, as in a query (#4764), and
/// `any time from 3pm` keeps its whole surface as a lower bound (#4749).
pub(in crate::lang) fn b_any_time_from(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let from = c.start + 2;
    // `to date` after the point closes the bound itself (`any time from
    // the year to date`), so a range that opens at `from` there yields.
    let to_date = c.nodes_at(c.end, DATE).any(|node| date_of(c, &node.value) == Some(DateSpec::CurrentDate));
    if !to_date
        && [RANGE, TRANGE, LRANGE].into_iter().any(|dim| c.nodes_at(from, dim).any(|node| node.end as usize > c.end))
    {
        return None;
    }
    article_bound(v, c, b_since)
}
