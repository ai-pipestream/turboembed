//! The words around an amount of money or a measured quantity that make it
//! a range (`between $5000 and $7000`), a bound (`$5000 or less`,
//! `upwards of 25 kg`) or a rough value (`about $5000`).
//!
//! This runs on the filters the one-pass plan already holds. It reads
//! money and quantities only and leaves every other filter as it is.

mod cues;
mod ranges;
mod units;

use turbo_analysis::{Error, Span};
use turbo_grammar::engine::lexer::in_address;
use turbo_grammar::time::comparison_cue;

use crate::one_pass_filters::{CUE_SEPARATORS, FilterEnricherConfig, cue_op, cue_parts, same_line_gap_char};
use crate::one_pass_types::{QueryComparisonOp, StructuredFilterPayload, StructuredFilterPlan};
use crate::profile::QueryAnalysisProfile;
use cues::{Says, Then};

/// The query, its words, and what reads a number the plan has no filter
/// for (the `10` of `10 to 25 kg`).
pub(crate) struct AmountReader<'a> {
    pub(crate) src: &'a str,
    pub(crate) toks: &'a [Span],
    pub(crate) profile: &'a QueryAnalysisProfile,
    pub(crate) cfg: &'a FilterEnricherConfig<'a>,
}

/// Reads the phrases around each amount in `filters`, which are in source
/// order and stay so.
pub(crate) fn read_amount_phrases(r: &AmountReader<'_>, filters: &mut Vec<StructuredFilterPlan>) -> Result<(), Error> {
    if !filters.iter().any(|f| is_amount(&f.payload)) {
        return Ok(());
    }
    ranges::join_ranges(r, filters)?;
    for i in 0..filters.len() {
        if is_amount(&filters[i].payload) {
            r.read_before(filters, i);
            r.drop_rejected_joiner_bound(filters, i);
            r.read_behind(filters, i);
        }
    }
    // A place in the words of a phrase (`Como` of `25 kg como máximo`) is
    // no place.
    let phrases: Vec<(Span, Span)> =
        filters.iter().filter(|f| is_amount(&f.payload)).map(|f| (f.span, f.value_span)).collect();
    filters.retain(|f| {
        is_value(&f.payload)
            || !phrases.iter().any(|(all, value)| {
                all.start <= f.span.start
                    && f.span.end <= all.end
                    && (f.span.end <= value.start || value.end <= f.span.start)
            })
    });
    Ok(())
}

fn is_amount(payload: &StructuredFilterPayload) -> bool {
    matches!(payload, StructuredFilterPayload::Money { .. } | StructuredFilterPayload::Quantity { .. })
}

/// Two ends that can be one range: one currency and rate, or one base unit.
fn same_domain(a: &StructuredFilterPayload, b: &StructuredFilterPayload) -> bool {
    use StructuredFilterPayload::{Money, Quantity};
    match (a, b) {
        (Money { raw: a, .. }, Money { raw: b, .. }) => {
            a.currency == b.currency && (a.per == b.per || a.per.is_none() || b.per.is_none())
        }
        (Quantity { si_base_unit: a, .. }, Quantity { si_base_unit: b, .. }) => a == b,
        _ => false,
    }
}

/// Whether both amounts are in one written unit and [`same_domain`].
fn same_unit(a: &StructuredFilterPayload, b: &StructuredFilterPayload) -> bool {
    use StructuredFilterPayload::Quantity;
    let units_match = match (a, b) {
        (Quantity { raw: a, .. }, Quantity { raw: b, .. }) => a.unit == b.unit,
        _ => true,
    };
    units_match && same_domain(a, b)
}

/// Whether the filter owns its words, so no phrase of another amount may
/// take them in.
fn is_value(payload: &StructuredFilterPayload) -> bool {
    is_amount(payload) || matches!(payload, StructuredFilterPayload::Temporal(_))
}

fn mark_rough(f: &mut StructuredFilterPlan) {
    if let StructuredFilterPayload::Money { approximate, .. } | StructuredFilterPayload::Quantity { approximate, .. } =
        &mut f.payload
    {
        *approximate = true;
    }
}

/// `word` in lowercase, its accents composed.
fn normal(word: &str) -> String {
    let mut out = String::with_capacity(word.len());
    for c in word.chars().flat_map(char::to_lowercase) {
        let joined = out.chars().next_back().and_then(|last| turbo_unicode::normalize::compose(last, c));
        match joined {
            Some(both) => {
                out.pop();
                out.push(both);
            }
            None => out.push(if c == '\u{2019}' { '\'' } else { c }),
        }
    }
    out
}

fn gap_char(c: char) -> bool {
    same_line_gap_char(c) || CUE_SEPARATORS.contains(&c)
}

/// Whether nothing glued to it goes on after a word: `max-speed`,
/// `up/down` and `less's` go on.
fn word_ends(rest: &str) -> bool {
    !rest.starts_with(|c: char| {
        c.is_alphanumeric() || matches!(c, '/' | '\'' | '\u{2019}' | '_' | '&') || ranges::is_dash(c)
    })
}

impl AmountReader<'_> {
    /// Up to `n` words before byte `end` on its line, oldest first.
    fn words_before(&self, end: u32, n: usize) -> Vec<(Span, String)> {
        let mut words: Vec<(Span, String)> = Vec::new();
        let mut next = end;
        let idx = self.toks.partition_point(|t| t.start < end);
        for t in self.toks[..idx].iter().rev() {
            let t_end = t.end.min(end);
            let gap = &self.src[t_end as usize..next as usize];
            // One glued `-` joins a negation to the cue after it (`no-más de`).
            let hyphen_negation = !words.is_empty()
                && gap == "-"
                && t_end == t.end
                && cues::is_negation(&normal(&self.src[t.start as usize..t_end as usize]));
            if words.len() >= n
                || !(hyphen_negation || gap.chars().all(gap_char))
                || in_address(self.src, t.start as usize, t.end as usize)
            {
                break;
            }
            for (at, part) in cue_parts(&self.src[t.start as usize..t_end as usize]).into_iter().rev() {
                let start = t.start + at as u32;
                words.push((Span::new(start, start + part.len() as u32), normal(part)));
            }
            next = t.start;
        }
        words.truncate(n);
        words.reverse();
        words
    }

    /// Up to `n` words after byte `start` on its line. An `&` between
    /// spaces is a word here.
    fn words_behind(&self, start: u32, n: usize) -> Vec<(Span, String)> {
        let mut words: Vec<(Span, String)> = Vec::new();
        let mut at = start;
        while words.len() < n {
            let rest = &self.src[at as usize..];
            let open = at + (rest.len() - rest.trim_start_matches(gap_char).len()) as u32;
            if self.src[open as usize..].starts_with("& ") && open > at {
                words.push((Span::new(open, open + 1), "and".to_owned()));
                at = open + 1;
                continue;
            }
            let Some(t) = self.toks.get(self.toks.partition_point(|t| t.end <= open)).filter(|t| t.start <= open)
            else {
                break;
            };
            if in_address(self.src, t.start as usize, t.end as usize) {
                break;
            }
            for (i, part) in cue_parts(&self.src[open as usize..t.end as usize]) {
                let from = open + i as u32;
                words.push((Span::new(from, from + part.len() as u32), normal(part)));
            }
            at = t.end;
        }
        words.truncate(n);
        words
    }

    /// Whether a `~` that belongs to no longer word stands before byte
    /// `at`, and where.
    fn tilde_before(&self, at: u32) -> Option<u32> {
        let head = self.src[..at as usize].trim_end_matches(same_line_gap_char);
        let before = head.strip_suffix(['~', '\u{2248}', '\u{223c}'])?;
        let free = before.chars().next_back().is_none_or(|c| c.is_whitespace() || matches!(c, '(' | '[' | '"'));
        free.then_some(before.len() as u32)
    }

    /// The rough word right before byte `at`: where it starts.
    fn rough_before(&self, at: u32) -> Option<u32> {
        if let Some(tilde) = self.tilde_before(at) {
            return Some(tilde);
        }
        // `approx. $5000`, `ca. 25 kg`.
        let head = self.src[..at as usize].trim_end_matches(same_line_gap_char);
        if let Some(short) = head.strip_suffix('.')
            && let Some((span, word)) = self.words_before(short.len() as u32, 1).pop()
            && span.end as usize == short.len()
            && matches!(word.as_str(), "approx" | "ca" | "aprox" | "env")
        {
            return Some(span.start);
        }
        let words = self.words_before(at, 4);
        let strs: Vec<&str> = words.iter().map(|(_, w)| w.as_str()).collect();
        match cues::before(&strs)? {
            (n, Says::Rough) => Some(words[words.len() - n].0.start),
            _ => None,
        }
    }

    /// Takes in the phrase before amount `i`.
    fn read_before(&self, filters: &mut [StructuredFilterPlan], i: usize) {
        let floor = owned_before(filters, i);
        let (mut start, mut op) = (filters[i].span.start, filters[i].comparison);
        let mut rough = false;
        if let Some(at) = self.rough_before(start).filter(|&at| at >= floor) {
            (start, rough) = (at, true);
        }
        if !matches!(op, QueryComparisonOp::Eq | QueryComparisonOp::Range)
            && let Some(at) = self.negation_before(start).filter(|&at| at >= floor)
        {
            (start, op) = (at, cues::turned(op));
        }
        if op == QueryComparisonOp::Eq
            && let Some((at, bound)) =
                self.bound_before(filters, i, start, filters[i].span.end).filter(|&(at, _)| at >= floor)
        {
            (start, op) = (at, bound);
            if let Some(at) = self.rough_before(start).filter(|&at| at >= floor && !rough) {
                (start, rough) = (at, true);
            }
        }
        let f = &mut filters[i];
        if start < f.span.start {
            f.span = Span::new(start, f.span.end);
            f.surface = self.src[f.span.range()].to_owned();
            f.comparison = op;
        }
        if rough {
            mark_rough(f);
        }
    }

    /// The negation right before the bound that starts at byte `at`, unless
    /// that bound counts one already (`no more than`), and where it starts.
    /// A bound a sign states (`not < $50`) takes no negation.
    fn negation_before(&self, at: u32) -> Option<u32> {
        let (cue, first) = self.words_behind(at, 1).pop()?;
        let (span, word) = self.words_before(at, 1).pop().or_else(|| {
            let before = self.src[..at as usize].strip_suffix('-')?;
            let found = self.words_before(before.len() as u32, 1).pop()?;
            (found.0.end as usize == before.len()).then_some(found)
        })?;
        (cue.start == at && !cues::is_negation(&first) && cues::is_negation(&word)).then_some(span.start)
    }

    /// The bound the words before byte `at` state on the amount that ends
    /// at `end`, and where those words start.
    fn bound_before(
        &self,
        filters: &[StructuredFilterPlan],
        i: usize,
        at: u32,
        end: u32,
    ) -> Option<(u32, QueryComparisonOp)> {
        let words = self.words_before(at, 4);
        let strs: Vec<&str> = words.iter().map(|(_, w)| w.as_str()).collect();
        // The shared cues have been read right before the amount. Here
        // they stand before a rough word: `more than about $5000`.
        let shared = comparison_cue(&strs[strs.len().saturating_sub(3)..]).map(|(n, cue)| {
            let cue_at = strs.len() - n;
            let negated = cue_at > 0 && cues::is_negation(strs[cue_at - 1]) && !cues::is_negation(strs[cue_at]);
            if negated { (n + 1, cues::turned(cue_op(cue))) } else { (n, cue_op(cue)) }
        });
        let own = cues::before(&strs).and_then(|(n, says)| match says {
            Says::Bound(op) => Some((n, op)),
            Says::From => (!self.range_goes_on(filters, i, end)).then_some((n, QueryComparisonOp::Gte)),
            Says::Within(op) => {
                let next = self.words_behind(end, 1);
                (!next.first().is_some_and(|(_, w)| w == "of")).then_some((n, op))
            }
            Says::Rough => None,
        });
        let (n, op) = shared.into_iter().chain(own).max_by_key(|&(n, _)| n)?;
        Some((words[words.len() - n].0.start, op))
    }

    /// After a failed range, `hasta`, `tot`, `bis` or `up to` following an
    /// `Eq` amount of the same domain or an opened bare number that lends a
    /// unit reads `Eq` on its amount as `to` does (`desde $7000 hasta $5000`),
    /// not `Lte`. Bounds already held (`min €50`) and unrelated numbers or
    /// amounts (`iphone 15`, `$1000` before `up to 2 kg`) keep their `Lte`.
    /// The words behind amount `i` are read after this.
    fn drop_rejected_joiner_bound(&self, filters: &mut [StructuredFilterPlan], i: usize) {
        let f = &filters[i];
        if f.comparison != QueryComparisonOp::Lte || !is_amount(&f.payload) {
            return;
        }
        let amount_start = self.rough_before(f.value_span.start).unwrap_or(f.value_span.start);
        let words = self.words_before(amount_start, 2);
        let (join_start, join_end, join_word) = match words.as_slice() {
            [.., (span, word)] if matches!(word.as_str(), "hasta" | "tot" | "bis") => {
                (span.start, span.end, word.as_str())
            }
            [up, (span, word)] if up.1 == "up" && word == "to" => (up.0.start, span.end, "to"),
            _ => return,
        };
        if !self.src[join_end as usize..amount_start as usize].chars().all(gap_char) {
            return;
        }
        let prev_value = filters[..i].iter().filter(|g| is_value(&g.payload)).max_by_key(|g| g.span.end);
        let adjacent = prev_value.filter(|g| self.src[g.span.end as usize..join_start as usize].chars().all(gap_char));
        let ok = match adjacent {
            Some(g) => g.comparison == QueryComparisonOp::Eq && same_domain(&g.payload, &f.payload),
            None => {
                let floor = prev_value.map_or(0, |g| g.span.end);
                let head = self.src[..join_start as usize].trim_end_matches(gap_char);
                let join = cues::join(join_word);
                self.number_before(head.len() as u32).is_some_and(|n| {
                    n.start >= floor
                        && n.end as usize == head.len()
                        && join.as_ref().is_some_and(|j| self.opener(j, n.start).is_some())
                        && !units::with_unit_of(&self.src[n.range()], &self.src[f.value_span.range()]).is_empty()
                })
            }
        };
        if ok {
            let f = &mut filters[i];
            f.comparison = QueryComparisonOp::Eq;
            f.span = Span::new(amount_start, f.value_span.end);
            f.surface = self.src[f.span.range()].to_owned();
        }
    }

    /// Whether the amount that ends at `end` is the first end of a range
    /// no filter holds: `$7000 to $5000`, `10 kg to $25`.
    fn range_goes_on(&self, filters: &[StructuredFilterPlan], i: usize, end: u32) -> bool {
        let rest = self.src[end as usize..].trim_start_matches(gap_char);
        let number = |s: &str| {
            s.trim_start_matches(gap_char).starts_with(|c: char| c.is_numeric() || ranges::is_currency_sign(c))
        };
        // The next amount's own words (`USD 5000`, `-5 °C`, `about $5000`)
        // follow the joiner across a same-line gap only.
        let next_amount = filters[i + 1..]
            .iter()
            .find(|g| is_amount(&g.payload))
            .map(|g| self.rough_before(g.value_span.start).unwrap_or(g.value_span.start));
        let at_next = |from: u32| {
            next_amount.is_some_and(|s| from <= s && self.src[from as usize..s as usize].chars().all(gap_char))
        };
        if let Some(after) = rest.strip_prefix(ranges::is_dash) {
            let from = (self.src.len() - after.len()) as u32;
            return number(after) || at_next(from);
        }
        let words = self.words_behind(end, 3);
        let up_to = usize::from(words.first().is_some_and(|(_, w)| w == "up"));
        words.get(up_to).is_some_and(|(span, w)| {
            cues::join(w).is_some_and(|j| !j.sure)
                && (number(&self.src[span.end as usize..])
                    || at_next(span.end)
                    || words.get(up_to + 1).is_some_and(|(_, w)| crate::extract::is_number_word(w)))
        })
    }

    /// Takes in the phrase behind amount `i`.
    fn read_behind(&self, filters: &mut [StructuredFilterPlan], i: usize) {
        let ceiling = filters[i + 1..].iter().filter(|f| is_value(&f.payload)).map(|f| f.span.start).min();
        let f = &mut filters[i];
        let Some((end, says)) = self.phrase_behind(f.span.end).filter(|&(end, _)| ceiling.is_none_or(|c| end <= c))
        else {
            return;
        };
        match says {
            Says::Bound(op) if f.comparison == QueryComparisonOp::Eq || f.comparison == op => f.comparison = op,
            Says::Rough => mark_rough(f),
            _ => return,
        }
        f.span = Span::new(f.span.start, end);
        f.surface = self.src[f.span.range()].to_owned();
    }

    /// What the words right behind byte `end` say about the amount that
    /// ends there, and where they end.
    fn phrase_behind(&self, end: u32) -> Option<(u32, Says)> {
        let rest = &self.src[end as usize..];
        if let Some(after) = rest.strip_prefix('+') {
            let open = after.trim_start_matches(gap_char);
            let sum = open.starts_with(|c: char| c.is_numeric() || ranges::is_currency_sign(c));
            let glued = after.starts_with(|c: char| c.is_alphanumeric() || matches!(c, '+' | '-' | '/'));
            return (!sum && !glued).then_some((end + 1, Says::Bound(QueryComparisonOp::Gte)));
        }
        let words = self.words_behind(end, 4);
        // The first word stands apart from the amount.
        if words.first()?.0.start == end {
            return None;
        }
        let strs: Vec<&str> = words.iter().map(|(_, w)| w.as_str()).collect();
        let (n, says, then) = cues::after(&strs)?;
        let last = words[n - 1].0.end;
        let rest = &self.src[last as usize..];
        if !word_ends(rest) {
            return None;
        }
        let next = strs.get(n);
        let free = match then {
            Then::AnyBut(but) => next.is_none_or(|w| !but.contains(w)),
            Then::Close => next.map_or_else(|| self.line_part_ends(last), |w| cues::opens_a_part(w)),
        };
        free.then_some((last, says))
    }

    /// Whether the part of the query that byte `at` is in ends there: at
    /// the end of its line or at a punctuation mark. A number or a sign
    /// with no word of its own goes on.
    fn line_part_ends(&self, at: u32) -> bool {
        let rest = self.src[at as usize..].trim_start_matches(gap_char);
        rest.chars().next().is_none_or(|c| {
            turbo_unicode::whitespace::is_line_break(c as u32)
                || matches!(c, ',' | '.' | ';' | ':' | '!' | '?' | ')' | ']' | '"')
        })
    }
}

/// Where the last value filter before filter `i` ends.
fn owned_before(filters: &[StructuredFilterPlan], i: usize) -> u32 {
    filters[..i].iter().filter(|f| is_value(&f.payload)).map(|f| f.span.end).max().unwrap_or(0)
}
