//! Two ends of one range of money or quantities: `between $5000 and
//! $7000`, `10-25 kg`, `de 500 a 700 euros`.
//!
//! An end written with no unit (`10` of `10 to 25 kg`) takes the unit of
//! the other end. It is read by writing the number and that unit together
//! (`10 kg`) and asking the query's own readers for the amount, so its
//! decimal marks, its scale word and its base unit come out as they would
//! in the query.

use std::cmp::Ordering;

use turbo_analysis::{Error, Span};
use turbo_numeric::money::Decimal;
use turbo_unicode::category::{GeneralCategory, general_category};

use super::cues::{self, Join};
use super::{AmountReader, gap_char, is_amount, mark_rough, owned_before};
use crate::extract::is_number_word;
use crate::model::{FilterKind, QueryFilter};
use crate::one_pass_filters::{convert_money_ecb, lookup_si_quantity};
use crate::one_pass_types::{
    MoneyUpperBound, QuantityUpperBound, QueryComparisonOp, StructuredFilterPayload, StructuredFilterPlan,
};

pub(super) fn is_dash(c: char) -> bool {
    general_category(c) == GeneralCategory::Pd || c == '\u{2212}'
}

pub(super) fn is_currency_sign(c: char) -> bool {
    general_category(c) == GeneralCategory::Sc
}

/// How the two ends are joined.
struct Joined {
    join: Join,
    /// A dash, and whether it touches both ends.
    dash: Option<bool>,
    /// Where the first end stops and the second one starts, with a rough
    /// word before the second end left out.
    first_ends: u32,
    second_starts: u32,
    rough: bool,
}

/// One end of a range: its payload, where its amount and its words start,
/// and where it stops.
struct End {
    payload: StructuredFilterPayload,
    span: Span,
}

/// Replaces the filters of the two ends of each range in `filters` by one
/// `Range` filter.
pub(super) fn join_ranges(r: &AmountReader<'_>, filters: &mut Vec<StructuredFilterPlan>) -> Result<(), Error> {
    let mut i = 0;
    while i < filters.len() {
        if is_amount(&filters[i].payload) {
            let joined = match r.range_ending_with(filters, i)? {
                Some(range) => Some(range),
                None => r.range_opening_with(filters, i)?,
            };
            if let Some(range) = joined {
                let span = range.span;
                filters.retain(|f| !f.span.overlaps(span));
                i = filters.partition_point(|f| f.span.start < span.start);
                filters.insert(i, range);
            }
        }
        i += 1;
    }
    Ok(())
}

impl AmountReader<'_> {
    /// The range whose second end is amount `i`.
    fn range_ending_with(
        &self,
        filters: &[StructuredFilterPlan],
        i: usize,
    ) -> Result<Option<StructuredFilterPlan>, Error> {
        let second = &filters[i];
        // `$5000 up to $7000`: the plan holds `up to` as a bound.
        let up_to = second.comparison == QueryComparisonOp::Lte
            && self.src[second.span.start as usize..].to_lowercase().starts_with("up");
        if (second.comparison != QueryComparisonOp::Eq && !up_to) || self.dash_goes_on(second.span.end) {
            return Ok(None);
        }
        let Some(joined) = self.joined_before(second.value_span.start) else { return Ok(None) };
        let owned = owned_before(filters, i);
        if let Some(first) = filters[..i].iter().find(|f| is_amount(&f.payload) && f.span.end == joined.first_ends) {
            if first.comparison != QueryComparisonOp::Eq {
                return Ok(None);
            }
            // `$5 to $10 million`: the scale word counts for both ends, but
            // `$1 to $1 million` and `$100 to $2 million` say what they say.
            let first_text = &self.src[first.value_span.range()];
            let mut lows = Vec::new();
            if let Some(scale) = shared_scale(first_text, &self.src[second.value_span.range()]) {
                let scaled = self.amount(&format!("{first_text} {scale}"))?;
                lows.extend(scaled.filter(|low| !not_below(low, &second.payload)));
            }
            lows.push(first.payload.clone());
            return Ok(lows.into_iter().find_map(|payload| {
                let low = End { payload, span: first.value_span };
                let high = End { payload: second.payload.clone(), span: second.value_span };
                self.range(filters, &joined, low, high, second)
            }));
        }
        if owned > joined.first_ends {
            return Ok(None);
        }
        let Some(number) = self.number_before(joined.first_ends).filter(|n| n.start >= owned) else {
            return Ok(None);
        };
        let opener = self.opener(&joined.join, number.start);
        let second_text = &self.src[second.value_span.range()];
        if opener.is_none() {
            // With no word that opens the range, a dash between spaces and
            // a sign before the second number leave the first number to the
            // words before it: `flight 10 - 25 kg`, `phone 15 to $500`.
            if joined.dash == Some(false) || !second_text.starts_with(|c: char| c.is_alphanumeric()) {
                return Ok(None);
            }
        }
        let mut lows = Vec::new();
        for text in with_unit_of(&self.src[number.range()], second_text) {
            lows.extend(self.amount(&text)?);
        }
        // Prefer a lower tail over a scaled tail that ties the upper end.
        let start = lows.iter().position(|low| !not_below(low, &second.payload)).unwrap_or(0);
        for payload in &lows[start..] {
            let low = End { payload: payload.clone(), span: number };
            let high = End { payload: second.payload.clone(), span: second.value_span };
            if let Some(range) = self.range(filters, &joined, low, high, second) {
                return Ok(Some(range));
            }
        }
        Ok(None)
    }

    /// The range whose first end is amount `i` and whose second end is a
    /// number with no unit: `$5000-7000`, `from $5000 to 7000`.
    fn range_opening_with(
        &self,
        filters: &[StructuredFilterPlan],
        i: usize,
    ) -> Result<Option<StructuredFilterPlan>, Error> {
        let first = &filters[i];
        if first.comparison != QueryComparisonOp::Eq {
            return Ok(None);
        }
        let Some(joined) = self.joined_behind(first.span.end) else { return Ok(None) };
        let Some(number) = self.number_behind(joined.second_starts) else { return Ok(None) };
        let next = filters[i + 1..].iter().map(|f| f.span.start).min().unwrap_or(u32::MAX);
        let first_text = &self.src[first.value_span.range()];
        if number.end > next || self.dash_goes_on(number.end) {
            return Ok(None);
        }
        let opener = self.opener(&joined.join, first.value_span.start);
        let sure = opener.is_some() && joined.join.sure;
        for tail in self.unit_tails(number.end).into_iter().filter(|t| t.end <= next) {
            let whole = Span::new(number.start, tail.end);
            let text = &self.src[whole.range()];
            let tail = &self.src[tail.range()];
            // A bare number may count what follows it (`$5000 to 7000
            // people`), unless a dash or `between` ties it to the amount.
            if tail.is_empty() && !sure && joined.dash != Some(true) && !self.closes(number.end) {
                continue;
            }
            let Some(high) =
                with_unit_of(text, first_text).into_iter().find_map(|t| self.amount(&t).transpose()).transpose()?
            else {
                continue;
            };
            // `$5-7k` is 5k to 7k: the scale and the rate behind the
            // second number are the first one's too.
            let scale = text.trim_start_matches(|c: char| !c.is_alphabetic() && c != '/');
            let mut lows = Vec::new();
            if !scale.is_empty() {
                let gap = if text[..text.len() - scale.len()].ends_with(gap_char) { " " } else { "" };
                lows.extend(self.amount(&format!("{first_text}{gap}{scale}"))?.filter(|low| !not_below(low, &high)));
            }
            lows.push(first.payload.clone());
            for payload in lows {
                let low = End { payload, span: first.value_span };
                let high = End { payload: high.clone(), span: whole };
                if let Some(range) = self.range(filters, &joined, low, high, first) {
                    return Ok(Some(range));
                }
            }
        }
        Ok(None)
    }

    /// One `Range` filter for two ends of one kind and unit in ascending
    /// order, or `None` when the ends make no range.
    fn range(
        &self,
        filters: &[StructuredFilterPlan],
        joined: &Joined,
        low: End,
        high: End,
        from: &StructuredFilterPlan,
    ) -> Option<StructuredFilterPlan> {
        let rough = self.rough_before(low.span.start);
        let opener = self.opener(&joined.join, low.span.start);
        if opener.is_none() && (!joined.join.alone || self.joins_more_before(low.span.start)) {
            return None;
        }
        let owned = filters.iter().filter(|f| super::is_value(&f.payload) && f.span.end <= low.span.start);
        let start = opener.unwrap_or(low.span.start);
        if owned.map(|f| f.span.end).max().is_some_and(|end| end > start) {
            return None;
        }
        let span = Span::new(start, high.span.end);
        let mut plan = StructuredFilterPlan {
            span,
            value_span: Span::new(low.span.start, high.span.end),
            surface: self.src[span.range()].to_owned(),
            comparison: QueryComparisonOp::Range,
            evidence: from.evidence.clone(),
            payload: both(low.payload, high.payload, self)?,
        };
        if joined.rough || (opener.is_some() && rough.is_some()) {
            mark_rough(&mut plan);
        }
        Some(plan)
    }

    /// What joins an amount or number before it to the amount that starts
    /// at byte `at`.
    fn joined_before(&self, at: u32) -> Option<Joined> {
        let rough = self.rough_before(at);
        let start = rough.unwrap_or(at);
        let head = self.src[..start as usize].trim_end_matches(gap_char);
        if let Some(before) = head.strip_suffix(is_dash) {
            let first = before.trim_end_matches(gap_char);
            let glued = head.len() == start as usize && first.len() == before.len();
            return Some(Joined {
                join: cues::DASH,
                dash: Some(glued),
                first_ends: first.len() as u32,
                second_starts: at,
                rough: rough.is_some(),
            });
        }
        let (word_start, join) = match head.strip_suffix('&') {
            Some(before) if before.ends_with(gap_char) => (before.len() as u32, cues::join("&")?),
            _ => {
                let words = self.words_before(start, 2);
                let (span, word) = words.last()?;
                let up = words.len() == 2 && word == "to" && words[0].1 == "up";
                (if up { words[0].0.start } else { span.start }, cues::join(word)?)
            }
        };
        let first = self.src[..word_start as usize].trim_end_matches(gap_char);
        (first.len() < word_start as usize).then_some(Joined {
            join,
            dash: None,
            first_ends: first.len() as u32,
            second_starts: at,
            rough: rough.is_some(),
        })
    }

    /// What joins the amount that ends at byte `end` to a number after it.
    fn joined_behind(&self, end: u32) -> Option<Joined> {
        let rest = &self.src[end as usize..];
        let open = rest.trim_start_matches(gap_char);
        if let Some(after) = open.strip_prefix(is_dash) {
            let number = after.trim_start_matches(gap_char);
            let glued = open.len() == rest.len() && number.len() == after.len();
            return Some(Joined {
                join: cues::DASH,
                dash: Some(glued),
                first_ends: end,
                second_starts: (self.src.len() - number.len()) as u32,
                rough: false,
            });
        }
        let words = self.words_behind(end, 2);
        let up = usize::from(words.len() == 2 && words[0].1 == "up" && words[1].1 == "to");
        let (span, word) = words.get(up)?;
        let join = cues::join(word)?;
        let number = self.src[span.end as usize..].trim_start_matches(gap_char);
        Some(Joined {
            join,
            dash: None,
            first_ends: end,
            second_starts: (self.src.len() - number.len()) as u32,
            rough: false,
        })
    }

    /// Where the word that opens a range before byte `at` starts. A rough
    /// word may stand between the two: `between about $5000 and $7000`.
    pub(super) fn opener(&self, join: &Join, at: u32) -> Option<u32> {
        [Some(at), self.rough_before(at)].into_iter().flatten().find_map(|at| {
            let words = self.words_before(at, 2);
            // Dutch counts with an article here: `tussen de 10 en 25 kg`.
            let words = match words.as_slice() {
                [(_, first), (_, article)] if first == "tussen" && article == "de" => &words[..1],
                all => all,
            };
            let (span, word) = words.last()?;
            join.openers.contains(&word.as_str()).then_some(span.start)
        })
    }

    /// The number that ends at byte `end`: digits with their marks and a
    /// scale letter (`10`, `1.500`, `5k`), digits in groups of three (`1
    /// 000`), or number words (`five hundred`).
    pub(super) fn number_before(&self, end: u32) -> Option<Span> {
        let run = |end: usize| {
            let head = self.src[..end].trim_end_matches(is_number_char);
            (head.len() < end && self.src[head.len()..].starts_with(char::is_numeric)).then_some(head.len())
        };
        let end = end as usize;
        if let Some(mut start) = run(end) {
            while end_group(&self.src[start..end])
                && let Some(before) = self.src[..start].strip_suffix([' ', '\u{a0}', '\u{202f}', '\u{2009}'])
                && let Some(group) = run(before.len())
                && self.src[group..before.len()].bytes().all(|b| b.is_ascii_digit())
                && before.len() - group <= 3
            {
                start = group;
            }
            // A minus that touches the number and no word before it.
            let signed = self.src[..start]
                .strip_suffix(is_dash)
                .filter(|before| before.is_empty() || before.ends_with(char::is_whitespace));
            let start = signed.map_or(start, str::len);
            let free = self.src[..start]
                .chars()
                .next_back()
                .is_none_or(|c| c.is_whitespace() || matches!(c, '(' | '[' | '"' | ':'));
            return free.then_some(Span::new(start as u32, end as u32));
        }
        let words = self.words_before(end as u32, 4);
        let first = words.iter().rposition(|(_, w)| !is_number_word(w)).map_or(0, |i| i + 1);
        let start = words.get(first)?.0.start;
        (words.last()?.0.end as usize == end).then_some(Span::new(start, end as u32))
    }

    /// The digits that start at byte `start`, with their marks and a scale
    /// letter.
    fn number_behind(&self, start: u32) -> Option<Span> {
        let rest = &self.src[start as usize..];
        if !rest.starts_with(|c: char| c.is_ascii_digit()) {
            return None;
        }
        let run = rest.len() - rest.trim_start_matches(is_number_char).len();
        let run = rest[..run].trim_end_matches(['.', ',']).len();
        let free = !rest[run..]
            .starts_with(|c: char| c.is_alphanumeric() || matches!(c, '%' | ':' | '\'') || is_currency_sign(c));
        free.then(|| Span::new(start, start + run as u32))
    }

    /// The words behind a number that may be the scale or the rate of its
    /// amount, longest first, and none: `million`, `per hour`, `/hour`.
    fn unit_tails(&self, end: u32) -> Vec<Span> {
        let mut tails = Vec::new();
        if self.src[end as usize..].starts_with('/') {
            tails.extend(self.words_behind(end + 1, 1).iter().map(|(w, _)| Span::new(end, w.end)));
        } else {
            tails.extend(self.words_behind(end, 3).iter().rev().map(|(w, _)| Span::new(end, w.end)));
        }
        tails.push(Span::new(end, end));
        tails
    }

    /// Whether the number that ends at `end` stands at the end of its part
    /// of the query and counts nothing.
    fn closes(&self, end: u32) -> bool {
        match self.words_behind(end, 1).first() {
            Some((_, w)) => cues::opens_a_part(w),
            None => self.line_part_ends(end),
        }
    }

    /// Whether a dash and one more number follow (`10-25-40 kg`).
    fn dash_goes_on(&self, end: u32) -> bool {
        self.src[end as usize..].trim_start_matches(gap_char).strip_prefix(is_dash).is_some_and(|after| {
            after.trim_start_matches(gap_char).starts_with(|c: char| c.is_ascii_digit() || is_currency_sign(c))
        })
    }

    /// Whether a dash, or a word that joins two ends, stands between more
    /// numbers and the first end, which is then the middle of a list (`10
    /// to 25 to 30 kg`).
    fn joins_more_before(&self, at: u32) -> bool {
        let head = self.src[..at as usize].trim_end_matches(gap_char);
        if let Some(before) = head.strip_suffix(is_dash) {
            return before.trim_end_matches(gap_char).ends_with(char::is_alphanumeric);
        }
        self.words_before(at, 1).last().is_some_and(|(span, word)| {
            cues::join(word).is_some_and(|join| join.alone)
                && self.src[..span.start as usize].trim_end_matches(gap_char).ends_with(char::is_numeric)
        })
    }

    /// The amount all of `text` states, read as the query is.
    fn amount(&self, text: &str) -> Result<Option<StructuredFilterPayload>, Error> {
        let doc = self.profile.annotate_query(text)?;
        let filters = crate::extract::extract_filters(&doc);
        let [QueryFilter { span, kind, .. }] = filters.as_slice() else { return Ok(None) };
        if span.start != 0 || span.end as usize != text.len() {
            return Ok(None);
        }
        Ok(match kind {
            FilterKind::Money(raw) => {
                let amount_f64 = raw.decimal_text.parse().unwrap_or(0.0);
                let ecb_converted = convert_money_ecb(raw, amount_f64, self.cfg.ecb);
                Some(StructuredFilterPayload::Money {
                    raw: raw.clone(),
                    amount_f64,
                    ecb_converted,
                    upper: None,
                    approximate: false,
                })
            }
            FilterKind::Quantity(raw) => {
                let (si_base_unit, si_plain_value, si_value_f64) = lookup_si_quantity(&doc, *span, raw);
                Some(StructuredFilterPayload::Quantity {
                    raw: raw.clone(),
                    si_base_unit,
                    si_plain_value,
                    si_value_f64,
                    upper: None,
                    approximate: false,
                })
            }
            _ => None,
        })
    }
}

/// A character of a number written in digits, or its scale letter.
fn is_number_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c.is_numeric() || matches!(c, '.' | ',')
}

/// Whether `text` starts with a group of three digits and nothing before
/// it but digits: more digits may stand before a space.
fn end_group(text: &str) -> bool {
    let digits = text.bytes().take_while(u8::is_ascii_digit).count();
    digits == 3
}

/// `number` written with what stands around the number of `amount`: its
/// sign or code in front, and from its unit words the longest tail first,
/// so `10` of `10 to 25 million dollars` reads `10 million dollars` before
/// `10 dollars`. A half after the unit is the amount's own (`10 dollars
/// and a half`). An amount in two parts (`6 ft 2 in`) lends no unit.
pub(super) fn with_unit_of(number: &str, amount: &str) -> Vec<String> {
    let front = amount.find(char::is_numeric);
    let front_text = front.map_or("", |at| &amount[..at]);
    let rest = &amount[front.unwrap_or(0)..];
    let digits = if front.is_some() { number_len(rest) } else { 0 };
    let unit = without_half(&rest[digits..]);
    if front_text.contains(is_dash) || unit.split(gap_char).any(|part| part.starts_with(char::is_numeric)) {
        return Vec::new();
    }
    let mut tails: Vec<&str> = Vec::new();
    if front.is_some() {
        tails.push(&unit);
    }
    // Every later word boundary: past number words or a scale.
    let mut at = 0;
    while let Some(gap) = unit[at..].find(gap_char) {
        at += gap;
        tails.push(&unit[at..]);
        at += unit[at..].len() - unit[at..].trim_start_matches(gap_char).len();
    }
    if !front_text.is_empty() {
        tails.push("");
    }
    tails.dedup();
    tails.into_iter().map(|tail| format!("{front_text}{number}{tail}")).collect()
}

/// The scale word of `second` that `first`, a sign and a bare number,
/// leaves out: the `million` of `$5 to $10 million`.
fn shared_scale<'a>(first: &str, second: &'a str) -> Option<&'a str> {
    #[rustfmt::skip]
    const SCALES: &[&str] = &[
        "thousand", "million", "billion", "trillion", "millones", "duizend", "miljoen", "miljard", "millionen",
        "milliarden", "millions", "milliards", "milioni", "miliardi",
    ];
    if !first.ends_with(char::is_numeric) {
        return None;
    }
    second.split(gap_char).skip(1).find(|word| SCALES.contains(&super::normal(word).as_str()))
}

/// Whether amount `a` is as high as `b` or higher.
fn not_below(a: &StructuredFilterPayload, b: &StructuredFilterPayload) -> bool {
    use StructuredFilterPayload::{Money, Quantity};
    match (a, b) {
        (Money { raw: a, .. }, Money { raw: b, .. }) => ascending(&b.decimal_text, &a.decimal_text),
        (Quantity { si_plain_value: a, .. }, Quantity { si_plain_value: b, .. }) => ascending(b, a),
        _ => false,
    }
}

/// The bytes of the number `text` starts with: its digits and marks, more
/// digits in groups of three, and a fraction after a space (`3 1/2`).
fn number_len(text: &str) -> usize {
    let run = |s: &str| {
        s.len() - s.trim_start_matches(|c: char| c.is_numeric() || matches!(c, '.' | ',' | '/' | '\u{2044}')).len()
    };
    let mut len = run(text);
    loop {
        let rest = &text[len..];
        let next = rest.trim_start_matches(gap_char);
        let part = &next[..run(next)];
        let group = part.len() == 3 && part.bytes().all(|b| b.is_ascii_digit());
        let fraction = part.contains(['/', '\u{2044}']) || part.starts_with(|c: char| !c.is_ascii_digit());
        if next.len() == rest.len() || part.is_empty() || !(group || fraction) {
            return len;
        }
        len = text.len() - next.len() + part.len();
    }
}

/// `unit` with no half after it: ` dollars per hour` of ` dollars and a
/// half per hour`.
fn without_half(unit: &str) -> String {
    const HALVES: &[&str] = &[" and a half", " and half", " y medio", " y media", " en een half", " en half"];
    let lower = unit.to_ascii_lowercase();
    match HALVES.iter().find_map(|half| Some((lower.find(half)?, half.len()))) {
        Some((at, len)) => [&unit[..at], &unit[at + len..]].concat(),
        None => unit.to_owned(),
    }
}

/// One payload with both ends, when they are of one currency or one base
/// unit, both fit a finite `f64` and the first is not above the second.
fn both(
    low: StructuredFilterPayload,
    high: StructuredFilterPayload,
    r: &AmountReader<'_>,
) -> Option<StructuredFilterPayload> {
    use StructuredFilterPayload::{Money, Quantity};
    let finite = |end: &StructuredFilterPayload| match end {
        Money { amount_f64: value, ecb_converted, .. } => {
            value.is_finite() && ecb_converted.as_ref().is_none_or(|c| c.amount_f64.is_finite())
        }
        Quantity { si_value_f64: value, .. } => value.is_finite(),
        _ => false,
    };
    if !finite(&low) || !finite(&high) {
        return None;
    }
    match (low, high) {
        (Money { mut raw, amount_f64, ecb_converted, .. }, Money { raw: mut top, amount_f64: top_f64, .. }) => {
            // `$20-$30 per hour`: the rate counts for both.
            if raw.per.is_none() {
                raw.per.clone_from(&top.per);
            } else if top.per.is_none() {
                top.per.clone_from(&raw.per);
            }
            if raw.currency != top.currency || raw.per != top.per || !ascending(&raw.decimal_text, &top.decimal_text) {
                return None;
            }
            let top_ecb = convert_money_ecb(&top, top_f64, r.cfg.ecb);
            Some(Money {
                raw,
                amount_f64,
                ecb_converted,
                upper: Some(MoneyUpperBound { raw: top, amount_f64: top_f64, ecb_converted: top_ecb }),
                approximate: false,
            })
        }
        (
            Quantity { raw, si_base_unit, si_plain_value, si_value_f64, .. },
            Quantity { raw: top, si_base_unit: top_unit, si_plain_value: top_plain, si_value_f64: top_f64, .. },
        ) => {
            if si_base_unit != top_unit || !ascending(&si_plain_value, &top_plain) {
                return None;
            }
            Some(Quantity {
                raw,
                si_base_unit,
                si_plain_value,
                si_value_f64,
                upper: Some(QuantityUpperBound { raw: top, si_plain_value: top_plain, si_value_f64: top_f64 }),
                approximate: false,
            })
        }
        _ => None,
    }
}

fn ascending(low: &str, high: &str) -> bool {
    match (Decimal::parse(low), Decimal::parse(high)) {
        (Ok(low), Ok(high)) => low.cmp_value(&high) != Ordering::Greater,
        _ => false,
    }
}
