//! Composite `DateTime` / `DateTimeRange` decomposition and ISO 8601
//! `T`-joined clock extraction for `"turbo-namefind:rule-entities"`.

use std::fmt::Write as _;

use turbo_analysis::{Ix, Layer, Span, ViewId};
use turbo_analysis_layers::{DAY_SECONDS, Date, DateTime, Modifier, TimeGrain, TimeKind, TimeMention};
use turbo_grammar::TimeAnnotator;

pub(super) struct OwnedMention {
    pub(super) span: Span,
    pub(super) kind: TimeKind,
    pub(super) grain: TimeGrain,
    pub(super) modifier: Modifier,
    pub(super) start: Option<i64>,
    pub(super) end: Option<i64>,
    pub(super) duration_ms: Option<i64>,
    pub(super) ambiguous: bool,
    pub(super) relative: bool,
    pub(super) timex: String,
}

impl OwnedMention {
    pub(super) fn from_ref(m: TimeMention<'_>, span: Span) -> Self {
        Self {
            span,
            kind: m.kind,
            grain: m.grain,
            modifier: m.modifier,
            start: m.start,
            end: m.end,
            duration_ms: m.duration_ms,
            ambiguous: m.ambiguous,
            relative: m.relative,
            timex: m.timex.to_owned(),
        }
    }

    pub(super) fn as_ref(&self) -> TimeMention<'_> {
        TimeMention {
            span: self.span,
            kind: self.kind,
            grain: self.grain,
            modifier: self.modifier,
            start: self.start,
            end: self.end,
            duration_ms: self.duration_ms,
            ambiguous: self.ambiguous,
            relative: self.relative,
            timex: &self.timex,
        }
    }
}

#[inline]
pub(super) fn is_date_kind(kind: TimeKind) -> bool {
    matches!(kind, TimeKind::Date | TimeKind::DateRange)
}

#[inline]
pub(super) fn is_clock_kind(kind: TimeKind) -> bool {
    matches!(kind, TimeKind::Time | TimeKind::TimeRange)
}

#[inline]
pub(super) fn is_datetime_kind(kind: TimeKind) -> bool {
    matches!(kind, TimeKind::DateTime | TimeKind::DateTimeRange)
}

fn two_digits(b: &[u8], at: usize) -> Option<u32> {
    let (hi, lo) = (*b.get(at)?, *b.get(at + 1)?);
    (hi.is_ascii_digit() && lo.is_ascii_digit()).then(|| u32::from(hi - b'0') * 10 + u32::from(lo - b'0'))
}

fn minute_fraction_seconds(digits: &[u8]) -> i64 {
    let mut carry = 0i64;
    for &d in digits.iter().rev() {
        carry = (i64::from(d - b'0') * 60 + carry) / 10;
    }
    carry
}

fn iso_zone_suffix(b: &[u8], mut i: usize, timex: &mut String) -> Option<usize> {
    match b.get(i) {
        Some(b'Z') => {
            timex.push('Z');
            Some(i + 1)
        }
        Some(sign @ (b'+' | b'-')) => {
            let start = i + 1;
            let mut end = start;
            while b.get(end).is_some_and(u8::is_ascii_digit) {
                end += 1;
            }
            let (hours, mut minutes) = match end - start {
                2 => (two_digits(b, start)?, 0),
                4 => (two_digits(b, start)?, two_digits(b, start + 2)?),
                _ => return None,
            };
            if b.get(end) == Some(&b':') {
                if end - start > 2 {
                    return None;
                }
                minutes = two_digits(b, end + 1)?;
                end += 3;
            }
            if hours > 14 || minutes > 59 || (hours == 14 && minutes != 0) {
                return None;
            }
            i = end;
            if hours == 0 && minutes == 0 {
                timex.push('Z');
            } else {
                let _ = write!(timex, "{}{hours:02}:{minutes:02}", *sign as char);
            }
            Some(i)
        }
        _ => Some(i),
    }
}

/// Parses an ISO 8601 clock expression after `'T'` (e.g., `15:30:00`,
/// `15:30:00Z`, `07:30:00-05:00`, `15:30:00.125Z`) and returns
/// `(byte_len, clock_mention)` excluding the `'T'` marker.
pub(super) fn parse_iso_clock_after_t(tail: &str) -> Option<(usize, OwnedMention)> {
    let b = tail.as_bytes();
    let hour = two_digits(b, 0)?;
    if b.get(2) != Some(&b':') {
        return None;
    }
    let minute = two_digits(b, 3)?;
    if hour > 24 || minute > 59 {
        return None;
    }
    let mut i = 5usize;
    let mut second = 0u32;
    let mut grain = TimeGrain::Minute;
    if b.get(i) == Some(&b':') {
        if !b.get(i + 1).is_some_and(u8::is_ascii_digit) {
            return None;
        }
        second = two_digits(b, i + 1)?;
        if second > 60 {
            return None;
        }
        i += 3;
        grain = TimeGrain::Second;
    } else if b.get(i).is_some_and(u8::is_ascii_digit) {
        return None;
    }

    let mut frac: Option<(usize, usize)> = None;
    let mut nonzero_frac = false;
    if matches!(b.get(i), Some(b'.' | b',')) && b.get(i + 1).is_some_and(u8::is_ascii_digit) {
        let f_start = i + 1;
        i += 1;
        while b.get(i).is_some_and(u8::is_ascii_digit) {
            nonzero_frac |= b[i] != b'0';
            i += 1;
        }
        frac = Some((f_start, i));
    }
    if hour == 24 && (minute != 0 || second != 0 || nonzero_frac) {
        return None;
    }

    let mut timex = String::with_capacity(20);
    let mut sec_of_day = i64::from(hour % 24) * 3600 + i64::from(minute) * 60 + i64::from(second.min(59));
    if grain == TimeGrain::Minute {
        if let Some((fs, fe)) = frac {
            sec_of_day = (sec_of_day + minute_fraction_seconds(&b[fs..fe])) % DAY_SECONDS;
            let s = sec_of_day % 60;
            let m = (sec_of_day / 60) % 60;
            let h = sec_of_day / 3600;
            let _ = write!(timex, "T{h:02}:{m:02}:{s:02}");
        } else {
            let _ = write!(timex, "T{:02}:{minute:02}", hour % 24);
        }
    } else {
        let _ = write!(timex, "T{:02}:{minute:02}:{second:02}", hour % 24);
        if let Some((fs, fe)) = frac {
            timex.push('.');
            timex.push_str(&tail[fs..fe]);
        }
    }

    i = iso_zone_suffix(b, i, &mut timex)?;
    if tail[i..].chars().next().is_some_and(|c| c == '_' || c.is_alphanumeric() || matches!(c, ':' | '+' | '-')) {
        return None;
    }
    Some((
        i,
        OwnedMention {
            span: Span::new(0, i as u32),
            kind: TimeKind::Time,
            grain,
            modifier: Modifier::NONE,
            start: Some(sec_of_day),
            end: None,
            duration_ms: None,
            ambiguous: false,
            relative: false,
            timex,
        },
    ))
}

fn try_split_iso_datetime(sub_text: &str, base: u32) -> Option<[OwnedMention; 2]> {
    let trimmed =
        sub_text.trim_start_matches(['<', '>', '=', ' ', '\t', '\u{2264}', '\u{2265}', '\u{2a7d}', '\u{2a7e}']);
    let date_off = sub_text.len() - trimmed.len();
    let date_str = trimmed.get(..10)?;
    let date = Date::parse(date_str)?;
    if trimmed.as_bytes().get(10) != Some(&b'T') {
        return None;
    }
    let (clock_len, mut clock) = parse_iso_clock_after_t(&trimmed[11..])?;
    if 11 + clock_len != trimmed.len() {
        return None;
    }
    let date_start = base + date_off as u32;
    let date_end = date_start + 10;
    let date_m = OwnedMention {
        span: Span::new(date_start, date_end),
        kind: TimeKind::Date,
        grain: TimeGrain::Day,
        modifier: Modifier::NONE,
        start: Some(DateTime::midnight(date).local_seconds()),
        end: None,
        duration_ms: None,
        ambiguous: false,
        relative: false,
        timex: date_str.to_owned(),
    };
    clock.span = Span::new(date_end + 1, date_end + 1 + clock_len as u32);
    Some([date_m, clock])
}

#[derive(Copy, Clone)]
pub(super) struct Probe<'a> {
    pub(super) annotator: &'a TimeAnnotator,
    pub(super) vid: ViewId,
    pub(super) reference: Option<DateTime>,
}

fn strip_connector_prefix(s: &str) -> Option<(usize, &str, bool)> {
    for conn in ["around", "at", "on", "of", "for", "@", "-", ","] {
        if !s.get(..conn.len()).is_some_and(|p| p.eq_ignore_ascii_case(conn)) {
            continue;
        }
        let tail = &s[conn.len()..];
        let trimmed = tail.trim_start_matches(char::is_whitespace);
        if trimmed.len() < tail.len() && !trimmed.is_empty() {
            let keep_ctx = matches!(conn, "at" | "on" | "of");
            return Some((s.len() - trimmed.len(), trimmed, keep_ctx));
        }
    }
    None
}

fn single_covering_mention(probe: Probe<'_>, text: &str, allow_leading_prefix: usize) -> Option<OwnedMention> {
    let found = probe.annotator.find(text, probe.vid, probe.reference);
    if found.len() != 1 {
        return None;
    }
    let m = found.get(Ix::new(0));
    let full_end = m.span.end as usize == text.len();
    let valid_start = m.span.start as usize <= allow_leading_prefix;
    (full_end && valid_start).then(|| OwnedMention::from_ref(m, m.span))
}

fn match_pair(probe: Probe<'_>, left: (&str, u32), right: (&str, u32, usize)) -> Option<[OwnedMention; 2]> {
    let mut lm = single_covering_mention(probe, left.0, 0)?;
    let mut rm = single_covering_mention(probe, right.0, right.2)?;
    let valid = (is_date_kind(lm.kind) && is_clock_kind(rm.kind)) || (is_clock_kind(lm.kind) && is_date_kind(rm.kind));
    if !valid {
        return None;
    }
    lm.span = Span::new(left.1 + lm.span.start, left.1 + lm.span.end);
    rm.span = Span::new(right.1 + rm.span.start, right.1 + rm.span.end);
    Some([lm, rm])
}

fn split_date_time_pair(probe: Probe<'_>, sub_text: &str, base: u32) -> Option<[OwnedMention; 2]> {
    let bytes = sub_text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let ch = sub_text[i..].chars().next()?;
        if ch.is_whitespace() {
            let ws_start = i;
            while i < bytes.len() && sub_text[i..].chars().next().is_some_and(char::is_whitespace) {
                i += sub_text[i..].chars().next()?.len_utf8();
            }
            let ws_end = i;
            let left = sub_text[..ws_start].trim_end_matches(',');
            let right_raw = &sub_text[ws_end..];
            if left.is_empty() || right_raw.is_empty() {
                continue;
            }
            if let Some((conn_len, right_stripped, keep_ctx)) = strip_connector_prefix(right_raw) {
                if let Some(pair) =
                    match_pair(probe, (left, base), (right_stripped, base + (ws_end + conn_len) as u32, 0))
                {
                    return Some(pair);
                }
                if keep_ctx
                    && let Some(pair) = match_pair(probe, (left, base), (right_raw, base + ws_end as u32, conn_len))
                {
                    return Some(pair);
                }
            }
            if let Some(pair) = match_pair(probe, (left, base), (right_raw, base + ws_end as u32, 0)) {
                return Some(pair);
            }
        } else {
            if matches!(ch, '@' | '-' | ',') && i > 0 && i + 1 < bytes.len() {
                let left = &sub_text[..i];
                let right = &sub_text[i + 1..];
                if !left.ends_with(char::is_whitespace)
                    && !right.starts_with(char::is_whitespace)
                    && let Some(pair) = match_pair(probe, (left, base), (right, base + (i + 1) as u32, 0))
                {
                    return Some(pair);
                }
            }
            i += ch.len_utf8();
        }
    }
    None
}

fn split_datetime_range(probe: Probe<'_>, sub_text: &str, base: u32, depth: u8) -> Option<Vec<OwnedMention>> {
    if depth > 0 {
        return None;
    }
    let (body, body_off, has_between) = if let Some(rest) = sub_text.strip_prefix("from ") {
        (rest, 5usize, false)
    } else if let Some(rest) = sub_text.strip_prefix("between ") {
        (rest, 8usize, true)
    } else {
        (sub_text, 0usize, false)
    };
    let mut conns: Vec<&str> =
        vec![" to ", " through ", " thru ", " till ", " til ", " until ", " - ", " \u{2013} ", " ~ "];
    if has_between {
        conns.push(" and ");
    }
    for conn in conns {
        for (pos, _) in body.match_indices(conn) {
            let left = &body[..pos];
            let right = &body[pos + conn.len()..];
            if left.is_empty() || right.is_empty() {
                continue;
            }
            let Some(lm) = single_covering_mention(probe, left, 0) else { continue };
            let Some(rm) = single_covering_mention(probe, right, 0) else { continue };
            let valid = |k: TimeKind| is_date_kind(k) || is_clock_kind(k) || is_datetime_kind(k);
            if !valid(lm.kind) || !valid(rm.kind) {
                continue;
            }
            let mut parts = Vec::with_capacity(4);
            let l_base = base + body_off as u32;
            let r_base = base + (body_off + pos + conn.len()) as u32;
            for (slice, m, s_base) in [(left, lm, l_base), (right, rm, r_base)] {
                if is_datetime_kind(m.kind) {
                    parts.extend(split_unpaired_datetime(probe, slice, m, s_base, depth + 1));
                } else {
                    let mut out_m = m;
                    out_m.span = Span::new(s_base + out_m.span.start, s_base + out_m.span.end);
                    parts.push(out_m);
                }
            }
            if parts.len() >= 2 {
                return Some(parts);
            }
        }
    }
    None
}

pub(super) fn split_unpaired_datetime(
    probe: Probe<'_>,
    sub_text: &str,
    fallback: OwnedMention,
    base: u32,
    depth: u8,
) -> Vec<OwnedMention> {
    if let Some(pair) = try_split_iso_datetime(sub_text, base) {
        return pair.into_iter().collect();
    }
    if let Some(pair) = split_date_time_pair(probe, sub_text, base) {
        return pair.into_iter().collect();
    }
    if fallback.kind == TimeKind::DateTimeRange
        && let Some(parts) = split_datetime_range(probe, sub_text, base, depth)
    {
        return parts;
    }
    let mut keep = fallback;
    keep.span = Span::new(base, base + sub_text.len() as u32);
    vec![keep]
}
