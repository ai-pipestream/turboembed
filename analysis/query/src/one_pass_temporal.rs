//! Temporal comparison, determiner widening, and negation enrichment for
//! [`crate::OnePassQueryAnalyzer`].

mod bounds;

use bounds::{BoundaryKind, anchors_nothing, apply_boundary, names_bare_unit};
pub(crate) use bounds::{existing_temporal_op, is_unanchored, recovered_day};
use turbo_analysis::Span;
use turbo_analysis_layers::{DAY_SECONDS, Date, Portion, Relation, TimeGrain, TimeKind};

use crate::lang_model::{is_despues, is_negatable_relation, joined_negation, with_lowercase};
use crate::model::TemporalFilter;
use crate::one_pass_filters::{
    CUE_SEPARATORS, prev_tokens, same_line_gap_char, same_line_whitespace_gap, widen_numeric_cue,
};
use crate::one_pass_types::QueryComparisonOp;
pub(crate) use crate::temporal_negation::negate_temporal;
use turbo_grammar::engine::paragraph_break_in;

/// Resolves relational comparison cues (optionally across a determiner) and
/// leading `no`/`not` negations around a temporal filter.
///
/// `unit` is the unit word of an article unit planned just before this
/// filter (`a min`), when that is what the previous filter is. It lets
/// the shared `min of` head form for this filter only; a counted unit
/// keeps its word and never reaches here with `unit` set.
///
/// Returns `None` for an unresolved calendar value or a comparison
/// without an operand, leaving the mention in free text.
pub(crate) fn enrich_temporal(
    src: &str,
    toks: &[Span],
    val_span: Span,
    t: TemporalFilter,
    unit: Option<Span>,
    dutch: bool,
) -> Option<(Span, Span, QueryComparisonOp, TemporalFilter)> {
    let mut value_span = val_span;
    if t.kind == TimeKind::Duration && matches!(t.modifier.relation, Relation::More | Relation::Less) {
        let first = toks.partition_point(|token| token.end <= val_span.start);
        // A modified duration mention starts with the grammar's two-word comparison cue.
        if let Some(value_start) = toks.get(first + 2).filter(|token| token.start < val_span.end) {
            value_span.start = value_start.start;
        }
    }
    let already_bounded = t.start_epoch_seconds.is_some() != t.end_epoch_seconds.is_some()
        || existing_temporal_op(&t) == Some(QueryComparisonOp::Range);
    let (span, op, mut t) = relate_temporal(src, toks, val_span, t, unit)?;
    if already_bounded {
        // The query profile already folded a leading negation cue into the
        // mention; the value span starts after it, as for an unnegated bound.
        // A negated head of the cue table (`not over`, `no more`) is one
        // head on its own, so the whole mention is tried first.
        let whole = value_span;
        value_span.start = after_negation_cue(src, value_span, dutch);
        if let Some(inner) = shifted_threshold(src, toks, whole).or_else(|| shifted_threshold(src, toks, value_span)) {
            value_span = inner;
            t.origin = turbo_analysis_layers::Origin::Relative;
        }
        return Some((span, value_span, op, t));
    }
    let (span, op, t) = negate_temporal(src, toks, span, op, t, dutch);
    Some((span, value_span, op, t))
}

/// Strip the anchor and the comparator head from a resolved shift.
/// Only bounded shifts reach here, so bare durations retain their own spans.
fn shifted_threshold(src: &str, toks: &[Span], span: Span) -> Option<Span> {
    let first = toks.partition_point(|t| t.end <= span.start);
    let end = toks.partition_point(|t| t.end <= span.end);
    let words = toks.get(first..end)?;
    // A negation can share a token with the relation (U+058A).
    let word = |token: &Span| &src[token.start.max(span.start) as usize..token.end as usize];
    let (comparison, tail) = match words {
        [head, rest @ ..] if with_lowercase(word(head), crate::move_head::is_move_word) => (rest, 0),
        [.., last] => (
            words,
            with_lowercase(word(last), |w| match w {
                "ago" | "later" => Some(1),
                _ if is_despues(w) => Some(1),
                "now" => Some(2),
                "ahora" => Some(4),
                _ => None,
            })?,
        ),
        _ => return None,
    };
    // The head is a cue from the shared table (`at most`, `over`, `al
    // menos`), longest first, or the `more than` and `más de` link the
    // duration rules read, also negated (`no más de`).
    let lower: Vec<String> = comparison.iter().take(3).map(|t| word(t).to_lowercase()).collect();
    let heads: Vec<&str> = lower.iter().map(String::as_str).collect();
    let taken = (1..=heads.len())
        .rev()
        .find(|&k| matches!(turbo_grammar::time::comparison_cue(&heads[..k]), Some((n, _)) if n == k))
        .or_else(|| {
            let negated = usize::from(matches!(heads.first().copied(), Some("no" | "not")));
            matches!(&heads[negated..], [cue, link, ..]
                if (matches!(*cue, "more" | "less" | "menos") || crate::move_head::is_mas(cue)) && matches!(*link, "than" | "de"))
            .then_some(negated + 2)
        })?;
    let value = &comparison[taken..];
    let inner = value.get(..value.len().checked_sub(tail)?)?;
    Some(Span::new(inner.first()?.start, inner.last()?.end))
}

/// These heads take a leading `no` or `not` as part of the distance comparison.
/// A named anchor retains the complete comparison as its value.
pub(crate) fn distance_head(cue: &str, head: &str, than: bool) -> bool {
    with_lowercase(head, |w| {
        if than {
            // `less` and `menos` join `fewer` and `lower`: the grammar
            // reads `no less than` and `no menos de` before a moved
            // point as one head, as it does `no fewer than`. `more`
            // and Spanish `más` keep a negated head after the move word
            // whole (`in no more than 3 days`), and the grammar sees the
            // `no` of `no más de 3 horas antes de las 5` as it sees the
            // `no` of `no more than`, so no move reads either. `greater`
            // and `higher` join them: the grammar reads `no greater than`
            // as one head too, before a moved point and before a span.
            return matches!(w, "fewer" | "lower" | "less" | "more" | "menos" | "greater" | "higher")
                || crate::move_head::is_mas(w);
        }
        with_lowercase(cue, |neg| crate::one_pass_filters::words_form_cue(&[neg, w]))
    })
}

/// Where a mention starts once a leading `no` or `not` cue, joined to it as
/// [`joins_temporal_negation`] allows, is left out.
fn after_negation_cue(src: &str, span: Span, dutch: bool) -> u32 {
    let text = &src[span.range()];
    let cue_len = text.find(|c: char| !c.is_alphabetic()).unwrap_or(text.len());
    let (cue, rest) = text.split_at(cue_len);
    if !is_negation_cue(cue, dutch) {
        return span.start;
    }
    let mut words = rest.split_whitespace();
    if words
        .next()
        .is_some_and(|head| distance_head(cue, head, words.next().is_some_and(|w| w.eq_ignore_ascii_case("than"))))
    {
        return span.start;
    }
    // UAX #29 keeps a WORD JOINER or BOM right after the cue in its token.
    let joined = rest.trim_start_matches(['\u{2060}', '\u{feff}']);
    let (gap, phrase) = match joined.strip_prefix(turbo_grammar::engine::lexer::comparison_dash) {
        Some(phrase) => (&joined[..joined.len() - phrase.len()], phrase),
        None => {
            let phrase = rest
                .trim_start_matches(|c: char| c.is_whitespace() || matches!(c, '\u{200b}' | '\u{2060}' | '\u{feff}'));
            (&rest[..rest.len() - phrase.len()], phrase)
        }
    };
    if gap.is_empty() {
        return span.start;
    }
    match !phrase.is_empty() && joins_temporal_negation(cue, gap, phrase, dutch) {
        true => span.end - phrase.len() as u32,
        false => span.start,
    }
}

/// The words that negate a temporal bound: English `no` and `not`, and
/// Dutch `niet` (`niet meer dan 3 dagen geleden`) for Dutch mentions.
fn is_negation_cue(cue: &str, dutch: bool) -> bool {
    cue.eq_ignore_ascii_case("no") || cue.eq_ignore_ascii_case("not") || (dutch && cue.eq_ignore_ascii_case("niet"))
}

/// Exactly one dash, glued to both words.
pub(crate) fn comparison_dash_gap(gap: &str) -> bool {
    gap.strip_prefix(turbo_grammar::engine::lexer::comparison_dash) == Some("")
}

/// A hyphen attaches `no` or `not` only to a leading relation word
/// (`not-before`, `no-more than`), Dutch `niet` to `minder` or `meer`.
/// A separator before the hyphen leaves it loose (`no<U+2060>-less`).
pub(crate) fn joins_temporal_negation(cue: &str, gap: &str, phrase: &str, dutch: bool) -> bool {
    // UAX #29 keeps a WORD JOINER or BOM right after the cue in its token.
    let trimmed = cue.trim_end_matches(['\u{2060}', '\u{feff}']);
    let separator_before_gap = trimmed.len() != cue.len();
    let cue = trimmed;
    if !is_negation_cue(cue, dutch) {
        return false;
    }
    if cue.eq_ignore_ascii_case("niet") {
        return crate::temporal_negation::dutch_gap(gap, phrase, separator_before_gap);
    }
    if gap == "-" {
        if separator_before_gap {
            return false;
        }
        // A decomposed accent belongs to the relation word.
        let word = phrase
            .split(|c: char| !c.is_alphabetic() && !turbo_unicode::category::general_category(c).is_mark())
            .next()
            .unwrap_or_default();
        return is_negatable_relation(word);
    }
    if comparison_dash_gap(gap) {
        let head = phrase.split(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
        return !separator_before_gap && turbo_grammar::time::negated_less(cue, head);
    }
    gap.chars().all(|c| same_line_gap_char(c) || CUE_SEPARATORS.contains(&c))
}

/// `or more` includes the stated duration. In `or more than 5 days`
/// the comparison belongs to the next value instead.
fn duration_suffix(src: &str, toks: &[Span], span: Span) -> Option<(Span, QueryComparisonOp)> {
    let next = toks.partition_point(|t| t.end <= span.end);
    let [link, cue, rest @ ..] = &toks[next..] else { return None };
    let adjacent =
        |a: Span, b: Span| a.end < b.start && same_line_whitespace_gap(&src[a.end as usize..b.start as usize]);
    if turbo_grammar::engine::lexer::in_address(src, link.start as usize, link.end as usize)
        || turbo_grammar::engine::lexer::in_address(src, cue.start as usize, cue.end as usize)
        || !adjacent(span, *link)
        || !adjacent(*link, *cue)
        || rest
            .first()
            .is_some_and(|t| adjacent(*cue, *t) && with_lowercase(&src[t.range()], |w| matches!(w, "than" | "de")))
    {
        return None;
    }
    let op = with_lowercase(&src[link.range()], |link| {
        with_lowercase(&src[cue.range()], |cue| match (link, cue) {
            ("or", "more") => Some(QueryComparisonOp::Gte),
            ("o", w) if crate::move_head::is_mas(w) => Some(QueryComparisonOp::Gte),
            ("or", "less") | ("o", "menos") => Some(QueryComparisonOp::Lte),
            _ => None,
        })
    })?;
    Some((Span::new(span.start, cue.end), op))
}

/// The comparative heads the duration rules accept before a length, as
/// (head word, connector) pairs, the one list the connector paths, the
/// window's joined admission, and the grammar guard read.
pub(crate) const MORE_HEADS: &[(&str, &str)] =
    &[("more", "than"), ("longer", "than"), ("m\u{e1}s", "de"), ("mas", "de")];
pub(crate) const LESS_HEADS: &[(&str, &str)] = &[("less", "than"), ("shorter", "than"), ("menos", "de")];
pub(crate) const LATER_THAN: &[(&str, &str)] = &[("later", "than")];
pub(crate) const EARLIER_THAN: &[(&str, &str)] = &[("earlier", "than")];

/// The (relation, op) a comparative head and its connector name.
pub(crate) fn duration_head_relation(cue: &str, connector: &str) -> Option<(Relation, QueryComparisonOp)> {
    let pair = (cue, connector);
    if MORE_HEADS.contains(&pair) || LATER_THAN.contains(&pair) {
        Some((Relation::More, QueryComparisonOp::Gt))
    } else if LESS_HEADS.contains(&pair) || EARLIER_THAN.contains(&pair) {
        Some((Relation::Less, QueryComparisonOp::Lt))
    } else {
        None
    }
}

fn relate_temporal(
    src: &str,
    toks: &[Span],
    val_span: Span,
    mut t: TemporalFilter,
    unit: Option<Span>,
) -> Option<(Span, QueryComparisonOp, TemporalFilter)> {
    if week_counted_times(src, toks, val_span, &t) {
        return None;
    }
    if is_unanchored(&t) {
        return None;
    }
    if let Some(op) = existing_temporal_op(&t) {
        return Some((val_span, op, t));
    }
    if t.kind == TimeKind::Duration && t.duration_ms.is_some() {
        // Resolve these cues after date parsing so a duration can still compose with `ago`.
        let prev = prev_tokens(src, toks, val_span.start);
        if let (Some((_, connector)), Some((cue_span, cue)), _) = prev {
            let offset = joined_negation(cue).unwrap_or(0);
            let relation =
                with_lowercase(&cue[offset..], |cue| with_lowercase(connector, |c| duration_head_relation(cue, c)));
            if let Some((relation, op)) = relation {
                t.modifier.relation = relation;
                t.start_inclusive = op != QueryComparisonOp::Gt;
                return Some((Span::new(cue_span.start + offset as u32, val_span.end), op, t));
            }
        }
        // A head joined into one token (`longer<U+2060>than 3 days`,
        // `much<U+2060>longer<U+2060>than 3 days`) or glued to its value
        // (`longer<U+2060>than<U+2060>3 days`) carries its connector
        // inside; both checks run whenever the spaced pair did not
        // match; negation and whole-token cues decline in the helper.
        let neg = prev.1.map(|(_, word)| word);
        if let (Some((sp, word)), _, _) = prev {
            let parts: Vec<(u32, &str)> = crate::one_pass_filters::cue_parts(word)
                .into_iter()
                .map(|(at, part)| (sp.start + at as u32, part))
                .rev()
                .collect();
            if let Some((span, op)) = crate::one_pass_filters::joined_duration_head(&parts, val_span, &mut t, neg) {
                return Some((span, op, t));
            }
        }
        if let Some((span, op)) =
            crate::one_pass_filters::joined_duration_head_at_value(src, toks, val_span, &mut t, neg)
        {
            return Some((span, op, t));
        }
        let (span, op) = crate::one_pass_filters::comma_duration_cue(src, toks, val_span)
            .unwrap_or_else(|| widen_numeric_cue(src, toks, val_span, unit));
        if op != QueryComparisonOp::Eq {
            // A sign (`< 3 hours`) also names the relation; a cue word leaves it.
            if let Some((at, relation)) =
                turbo_grammar::time::comparison_sign(src, val_span.start as usize, val_span.end as usize)
                && at == span.start as usize
            {
                t.modifier.relation = match relation {
                    Relation::Until | Relation::Since => relation,
                    Relation::After => Relation::More,
                    _ => Relation::Less,
                };
            }
            t.start_inclusive = op != QueryComparisonOp::Gt;
            t.end_inclusive = op == QueryComparisonOp::Lte;
            return Some((span, op, t));
        }
        if let Some((span, op)) = duration_suffix(src, toks, val_span) {
            t.end_inclusive = op == QueryComparisonOp::Lte;
            return Some((span, op, t));
        }
    }
    // A directional word or sign, also across a determiner (`<= the 1990s`),
    // makes a one-sided bound; an operand that anchors nothing stands down.
    // Look past the price sign the time window left outside a numeric
    // date or clock. Keep the original value span and source offsets.
    let mut operand = val_span;
    if matches!(t.kind, TimeKind::Date | TimeKind::DateRange | TimeKind::Time | TimeKind::DateTime)
        && src.as_bytes().get(operand.start as usize).is_some_and(u8::is_ascii_digit)
        && let Some(sign) =
            src[..operand.start as usize].chars().next_back().filter(|&c| crate::extract::is_price_sign(c))
    {
        operand.start -= sign.len_utf8() as u32;
    }
    if let Some((cue_start, kind)) = find_directional_cue(src, toks, operand, &t) {
        if t.kind == TimeKind::Duration && t.duration_ms.is_none() {
            return Some((val_span, QueryComparisonOp::Eq, t));
        }
        if anchors_nothing(&t) {
            return None;
        }
        let op = apply_boundary(&mut t, kind);
        return Some((Span::new(cue_start, val_span.end), op, t));
    }
    if t.kind != TimeKind::Duration
        && let Some((cue_end, kind)) = find_directional_suffix(src, toks, val_span, t.kind)
    {
        if anchors_nothing(&t) {
            return None;
        }
        let op = apply_boundary(&mut t, kind);
        return Some((Span::new(val_span.start, cue_end), op, t));
    }
    let mut span = val_span;
    if let (Some((sp1, w1)), _, _) = prev_tokens(src, toks, operand.start)
        && matches!(w1.to_ascii_lowercase().as_str(), "in" | "during" | "on")
    {
        // An ISO timestamp is a self-contained literal in the document grammar.
        // Keep its source span even in a query such as `on 2016-07-14T15:00`.
        let on_timestamp = w1.eq_ignore_ascii_case("on")
            && t.kind == TimeKind::DateTime
            && src[val_span.range()].split_once('T').is_some_and(|(date, _)| Date::parse(date).is_some());
        if !on_timestamp {
            span.start = sp1.start;
        }
    }
    let cmp = if t.start_epoch_seconds.is_some() && t.end_epoch_seconds.is_some() {
        QueryComparisonOp::Range
    } else {
        QueryComparisonOp::Eq
    };
    Some((span, cmp, t))
}

fn find_directional_cue(src: &str, toks: &[Span], val: Span, t: &TemporalFilter) -> Option<(u32, BoundaryKind)> {
    let value = t.kind;
    // A whole day or longer period, as the grammar left it without its
    // cue (`hasta Q3 2024`): `until`, `till` and `hasta` take it in,
    // and `by` takes in one day only.
    let whole = matches!(value, TimeKind::Date | TimeKind::DateRange) && t.modifier.portion == Portion::Whole;
    let one_day = whole
        && matches!((t.start_epoch_seconds, t.end_epoch_seconds), (Some(start), Some(end)) if end - start == DAY_SECONDS);
    let val_start = val.start;
    let idx = toks.partition_point(|s| s.end <= val_start);
    let prefix = &toks[..idx];
    let cue_on_its_paragraph = |(at, _): (u32, BoundaryKind)| {
        value == TimeKind::DateTime || !paragraph_break_in(&src[at as usize..val_start as usize])
    };
    if let Some(found) = match_directional_cue(src, prefix, val_start, val.end, whole, one_day) {
        return cue_on_its_paragraph(found).then_some(found);
    }
    let det = prefix.last()?;
    if turbo_grammar::engine::lexer::in_address(src, det.start as usize, det.end as usize) {
        return None;
    }
    if !src[det.end as usize..val_start as usize].chars().all(char::is_whitespace) {
        return None;
    }
    let spanish = match src[det.range()].to_ascii_lowercase().as_str() {
        "the" => false,
        "el" | "la" | "los" | "las" => true,
        _ => return None,
    };
    let (at, kind) = match_directional_cue(src, &prefix[..prefix.len() - 1], det.start, val.end, whole, one_day)?;
    // The Spanish grammar reads a sign before an article and a clock
    // itself (`> las 15:00`), and leaves an hour count after one alone
    // (`> las 3 horas de espera`). Where it left the clock or the count
    // plain, the sign bounds nothing: not after `los` or `el`, not from
    // the line above, and not as a quote mark on a continuation line.
    let signed = src[at as usize..].starts_with(['<', '>', '\u{2264}', '\u{2265}', '\u{2a7d}', '\u{2a7e}']);
    if signed
        && (spanish && matches!(value, TimeKind::Time | TimeKind::Duration)
            || src[det.end as usize..val_start as usize]
                .chars()
                .any(|c| turbo_unicode::whitespace::is_line_break(c as u32)))
    {
        return None;
    }
    cue_on_its_paragraph((at, kind)).then_some((at, kind))
}

/// `whole` says the value is a whole day or longer period, which
/// `until`, `till` and `hasta` take in; `one_day` says it is one day,
/// which `by` takes in too.
fn match_directional_cue(
    src: &str,
    prefix: &[Span],
    anchor: u32,
    val_end: u32,
    whole: bool,
    one_day: bool,
) -> Option<(u32, BoundaryKind)> {
    // The grammar's own sign rule: a sign glued after another operator
    // (`->`, `<>`), a `>` closing a markup tag (`<td>`) and a `<` whose
    // value ends at a glued closing bracket (`<tomorrow>`) compare nothing.
    let floor = prefix.last().map_or(0, |s| s.end as usize);
    if let Some((at, relation)) = turbo_grammar::time::comparison_sign(src, anchor as usize, val_end as usize)
        && at >= floor
        && !turbo_grammar::engine::lexer::in_address(src, at, anchor as usize)
    {
        let kind = match relation {
            Relation::Until => BoundaryKind::Until,
            Relation::Since => BoundaryKind::Since,
            Relation::After => BoundaryKind::After,
            _ => BoundaryKind::Before,
        };
        return Some((at as u32, kind));
    }

    let n = prefix.len();
    let tok_ws = |i: usize, next_start: u32| -> Option<(u32, String)> {
        let sp = prefix[i];
        if turbo_grammar::engine::lexer::in_address(src, sp.start as usize, sp.end as usize) {
            return None;
        }
        src[sp.end as usize..next_start as usize].chars().all(char::is_whitespace).then(|| {
            let word = &src[sp.range()];
            let offset = joined_negation(word).unwrap_or(0);
            (sp.start + offset as u32, word[offset..].to_lowercase())
        })
    };
    let (s1, w1) = n.checked_sub(1).and_then(|i| tok_ws(i, anchor))?;
    // The trailing word of `the day after` or `the day before` belongs
    // to that date when a line break separates it from the next date.
    if matches!(w1.as_str(), "after" | "before")
        && n >= 2
        && !turbo_grammar::engine::lexer::in_address(src, prefix[n - 2].start as usize, prefix[n - 2].end as usize)
        && src[prefix[n - 2].range()].eq_ignore_ascii_case("day")
        && src[prefix[n - 1].end as usize..anchor as usize]
            .chars()
            .any(|c| turbo_unicode::whitespace::is_line_break(c as u32))
    {
        return None;
    }
    if let Some((s2, w2)) = n.checked_sub(2).and_then(|i| tok_ws(i, s1)) {
        if let Some((s3, w3)) = n.checked_sub(3).and_then(|i| tok_ws(i, s2)) {
            let three = match (w3.as_str(), w2.as_str(), w1.as_str()) {
                ("as", "late", "as") | ("tan", "tarde", "como") => Some(BoundaryKind::Until),
                ("as", "early", "as")
                | ("any", "time", "from")
                | ("a", "partir", "de")
                | ("a", "partir", "del")
                | ("tan", "temprano", "como")
                | ("tan", "pronto", "como") => Some(BoundaryKind::Since),
                _ => None,
            };
            if let Some(kind) = three {
                return Some((s3, kind));
            }
        }
        let two = match (w2.as_str(), w1.as_str()) {
            ("prior", "to")
            | ("antes", "de")
            | ("antes", "del")
            | ("anterior", "a")
            | ("anterior", "al")
            | ("anterior", "de")
            | ("anterior", "del") => Some(BoundaryKind::Before),
            ("posterior", "a") | ("posterior", "al") | ("posterior", "de") | ("posterior", "del") => {
                Some(BoundaryKind::After)
            }
            (cue, "de" | "del") if is_despues(cue) => Some(BoundaryKind::After),
            pair if EARLIER_THAN.contains(&pair) => Some(BoundaryKind::Before),
            pair if LATER_THAN.contains(&pair) => Some(BoundaryKind::After),
            _ => None,
        };
        if let Some(kind) = two {
            let named = kind == BoundaryKind::After && is_despues(&w2) && names_bare_unit(src, prefix, n - 2);
            if !named {
                return Some((s2, kind));
            }
        }
    }
    let one = match w1.as_str() {
        "until" | "till" | "hasta" if whole => Some(BoundaryKind::Until),
        "by" if one_day => Some(BoundaryKind::Until),
        "before" | "until" | "till" | "by" | "hasta" => Some(BoundaryKind::Before),
        "after" => Some(BoundaryKind::After),
        "since" | "from" | "desde" => Some(BoundaryKind::Since),
        _ => None,
    };
    if matches!(w1.as_str(), "before" | "after") && one.is_some() && names_bare_unit(src, prefix, n - 1) {
        return None;
    }
    one.map(|kind| (s1, kind))
}

/// A trailing relational phrase after a time expression (`2026-07-14T15:00 or
/// later`, `2026-07-14T15:00 or earlier`, `2026-07-14T15:00 o posterior`).
fn find_directional_suffix(src: &str, toks: &[Span], val_span: Span, time: TimeKind) -> Option<(u32, BoundaryKind)> {
    let next = toks.partition_point(|t| t.end <= val_span.end);
    let [link, w1, tail @ ..] = &toks[next..] else { return None };
    let same_line =
        |a: Span, b: Span| a.end < b.start && same_line_whitespace_gap(&src[a.end as usize..b.start as usize]);
    if turbo_grammar::engine::lexer::in_address(src, link.start as usize, link.end as usize)
        || turbo_grammar::engine::lexer::in_address(src, w1.start as usize, w1.end as usize)
        || !same_line(val_span, *link)
        || !same_line(*link, *w1)
    {
        return None;
    }
    let clause_end = |end: u32, after: Option<Span>, allow_conj: bool| match after {
        None => true,
        Some(tok) => {
            // A hyphen joins the word to the next one (`later-than 5pm`),
            // which then belongs to the following mention.
            let gap = &src[end as usize..tok.start as usize];
            (gap != "-" && !gap.chars().all(char::is_whitespace))
                || (allow_conj && with_lowercase(&src[tok.range()], |w| matches!(w, "and" | "or")))
        }
    };
    // Three-word Spanish suffixes: `o más tarde`, `y más tarde`.
    if let Some(&w2) = tail.first()
        && !turbo_grammar::engine::lexer::in_address(src, w2.start as usize, w2.end as usize)
        && same_line(*w1, w2)
        && with_lowercase(&src[link.range()], |l| matches!(l, "o" | "y"))
        && with_lowercase(&src[w1.range()], crate::move_head::is_mas)
        && with_lowercase(&src[w2.range()], |w| w == "tarde")
        && clause_end(w2.end, tail.get(1).copied(), false)
    {
        return Some((w2.end, BoundaryKind::Since));
    }
    let kind = with_lowercase(&src[link.range()], |l| {
        with_lowercase(&src[w1.range()], |w| match (l, w) {
            ("or" | "and", "later" | "after")
            | ("o", "posterior")
            | ("o" | "y", "después" | "despues" | "despue\u{0301}s") => Some(BoundaryKind::Since),
            ("or", "earlier") if matches!(time, TimeKind::Time | TimeKind::DateTime) => Some(BoundaryKind::Until),
            _ => None,
        })
    })?;
    // `or earlier and 2026-07-15` still ends the clause; a following word,
    // `de` or `del` included (`y después de 2016`), does not.
    clause_end(w1.end, tail.first().copied(), kind == BoundaryKind::Until).then_some((w1.end, kind))
}

/// Whether a numbered week ends in the number `keer` counts: `week 2
/// keer` says the week twice, so the number is no week.
fn week_counted_times(src: &str, toks: &[Span], val: Span, t: &TemporalFilter) -> bool {
    if !matches!(t.grain, TimeGrain::Week)
        || !src[..val.end as usize].chars().last().is_some_and(|c| c.is_ascii_digit())
    {
        return false;
    }
    let next = toks.partition_point(|t| t.end <= val.end);
    toks.get(next).is_some_and(|tok| {
        let gap = &src[val.end as usize..tok.start as usize];
        !gap.is_empty() && same_line_whitespace_gap(gap) && with_lowercase(&src[tok.range()], |w| w == "keer")
    })
}

#[cfg(test)]
#[path = "one_pass_temporal_tests.rs"]
mod tests;
