//! A length the grammar cannot move a day or the reference time by: `1.5 months
//! after today`, `less than 1.5 months after today`, `1,5 meses después
//! de hoy`, `minder dan 1,5 maand na vandaag`, `1.5 years ago`. The
//! grammar reads a length `after`, `before` or `from` a day (or `ago` or `from now`),
//! with a comparison or not, as one mention or not at all: it refuses a
//! length with no exact span. Its parts can still read alone: the day after
//! the relation bounds the query at that day, which excludes the span the
//! query asks for, a bare `ago` reads as a month, and the length or the
//! comparison can read as a duration. So when no filter covers the phrase
//! from the comparison or the length to the day, the whole phrase is
//! refused: its filters are dropped and it stays free text. Only a whole
//! day with no time is moved: a length before the end of a day reads
//! apart from it, while a day moved by its own length merges with the
//! move (`3 days after 2 days ago` is one Range). The grammar moves
//! no weekend, so a fraction moving one (`1.5 weeks after the weekend`)
//! is refused as before a day, with any comparison before the fraction
//! and one more word before a bare weekend (`after the long weekend`),
//! and a whole length reads apart from it. A length whose unit
//! one language shares with another (`week` is English and Dutch) can
//! read alone when no filter reads the day it moves at all: `1,5 week na
//! vandaag`. It is refused the same way.

mod tail;
mod whole;
mod words;

use turbo_analysis::{Document, Span};
use turbo_analysis_layers::{DAY_SECONDS, Portion, Relation, TimeGrain, TimeKind};
use turbo_grammar::engine::paragraph_break_in;
use turbo_grammar::lang::names_day;

use crate::lang_model::{compose_es_accents, with_lowercase};
use crate::model::{FilterKind, QueryFilter, TemporalFilter};
use crate::one_pass_filters::source_word_spans;
use crate::refused_comparison::is_length_word;

pub(crate) use self::words::is_unit;
use self::words::{
    MAX_PART_WORDS, ends_in_equality_sign, ends_in_equality_word, ends_in_limit, ends_in_range_link, has_bare_rule,
    has_rule, is_comparison, is_day_unit, is_exact_word, is_joining_word, is_second_unit, is_two_week_unit,
    is_weekend_noun, joins_parts, outer_relation, strip_trailing_fraction,
};
pub(super) use self::words::{is_ago, is_part_word, is_relation, is_relation_link, joins_phrase};
use super::written_amounts::{Amount, amount_before, halved_amount, joins_words, unit_before_half};

/// Whether the text immediately after a day span continues as an English
/// possessive (`today's meeting`, `tomorrow's call`).
fn is_possessive_suffix(after: &str) -> bool {
    let Some(rest) = after.strip_prefix('\'').or_else(|| after.strip_prefix('\u{2019}')) else {
        return false;
    };
    let Some(after_s) = rest.strip_prefix(['s', 'S']) else {
        return false;
    };
    !after_s.chars().next().is_some_and(char::is_alphanumeric)
}

/// Whether `filter` is a standalone part-of-day filter (`morning`,
/// `afternoon`, `evening`, `night`).
fn is_bare_day_part(filter: &QueryFilter) -> bool {
    matches!(&filter.kind, FilterKind::Temporal(t) if t.grain == TimeGrain::PartOfDay)
        && with_lowercase(&filter.surface, |word| matches!(word, "morning" | "afternoon" | "evening" | "night"))
}

/// Keep every combining mark inside its word, as the lexer does: the
/// accent of a decomposed `después` or `días`, and any other mark.
fn word_break(c: char) -> bool {
    !c.is_alphabetic() && !turbo_unicode::category::general_category(c).is_mark()
}

/// Whether the filter is a single plain day (not a portion, clock,
/// multi-day range, duration, set, or possessive day), `now`, `ago`, or a
/// calendar weekend that a relation word may move.
fn may_follow_relation(src: &str, filter: &QueryFilter) -> bool {
    let FilterKind::Temporal(t) = &filter.kind else { return false };
    let first = filter.surface.split(word_break).next().unwrap_or_default();
    let ago = with_lowercase(first, |w| w == "ago");
    let present = t.value_text == "PRESENT_REF";
    let single_day = t.duration_ms.is_none() || t.duration_ms == Some(DAY_SECONDS * 1_000);
    if !ago
        && !present
        && !is_plain_weekend(t)
        && (!single_day
            || !matches!(t.modifier.relation, Relation::None | Relation::After | Relation::Before)
            || is_possessive_suffix(&src[filter.span.end as usize..]))
    {
        return false;
    }
    let before = src[..filter.span.start as usize].trim_end();
    let last = before.rsplit(word_break).next().unwrap_or_default();
    ago || is_plain_weekend(t)
        || (present || is_plain_day(t))
            && (with_lowercase(last, |w| is_relation(w) || is_relation_link(w)) || with_lowercase(first, is_relation))
}

/// Whether the filter is a time of day with no date bounded by its own
/// relation word: `after 5pm`, `na 17:00`, `después de las 5`. The grammar
/// moves such a clock by a clock length as one mention (`1.5 minutes
/// after 5pm`, and `1.5 seconds after 5pm` to 17:00:01, the second it
/// lands in), so a fraction of a second left before it where a whole
/// length would move it is a move no mention read, refused as `1.5
/// months ago` is.
fn is_bounded_clock(filter: &QueryFilter) -> bool {
    let FilterKind::Temporal(t) = &filter.kind else { return false };
    let first = filter.surface.split(word_break).next().unwrap_or_default();
    matches!(t.kind, TimeKind::Time | TimeKind::TimeRange)
        && t.grain != TimeGrain::PartOfDay
        && matches!(t.modifier.relation, Relation::After | Relation::Before)
        && with_lowercase(first, is_relation)
}

/// Where the plain, non-possessive day immediately before a bare day-part
/// filter (`morning` in `less than 1.5 months after tomorrow morning`)
/// starts, when no moved-day filter already covers that day.
fn day_anchor_before_part(src: &str, toks: &[Span], filters: &[QueryFilter], filter: &QueryFilter) -> Option<u32> {
    if !is_bare_day_part(filter) {
        return None;
    }
    let at = toks.partition_point(|t| t.end <= filter.span.start);
    let day_tok = at.checked_sub(1)?;
    let day_span = toks[day_tok];
    if !joins_words(&src[day_span.end as usize..filter.span.start as usize])
        || is_possessive_suffix(&src[day_span.end as usize..])
    {
        return None;
    }
    if let Some(day) = filters.iter().find(|d| d.span.end == day_span.end && may_follow_relation(src, d)) {
        return Some(day.span.start);
    }
    if filters.iter().any(|d| d.span.overlaps(day_span)) {
        return None;
    }
    let cur = &src[day_span.range()];
    if let Some(prev_tok) = day_tok.checked_sub(1) {
        let prev_span = toks[prev_tok];
        if !filters.iter().any(|d| d.span.overlaps(prev_span))
            && joins_words(&src[prev_span.end as usize..day_span.start as usize])
            && with_lowercase(&src[prev_span.range()], |p| {
                !names_day(p, "") && with_lowercase(cur, |c| names_day(p, c))
            })
        {
            return Some(prev_span.start);
        }
    }
    with_lowercase(cur, |c| names_day(c, "")).then_some(day_span.start)
}

/// A whole day can be moved again, including a day described by a
/// relative phrase such as `2 days ago` or `the day after tomorrow`.
pub(super) fn is_plain_day(t: &TemporalFilter) -> bool {
    t.grain == TimeGrain::Day
        && t.modifier.portion == Portion::Whole
        && matches!(t.kind, TimeKind::Date | TimeKind::DateRange)
}

/// Whether the filter is a weekend on the calendar: `after the weekend`,
/// `na het weekend`, `después del fin de semana`. The grammar moves no
/// weekend by a length, so only a fraction before one is refused, as it
/// is before a day: a whole length reads apart from it. A count of
/// weekends (`two weekends`, `2 weekends`) is a length and no weekend.
pub(super) fn is_plain_weekend(t: &TemporalFilter) -> bool {
    t.grain == TimeGrain::Weekend && matches!(t.kind, TimeKind::Date | TimeKind::DateRange)
}

/// Where the phrase before a weekend filter at `start` ends. A bare
/// weekend takes one more word after the relation and its links, with
/// only space on one line between the two: `long` in `after the long
/// weekend`, `2nd` in `after the 2nd weekend`. A weekend with its own
/// determiner (`this weekend`) takes none, and Dutch `een` or `één`
/// counts the weekend instead of describing it.
pub(super) fn weekend_anchor(src: &str, toks: &[Span], start: u32) -> u32 {
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(&src[toks[k].range()], f);
    let at = toks.partition_point(|t| t.end <= start);
    let Some(word) = at.checked_sub(1).filter(|_| at < toks.len()) else { return start };
    let spaced = crate::one_pass_filters::same_line_whitespace_gap(&src[toks[word].end as usize..start as usize]);
    if is(at, is_weekend_noun) && spaced && !is(word, |w| matches!(w, "een" | "één")) {
        toks[word].start
    } else {
        start
    }
}

/// Where the comparison starts when the two words just before the
/// phrase at `first` read one, with or without a rule for the relation
/// after the length: `less than` in `less than 1.5 weeks before the
/// weekend`.
fn any_comparison_before(src: &str, toks: &[Span], first: u32) -> Option<u32> {
    let word = |k: usize| &src[toks[k].range()];
    let link = toks.partition_point(|t| t.start < first).checked_sub(1)?;
    let cue = link.checked_sub(1)?;
    with_lowercase(word(cue), |cue| with_lowercase(word(link), |link| is_comparison(cue, link)))
        .then(|| toks[cue].start)
}

/// The filter's own words name a unit of time, as `2 days ago` does.
fn names_a_unit(filter: &QueryFilter) -> bool {
    filter.surface.split(word_break).any(|w| with_lowercase(w, is_unit))
}

/// The start of a fractional length in the same paragraph as the anchor
/// (one line break is part of the phrase, as in a grammar mention),
/// including a comparison if the grammar can use it for this relation,
/// and whether there is such a comparison. `clock` says the anchor is
/// `now` or a time of day, which a clock unit moves.
fn phrase_before(src: &str, toks: &[Span], start: u32, clock: bool) -> Option<(u32, bool)> {
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(&src[toks[k].range()], f);
    let at = toks.partition_point(|t| t.end <= start);
    // The relation is in the filter (`after today`, `ago`) or just before
    // it. `ago` takes no day after it: `1.5 months ago today`.
    let mut relation =
        if toks.get(at).is_some_and(|t| t.start == start) && is(at, is_relation) { at } else { at.checked_sub(1)? };
    for _ in 0..2 {
        if is(relation, is_relation_link) {
            relation = relation.checked_sub(1)?;
        }
    }
    relation = outer_relation(src, toks, relation).unwrap_or(relation);
    // A sentence break separates two filters. A comma or dash still
    // joins the length to the relation.
    if !joins_phrase(&src[toks[relation.checked_sub(1)?].end as usize..toks[relation].start as usize]) {
        return None;
    }
    let ago_before = relation < at && is(relation, is_ago);
    if ago_before || !is(relation, is_relation) {
        return None;
    }
    let last = relation.checked_sub(1)?;
    let (unit_end, trailing_fraction) = strip_trailing_fraction(src, toks, relation);
    let unit =
        if trailing_fraction { unit_end.checked_sub(1)? } else { unit_before_half(src, toks, last).unwrap_or(last) };
    // A sentence can end before the relation or between the relation
    // and its day: `We liggen 1,5 week voor. Morgen beginnen we.`
    let links = toks.get(last..=at)?;
    if !is(unit, is_unit)
        || !(last..=unit).all(|k| is(k, is_length_word))
        || !links.windows(2).all(|pair| joins_phrase(&src[pair[0].end as usize..pair[1].start as usize]))
    {
        return None;
    }
    // Clock units move the reference instant, but read separately from
    // a day in phrases like `2.5 hours after today`.
    let clock = clock || is(relation, is_ago);
    let length = fractional_length_before(src, toks, unit, unit != last || trailing_fraction, clock)?;
    // A comparison no rule reads with a move from a day goes with the
    // refused move: `less than half a day before 2 days ago` is free text,
    // as `less than half a day before today` is, not a comparison over
    // `half a day` with `2 days ago` left over. From `now` the comparison
    // still reads alone (`less than 1.5 hours before now`). No paragraph
    // break sits inside the phrase. A comparison in the paragraph before
    // is no part of it, but the length on its own may still be refused.
    let in_paragraph = |first: &u32| !paragraph_break_in(&src[*first as usize..start as usize]);
    let cue = || (!clock).then(|| cue_before(src, toks, length.first)).flatten().filter(in_paragraph);
    let mixed_day = (length.first..=unit).any(|unit| {
        is(unit, is_day_unit)
            && amount_before(src, toks, unit)
                .is_some_and(|amount| amount.fraction && !(amount.halves && is(unit, is_two_week_unit)))
    });
    if let Some(first) = comparison_before(src, toks, length.first, relation).filter(in_paragraph) {
        return Some((first, true));
    }
    let first = ((clock || mixed_day || is(unit, is_day_unit)) && is(relation, has_bare_rule))
        .then_some(length.start)
        .filter(in_paragraph)?;
    let cue = cue();
    Some((cue.unwrap_or(first), cue.is_some()))
}

/// Where the comparison starts when the two words just before the length
/// at `length` read a comparison the grammar has a rule for, including a
/// negation before it. A comparison further back belongs to another
/// mention: `less than 3 kg 1.5 months after today`.
fn comparison_before(src: &str, toks: &[Span], length: usize, relation: usize) -> Option<u32> {
    let word = |k: usize| &src[toks[k].range()];
    let (cue, link) = (length.checked_sub(2)?, length - 1);
    let ruled = with_lowercase(word(cue), |cue| {
        with_lowercase(word(link), |link| with_lowercase(word(relation), |rel| has_rule(cue, link, rel)))
    });
    if !ruled {
        return None;
    }
    let negated = cue.checked_sub(1).filter(|&neg| {
        let gap = &src[toks[neg].end as usize..toks[cue].start as usize];
        (gap == "-" || joins_words(gap))
            && with_lowercase(word(neg), |neg| {
                with_lowercase(word(cue), |head| {
                    matches!(
                        (neg, compose_es_accents(head).as_ref()),
                        ("no" | "not", "less" | "more") | ("no", "menos" | "más" | "mas") | ("niet", "minder" | "meer")
                    )
                })
            })
    });
    Some(toks[negated.unwrap_or(cue)].start)
}

/// Where a comparison cue ends right before the length at `length` starts:
/// `less than`, `no less than`, `al menos`, `niet minder dan`, and the
/// Spanish links `menos de` and `no más de`, which the shared table reads
/// only with `no menos de`.
fn cue_before(src: &str, toks: &[Span], length: usize) -> Option<u32> {
    let words: Vec<String> =
        (length.saturating_sub(3)..length).map(|k| compose_es_accents(&src[toks[k].range()]).to_lowercase()).collect();
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    let taken = match words.as_slice() {
        [.., "niet", "minder" | "meer" | "langer", "dan"] | [.., "no", "menos" | "mas" | "más", "de"] => 3,
        [.., "minder" | "meer" | "langer", "dan"] | [.., "menos" | "mas" | "más", "de"] => 2,
        _ => turbo_grammar::time::comparison_cue(&words)?.0,
    };
    Some(toks[length - taken].start)
}

/// The first amount of a length with at least one fractional part.
/// Walk back through parts joined by `and`, `y` or `en` (`1 month and
/// 1.5 days`). A length without a joining word is a separate mention
/// (`2 days 1.5 months after today`). Halves of a unit of two weeks are
/// whole weeks and no fraction (`1.5 fortnights`).
fn fractional_length_before(
    src: &str,
    toks: &[Span],
    mut unit: usize,
    mut halved: bool,
    clock: bool,
) -> Option<Amount> {
    let word = |k: usize| &src[toks[k].range()];
    // Ignore a joining word separated from either part by a sentence
    // or paragraph break. The nearest amount still belongs to the move.
    let word = |k: usize| {
        let text = word(k);
        if with_lowercase(text, is_joining_word) && !joins_parts(src, toks, k) { "" } else { text }
    };
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(word(k), f);
    // The words of one part sit in one sentence: in `version 1.5. Months
    // after today` the amount ends a sentence, so it is no length of the
    // unit after it.
    let inline_after = |k: usize| {
        src[toks[k].end as usize..toks[k + 1].start as usize]
            .chars()
            .all(|c| c.is_whitespace() || turbo_unicode::props::dash(c))
    };
    let mut fraction = false;
    loop {
        // Back over the unit and the words inside the part to its amount:
        // `1.5 business days`, `1,5 días hábiles`.
        let mut part = unit;
        let amount = if halved {
            halved_amount(src, toks, unit)
        } else {
            loop {
                if unit - part >= MAX_PART_WORDS || !is(part, is_part_word) {
                    return None;
                }
                if let Some(amount) = amount_before(src, toks, part) {
                    break amount;
                }
                part = part.checked_sub(1)?;
                if !inline_after(part) {
                    return None;
                }
            }
        };
        let whole_weeks = amount.halves && is(unit, is_two_week_unit);
        fraction |= amount.fraction && !whole_weeks && (clock || is(unit, is_day_unit));
        let first = amount.first;
        if first < 2 || !is(first - 1, is_joining_word) {
            return fraction.then_some(amount);
        }
        // An earlier part can also end in a half: “2 días y medio y 1,5 meses”.
        let last = first - 2;
        unit = unit_before_half(src, toks, last).or_else(|| tail::half_tail_unit(src, toks, last + 1)).unwrap_or(last);
        if !is(unit, is_unit) {
            return fraction.then_some(amount);
        }
        halved = unit != last;
    }
}

/// A length can be followed by its relation or by another part: `1,5 week
/// na vandaag`, `2 días y 1,5 meses después de hoy`. `phrase_before` then
/// refuses a paragraph break between them.
fn may_precede_relation(src: &str, filter: &QueryFilter) -> bool {
    let slash_date = match &filter.kind {
        FilterKind::Temporal(t) if t.kind == TimeKind::Duration => false,
        FilterKind::Quantity(_) => false,
        // The date reader can take just the amount in “1/2 meses después de hoy”.
        FilterKind::Temporal(t) if filter.surface.contains('/') && is_plain_day(t) && !names_a_unit(filter) => true,
        _ => return false,
    };
    let after = src[filter.span.end as usize..]
        .trim_start_matches(|c: char| c.is_whitespace() || c == ',' || turbo_unicode::props::dash(c));
    let word = after.split(word_break).next().unwrap_or_default();
    with_lowercase(word, |w| if slash_date { is_part_word(w) } else { has_bare_rule(w) || is_joining_word(w) })
}

/// Where the day starts that the length `filter` moves through the
/// relation after it, when a time grammar has a word for that day
/// and no filter reads it, with no paragraph break: `vandaag` in `1,5 week na
/// vandaag`, which a profile without the Dutch grammar does not read and
/// the Dutch grammar refuses as a whole.
fn unread_day_after(src: &str, toks: &[Span], filters: &[QueryFilter], filter: &QueryFilter) -> Option<u32> {
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(&src[toks[k].range()], f);
    let mut relation = toks.partition_point(|t| t.start < filter.span.end);
    // Only the first part or a slash date may have a filter. Look
    // ahead by one amount (at most “one and a half”) and its unit.
    // phrase_before checks the whole length and every conjunction.
    if relation < toks.len() && !is(relation, is_relation) {
        const MAX_AMOUNT_WORDS: usize = 4;
        relation =
            (relation + 1..toks.len()).take(MAX_AMOUNT_WORDS + MAX_PART_WORDS + 1).find(|&k| is(k, is_relation))?;
    }
    let mut day = relation + 1;
    while day < toks.len() && day <= relation + 2 && is(day, is_relation_link) {
        day += 1;
    }
    unread_day(src, toks, filters, day)
}

/// The day at `day` when the grammar knows its name but no filter covers it.
pub(super) fn unread_day(src: &str, toks: &[Span], filters: &[QueryFilter], day: usize) -> Option<u32> {
    let word = *toks.get(day)?;
    if filters.iter().any(|f| f.span.overlaps(word)) {
        return None;
    }
    let next = toks
        .get(day + 1)
        .filter(|t| joins_words(&src[word.end as usize..t.start as usize]))
        .map_or("", |t| &src[t.range()]);
    with_lowercase(&src[word.range()], |first| with_lowercase(next, |second| names_day(first, second)))
        .then_some(word.start)
}

/// Whether the filter is only the unit of a length with a written
/// fraction before or a half after it: `weekend` in `half a weekend after
/// today` or `a weekend and a half ago`, which a profile with no rule for
/// the length reads as this weekend. A unit with an amount is a length,
/// not a date.
fn is_unit_of_fraction(src: &str, toks: &[Span], filter: &QueryFilter) -> bool {
    let at = toks.partition_point(|t| t.start < filter.span.start);
    if toks.get(at) != Some(&filter.span) || !with_lowercase(&filter.surface, is_day_unit) {
        return false;
    }
    amount_before(src, toks, at).is_some_and(|amount| amount.fraction)
        || (at + 2..(at + 4).min(toks.len())).any(|last| unit_before_half(src, toks, last) == Some(at))
}

/// Drops the time and quantity filters of a phrase that moves a day by a length
/// the grammar refuses: the day's own filter, and any filter the length
/// or the comparison read alone. A length that moves a day no filter
/// reads (`1,5 week na vandaag`) is refused the same way when the length
/// is one the grammar refuses to move a day by. A unit of a fractional length
/// read alone as a date is dropped too. Keep the spans for counted
/// moves whose upper end includes a day removed here.
pub(super) fn drop_refused_shifts(
    doc: &Document,
    filters: &mut Vec<QueryFilter>,
    quantities: &mut Vec<QueryFilter>,
) -> Vec<Span> {
    let src = doc.source();
    let lone_unit = |f: &QueryFilter| with_lowercase(&f.surface, is_day_unit);
    let may_move = |f: &QueryFilter| {
        may_follow_relation(src, f)
            || is_bare_day_part(f)
            || may_precede_relation(src, f)
            || is_bounded_clock(f)
            || tail::may_precede_tail(src, f, is_unit)
    };
    if !filters.iter().chain(quantities.iter()).any(may_move) && !filters.iter().any(lone_unit) {
        return Vec::new();
    }
    let toks = source_word_spans(doc);
    filters.retain(|f| !is_unit_of_fraction(src, &toks, f));
    // Compared phrases drop quantities inside them. An uncompared large
    // fractional quantity keeps its own reading (`3000000.5 hours ago`).
    let phrases: Vec<(Span, bool)> = filters
        .iter()
        .filter_map(|f| {
            let present = matches!(&f.kind, FilterKind::Temporal(t) if t.value_text == "PRESENT_REF");
            // The grammar moves no weekend, so any comparison before the
            // fraction belongs to the refused phrase.
            let weekend = matches!(&f.kind, FilterKind::Temporal(t) if is_plain_weekend(t));
            let clock = is_bounded_clock(f);
            let anchor = if may_follow_relation(src, f) {
                if weekend { weekend_anchor(src, &toks, f.span.start) } else { f.span.start }
            } else if clock {
                f.span.start
            } else {
                day_anchor_before_part(src, &toks, filters, f)?
            };
            let (mut first, compared) = phrase_before(src, &toks, anchor, present || clock)?;
            // Only a fraction of a second moves a clock by no whole second.
            // A day length reads apart from a clock with no date (`1.5 days
            // after 5pm`), and so do joined parts, which move no clock even
            // when whole (`1 sec and 2 minutes after 5pm`, `0.5 sec and 1.5
            // minutes after 5pm`): a joining word with a unit on both sides,
            // not one amount (`one and a half seconds`, `un segundo y
            // medio`), and a compared length, which bounds the
            // length and leaves the clock its own bound: `less than 1.5
            // seconds before 5pm`, `al menos 1,5 segundos antes de las 5`,
            // `fewer than one and a half hours before 5pm`.
            let unit = |t: &Span, f: fn(&str) -> bool| {
                t.start >= first && t.end <= anchor && with_lowercase(&src[t.range()], f)
            };
            // A limit or bound word reads the length on its own too (`until
            // 1.5 secs before 5pm`, `hasta 1,5 segundos antes de las 5`,
            // `minstens 1,5 seconde voor 17:00`, `a lo sumo 1,5 segundos`),
            // and so does a comparison sign, read as the grammar and the
            // filter step read it (`> 1.5 secs before 5pm`, `<= 1.5 secs`).
            // An equality or inequality sign or word states the length as a
            // value of its own (`= 1.5 secs after 5pm`, `!= 1.5 secs`,
            // `equals 1.5 secs`), also with `exactly` between them (`=
            // exactly 1.5 secs`), and so does a range of lengths (`between
            // 0.5 and 1.5 secs`, `from 0.5 secs to 1.5 secs`). Words count
            // only on the length's line, joined to it by spaces, as signs
            // do: `equals. 1.5 secs` and `until\n\n1.5 secs` state nothing.
            let compared_alone = || {
                let spaced = |gap: &str| {
                    gap.chars().all(|c| c.is_whitespace() && !turbo_unicode::whitespace::is_line_break(c as u32))
                };
                let mut length = toks.partition_point(|t| t.start < first);
                let mut start = first as usize;
                if let Some(t) = length.checked_sub(1).map(|i| toks[i])
                    && with_lowercase(&src[t.range()], is_exact_word)
                    && spaced(&src[t.end as usize..start])
                {
                    length -= 1;
                    start = t.start as usize;
                }
                let next = |k: usize| if k == length { start } else { toks[k].start as usize };
                let mut from = length;
                while from + 3 > length && from > 0 && spaced(&src[toks[from - 1].end as usize..next(from)]) {
                    from -= 1;
                }
                let words: Vec<String> =
                    toks[from..length].iter().map(|t| compose_es_accents(&src[t.range()]).to_lowercase()).collect();
                let words: Vec<&str> = words.iter().map(String::as_str).collect();
                let end = toks[length..].iter().take_while(|t| t.end <= anchor).last().map_or(anchor, |t| t.end);
                ends_in_limit(&words)
                    || ends_in_equality_word(&words)
                    || ends_in_range_link(&words)
                    || cue_before(src, &toks[from..], length - from).is_some()
                    || turbo_grammar::time::comparison_sign(src, start, end as usize).is_some()
                    || ends_in_equality_sign(&src[..start])
                    || filters.iter().any(|g| g.span.start < first && first < g.span.end)
            };
            // A length the profile reads as no length is no move in it, and
            // the clock keeps its bound (`1,5 seconde after 5pm` in English).
            // Nor is a fraction where the grammar would not move the clock
            // by a whole length in its place (`1,5 segundos after 5pm`, `0.5
            // sec, 0.5 secs after 5pm`): it reads apart as a whole one does.
            let read =
                || filters.iter().chain(quantities.iter()).any(|g| first <= g.span.start && g.span.end <= anchor);
            if clock
                && (compared
                    || compared_alone()
                    || !read()
                    || toks.iter().any(|t| unit(t, is_day_unit))
                    || toks.iter().any(|j| {
                        unit(j, is_joining_word)
                            && toks.iter().any(|t| t.end <= j.start && unit(t, is_unit))
                            && toks.iter().any(|t| t.start >= j.end && unit(t, is_unit))
                    })
                    || toks
                        .iter()
                        .find(|t| unit(t, is_second_unit))
                        .is_none_or(|u| !whole::whole_moves(doc, &toks, first, *u, anchor, f.span.end)))
            {
                return None;
            }
            if weekend {
                first = any_comparison_before(src, &toks, first).unwrap_or(first);
            }
            (first < anchor).then(|| (Span::new(first, f.span.end), compared))
        })
        .collect();
    let compared: Vec<Span> = phrases.iter().filter_map(|(phrase, compared)| compared.then_some(*phrase)).collect();
    let mut refused: Vec<Span> = phrases.into_iter().map(|(phrase, _)| phrase).collect();
    // Only unread days can strand a length as a quantity. A filter on
    // `ago` alone can also follow an independent, very large quantity.
    let unread = refused.len();
    refused.extend(filters.iter().chain(quantities.iter()).filter(|f| may_precede_relation(src, f)).filter_map(|f| {
        let day = unread_day_after(src, &toks, filters, f)?;
        let (first, _) = phrase_before(src, &toks, day, false)?;
        (first <= f.span.start).then(|| Span::new(first, day))
    }));
    refused.extend(
        filters
            .iter()
            .filter(|f| tail::may_precede_tail(src, f, is_day_unit))
            .chain(quantities.iter().filter(|f| tail::may_precede_tail(src, f, is_unit)))
            .filter_map(|f| tail::postposed_after_tail(src, &toks, f.span.end).map(|end| Span::new(f.span.start, end))),
    );
    filters.retain(|f| !refused.iter().any(|phrase| phrase.contains(f.span)));
    quantities.retain(|f| !compared.iter().chain(&refused[unread..]).any(|phrase| phrase.contains(f.span)));
    refused
}
