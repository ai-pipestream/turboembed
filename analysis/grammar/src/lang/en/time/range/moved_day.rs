//! A length before or after a day: `more than 2 weeks before today`,
//! `less than 3 hours after today`, `no less than 3 days after today`.

use crate::lang::en::time::compared::{ENGLISH_HEADS, bounds_a_move};
use crate::lang::en::time::compose::{head_words, today};
use crate::lang::en::time::emit_point;
use crate::time::duration::{MILLI, Unit};
use crate::time::{ComparisonCue, comparison_cue};

use super::bounds::past_cue_hyphen;
use super::for_length::length_start;
use super::modifiers::{moved_point, part_of_day_follows};
use super::starting::cuts_a_longer_date;
use super::*;

/// The words that join the two ends of an English range.
pub(in crate::lang) const TO_WORDS: &[&str] = &["to", "-", "\u{2013}", "~", "till", "til", "until", "through", "thru"];

/// The words that end an hour said as a bare number: `9 pm`, `9 oclock`,
/// `9 horas`, `9 uur`. `9 o'clock` needs no word here: cut from it,
/// `tomorrow at 9` is not the reading kept.
const HOUR_ENDS: &[&str] = &["am", "pm", "oclock", "h", "hora", "horas", "uur"];

/// Whether the words from `i` on end an hour said as a bare number, the
/// spelled `9 p.m.` and `9 a m` too.
fn ends_an_hour(c: &Ctx<'_>, i: usize) -> bool {
    let word = |k: usize| (i + k < c.lexed.len()).then(|| c.word(i + k));
    let dotted = word(1) == Some("m") || (word(1) == Some(".") && word(2) == Some("m"));
    HOUR_ENDS.contains(&c.word(i)) || (matches!(c.word(i), "a" | "p") && dotted)
}

/// Whether `within`, `binnen` or `dentro de` stands right before the
/// match. It makes a window of the length alone, so a move that is new
/// beside the reading with two mentions gives way to it.
pub(in crate::lang) fn after_within(c: &Ctx<'_>) -> bool {
    matches!(head_words(c).as_slice(), [.., "within" | "binnen"] | [.., "dentro", "de"])
}

/// Whether the match opens right after `for` and moves its length `d`, a
/// fraction of a second, `from` a point. A whole length reads a window
/// there (`for 2 seconds from tomorrow`), and a window of a fraction of a
/// second has no end inside a second, so no point is moved either: the
/// words of `for 1.5 seconds from now` read as they would with no move.
pub(in crate::lang) fn fraction_opens_a_for_window(c: &Ctx<'_>, d: &Duration) -> bool {
    d.subsecond().is_some_and(|(_, rest)| rest != 0)
        && matches!(head_words(c).as_slice(), [.., "for"])
        && (c.start..c.end).any(|i| c.word(i) == "from")
}

/// A point moved after or before another, which may be a day already
/// moved or a clock, as `moved_point` moves it: `3 hours after today` is
/// three hours from now, `3 days after 2 days ago` is tomorrow, `3 hours after
/// 5pm` is 20:00.
///
/// A head before the length is never left behind. `more than`, `less
/// than`, Spanish `más de`, `menos de` and Dutch `meer dan`, `minder
/// dan` (`langer`, `korter`) reach a moved point through their own
/// rules, and `within`, `dentro de` and `binnen` make a window of the
/// length alone, so right after one of them only the move that was
/// always read is built here: whole days from a day with no time of day.
/// Where the comparison rules build nothing (`less than 3 days and 2
/// hours before christmas`, `less- than 3 hours after today`, `less than
/// 3 hours before tomorrow at 9`) the length keeps its comparison and the
/// point its bound. After any other head that ends in `than` (`no less
/// than`, `fewer than`) a move from a day at a clock is built too, for
/// the rule of that head to bound. Dutch has no such rule after `niet
/// minder dan`, so there the head stands alone as `minder dan` does.
///
/// The same holds before one of the range connectors `to`: in `3 hours
/// after 5pm to 7pm` and `3 hours after tomorrow at 9 to 5pm` the point
/// starts a range, so the length and the bound on that range stay two
/// readings. A whole-day move from a day starts a range itself (`3 days
/// after christmas to january 5`). A point refused there is not moved
/// without the word that ends its hour either: `3 days after tomorrow at
/// 9 pm to friday` does not move `tomorrow at 9` and leave `pm` behind,
/// and `tomorrow at 9 p.m. to friday` is not moved without its full stop.
fn moved(c: &Ctx<'_>, d: Duration, base: &Value, to: &[&str]) -> Option<Value> {
    let (point, d) = (plain(c, base)?, d.for_shift());
    if fraction_opens_a_for_window(c, &d) || super::move_anchor::leaves_its_article(c) {
        return None;
    }
    // From a clock or `now` the move is exact, as `more than` moves it: a
    // fraction of a day or a week is that many hours (`half a week after
    // 2 hours ago` is 84 hours on). A length with no exact span (`1.25
    // months after now`) moves nothing, so the length and the point keep
    // their own readings, as they do with no move rule.
    let d = if point.time == TimeOfDay::None { d } else { exact_from(&point, &d)? };
    let clock = d.parts().iter().any(|(unit, _)| unit.is_clock());
    let dated = point.shift.is_zero() && point.date != DateSpec::None && !(clock && point.time == TimeOfDay::None);
    let always = dated && point.time == TimeOfDay::None;
    let lead = head_words(c);
    let bare = matches!(
        lead.as_slice(),
        [.., "less" | "more", "than"]
            | [.., "más" | "mas" | "menos", "de"]
            | [.., "meer" | "langer" | "minder" | "korter", "dan"]
    );
    let than = bare || matches!(lead.as_slice(), [.., "than"]);
    // `after_within` read from the words already gathered in `lead`.
    let within = matches!(lead.as_slice(), [.., "within" | "binnen"] | [.., "dentro", "de"]);
    let alone = within || (bare && !matches!(lead.as_slice(), ["no" | "not", _, _]));
    // Dutch `langer dan` and `korter dan` have no rule with a move after
    // them but `langer dan 3 maanden voor kerstmis`, which reads its own
    // move, so no move is built after them, the one always read neither:
    // `langer dan 3 maanden vanaf kerstmis` keeps its head on the length.
    let length_head = matches!(lead.as_slice(), [.., "langer" | "korter", "dan"]);
    // A clock or exact fractional move from a plain day is built for a
    // cue head to bound whole, as the same move written in days is: the
    // head's rule bounds the moved instant, so `under 36 hours after
    // christmas` reads as `under 1.5 days after christmas` does, under
    // negated heads too (`no fewer than`, `no more than`), whose cue
    // the head's rule states on the moved point. A move from a clock
    // or a part of a day keeps the split below. The plain day is the
    // landed anchor (`2 days ago` lands on its own day), and today is
    // no plain day here: a written clock length from today counts
    // from now, not from its 00:00, and keeps the split that anchor
    // has always had under a strict upper head. A length with no exact
    // move (`no less than 1.5 months before 2 days ago`) binds nothing,
    // so the length and the point keep their own readings.
    let next = next_word(c);
    let starts_more =
        next.is_some_and(|w| to.contains(&w)) || c.after().is_some_and(|i| ends_an_hour(c, i)) || clock_goes_on(c);
    // The cue, tail and landed-anchor checks run only where
    // `plain_day` is read below: not behind a length head or alone,
    // only for a `than` head on an undated point or a move that was
    // not always read, and not where `starts_more` refuses anyway.
    let plain_day = !length_head
        && !alone
        && ((than && !dated) || !always)
        && (always || !starts_more)
        && (clock || d.parts().iter().any(|(_, n)| n % MILLI != 0))
        && d.subsecond().is_some_and(|(whole, _)| whole.exact_move().is_some())
        && point.date.is_day()
        && point.time == TimeOfDay::None
        && bindable_head(c, &lead, &d, to)
        && landed(point).date != today()
        && !cuts_a_longer_date(base, c);
    let left_behind = length_head || if alone { !always } else { than && !dated && !plain_day };
    // A move from a clock leaves the range after it its start.
    if left_behind || (!always && starts_more && !super::move_anchor::stands_before_a_range(c, &point)) {
        return None;
    }
    // An upper head (`at most`, `under`, `no more than`) bounds the far
    // end of a move only, so the moved point alone would drop the point
    // the move starts from. The move that was always read keeps the
    // reading of the head's rule (`at most 2 days after today`); after
    // any other move the length keeps its head and the point its bound.
    if !alone && !always && !plain_day && upper_head(c, &lead) {
        return None;
    }
    // Hours from a day followed by a part of it or a clock (`3 hours after
    // tomorrow morning`, `3 hours after tomorrow at 9`, `half an hour from
    // today 5pm - 7pm`) do not start at its 00:00: the part or the clock
    // belongs to the point.
    let number_next = next.is_some_and(|w| w.starts_with(|ch: char| ch.is_ascii_digit()));
    if clock && (part_of_day_follows(c) || next == Some("at") || number_next) {
        return None;
    }
    let moved = moved_point(point, &d)?;
    // Any other head (`at least`, `under`, `al menos`) bounds the move by
    // the rule of its own, which takes a point moved one way only, the
    // way the move word says. A point moved back and then forward (`at
    // least 30 minutes after 2 hours ago`, `at least 1 hour after 2 hours
    // ago`) has no such bound, so the length keeps its head and the point
    // its own bound.
    let forward = d.parts().iter().all(|&(_, k)| k >= 0);
    if !than && !alone && comparison_cue(&lead).is_some() && !bounds_a_move(&moved, forward) {
        return None;
    }
    emit_point(c, moved)
}

/// Whether the length `v` moves a day to a day: whole units (`3 meses`) or
/// a length with an exact span (`1,5 días`, `1,5 segundos`). A fraction of
/// a month or a year (`1,5 meses`) has neither, so a move by it lands
/// nowhere.
pub(in crate::lang) fn has_span(c: &Ctx<'_>, v: &Value) -> bool {
    duration_of(c, v)
        .is_some_and(|d| d.exact_to_the_milli().is_some() || d.parts().iter().all(|&(_, k)| k % MILLI == 0))
}

/// Whether the head before the match states an upper bound: `at most`,
/// `under`, `no more than`, Spanish `como máximo` and `no más de`.
fn upper_head(c: &Ctx<'_>, lead: &[&str]) -> bool {
    let Some((n, ComparisonCue::Lt | ComparisonCue::Lte)) = (match lead {
        [.., "no", "mas" | "más", "de"] => Some((3, ComparisonCue::Lte)),
        _ => comparison_cue(lead),
    }) else {
        return false;
    };
    // A limit on a previous line or across an address cannot take the
    // duration, so it must not split an otherwise valid move.
    let head = Ctx { end: c.start + 1, ..*c };
    crate::time::comparison::horizontal_gaps(&head, c.start - n)
}

/// Whether the match stops inside a clock written with a colon or a full
/// stop: `17` of `17:00`, `9` of `9.30`. The rest of the clock belongs to
/// the point, so nothing moves from the part before it.
fn clock_goes_on(c: &Ctx<'_>) -> bool {
    let glued = |i: usize| i < c.lexed.len() && c.lexeme(i).start == c.lexeme(i - 1).end;
    c.after().is_some_and(|i| {
        matches!(c.punct(i), Some(':' | '.'))
            && glued(i)
            && glued(i + 1)
            && c.word(i + 1).starts_with(|ch: char| ch.is_ascii_digit())
    })
}

/// Only a head its own rule takes: plain words right before the
/// length, on one line through the end of the match, no strict window
/// that ends inside a second, and no tail that takes the moved point
/// first. A hyphen, sign or invisible separator in or after the head
/// keeps the length under it, and so do a soft hyphen before it, which
/// joins it to its `not`, and a head with no rule beside these move
/// words: `longer than`, or `max` and `under` before `36 uur na
/// kerstmis`, since the cue table knows the heads of every language.
fn bindable_head(c: &Ctx<'_>, lead: &[&str], d: &Duration, to: &[&str]) -> bool {
    let Some((words, cue)) = comparison_cue(lead) else { return false };
    let head = c.start - words;
    (head..c.start).all(|i| c.lexeme(i).is_alnum())
        && head.checked_sub(1).is_none_or(|i| c.punct(i) != Some('\u{ad}'))
        && (to == TO_WORDS) == ENGLISH_HEADS.contains(&&lead[lead.len() - words..])
        && !bound_follows(c)
        && !(cue == ComparisonCue::Lt && d.subsecond().is_none_or(|(_, rest)| rest != 0))
        && crate::time::comparison::horizontal_gaps(c, head)
}

/// Whether a tail that bounds the point itself follows the match:
/// `or later`, `or after`, `and greater`, `o después`, `o más tarde`,
/// `of later`, `en hoger`. It takes the moved point before a head can.
fn bound_follows(c: &Ctx<'_>) -> bool {
    let Some(i) = c.after() else { return false };
    let word = |k: usize| (i + k < c.lexed.len()).then(|| c.word(i + k));
    matches!(word(0), Some("or" | "and" | "o" | "y" | "of" | "en"))
        && (matches!(
            word(1),
            Some(
                "later"
                    | "greater"
                    | "earlier"
                    | "after"
                    | "before"
                    | "despues"
                    | "antes"
                    | "posterior"
                    | "anterior"
                    | "eerder"
                    | "daarna"
                    | "hoger"
            )
        ) || (word(1) == Some("mas") && matches!(word(2), Some("tarde" | "temprano"))))
}

/// The word after the match. The full stop of `9 p.m.` does not hide the
/// connector after it. Any other full stop ends the sentence, so the
/// word after it starts a new one (`3 hours after today. To go home
/// early`).
fn next_word<'a>(c: &Ctx<'a>) -> Option<&'a str> {
    let dot = ends_in_meridiem(c) && c.after().is_some_and(|i| c.word(i) == "." && i + 1 < c.lexed.len());
    c.after().map(|i| c.word(i + usize::from(dot)))
}

/// Whether the match ends in the `m` of a spelled meridiem (`9 p.m`, `9
/// a.m`, `9 p m`), whose full stop may follow it.
fn ends_in_meridiem(c: &Ctx<'_>) -> bool {
    let word = |back: usize| c.end.checked_sub(back).filter(|&i| i >= c.start).map(|i| c.word(i));
    word(1) == Some("m")
        && (matches!(word(2), Some("a" | "p")) || (word(2) == Some(".") && matches!(word(3), Some("a" | "p"))))
}

/// `N after <point>`, where `to` lists the range connectors of the
/// language of the rule.
pub(in crate::lang) fn moved_after(v: &[Value], c: &Ctx<'_>, to: &[&str]) -> Option<Value> {
    moved(c, duration_of(c, &v[0])?, v.last()?, to)
}

/// `N before <point>`.
pub(in crate::lang) fn moved_before(v: &[Value], c: &Ctx<'_>, to: &[&str]) -> Option<Value> {
    moved(c, duration_of(c, &v[0])?.negated(), v.last()?, to)
}

/// A day counted from today and moved by whole days or weeks is the day
/// it lands on: `2 days ago` is the day before yesterday. A move from it
/// then starts where a move from that day starts, so `1 month after 1 day
/// ago` is `1 month after yesterday`.
pub(super) fn landed(point: Point) -> Point {
    let DateSpec::Rel { grain: TimeGrain::Day, n } = point.date else { return point };
    if point.time != TimeOfDay::None {
        return point;
    }
    let mut days = i64::from(n);
    for &(unit, milli) in point.shift.parts() {
        let per = match unit {
            Unit::Week => 7,
            Unit::Day => 1,
            _ => return point,
        };
        if milli % MILLI != 0 {
            return point;
        }
        days += per * i64::from(milli / MILLI);
    }
    match i16::try_from(days) {
        Ok(n) => Point { date: DateSpec::Rel { grain: TimeGrain::Day, n }, shift: Duration::ZERO, ..point },
        Err(_) => point,
    }
}

pub(super) fn moves_from_now(point: Point, d: &Duration) -> bool {
    point == Point::date(DateSpec::Rel { grain: TimeGrain::Day, n: 0 })
        && d.parts().iter().any(|(unit, _)| unit.is_clock())
}

/// A plain day moved by an exact length: the day it lands on, the exact
/// length, and the point the move lands on. Only a length written in
/// clock units moves `today` from now (`3 hours after today`). A fraction
/// of a day or a week is that many hours from today's 00:00, as from any
/// other day: `more than 1.5 days after today` is after tomorrow at
/// 12:00, whatever the time now.
fn day_move(c: &Ctx<'_>, v: &[Value], after: bool) -> Option<(Point, Duration, Point)> {
    let written = duration_of(c, &v[0])?.for_shift();
    let d = written.exact_to_the_milli()?;
    let TimeValue::Point { point: raw, modifier, clip: false } = tval(c, v.last()?)? else { return None };
    let point = landed(raw);
    if !modifier.is_none() || !point.shift.is_zero() || !point.date.is_day() || point.time != TimeOfDay::None {
        return None;
    }
    let shift = if after { d } else { d.negated() };
    let today = Point::date(DateSpec::Rel { grain: TimeGrain::Day, n: 0 });
    let moved = if raw == today && !moves_from_now(raw, &written) {
        Point { shift, ..point }
    } else {
        moved_point(raw, &shift)?
    };
    Some((point, d, moved))
}

/// The exact length a point at a clock or `now` moves by. A clock with no
/// date moves only by a length written in clock units: `1.5 days after
/// 5pm`, like `2 days after 5pm`, names no day, so the 36 hours are not
/// counted from it. A fraction of a second is kept: `1.5 seconds after
/// 5pm` lands inside 17:00:01 and reads that second.
fn exact_from(point: &Point, d: &Duration) -> Option<Duration> {
    let bare_clock = matches!(point.time, TimeOfDay::Clock(_)) && point.date == DateSpec::None;
    if bare_clock && !d.parts().iter().all(|(unit, _)| unit.is_clock()) {
        return None;
    }
    d.exact_to_the_milli()
}

/// The same for a clock or a point that is no plain day: the point, the
/// length, and the point moved after or before it as `moved_point` moves
/// it.
fn point_move(c: &Ctx<'_>, v: &[Value], after: bool) -> Option<(Point, Duration, Point)> {
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v.last()?)? else { return None };
    // A Dutch hour before `geleden` is the length of a past point, not a
    // clock: `2 uur` in `minder dan 3 uur na 2 uur geleden` is no 02:00.
    let bare_clock = matches!(point.time, TimeOfDay::Clock(_)) && point.date == DateSpec::None;
    if bare_clock && c.after().is_some_and(|i| matches!(c.word(i), "ago" | "geleden")) {
        return None;
    }
    // A clock that starts a range (`more than 3 hours after 5pm to 7pm`,
    // `9 p.m. to 7pm`, `tomorrow at 17:00 to 19:00`) is not moved alone,
    // and neither is the hour of a clock that goes on (`17` of `17:00`):
    // the length keeps its comparison and the range its own bound.
    let connector = |w: &str| TO_WORDS.contains(&w) || matches!(w, "a" | "al" | "hasta" | "tot");
    // Dutch `t/m` (`tot en met`) is three words.
    let word = |k: usize| c.after().map(|i| i + k).filter(|&i| i < c.lexed.len()).map(|i| c.word(i));
    let through = word(0) == Some("t") && word(1) == Some("/") && word(2) == Some("m");
    let timed = point.date == DateSpec::None || point.time != TimeOfDay::None;
    if (timed && (next_word(c).is_some_and(connector) || through)) || clock_goes_on(c) {
        return None;
    }
    let d = exact_from(&point, &duration_of(c, &v[0])?.for_shift())?;
    if !modifier.is_none() || (point.time == TimeOfDay::None && !point.date.is_day()) {
        return None;
    }
    let moved = moved_point(point, &if after { d } else { d.negated() })?;
    Some((point, d, moved))
}

/// Keep the Dutch comparison through `dan` on one line. The length and
/// its anchor can then cross one line break like any other move.
fn negated_head(c: &Ctx<'_>) -> Option<usize> {
    let head = past_cue_hyphen(c, c.start)?;
    let link = past_cue_hyphen(c, head)?;
    let end = if c.word(c.start) == "niet" { link + 1 } else { head + 1 };
    crate::time::comparison::horizontal_gaps(&Ctx { end, ..*c }, c.start).then_some(head)
}

/// `niet minder dan 3 uur geleden` includes the instant three hours
/// ago and earlier times. `niet meer dan` includes it and later times.
pub(in crate::lang) fn b_niet_ago(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let head = negated_head(c)?;
    let point = crate::lang::en::time::compose::moved_from_now(duration_of(c, &v[0])?, true);
    let relation = if c.word(head) == "meer" { Relation::Since } else { Relation::Until };
    let point =
        if relation == Relation::Until { crate::lang::en::time::compared::at_moved_instant(point)? } else { point };
    emit(c, TimeValue::Point { point, modifier: Modifier::relation(relation), clip: false })
}

/// `niet meer dan` reverses the strict comparison at a moved day. As
/// with spaced `niet meer dan`, a bare clock keeps its own bound.
fn no_more_day(v: &[Value], c: &Ctx<'_>, after: bool) -> Option<Value> {
    negated_head(c)?;
    let (_, _, point) = day_move(c, v, after).or_else(|| {
        // `vanaf nu` moves from now. A bare clock is a separate bound.
        point_move(c, v, after).filter(|(base, _, _)| base.time == TimeOfDay::Now)
    })?;
    let relation = if after { Relation::Until } else { Relation::Since };
    emit(c, TimeValue::Point { point, modifier: Modifier::relation(relation), clip: false })
}

pub(in crate::lang) fn b_no_more_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    no_more_day(v, c, true)
}

pub(in crate::lang) fn b_no_more_before_day(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    no_more_day(v, c, false)
}

/// `no less than 3 hours after today`, `no-less-than 3 days after today`,
/// `no menos de 3 horas después de hoy`, in every joining the rules admit.
/// From a clock the bound starts at the moved clock: `no less than 3
/// hours after 5pm` is 20:00 and later. The negation shares a line with
/// its comparison word: a `no` on the line before `less than 3 hours after
/// today` leaves the plain window. A fraction of a day or a week is that
/// many hours, as in [`shifted`]: `no less than 1.5 days after today` is
/// from tomorrow at 12:00.
pub(in crate::lang) fn b_no_less_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    negated_head(c)?;
    let point = match day_move(c, v, true) {
        Some((.., moved)) => moved,
        None => point_move(c, v, true)?.2,
    };
    emit(c, TimeValue::Point { point, modifier: Modifier::relation(Relation::Since), clip: false })
}

/// `no less than 3 days before christmas` includes the moved day or earlier.
fn no_less_before(v: &[Value], c: &Ctx<'_>, clock: bool) -> Option<Value> {
    let TimeValue::Point { point, .. } = tval(c, v.last()?)? else { return None };
    if !point.shift.is_zero() {
        return None;
    }
    negated_head(c)?;
    let point = match day_move(c, v, false) {
        Some((.., moved)) => moved,
        None if clock => point_move(c, v, false)?.2,
        None => return None,
    };
    emit(c, TimeValue::Point { point, modifier: Modifier::relation(Relation::Until), clip: false })
}

pub(in crate::lang) fn b_no_less_before(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    no_less_before(v, c, true)
}

/// Dutch `niet minder dan` before a bare clock leaves the head with the
/// length: a bare `5 uur` is a length as much as a clock. A day moves as
/// the English head moves it, and a day continued by a clock (`... voor
/// 25 december om 5 uur`, `... voor morgen om 9 uur`) moves clock and
/// all, as after `na`. Whatever follows the day, a clock continuation or
/// a phrase of its own (`3 personen`), the negated head binds the point
/// it can read: refusing here would leave the length under the
/// unnegated `minder dan` alone.
pub(in crate::lang) fn b_no_less_before_day(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let TimeValue::Point { point, .. } = tval(c, v.last()?)? else { return None };
    if point.date == DateSpec::None {
        return no_less_before(v, c, false);
    }
    no_less_before(v, c, true)
}

/// `more than 2 weeks before today`: before the shifted day; `less than
/// 3 days after tomorrow` and `less than 3 days before christmas` are
/// the days between the point and the shifted day, neither included. A
/// length in hours, minutes or seconds runs from the start of the day:
/// `less than 3 hours after today` runs from midnight to three hours from
/// now. A fraction of a day or a week is that many hours
/// ([`Duration::exact`], taken in `day_move`): `less than 1.5 days after
/// tomorrow` is tomorrow from 00:00 to the day after at 12:00, and `less
/// than 1.5 days after today` is today from 00:00 to tomorrow at 12:00,
/// since only a length written in clock units counts from now. A fraction
/// of a month, a year or a working day has no exact length, so the rule
/// refuses it.
///
/// A day already moved by whole days (`2 days ago`) is the day it lands
/// on and reads as that day does. A clock moves as `moved_point` moves
/// it: `more than 3 hours after 5pm` is after 20:00, and `less than 3
/// hours after 5pm` is 17:00 to 20:00.
pub(super) fn shifted(c: &Ctx<'_>, v: &[Value], more: bool, after: bool) -> Option<Value> {
    let raw = duration_of(c, &v[0])?.for_shift();
    // A window ends on a whole second, so a length with a fraction of a
    // second makes none (`less than 0.5 seconds after 5pm`): the length
    // and the point keep their own readings. A bound on the moved point
    // still reads the second it lands in (`more than 1.5 seconds after
    // 5pm`).
    if !more && raw.subsecond().is_none_or(|(_, rest)| rest != 0) {
        return None;
    }
    let Some((point, d, moved)) = day_move(c, v, after) else { return shifted_point(c, v, more, after) };
    if more {
        let relation = if after { Relation::After } else { Relation::Before };
        return emit(c, TimeValue::Point { point: moved, modifier: Modifier::relation(relation), clip: false });
    }
    let clock_only = d.parts().iter().all(|(u, _)| u.is_clock());
    if after && clock_only && d.millis() > 0 && moved.time == TimeOfDay::Now {
        let window = Range::Between { start: point, start_edge: Edge::Start, end: moved, end_edge: Edge::Start };
        return emit(c, TimeValue::Range { range: window, modifier: Modifier::relation(Relation::Before) });
    }
    // A clock or exact fractional-day length after a named day counts from its
    // midnight. Other mixed calendar-and-clock lengths stay out of day windows.
    // From today a clock part counts from now while a calendar part counts
    // from the day, so a mixed length from today has no one window.
    let today = matches!(point.date, DateSpec::Rel { grain: TimeGrain::Day, n: 0 });
    let day_fraction =
        !today && raw.parts().iter().any(|&(u, n)| matches!(u, Unit::Day | Unit::Week) && n % MILLI != 0);
    let clock_window = (clock_only || day_fraction) && d.parts().iter().any(|(u, _)| u.is_clock());
    if after && clock_window && d.millis() > 0 && d.millis() % i64::from(MILLI) == 0 {
        let shown = match d.finest() {
            Some(Unit::Minute) => Shown::Minute,
            Some(Unit::Second) => Shown::Second,
            _ => Shown::Hour,
        };
        let midnight = Clock::new(0, 0, 0, shown, Meridiem::Day)?;
        let start = Point { time: TimeOfDay::Clock(midnight), ..point };
        return emit(
            c,
            TimeValue::Range { range: Range::For { start, length: d }, modifier: Modifier::relation(Relation::Before) },
        );
    }
    // Into the past the length runs the other way, so the moved day the
    // window stops short of lands before the point, as `more than` puts it.
    if d.parts().iter().any(|(u, _)| u.is_clock()) && d.millis() != 0 {
        return None;
    }
    // Nothing reads a `no` or `not` together with this window from a day
    // already moved (`no less than 3 days before 2 days ago`): the length
    // keeps its negated comparison and the point its bound. From a named
    // day the window is built as it always was, so the negated head's own
    // rule, or a range that starts at the day, can still outrank it.
    let moved_before = matches!(tval(c, v.last()?), Some(TimeValue::Point { point, .. }) if !point.shift.is_zero());
    if moved_before && matches!(head_words(c).as_slice(), [.., "no" | "not"]) {
        return None;
    }
    // A window counts the whole days between the point and the moved day, neither included.
    let length = if after { d } else { d.negated() };
    emit(c, TimeValue::range(Range::Toward { point, length }))
}

fn shifted_point(c: &Ctx<'_>, v: &[Value], more: bool, after: bool) -> Option<Value> {
    // A negation before `more than` makes the bound on the moved point an
    // upper one, which drops the point the move starts from (`no more
    // than 3 hours after 5pm` is not every time up to 20:00), so the
    // length keeps its head and the point its bound, as after `at most`.
    if more && matches!(head_words(c).as_slice(), [.., "no" | "not" | "niet"]) {
        return None;
    }
    let (point, d, moved) = point_move(c, v, after)?;
    if more {
        let relation = if after { Relation::After } else { Relation::Before };
        return emit(c, TimeValue::Point { point: moved, modifier: Modifier::relation(relation), clip: false });
    }
    // Whole days from a day read as the window of days between the two,
    // which only a day counted from today or named has. The window that
    // opens now is the one `less than 3 hours from now` reads by its own
    // rule; after `now` the length and the bound stay two readings.
    if !after
        || point.time == TimeOfDay::Now
        || (point.time == TimeOfDay::None && !d.parts().iter().any(|(u, _)| u.is_clock()))
    {
        return None;
    }
    // As from a plain day, the span is a window before its end, so a
    // negation before it (`no less than 3 hours from 5pm`) flips to the
    // moved point and later.
    let range = Range::For { start: length_start(point, &d)?, length: d };
    emit(c, TimeValue::Range { range, modifier: Modifier::relation(Relation::Before) })
}

pub(in crate::lang) fn b_more_before(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    shifted(c, v, true, false)
}

pub(in crate::lang) fn b_more_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    shifted(c, v, true, true)
}

pub(in crate::lang) fn b_less_before(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    shifted(c, v, false, false)
}

/// `less than 3 hours after today`, `less-than 3 hours after today`; the
/// word after a hyphen must touch it, as `past_cue_hyphen` enforces, so
/// `less- than` is no cue.
pub(in crate::lang) fn b_less_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    past_cue_hyphen(c, c.start)?;
    shifted(c, v, false, true)
}
