use turbo_analysis_layers::DateTime;

use super::*;
use crate::engine::{Item, Parser};
use crate::time::resolve;

/// Each mention as `text|kind|timex|modifier`, with its preferred
/// reading, against the reference `at`.
fn found(text: &str, at: &str) -> Vec<String> {
    found_in(&ENGLISH_TIMES, text, at)
}

fn found_in(grammar: &'static EnglishTimes, text: &str, at: &str) -> Vec<String> {
    let now = DateTime::parse(at).unwrap();
    let mut p = Parser::new(grammar);
    p.parse(text);
    let mut ms = Vec::new();
    p.select(text, Output::Time, &mut ms);
    ms.iter()
        .map(|m| {
            let v = p.times().get(&m.value).unwrap();
            let r = resolve(&v, now).unwrap();
            let a = r.alternatives[r.preferred];
            format!("{}|{}|{}|{}", &text[m.start as usize..m.end as usize], r.kind.name(), a.timex, r.modifier)
        })
        .collect()
}

fn one(text: &str) -> String {
    let f = found(text, "2016-11-07T16:12:00");
    assert_eq!(f.len(), 1, "{text}: {f:?}");
    f[0].clone()
}

fn none(text: &str) {
    let f = found(text, "2016-11-07T16:12:00");
    assert!(f.is_empty(), "{text}: {f:?}");
}

#[test]
fn clock_times() {
    assert_eq!(one("back 7:56:30 pm"), "7:56:30 pm|time|T19:56:30|");
    assert_eq!(one("at 5pm"), "5pm|time|T17|");
    assert_eq!(one("1140 a.m. please"), "1140 a.m.|time|T11:40|");
    assert_eq!(one("half past seven"), "half past seven|time|T07:30|");
    assert_eq!(one("at noon"), "noon|time|T12|");
    assert_eq!(one("eight in the evening"), "eight in the evening|time|T20|");
    assert_eq!(one("meet at 6.45"), "at 6.45|time|T06:45|");
    none("Mortgages were at 6.45 percent");
    none("the 5 cars");
}

#[test]
fn parts_of_the_day() {
    assert_eq!(one("in the morning"), "in the morning|timerange|TMO|");
    assert_eq!(one("late afternoon"), "late afternoon|timerange|TAF|end");
    none("Good morning");
    none("We will have lunch together");
}

#[test]
fn dates() {
    assert_eq!(one("back 04th Jan 2019."), "04th Jan 2019|date|2019-01-04|");
    assert_eq!(one("on 2016-11-07"), "2016-11-07|date|2016-11-07|");
    assert_eq!(one("see you 22/04 maybe"), "22/04|date|XXXX-04-22|");
    assert_eq!(one("see you Friday"), "Friday|date|XXXX-WXX-5|");
    assert_eq!(one("next Monday"), "next Monday|date|2016-11-14|");
    assert_eq!(one("tomorrow"), "tomorrow|date|2016-11-08|");
    assert_eq!(one("on the 18th"), "the 18th|date|XXXX-XX-18|");
    none("the 18th of them");
    assert_eq!(one("the first Monday of next month"), "the first Monday of next month|date|XXXX-12-WXX-1-#1|");
    assert_eq!(one("on Christmas"), "Christmas|date|XXXX-12-25|");
}

#[test]
fn ambiguous_words_need_their_cue() {
    assert_eq!(one("in May"), "May|daterange|XXXX-05|");
    none("This may take longer than expected.");
    none("One may ask");
    none("The sun will set");
    none("I paid $12 for it");
    none("up from 21 1/4");
    none("3/4 of a point");
    assert_eq!(found("in April. One vote", "2016-11-07T16:12:00"), ["April|daterange|XXXX-04|"]);
    assert_eq!(one("on Apr. 1st"), "Apr. 1st|date|XXXX-04-01|");
}

#[test]
fn periods() {
    assert_eq!(one("next week"), "next week|daterange|2016-W46|");
    assert_eq!(one("in 2016"), "2016|daterange|2016|");
    assert_eq!(one("Q3 2019"), "Q3 2019|daterange|(2019-07-01,2019-10-01,P3M)|");
    assert_eq!(one("H2 2019"), "H2 2019|daterange|(2019-07-01,2020-01-01,P6M)|");
    assert_eq!(one("h1-2020"), "h1-2020|daterange|(2020-01-01,2020-07-01,P6M)|");
    assert_eq!(one("in the 1990s"), "1990s|daterange|(1990-01-01,2000-01-01,P10Y)|");
    assert_eq!(one("in the nineteen eighties"), "nineteen eighties|daterange|(1980-01-01,1990-01-01,P10Y)|");
    assert_eq!(one("this summer"), "this summer|daterange|2016-SU|");
    assert_eq!(one("the same week"), "same week|daterange|XXXX-WXX|ref_undef");
}

#[test]
fn dates_with_times() {
    assert_eq!(one("tomorrow 8:00am"), "tomorrow 8:00am|datetime|2016-11-08T08:00|");
    assert_eq!(one("9am on Tuesday"), "9am on Tuesday|datetime|XXXX-WXX-2T09|");
    assert_eq!(one("this evening"), "this evening|datetimerange|2016-11-07TEV|");
    assert_eq!(one("tonight at 2am"), "tonight at 2am|datetime|2016-11-07T02|");
    assert_eq!(one("now"), "now|datetime|PRESENT_REF|");
    assert_eq!(one("in 5 minutes"), "in 5 minutes|datetime|2016-11-07T16:17:00|");
    assert_eq!(one("2 days ago"), "2 days ago|date|2016-11-05|");
    assert_eq!(one("3 days after January 12th"), "3 days after January 12th|date|2017-01-15|");
}

/// A web-address chunk the lexer skips joins no two times: the document
/// grammar reads `3pm` and `tomorrow` apart, as the query grammar does,
/// and no mention's surface spans the chunk. Years outside the
/// chunk keep their readings; a chunk without `://` and a plain gap are
/// controls whose rows do not change, and a space, a comma or one line
/// break still joins a clock and a day.
#[test]
fn a_skipped_address_chunk_does_not_bridge_two_times() {
    let at = "2026-07-14T00:00:00";
    for (text, want) in [
        ("meet at 3pm https://x.example/a?b=2016 tomorrow", &["3pm|time|T15|", "tomorrow|date|2026-07-15|"][..]),
        (
            "meet at 3pm https://x.example/a tomorrow evening",
            &["3pm|time|T15|", "tomorrow evening|datetimerange|2026-07-15TEV|"][..],
        ),
        ("meet at 3pm https://x.example/a on tomorrow", &["3pm|time|T15|", "tomorrow|date|2026-07-15|"][..]),
        (
            "meet at 3pm https://x.example/a?b=2016 tonight",
            &["3pm|time|T15|", "tonight|datetimerange|2026-07-14TNI|"][..],
        ),
        ("tomorrow https://x.example/a evening", &["tomorrow|date|2026-07-15|", "evening|timerange|TEV|"][..]),
        ("3 days https://x.example/a ago", &["3 days|duration|P3D|"][..]),
        ("a https://x.example/a?b=2016 2017", &["2017|daterange|2017|"][..]),
        (
            "meet at 3pm x.example/a?b=2016 tomorrow",
            &["3pm|time|T15|", "=2016|daterange|2016|", "tomorrow|date|2026-07-15|"][..],
        ),
        ("meet at 3pm gap 2016 tomorrow", &["3pm|time|T15|", "2016|daterange|2016|", "tomorrow|date|2026-07-15|"][..]),
        ("3pm tomorrow", &["3pm tomorrow|datetime|2026-07-15T15|"][..]),
        ("3pm, tomorrow", &["3pm, tomorrow|datetime|2026-07-15T15|"][..]),
        ("3pm\ntomorrow", &["3pm\ntomorrow|datetime|2026-07-15T15|"][..]),
        ("tomorrow evening", &["tomorrow evening|datetimerange|2026-07-15TEV|"][..]),
        ("3 days ago", &["3 days ago|date|2026-07-11|"][..]),
    ] {
        let want: Vec<String> = want.iter().map(|row| row.to_string()).collect();
        assert_eq!(found(text, at), want, "{text}");
        assert_eq!(found_in(&ENGLISH_QUERY_TIMES, text, at), want, "{text}");
    }
}

#[test]
fn durations() {
    assert_eq!(one("for 3.5years"), "3.5years|duration|P3.5Y|");
    assert_eq!(one("for an hour"), "an hour|duration|PT1H|");
    assert_eq!(one("for a few minutes"), "a few minutes|duration|PT3M|");
    assert_eq!(one("one hour and a half"), "one hour and a half|duration|PT1.5H|");
    assert_eq!(one("1 hour and 30 minutes"), "1 hour and 30 minutes|duration|PT1H30M|");
    assert_eq!(one("more than 4 days"), "more than 4 days|duration|P4D|more");
    assert_eq!(one("for 3h"), "3h|duration|PT3H|");
    assert_eq!(one("a fortnight and a half"), "a fortnight and a half|duration|P3W|");
    assert_eq!(one("2 fortnights and half"), "2 fortnights and half|duration|P5W|");
    none("wait a second");
    none("a second attempt");
    assert_eq!(one("a second and a half"), "a second and a half|duration|PT1.5S|");
}

#[test]
fn sets() {
    assert_eq!(one("weekly"), "weekly|set|P1W|");
    assert_eq!(one("every two days"), "every two days|set|P2D|");
    assert_eq!(one("once a week"), "once a week|set|P1W|");
    assert_eq!(one("each monday at 4pm"), "each monday at 4pm|set|XXXX-WXX-1T16|");
    assert_eq!(one("3pm each day"), "3pm each day|set|T15|");
    assert_eq!(one("tuesday afternoons"), "tuesday afternoons|set|XXXX-WXX-2TAF|");
    assert_eq!(one("semi-annually"), "semi-annually|set|P0.5Y|");
    assert_eq!(one("every other Friday"), "every other Friday|set|XXXX-WXX-5|");
    assert_eq!(
        one("The board meets every second Thursday at 9 a.m."),
        "every second Thursday at 9 a.m.|set|XXXX-WXX-4T09|"
    );
    assert_eq!(one("every alternate week"), "every alternate week|set|P2W|");
    assert_eq!(one("every second day"), "every second day|set|P2D|");
    assert_eq!(one("it beeps every second"), "every second|set|PT1S|");
}

#[test]
fn weekly_schedules_keep_their_weekday_and_clock() {
    for (text, expected) in [
        ("every week on Tuesday at 3pm", "XXXX-WXX-2T15"),
        ("weekly on Tuesday\u{a0}at\t3pm", "XXXX-WXX-2T15"),
        ("weekly on Friday at noon", "XXXX-WXX-5T12"),
        ("each week on Monday", "XXXX-WXX-1"),
        ("once a week on Sunday", "XXXX-WXX-7"),
        ("weekly on Wednesdays", "XXXX-WXX-3"),
    ] {
        assert_eq!(one(text), format!("{text}|set|{expected}|"));
    }
    for gap in ["\n", "\r\n", "\u{2028}", " https://x.example/ "] {
        for (day, tail) in [
            ("Tuesday", "at 3pm"),
            ("Tuesdays", "at 3:30pm"),
            ("Tuesday", "14:30"),
            ("Tuesday", "3.45"),
            ("Tuesday", "nine thirty"),
            ("Tuesday", "3:30pm"),
        ] {
            let text = format!("weekly on {day}{gap}{tail}");
            let rows = found(&text, "2024-01-08T12:00");
            assert_eq!(rows[0], format!("weekly on {day}|set|XXXX-WXX-2|"), "{text:?}: {rows:?}");
            assert!(rows.iter().all(|row| !row.contains(gap)), "{text:?}: {rows:?}");
        }
        for day in ["Tuesday", "Tuesdays"] {
            let text = format!("weekly on {day} at{gap}3pm");
            assert_eq!(
                found(&text, "2024-01-08T12:00"),
                [format!("weekly on {day}|set|XXXX-WXX-2|"), "3pm|time|T15|".to_owned()]
            );
        }
    }
    for text in ["weekly\non Tuesday", "weekly on https://example.org/ Tuesday"] {
        assert_eq!(found(text, "2024-01-08T12:00"), ["weekly|set|P1W|", "Tuesday|date|XXXX-WXX-2|"]);
    }
    for (period, timex) in [("every other week", "P2W"), ("every month", "P1M"), ("daily", "P1D")] {
        let text = format!("{period} on Tuesday");
        assert_eq!(
            found(&text, "2024-01-08T12:00"),
            [format!("{period}|set|{timex}|"), "Tuesday|date|XXXX-WXX-2|".to_owned()]
        );
    }
}

#[test]
fn ranges() {
    assert_eq!(one("from 2014 to 2018"), "from 2014 to 2018|daterange|(2014-01-01,2018-01-01,P4Y)|");
    assert_eq!(one("from May to Oct 2020"), "from May to Oct 2020|daterange|(2020-05-01,2020-10-01,P5M)|");
    assert_eq!(one("between 3 and 12 of Sept"), "between 3 and 12 of Sept|daterange|(XXXX-09-03,XXXX-09-12,P9D)|");
    assert_eq!(one("5 to 6pm"), "5 to 6pm|timerange|(T17,T18,PT1H)|");
    assert_eq!(one("Monday 8-9am"), "Monday 8-9am|datetimerange|(XXXX-WXX-1T08,XXXX-WXX-1T09,PT1H)|");
    assert_eq!(one("next 3 days"), "next 3 days|daterange|(2016-11-08,2016-11-11,P3D)|");
    assert_eq!(one("within 9 months"), "within 9 months|daterange|(2016-11-07,2017-08-07,P9M)|");
    assert_eq!(one("2 weeks starting May 20th"), "2 weeks starting May 20th|daterange|(2016-05-20,2016-06-03,P2W)|");
    assert_eq!(
        one("less than 3 days starting tomorrow"),
        "less than 3 days starting tomorrow|daterange|(2016-11-08,2016-11-11,P3D)|"
    );
    assert_eq!(
        one("more than 3 days starting tomorrow"),
        "more than 3 days starting tomorrow|daterange|2016-11-11|since"
    );
    assert_eq!(
        one("at most 3 days beginning tomorrow"),
        "at most 3 days beginning tomorrow|daterange|(2016-11-08,2016-11-11,P3D)|"
    );
    assert_eq!(
        one("at least 2 weeks starting next month"),
        "at least 2 weeks starting next month|daterange|2016-12-15|since"
    );
    // A clock with no day has no end a lower head can state, and the
    // tail of a declined head is no head: the bare span keeps the words.
    assert_eq!(one("more than 30 minutes starting 5pm"), "30 minutes starting 5pm|timerange|(T17,T17:30:00,PT30M)|");
    assert_eq!(one("no less than 2 hours starting noon"), "2 hours starting noon|timerange|(T12,T14:00:00,PT2H)|");
    assert_eq!(
        one("orders no more than 3 days starting tomorrow"),
        "no more than 3 days starting tomorrow|daterange|(2016-11-08,2016-11-11,P3D)|"
    );
    assert_eq!(one("from 9 for 2.5 hrs"), "from 9 for 2.5 hrs|timerange|(T09,T11:30:00,PT2H30M)|");
    assert_eq!(one("the course will last two hours"), "two hours|duration|PT2H|");
}

#[test]
fn modifiers() {
    assert_eq!(one("before 2018"), "before 2018|daterange|2018|before");
    assert_eq!(one("since the end of 1989"), "since the end of 1989|daterange|1989|since-end");
    assert_eq!(one("around 1pm"), "around 1pm|time|T13|approx");
    assert_eq!(one("before around 2pm"), "before around 2pm|timerange|T14|before-approx");
    let about = found("July 14 about 3pm", "2016-11-07T16:12:00");
    assert!(about.len() > 1, "{about:?}");
    assert!(about.iter().all(|row| !row.ends_with("|approx")), "{about:?}");
    assert_eq!(one("today before 4pm"), "today before 4pm|datetimerange|2016-11-07T16|before");
    assert_eq!(one("2018 or later"), "2018 or later|daterange|2018|since");
    assert_eq!(one("3pm or earlier"), "3pm or earlier|timerange|T15|until");
    assert_eq!(one("3pm or earlier; appointments"), "3pm or earlier|timerange|T15|until");
    assert_eq!(one("before 3pm or earlier"), "before 3pm|timerange|T15|before");
    assert_eq!(
        found("3pm or earlier and 5pm or later", "2016-11-07T16:12:00"),
        ["3pm or earlier|timerange|T15|until", "5pm or later|timerange|T17|since"],
    );
    assert_eq!(
        found("3pm or earlier or 5pm or later", "2016-11-07T16:12:00"),
        ["3pm or earlier|timerange|T15|until", "5pm or later|timerange|T17|since"],
    );
    assert_eq!(one("3pm or earlier appointments"), "3pm or earlier|timerange|T15|until");
    assert_eq!(one("today 3pm or earlier appointments"), "today 3pm or earlier|datetimerange|2016-11-07T15|until");
    assert_eq!(one("3pm or earlier in the notes"), "3pm or earlier|timerange|T15|until");
    assert_eq!(
        found("3pm or earlier in the week", "2016-11-07T16:12:00"),
        ["3pm|time|T15|", "earlier in the week|daterange|2016-W45|"],
    );
    assert_eq!(one("today at 3pm or earlier"), "today at 3pm or earlier|datetimerange|2016-11-07T15|until");
    assert_eq!(one("at 6 or earlier"), "at 6 or earlier|timerange|T06|until");
    none("6 or earlier");
    assert_eq!(one("at 6 or later"), "at 6 or later|timerange|T06|since");
    assert_eq!(one("at 6 or later; appointments"), "at 6 or later|timerange|T06|since");
    assert_eq!(one("at 6 or later appointments"), "6|time|T06|");
    none("6 or later");
    // `now` is an instant, as a clock is, so it takes the suffix as it
    // takes `or later`.
    assert_eq!(one("now or later"), "now or later|datetimerange|PRESENT_REF|since");
    assert_eq!(one("now or earlier"), "now or earlier|datetimerange|PRESENT_REF|until");
    assert_eq!(
        found("3pm or earlier today", "2016-11-07T16:12:00"),
        ["3pm|time|T15|", "earlier today|datetimerange|2016-11-07|start"],
    );
    assert_eq!(
        found("3pm or later today", "2016-11-07T16:12:00"),
        ["3pm|time|T15|", "later today|datetimerange|2016-11-07|end"],
    );
    assert_eq!(
        found("at 6 or later today", "2016-11-07T16:12:00"),
        ["6|time|T06|", "later today|datetimerange|2016-11-07|end"],
    );
    assert_eq!(one("later this week"), "later this week|daterange|2016-W45|");
    assert_eq!(one("mid-November"), "mid-November|daterange|XXXX-11|mid");
    assert_eq!(one("late 1980s"), "late 1980s|daterange|(1980-01-01,1990-01-01,P10Y)|end");
    assert_eq!(one("in the early seventies"), "early seventies|daterange|(XX70-01-01,XX80-01-01,P10Y)|start");
    assert_eq!(one("by the late eighties"), "by the late eighties|daterange|(XX80-01-01,XX90-01-01,P10Y)|before-end");
    assert_eq!(one("mid-2015"), "mid-2015|daterange|2015|mid");
    assert_eq!(one("end of tomorrow"), "end of tomorrow|datetime|2016-11-08T23:59:59|");
}

/// A day said after `end of the day` is the day that ends (#3481), and
/// `late` before a day is its second half, as `later` is (#3479).
#[test]
fn the_end_and_the_late_part_of_a_named_day() {
    for text in ["end of the day tomorrow", "The end of the day tomorrow", "end of day tomorrow", "eod tomorrow"] {
        assert_eq!(one(text), format!("{text}|datetime|2016-11-08T23:59:59|"));
    }
    assert_eq!(one("end of the day on monday"), "end of the day on monday|datetime|XXXX-WXX-1T23:59:59|");
    assert_eq!(one("the end of the day july 20"), "the end of the day july 20|datetime|XXXX-07-20T23:59:59|");
    // A week is no day that ends: two mentions, as before.
    assert_eq!(
        found("end of the day next week", "2016-11-07T16:12:00"),
        ["end of the day|datetime|2016-11-07T23:59:59|", "next week|daterange|2016-W46|"],
    );
    // A part of the day keeps its day instead of being stranded without one.
    assert_eq!(
        found("end of the day on monday morning", "2026-07-14T00:00:00"),
        ["end of the day|datetime|2026-07-14T23:59:59|", "monday morning|datetimerange|XXXX-WXX-1TMO|"],
    );
    assert_eq!(
        found("end of the day tomorrow evening", "2026-07-14T00:00:00"),
        ["end of the day|datetime|2026-07-14T23:59:59|", "tomorrow evening|datetimerange|2026-07-15TEV|"],
    );
    assert_eq!(
        found("eod tomorrow in the morning", "2026-07-14T00:00:00"),
        ["eod|datetime|2026-07-14T23:59:59|", "tomorrow in the morning|datetimerange|2026-07-15TMO|"],
    );
    assert_eq!(
        found("end of the day on monday, morning", "2026-07-14T00:00:00"),
        ["end of the day on monday|datetime|XXXX-WXX-1T23:59:59|", "morning|timerange|TMO|"],
    );
    assert_eq!(one("late tomorrow"), "late tomorrow|datetimerange|2016-11-08|end");
    assert_eq!(one("the late monday"), "late monday|datetimerange|XXXX-WXX-1|end");
    assert_eq!(one("after late tomorrow"), "after late tomorrow|datetimerange|2016-11-08|after-end");
    // A longer period keeps its end portion.
    assert_eq!(one("late july"), "late july|daterange|XXXX-07|end");
}

#[test]
fn years_from_two_digits() {
    let t = |y, f| year_ref(&Value::Term { value: y, flags: f });
    assert_eq!(t(2016, 0), YearRef::Abs(2016));
    assert_eq!(t(18, SHORT), YearRef::Abs(2018));
    assert_eq!(t(35, SHORT), YearRef::Short(35));
    assert_eq!(t(87, SHORT), YearRef::Abs(1987));
}

#[test]
fn the_grammar_holds_the_number_rules() {
    assert!(ENGLISH_TIMES.rules().len() > ENGLISH.rules().len());
    assert_eq!(ENGLISH_TIMES.name(), "en-times");
    assert_eq!(ENGLISH_TIMES.output(CLOCK), Some(Output::Time));
    assert_eq!(ENGLISH_TIMES.output(MDAY), None);
    let names: std::collections::HashSet<_> = ENGLISH_TIMES.rules().iter().map(|r| r.name).collect();
    assert_eq!(names.len(), ENGLISH_TIMES.rules().len(), "rule names are unique");
}

/// The hyphenated cues (`no-later-than`, `later-than`) ride on the spaced
/// rules as optional glued hyphens. A rule of their own that opens on `no`
/// or `later` is tried at every such word of a document: three of them
/// cost 1.3% of the instructions of a document with no hyphenated cue.
/// The rules that open on `no` are each a phrase of its own.
#[test]
fn hyphenated_cues_add_no_rule_that_opens_on_no_or_later() {
    let opening = |first: &str| -> Vec<&str> {
        range::rules()
            .iter()
            .filter(|r| matches!(r.items.first(), Some(Item::Word { text, .. }) if *text == first))
            .map(|r| r.name)
            .collect()
    };
    assert_eq!(opening("no"), ["moded_no_less_after", "moded_no_less_before", "moded_no_later_than"]);
    assert_eq!(opening("not"), ["moded_not_less_after", "moded_not_less_before"]);
    assert_eq!(opening("later"), ["moded_later_than", "moded_later_in", "moded_later", "moded_later_in_the"]);
}

#[test]
fn clocked_schedules_link_only_selected_weekdays_in_this_parse() {
    let text = "weekly on Monday at 3pm and Thursday at 4pm";
    let mut parser = Parser::new(&ENGLISH_TIMES);
    parser.parse(text);
    let mut out = Vec::new();
    parser.select(text, Output::Time, &mut out);
    let [first, second] = out.as_slice() else { panic!("{out:?}") };
    let pair = [*first, *second];
    for m in pair {
        let node = &parser.chart().nodes[m.node as usize];
        let lexemes = &parser.lexed().lexemes[node.start as usize..node.end as usize];
        assert_eq!((m.start, m.end), (lexemes[0].start, lexemes.last().unwrap().end));
        assert!(matches!(parser.times().get(&m.value), Some(TimeValue::Set(_))));
    }
    // Appending another selection cannot connect its first mention to a
    // previous output buffer or change the original matched nodes.
    parser.select(text, Output::Time, &mut out);
    assert_eq!(&out[..2], &pair);
    assert_eq!(&out[2..], &pair);
    assert!(matches!(
        parser.times().get(&parser.chart().nodes[pair[1].node as usize].value),
        Some(TimeValue::Point { .. })
    ));
    let unrelated = "Thursday and Saturday";
    parser.parse(unrelated);
    parser.select(unrelated, Output::Time, &mut out);
    assert_eq!(out.len(), 6);
    assert!(out[4..].iter().all(|m| matches!(parser.times().get(&m.value), Some(TimeValue::Point { .. }))));
}

#[test]
fn clocked_schedules_end_at_a_qualified_weekday() {
    assert_eq!(
        found("every Monday at 3pm and next Thursday and Friday", "2026-07-14T00:00"),
        ["every Monday at 3pm|set|XXXX-WXX-1T15|", "next Thursday|date|2026-07-23|", "Friday|date|XXXX-WXX-5|"]
    );
    for gap in ["\n", " https://example.org/ "] {
        let text = format!("every Monday at 3pm and Thursday{gap}morning");
        let rows = found(&text, "2026-07-14T00:00");
        assert!(rows.iter().all(|row| !row.contains("|set|") || !row.contains(gap)), "{rows:?}");
    }
}

/// `around` between a day and a clock: Recognizers-Text reads a plain
/// datetime there, so the document grammar does; the query grammar keeps
/// approx on the named grain, as `circa` does. `at` names the same instant.
#[test]
fn around_a_day_and_a_clock_is_plain_in_documents_and_approx_in_queries() {
    let at = "2016-11-07T16:12:00";
    let doc = |text| found(text, at);
    let query = |text| found_in(&ENGLISH_QUERY_TIMES, text, at);
    let cases = [
        ("tonight around 7", "tonight around 7|datetime|2016-11-07T19"),
        ("tonight around 8:30pm", "tonight around 8:30pm|datetime|2016-11-07T20:30"),
        ("tonight around 8pm", "tonight around 8pm|datetime|2016-11-07T20"),
        ("July 14 around 3:30", "July 14 around 3:30|datetime|XXXX-07-14T03:30"),
        ("July 14, around 3pm", "July 14, around 3pm|datetime|XXXX-07-14T15"),
        ("July 14 around 3", "July 14 around 3|datetime|XXXX-07-14T03"),
        ("July 14, around 3", "July 14, around 3|datetime|XXXX-07-14T03"),
    ];
    for (text, want) in cases {
        assert_eq!(doc(text), [format!("{want}|")], "{text}");
        assert_eq!(query(text), [format!("{want}|approx")], "{text}");
    }
    let body = |row: &str| row.split_once('|').unwrap().1.to_owned();
    let [around] = query("July 14 around 3pm").try_into().unwrap();
    let [circa] = query("July 14 circa 3pm").try_into().unwrap();
    let [plain] = query("July 14 at 3pm").try_into().unwrap();
    assert_eq!(body(&around), body(&circa));
    assert_eq!(body(&plain), body(&around).trim_end_matches("approx"));
    // A line break keeps the day and a bare hour apart.
    assert_eq!(query("July 14\naround 3"), ["July 14|date|XXXX-07-14|"]);
    assert_eq!(ENGLISH_QUERY_TIMES.name(), "en-query-times");
    assert_eq!(ENGLISH_QUERY_TIMES.rules().len(), ENGLISH_TIMES.rules().len());
}

/// `3pm or earlier tomorrow` keeps the upper bound and the day. A possessive
/// on `tomorrow` does not take `earlier`, including a curly or fullwidth
/// apostrophe and an `s` with a combining mark.
#[test]
fn or_earlier_keeps_tomorrow_and_ignores_a_possessive() {
    let at = "2016-11-07T16:12:00";
    let bound_and_day = ["3pm or earlier|timerange|T15|until", "tomorrow|date|2016-11-08|"];
    assert_eq!(found("3pm or earlier tomorrow", at), bound_and_day);
    assert_eq!(found("earlier tomorrow", at), ["earlier tomorrow|datetimerange|2016-11-08|start"]);
    assert_eq!(found("6 or earlier tomorrow", at), ["earlier tomorrow|datetimerange|2016-11-08|start"]);
    assert_eq!(
        found("at 6 or earlier tomorrow", at),
        ["at 6 or earlier|timerange|T06|until", "tomorrow|date|2016-11-08|"],
    );
    assert_eq!(
        found("now or earlier tomorrow", at),
        ["now or earlier|datetimerange|PRESENT_REF|until", "tomorrow|date|2016-11-08|"],
    );
    assert_eq!(
        found("15:00 or earlier tomorrow", at),
        ["15:00 or earlier|timerange|T15:00|until", "tomorrow|date|2016-11-08|"],
    );
    assert_eq!(
        found("noon or earlier tomorrow", at),
        ["noon or earlier|timerange|T12|until", "tomorrow|date|2016-11-08|"],
    );
    assert_eq!(
        found("3 p.m. or earlier tomorrow", at),
        ["3 p.m. or earlier|timerange|T15|until", "tomorrow|date|2016-11-08|"],
    );
    assert_eq!(
        found("3 o'clock or earlier tomorrow", at),
        ["3 o'clock or earlier|timerange|T03|until", "tomorrow|date|2016-11-08|"],
    );
    for mark in ["'", "\u{2019}", "\u{2018}", "\u{FF07}"] {
        let text = format!("3pm or earlier tomorrow{mark}s notes");
        assert_eq!(found(&text, at), bound_and_day, "{text}");
        let bare = format!("earlier tomorrow{mark}s notes");
        assert_eq!(found(&bare, at), ["tomorrow|date|2016-11-08|"], "{bare}");
    }
    assert_eq!(found("3pm or earlier tomorrow'\u{0301}s notes", at), bound_and_day);
    assert_eq!(found("earlier tomorrow'\u{0301}s notes", at), ["tomorrow|date|2016-11-08|"]);
    assert_eq!(found("3pm or earlier than 5pm", at), ["3pm|time|T15|", "earlier than 5pm|timerange|T17|before"],);
    assert_eq!(found("earlier today", at), ["earlier today|datetimerange|2016-11-07|start"]);
    assert_eq!(found("earlier this week", at), ["earlier this week|daterange|2016-W45|"]);
    assert_eq!(found("earlier in the week", at), ["earlier in the week|daterange|2016-W45|"]);
    assert_eq!(found("3pm or earlier this week", at), ["3pm|time|T15|", "earlier this week|daterange|2016-W45|"],);
    assert_eq!(found("3pm or earlier notes", at), ["3pm or earlier|timerange|T15|until"]);
    assert_eq!(found("cafe\u{0301} 3pm or earlier notes", at), ["3pm or earlier|timerange|T15|until"]);
    assert_eq!(found("3pm or earlier 5pm", at), ["3pm or earlier|timerange|T15|until", "5pm|time|T17|"],);
    assert_eq!(found("3pm or earlier Friday", at), ["3pm or earlier|timerange|T15|until", "Friday|date|XXXX-WXX-5|"],);
    assert_eq!(found("3pm or earlier 2 hours", at), ["3pm or earlier|timerange|T15|until", "2 hours|duration|PT2H|"],);
    assert_eq!(found("Friday 3pm or earlier", at), ["Friday 3pm or earlier|datetimerange|XXXX-WXX-5T15|until"],);
}

/// A bound before `or earlier` gives `earlier` up only to a whole phrase
/// it starts (`earlier this week`), never to a longer reading of the day
/// after it (`earlier Tuesday`) or to a head word with nothing after it
/// (`earlier than expected`).
#[test]
fn or_earlier_yields_only_to_a_whole_earlier_phrase() {
    let at = "2016-11-07T16:12:00";
    for (text, day) in [
        ("3pm or earlier Tuesday", "Tuesday|date|XXXX-WXX-2|"),
        ("3pm or earlier Wednesday", "Wednesday|date|XXXX-WXX-3|"),
        ("3pm or earlier September", "September|daterange|XXXX-09|"),
    ] {
        assert_eq!(found(text, at), ["3pm or earlier|timerange|T15|until", day], "{text}");
    }
    assert_eq!(
        found("15:00 or earlier Wednesday", at),
        ["15:00 or earlier|timerange|T15:00|until", "Wednesday|date|XXXX-WXX-3|"],
    );
    assert_eq!(found("6 or earlier Tuesday", at), ["earlier Tuesday|datetimerange|XXXX-WXX-2|start"]);
    for text in ["3pm or earlier than expected", "3pm or earlier this notes", "3pm or earlier next time"] {
        assert_eq!(found(text, at), ["3pm or earlier|timerange|T15|until"], "{text}");
    }
    assert_eq!(
        found("3pm or earlier this morning", at),
        ["3pm or earlier|timerange|T15|until", "this morning|datetimerange|2016-11-07TMO|"],
    );
    // The bound yields to `yesterday`, `last` and a glued `-than` as it does to
    // `today`, `this` and `than`; a plural unit starts no such phrase, and
    // `6ish` is a bound clock like `6pm`.
    for (text, phrase) in [
        ("3pm or earlier yesterday", "earlier yesterday|datetimerange|2016-11-06|start"),
        ("3pm or earlier last week", "earlier last week|daterange|2016-W44|start"),
        ("3pm or earlier-than 5pm", "earlier-than 5pm|timerange|T17|before"),
    ] {
        assert_eq!(found(text, at), ["3pm|time|T15|", phrase], "{text}");
    }
    for text in ["3pm or earlier this weeks", "3pm or earlier in the weeks"] {
        assert_eq!(found(text, at), ["3pm or earlier|timerange|T15|until"], "{text}");
    }
    assert_eq!(
        found("6ish or earlier Wednesday", at),
        ["6ish or earlier|timerange|T06|until", "Wednesday|date|XXXX-WXX-3|"],
    );
    // `earlier than` yields only to a point it can read from the next word.
    assert_eq!(found("3pm or earlier than five pm", at), ["3pm or earlier|timerange|T15|until", "five pm|time|T17|"],);
    assert_eq!(
        found("3pm or earlier than Easter", at),
        ["3pm|time|T15|", "earlier than Easter|daterange|XXXX-03-27|before"],
    );
    assert_eq!(
        found("3pm or earlier next Wednesday", at),
        ["3pm|time|T15|", "earlier next Wednesday|datetimerange|2016-11-16|start"],
    );
}
