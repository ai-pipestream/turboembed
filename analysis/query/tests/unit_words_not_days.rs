//! A unit word is never a day of the month. `seconds`, `segundos` and
//! `tweeden` are plurals, and a plural ordinal is a unit or a denominator,
//! never a position; `a second` is a length. Real ordinals (`the second of
//! august`, `2nd of august`, `el segundo de agosto`, `de tweede augustus`)
//! still name a day.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

use QueryComparisonOp::{Eq, Gt, Gte, Lt, Lte, Range};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn at(s: &str) -> Option<i64> {
    Some(local(s))
}

/// A time of day as the seconds after midnight its bounds carry.
fn tod(s: &str) -> Option<i64> {
    Some(local(&format!("1970-01-01T{s}")))
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each filter of `query` as its surface, comparison and bounds, with the
/// free text left over.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                return (format!("{} (not temporal)", filter.surface), filter.comparison, None, None);
            };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

struct Want {
    query: &'static str,
    filters: Vec<(&'static str, QueryComparisonOp, Option<i64>, Option<i64>)>,
    free: &'static str,
}

fn want(
    query: &'static str,
    filters: Vec<(&'static str, QueryComparisonOp, Option<i64>, Option<i64>)>,
    free: &'static str,
) -> Want {
    Want { query, filters, free }
}

/// Each query gives the filters and free text wanted in every profile named.
fn check(languages: &[&str], wants: &[Want]) {
    let mut failures = Vec::new();
    for language in languages {
        let analyzer = analyzer(language);
        for w in wants {
            let filters = w.filters.iter().map(|&(s, op, a, b)| (s.to_owned(), op, a, b)).collect();
            let want = (filters, w.free.to_owned());
            let got = rows(&analyzer, w.query);
            if got != want {
                failures.push(format!("{language} {:?}:\n   got {got:?}\n  want {want:?}", w.query));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_counted_second_moves_the_clock() {
    let moved = |q: &'static str| want(q, vec![(q, Range, tod("17:00:02"), tod("17:00:03"))], "");
    check(
        &["en", "es"],
        &[
            moved("2 seconds after 5pm"),
            moved("2 second after 5pm"),
            moved("2 secs after 5pm"),
            moved("2 sec after 5pm"),
            moved("2 Seconds After 5pm"),
            want("2 seconds before 5pm", vec![("2 seconds before 5pm", Range, tod("16:59:58"), tod("16:59:59"))], ""),
        ],
    );
}

#[test]
fn a_plural_ordinal_is_no_day() {
    // The unit word is left as free text and the rest is the bound.
    let after =
        |q: &'static str, word: &'static str| want(q, vec![(&q[word.len() + 1..], Gt, tod("17:00:00"), None)], word);
    check(
        &["en", "es"],
        &[
            after("seconds after 5pm", "seconds"),
            after("Seconds after 5pm", "Seconds"),
            after("seconds after 17:00", "seconds"),
            want("seconds before 5pm", vec![("before 5pm", Lt, None, tod("17:00:00"))], "seconds"),
            want("seconds\nafter 5pm", vec![("after 5pm", Gt, tod("17:00:00"), None)], "seconds"),
        ],
    );
    check(&["nl"], &[want("tweeden na 17:00", vec![("na 17:00", Gt, tod("17:00:00"), None)], "tweeden")]);
    check(
        &["es"],
        &[want(
            "segundos de agosto",
            vec![("agosto", Range, at("2026-08-01T00:00"), at("2026-09-01T00:00"))],
            "segundos",
        )],
    );
    check(
        &["en"],
        &[
            want(
                "seconds of august",
                vec![("august", Range, at("2026-08-01T00:00"), at("2026-09-01T00:00"))],
                "seconds",
            ),
            want(
                "the seconds week of august",
                vec![("august", Range, at("2026-08-01T00:00"), at("2026-09-01T00:00"))],
                "seconds week",
            ),
        ],
    );
}

#[test]
fn a_second_after_an_article_is_no_day() {
    check(
        &["en", "es"],
        &[
            want("a second after 5pm", vec![("after 5pm", Gt, tod("17:00:00"), None)], "second"),
            want("a second before 5pm", vec![("before 5pm", Lt, None, tod("17:00:00"))], "second"),
            want("A second after 5pm", vec![("after 5pm", Gt, tod("17:00:00"), None)], "second"),
            want("a-second after 5pm", vec![("after 5pm", Gt, tod("17:00:00"), None)], "second"),
        ],
    );
}

/// Only the lone word `second` after `a` is a length: a longer ordinal,
/// another ordinal after an article, or `a second` before `day`, still
/// names its day.
#[test]
fn an_ordinal_after_an_article_keeps_its_day_unless_it_is_a_lone_second() {
    let day = |q: &'static str, surface: &'static str, from: &'static str, to: &'static str| {
        want(q, vec![(surface, Range, at(from), at(to))], "")
    };
    check(
        &["en", "es"],
        &[
            day("a twenty-second of august", "twenty-second of august", "2026-08-22T00:00", "2026-08-23T00:00"),
            day("a twenty second of august", "twenty second of august", "2026-08-22T00:00", "2026-08-23T00:00"),
            day("a twenty-first of august", "twenty-first of august", "2026-08-21T00:00", "2026-08-22T00:00"),
            day("a twenty first of august", "twenty first of august", "2026-08-21T00:00", "2026-08-22T00:00"),
            day("a thirty-first of august", "thirty-first of august", "2026-08-31T00:00", "2026-09-01T00:00"),
            day("a twenty-third of may", "twenty-third of may", "2027-05-23T00:00", "2027-05-24T00:00"),
            day("a fourth of july", "fourth of july", "2027-07-04T00:00", "2027-07-05T00:00"),
            day("a second day of august", "second day of august", "2026-08-02T00:00", "2026-08-03T00:00"),
            day("A second Day of August", "second Day of August", "2026-08-02T00:00", "2026-08-03T00:00"),
            day("a-second day of august", "second day of august", "2026-08-02T00:00", "2026-08-03T00:00"),
            day("a second day of the month", "second day of the month", "2026-07-02T00:00", "2026-07-03T00:00"),
            day("a second day of next month", "second day of next month", "2026-08-02T00:00", "2026-08-03T00:00"),
        ],
    );
    check(
        &["en"],
        &[
            day("on a twenty-second of august", "twenty-second of august", "2026-08-22T00:00", "2026-08-23T00:00"),
            day("an eighth of may", "eighth of may", "2027-05-08T00:00", "2027-05-09T00:00"),
            day("on a second day of august", "second day of august", "2026-08-02T00:00", "2026-08-03T00:00"),
        ],
    );
}

/// `a` that ends one paragraph is no article of the `second` opening the
/// next, so that ordinal keeps its day. One line break stays inside the
/// phrase, as it does in a grammar mention.
#[test]
fn an_article_in_the_paragraph_before_leaves_the_day() {
    let aug2 = |q: &'static str, free: &'static str| {
        want(q, vec![("second of august", Range, at("2026-08-02T00:00"), at("2026-08-03T00:00"))], free)
    };
    check(&["en", "es"], &[aug2("a\n\nsecond of august", ""), aug2("a\n\n  second of august", "")]);
    check(
        &["en"],
        &[
            aug2("see a\n\nsecond of august", "see"),
            want(
                "a\nsecond of august",
                vec![("august", Range, at("2026-08-01T00:00"), at("2026-09-01T00:00"))],
                "second",
            ),
        ],
    );
}

/// The grammar moves no clock by a fractional second, so the whole phrase
/// stays free text, in every spelling of the unit, as `1.5 seconds ago`
/// does. A clock length of whole seconds still moves the clock, while a
/// compared length, a day length before a clock with no date, and a
/// length a sentence break ends read apart from the clock.
#[test]
fn a_fractional_second_before_a_clock_is_free_text() {
    let free = |q: &'static str, free: &'static str| want(q, vec![], free);
    check(
        &["en"],
        &[
            free("1.5 seconds after 5pm", "1.5 seconds 5pm"),
            free("1.5 seconds before 5pm", "1.5 seconds 5pm"),
            free("0.5 seconds after 17:00", "0.5 seconds 17 00"),
            free("2.5 secs after noon", "2.5 secs noon"),
            free("1.5 sec after 5pm", "1.5 sec 5pm"),
            free("half a second after 5pm", "half second 5pm"),
        ],
    );
    check(
        &["es"],
        &[
            free("1.5 seconds after 5pm", "1.5 seconds after 5pm"),
            free("1,5 segundos antes de las 5", "1,5 segundos 5"),
        ],
    );
    check(
        &["nl"],
        &[
            free("1,5 seconde na 17:00", "1,5 seconde 17 00"),
            want(
                "minder dan 1,5 seconde na 17:00",
                vec![("minder dan 1,5 seconde", Lt, None, None), ("na 17:00", Gt, tod("17:00:00"), None)],
                "",
            ),
            want(
                "minder dan 1,5 seconde voor 17:00",
                vec![("minder dan 1,5 seconde", Lt, None, None), ("voor 17:00", Lt, None, tod("17:00:00"))],
                "",
            ),
            want(
                "> 1,5 seconde voor 17:00",
                vec![("> 1,5 seconde", Gt, None, None), ("voor 17:00", Lt, None, tod("17:00:00"))],
                "",
            ),
        ],
    );
    // A Dutch or Spanish limit or bound word that no comparison rule reads
    // still keeps the length apart from the clock, as on main.
    let voor = |q: &'static str, free: &'static str| {
        want(q, vec![("1,5 seconde", Eq, None, None), ("voor 17:00", Lt, None, tod("17:00:00"))], free)
    };
    check(
        &["nl"],
        &[
            voor("maximaal 1,5 seconde voor 17:00", "maximaal"),
            voor("hooguit 1,5 seconde voor 17:00", "hooguit"),
            voor("ten minste 1,5 seconde voor 17:00", "ten minste"),
            voor("op zijn minst 1,5 seconde voor 17:00", "minst"),
            voor("tot 1,5 seconde voor 17:00", ""),
            voor("uiterlijk 1,5 seconde voor 17:00", "uiterlijk"),
            want(
                "minstens 1,5 seconde na 17:00",
                vec![("1,5 seconde", Eq, None, None), ("na 17:00", Gt, tod("17:00:00"), None)],
                "minstens",
            ),
        ],
    );
    let antes = |q: &'static str, free: &'static str| {
        want(q, vec![("1,5 segundos", Eq, None, None), ("antes de las 17:00", Lt, None, tod("17:00:00"))], free)
    };
    check(
        &["es"],
        &[
            antes("como mucho 1,5 segundos antes de las 17:00", ""),
            antes("a lo sumo 1,5 segundos antes de las 17:00", "sumo"),
        ],
    );
    check(
        &["en", "es", "nl"],
        &[
            want("2 seconds after 5pm", vec![("2 seconds after 5pm", Range, tod("17:00:02"), tod("17:00:03"))], ""),
            want("1.5 minutes after 5pm", vec![("1.5 minutes after 5pm", Range, tod("17:01:30"), tod("17:02:30"))], ""),
            want(
                "1.5 days after 5pm",
                vec![("1.5 days", Eq, None, None), ("after 5pm", Gt, tod("17:00:00"), None)],
                "",
            ),
            want(
                "1.5 seconds. After 5pm",
                vec![("1.5 seconds", Eq, None, None), ("After 5pm", Gt, tod("17:00:00"), None)],
                "",
            ),
            want(
                "less than 1.5 seconds after 5pm",
                vec![("less than 1.5 seconds", Lt, None, None), ("after 5pm", Gt, tod("17:00:00"), None)],
                "",
            ),
            want(
                "less than 1.5 seconds before 5pm",
                vec![("less than 1.5 seconds", Lt, None, None), ("before 5pm", Lt, None, tod("17:00:00"))],
                "",
            ),
            want(
                "at least 1.5 secs after 5pm",
                vec![("at least 1.5 secs", Gte, None, None), ("after 5pm", Gt, tod("17:00:00"), None)],
                "",
            ),
            want(
                "until 1.5 secs before 5pm",
                vec![("until 1.5 secs", Lt, None, None), ("before 5pm", Lt, None, tod("17:00:00"))],
                "",
            ),
            want(
                "menos de 1,5 segundos antes de las 5",
                vec![("menos de 1,5 segundos", Lt, None, None), ("antes de las 5", Lt, None, tod("05:00:00"))],
                "",
            ),
            want(
                "al menos 1,5 segundos antes de las 5",
                vec![("al menos 1,5 segundos", Gte, None, None), ("antes de las 5", Lt, None, tod("05:00:00"))],
                "",
            ),
            want(
                "hasta 1,5 segundos antes de las 5",
                vec![("hasta 1,5 segundos", Lt, None, None), ("antes de las 5", Lt, None, tod("05:00:00"))],
                "",
            ),
            // A comparison sign compares the length as a cue word does.
            want(
                "> 1.5 secs before 5pm",
                vec![("> 1.5 secs", Gt, None, None), ("before 5pm", Lt, None, tod("17:00:00"))],
                "",
            ),
            want(
                ">1.5 seconds after 5pm",
                vec![(">1.5 seconds", Gt, None, None), ("after 5pm", Gt, tod("17:00:00"), None)],
                "",
            ),
            want(
                "<= 0.5 secs after 17:00",
                vec![("<= 0.5 secs", Lte, None, None), ("after 17:00", Gt, tod("17:00:00"), None)],
                "",
            ),
            want(
                "\u{2265} 1/2 secs before noon",
                vec![("\u{2265} 1/2 secs", Gte, None, None), ("before noon", Lt, None, tod("12:00:00"))],
                "",
            ),
            want(
                "< half a second before 5pm",
                vec![("< half a second", Lt, None, None), ("before 5pm", Lt, None, tod("17:00:00"))],
                "",
            ),
            want(
                "> 1,5 segundos antes de las 5",
                vec![("> 1,5 segundos", Gt, None, None), ("antes de las 5", Lt, None, tod("05:00:00"))],
                "",
            ),
        ],
    );
    // An equality or inequality sign states the length as a value, apart
    // from the clock, as on main. Main reads no inequality, so `!=` and
    // `<>` keep its plain length.
    let stated = |q: &'static str, length: &'static str| {
        want(q, vec![(length, Eq, None, None), ("after 5pm", Gt, tod("17:00:00"), None)], "")
    };
    check(
        &["en", "es", "nl"],
        &[
            stated("= 1.5 secs after 5pm", "1.5 secs"),
            stated("== 1.5 secs after 5pm", "1.5 secs"),
            stated("=== 1.5 secs after 5pm", "1.5 secs"),
            stated("!= 1.5 secs after 5pm", "1.5 secs"),
            stated("!==1.5 secs after 5pm", "1.5 secs"),
            stated("\u{2260} 1.5 secs after 5pm", "1.5 secs"),
            stated("<> 1.5 secs after 5pm", "1.5 secs"),
            stated("=< 1.5 secs after 5pm", "1.5 secs"),
            stated("=> 1.5 secs after 5pm", "1.5 secs"),
            stated("\u{ff1d} 1.5 secs after 5pm", "1.5 secs"),
            stated("\u{ff1d}1.5 secs after 5pm", "1.5 secs"),
            stated("\u{2261} 1.5 secs after 5pm", "1.5 secs"),
            stated("\u{2262} 1.5 secs after 5pm", "1.5 secs"),
            stated("\u{ff01}\u{ff1d} 1.5 secs after 5pm", "1.5 secs"),
            stated("\u{ff1c} 1.5 secs after 5pm", "1.5 secs"),
            stated("\u{ff1e} 1/2 secs after 5pm", "1/2 secs"),
            stated("\u{2266} 0.5 secs after 5pm", "0.5 secs"),
            want(
                "=1.5 seconds before 5pm",
                vec![("1.5 seconds", Eq, None, None), ("before 5pm", Lt, None, tod("17:00:00"))],
                "",
            ),
        ],
    );
    // An equality word states the length as an equals sign does, and an
    // exactness word after either on one line only stresses it.
    let worded = |q: &'static str, free: &'static str| {
        want(q, vec![("1.5 secs", Eq, None, None), ("after 5pm", Gt, tod("17:00:00"), None)], free)
    };
    check(
        &["en", "es", "nl"],
        &[
            worded("equals 1.5 secs after 5pm", "equals"),
            worded("= exactly 1.5 secs after 5pm", "exactly"),
            worded("== exactly 1.5 secs after 5pm", "exactly"),
            worded("equals exactly 1.5 secs after 5pm", "equals exactly"),
            worded("= precisely 1.5 secs after 5pm", "precisely"),
            want(
                "= exactly 1.5 secs before 5pm",
                vec![("1.5 secs", Eq, None, None), ("before 5pm", Lt, None, tod("17:00:00"))],
                "exactly",
            ),
        ],
    );
    check(
        &["en"],
        &[worded("equal to 1.5 secs after 5pm", "equal"), worded("is equal to 1.5 secs after 5pm", "equal")],
    );
    check(
        &["es"],
        &[
            antes("igual a 1,5 segundos antes de las 17:00", "igual"),
            antes("es igual a 1,5 segundos antes de las 17:00", "igual"),
            antes("= exactamente 1,5 segundos antes de las 17:00", "exactamente"),
        ],
    );
    check(
        &["nl"],
        &[
            voor("gelijk aan 1,5 seconde voor 17:00", "gelijk"),
            voor("is gelijk aan 1,5 seconde voor 17:00", "gelijk"),
            voor("= precies 1,5 seconde voor 17:00", "precies"),
        ],
    );
    // Anything else before the length leaves it uncompared: a sign or a
    // word on the line before or past punctuation, an approximation (as
    // `about`, also after a sign), an exactness word alone, a plain verb,
    // an arrow, a quote marker opening a line, a markup tag.
    check(&["es"], &[free("hasta\n\n1,5 segundos antes de las 17:00", "1,5 segundos 17 00")]);
    check(
        &["nl"],
        &[
            free("ten\nminste 1,5 seconde voor 17:00", "ten minste 1,5 seconde 17 00"),
            free("minstens. 1,5 seconde voor 17:00", "minstens 1,5 seconde 17 00"),
        ],
    );
    check(
        &["en"],
        &[
            free("equals\n\n1.5 secs after 5pm", "equals 1.5 secs 5pm"),
            free("equals. 1.5 secs after 5pm", "equals 1.5 secs 5pm"),
            free("equals, 1.5 secs after 5pm", "equals 1.5 secs 5pm"),
            free("equal. to 1.5 secs after 5pm", "equal 1.5 secs 5pm"),
            free("= exactly, 1.5 secs after 5pm", "exactly 1.5 secs 5pm"),
            free("by. 1.5 secs after 5pm", "1.5 secs 5pm"),
            free("until\n1.5 secs after 5pm", "1.5 secs 5pm"),
            free("until\n\n1.5 secs after 5pm", "1.5 secs 5pm"),
            free("at least\n\n1.5 secs after 5pm", "least 1.5 secs 5pm"),
            free("exactly 1.5 secs after 5pm", "exactly 1.5 secs 5pm"),
            free("= exactly\n\n1.5 secs after 5pm", "exactly 1.5 secs 5pm"),
            free("=\nexactly 1.5 secs after 5pm", "exactly 1.5 secs 5pm"),
            free("= about 1.5 secs after 5pm", "1.5 secs 5pm"),
            free("is 1.5 secs after 5pm", "1.5 secs 5pm"),
            free("=\n\n1.5 secs after 5pm", "1.5 secs 5pm"),
            free("!=\n1.5 secs after 5pm", "1.5 secs 5pm"),
            free("~ 1.5 secs after 5pm", "1.5 secs 5pm"),
            free("about 1.5 secs after 5pm", "1.5 secs 5pm"),
            free("-> 1.5 secs after 5pm", "1.5 secs 5pm"),
            free(">> 1.5 secs after 5pm", "1.5 secs 5pm"),
            free("quote\n> 1.5 secs after 5pm", "quote 1.5 secs 5pm"),
            free("<b>1.5 secs after 5pm", "b 1.5 secs 5pm"),
        ],
    );
}

/// A length that ends a range of lengths is a value of its own, as on
/// main: `between`, `entre`, `tussen` open the range, and `to` or
/// Spanish `a` after an amount links its two ends. Joined parts move no
/// clock even when whole (`1 sec and 2 minutes after 5pm`), so they read
/// apart too. A part after a sentence stop stands alone. A length the
/// profile does not read moves nothing, and the clock keeps its bound.
#[test]
fn a_range_a_join_or_an_unread_length_keeps_the_clock() {
    let len = |text: &'static str| (text, Eq, None, None);
    let before = |text: &'static str| (text, Lt, None, tod("17:00:00"));
    let after = ("after 5pm", Gt, tod("17:00:00"), None);
    check(
        &["en"],
        &[
            want("between 0.5 secs and 1.5 secs after 5pm", vec![len("0.5 secs"), len("1.5 secs"), after], ""),
            want(
                "from 0.5 secs to 1.5 secs after 5pm",
                vec![("from 0.5 secs", Gte, None, None), len("1.5 secs"), after],
                "",
            ),
            want("0.5 secs to 1.5 secs before 5pm", vec![len("0.5 secs"), len("1.5 secs"), before("before 5pm")], ""),
            want("0.5 sec and 1.5 minutes after 5pm", vec![len("0.5 sec"), len("1.5 minutes"), after], ""),
            want("1 minute and 0.5 secs before 5pm", vec![len("1 minute and 0.5 secs"), before("before 5pm")], ""),
            want("between 0.5 secs and. 1.5 secs after 5pm", vec![len("0.5 secs")], "1.5 secs 5pm"),
            want(
                "from 0.5 sec and 1.5 secs after 5pm",
                vec![("from 0.5 sec", Gte, None, None), len("1.5 secs"), after],
                "",
            ),
            want("1 minute 1,5 seconde after 5pm", vec![len("1 minute"), after], "1,5 seconde"),
            want("1,5 seconde after 5pm", vec![after], "1,5 seconde"),
            want("within 1.5 secs after 5pm", vec![after], "within 1.5 secs"),
        ],
    );
    let antes = before("antes de las 17:00");
    check(
        &["es"],
        &[
            want("de 0,5 seg a 1,5 seg antes de las 17:00", vec![len("0,5 seg"), len("1,5 seg"), antes], ""),
            want("0,5 seg y 1,5 seg antes de las 17:00", vec![len("0,5 seg"), len("1,5 seg"), antes], ""),
            want(
                "entre 0,5 seg y 1,5 seg después de las 5",
                vec![len("0,5 seg"), len("1,5 seg"), ("después de las 5", Gt, tod("05:00:00"), None)],
                "",
            ),
        ],
    );
    let na = ("na 17:00", Gt, tod("17:00:00"), None);
    check(
        &["nl"],
        &[
            want(
                "tussen 0,5 seconde en 1,5 seconde na 17:00",
                vec![len("0,5 seconde"), len("1,5 seconde"), na],
                "tussen",
            ),
            want("1 minuut en 0,5 seconde na 17:00", vec![len("1 minuut en 0,5 seconde"), na], ""),
        ],
    );
}

#[test]
fn a_real_ordinal_still_names_a_day() {
    let aug2 = |q: &'static str| want(q, vec![(q, Range, at("2026-08-02T00:00"), at("2026-08-03T00:00"))], "");
    check(
        &["en", "es", "nl"],
        &[
            aug2("the second of august"),
            aug2("second of august"),
            aug2("august second"),
            aug2("2nd of august"),
            aug2("august 2nd"),
            want(
                "the second monday of may",
                vec![("the second monday of may", Range, at("2027-05-10T00:00"), at("2027-05-11T00:00"))],
                "",
            ),
            want(
                "the second week of august",
                vec![("the second week of august", Range, at("2026-08-10T00:00"), at("2026-08-17T00:00"))],
                "",
            ),
            want(
                "the second at 5pm",
                vec![("the second at 5pm", Range, at("2026-08-02T17:00"), at("2026-08-02T18:00"))],
                "",
            ),
            want("the second after 5pm", vec![("the second after 5pm", Gt, at("2026-08-02T17:00"), None)], ""),
        ],
    );
    check(
        &["es"],
        &[
            want(
                "el segundo de agosto",
                vec![("segundo de agosto", Range, at("2026-08-02T00:00"), at("2026-08-03T00:00"))],
                "",
            ),
            want(
                "el segundo día de agosto",
                vec![("segundo día de agosto", Range, at("2026-08-02T00:00"), at("2026-08-03T00:00"))],
                "",
            ),
        ],
    );
    check(
        &["nl"],
        &[want(
            "de tweede augustus",
            vec![("tweede augustus", Range, at("2026-08-02T00:00"), at("2026-08-03T00:00"))],
            "",
        )],
    );
}
