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

/// `a second` before or after a point is the one-second move (#4059);
/// elsewhere it stays an ordinal and names no filter.
#[test]
fn a_second_before_a_point_is_a_move() {
    let after = |q: &'static str| want(q, vec![(q, Range, tod("17:00:01"), tod("17:00:02"))], "");
    check(
        &["en", "es"],
        &[
            after("a second after 5pm"),
            after("A second after 5pm"),
            after("a-second after 5pm"),
            want("a second before 5pm", vec![("a second before 5pm", Range, tod("16:59:59"), tod("17:00:00"))], ""),
            want("a second opinion", vec![], "second opinion"),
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

/// `free` with each number masked, so a length and its whole twin leave
/// the same free text.
fn masked(free: &str) -> String {
    let mut out = String::new();
    let mut chars = free.chars().peekable();
    while let Some(c) = chars.next() {
        if !c.is_ascii_digit() {
            out.push(c);
            continue;
        }
        while chars.peek().is_some_and(|&d| d.is_ascii_digit() || matches!(d, '.' | ',' | '/')) {
            chars.next();
        }
        out.push('#');
    }
    out
}

/// Each query reads as its twin, the query with `from` written `to`, in
/// every profile named: the same comparisons and bounds, and the same
/// free text once numbers are masked. Each twin is a whole length that
/// lands in the same second, so the pair names one second.
fn check_twins(languages: &[&str], twins: &[(&str, &str, &str)]) {
    let mut failures = Vec::new();
    for language in languages {
        let analyzer = analyzer(language);
        let shape = |query: &str| {
            let (filters, free) = rows(&analyzer, query);
            (filters.into_iter().map(|(_, op, a, b)| (op, a, b)).collect::<Vec<_>>(), masked(&free))
        };
        for &(query, from, to) in twins {
            let twin = query.replacen(from, to, 1);
            let (got, read) = (shape(query), shape(&twin));
            if got != read || got.0.is_empty() {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  twin {twin:?} {read:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The grammar moves a clock by a fraction of a second to the second that
/// holds the moved instant, so a fraction before a clock reads as the
/// whole length that lands in the same second, in every spelling of the
/// unit: `1.5 seconds after 5pm` is 17:00:01, as `1 seconds after 5pm`
/// is, and `1.5 seconds before 5pm` is 16:59:58, as `2 seconds before
/// 5pm` is. A compared length, a day length before a clock with no date,
/// and a length a sentence break ends read apart from the clock, as whole
/// ones do; a strict upper head reads a window, which has no end inside a
/// second, so it keeps the length apart from the clock.
#[test]
fn a_fractional_second_before_a_clock_reads_as_its_whole_twin() {
    check_twins(
        &["en"],
        &[
            ("1.5 seconds after 5pm", "1.5", "1"),
            ("1.5 seconds before 5pm", "1.5", "2"),
            ("0.5 seconds after 17:00", "0.5", "0"),
            ("2.5 secs after noon", "2.5", "2"),
            ("1.5 sec after 5pm", "1.5", "1"),
            ("half a second after 5pm", "half a second", "0 seconds"),
        ],
    );
    check_twins(&["es"], &[("1.5 seconds after 5pm", "1.5", "1"), ("1,5 segundos antes de las 5", "1,5", "2")]);
    check_twins(&["nl"], &[("1,5 seconde na 17:00", "1,5", "1"), ("> 1,5 seconde voor 17:00", "1,5", "2")]);
    check(
        &["nl"],
        &[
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
        ],
    );
    // A Dutch limit word the comparison rules read takes the move as its
    // English twin does: `ten minste` and `minstens` join the length and
    // the clock into one bound instant, while `maximaal` and `hooguit`
    // keep the compared length apart. A bound word no comparison rule
    // reads leaves the move as main reads it: `op zijn minst` stays free
    // text beside the whole-length window; `tot` and `uiterlijk` bound
    // the moved instant as the limit words main's refused-shift rules know.
    let limit = |q: &'static str, op| {
        let length = q.strip_suffix(" voor 17:00").unwrap();
        want(q, vec![(length, op, None, None), ("voor 17:00", Lt, None, tod("17:00:00"))], "")
    };
    let one = |q: &'static str, op, a: Option<i64>, b: Option<i64>| want(q, vec![(q, op, a, b)], "");
    check(
        &["nl"],
        &[
            limit("maximaal 1,5 seconde voor 17:00", Lte),
            limit("hooguit 1,5 seconde voor 17:00", Lte),
            one("ten minste 1,5 seconde voor 17:00", Lte, None, tod("16:59:58")),
            want(
                "op zijn minst 1,5 seconde voor 17:00",
                vec![("1,5 seconde voor 17:00", Range, tod("16:59:58"), tod("16:59:59"))],
                "minst",
            ),
            one("tot 1,5 seconde voor 17:00", Lt, None, tod("16:59:58")),
            one("uiterlijk 1,5 seconde voor 17:00", Lt, None, tod("16:59:58")),
            one("minstens 1,5 seconde na 17:00", Gte, tod("17:00:01"), None),
        ],
    );
    let antes = |q| (q, "1,5", "2");
    check_twins(
        &["es"],
        &[antes("como mucho 1,5 segundos antes de las 17:00"), antes("a lo sumo 1,5 segundos antes de las 17:00")],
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
                "menos de 1,5 segundos antes de las 5",
                vec![("menos de 1,5 segundos", Lt, None, None), ("antes de las 5", Lt, None, tod("05:00:00"))],
                "",
            ),
        ],
    );
    // A bound word or a comparison sign bounds the second the moved clock
    // lands in, as it bounds a whole length's.
    check_twins(
        &["en", "es", "nl"],
        &[
            ("at least 1.5 secs after 5pm", "1.5", "1"),
            ("until 1.5 secs before 5pm", "1.5", "2"),
            ("al menos 1,5 segundos antes de las 5", "1,5", "2"),
            ("hasta 1,5 segundos antes de las 5", "1,5", "2"),
            ("> 1.5 secs before 5pm", "1.5", "2"),
            (">1.5 seconds after 5pm", "1.5", "1"),
            ("<= 0.5 secs after 17:00", "0.5", "0"),
            ("\u{2265} 1/2 secs before noon", "1/2", "1"),
            ("< half a second before 5pm", "half a second", "1 second"),
            ("> 1,5 segundos antes de las 5", "1,5", "2"),
        ],
    );
    // An equality or inequality sign, an equality word and an exactness
    // word read as they do before a whole length.
    let after = |q| (q, "1.5", "1");
    check_twins(
        &["en", "es", "nl"],
        &[
            after("= 1.5 secs after 5pm"),
            after("== 1.5 secs after 5pm"),
            after("=== 1.5 secs after 5pm"),
            after("!= 1.5 secs after 5pm"),
            after("!==1.5 secs after 5pm"),
            after("\u{2260} 1.5 secs after 5pm"),
            after("<> 1.5 secs after 5pm"),
            after("=< 1.5 secs after 5pm"),
            after("=> 1.5 secs after 5pm"),
            after("\u{ff1d} 1.5 secs after 5pm"),
            after("\u{ff1d}1.5 secs after 5pm"),
            after("\u{2261} 1.5 secs after 5pm"),
            after("\u{2262} 1.5 secs after 5pm"),
            after("\u{ff01}\u{ff1d} 1.5 secs after 5pm"),
            after("\u{ff1c} 1.5 secs after 5pm"),
            ("\u{ff1e} 1/2 secs after 5pm", "1/2", "0"),
            ("\u{2266} 0.5 secs after 5pm", "0.5", "0"),
            ("=1.5 seconds before 5pm", "1.5", "2"),
            after("equals 1.5 secs after 5pm"),
            after("= exactly 1.5 secs after 5pm"),
            after("== exactly 1.5 secs after 5pm"),
            after("equals exactly 1.5 secs after 5pm"),
            after("= precisely 1.5 secs after 5pm"),
            ("= exactly 1.5 secs before 5pm", "1.5", "2"),
        ],
    );
    check_twins(&["en"], &[after("equal to 1.5 secs after 5pm"), after("is equal to 1.5 secs after 5pm")]);
    check_twins(
        &["es"],
        &[
            antes("igual a 1,5 segundos antes de las 17:00"),
            antes("es igual a 1,5 segundos antes de las 17:00"),
            antes("= exactamente 1,5 segundos antes de las 17:00"),
            antes("hasta\n\n1,5 segundos antes de las 17:00"),
        ],
    );
    // A limit word on another line or past punctuation is no comparison
    // head, so it leaves the move as a whole length's word does.
    let moves = |q| (q, "1,5", "2");
    check_twins(
        &["nl"],
        &[
            moves("gelijk aan 1,5 seconde voor 17:00"),
            moves("is gelijk aan 1,5 seconde voor 17:00"),
            moves("= precies 1,5 seconde voor 17:00"),
            moves("ten\nminste 1,5 seconde voor 17:00"),
            moves("minstens. 1,5 seconde voor 17:00"),
        ],
    );
    // Anything else before the length, on the line before or past
    // punctuation, an approximation, a plain verb, an arrow, a quote
    // marker opening a line or a markup tag, leaves the move as it leaves
    // a whole one.
    check_twins(
        &["en"],
        &[
            after("equals\n\n1.5 secs after 5pm"),
            after("equals. 1.5 secs after 5pm"),
            after("equals, 1.5 secs after 5pm"),
            after("equal. to 1.5 secs after 5pm"),
            after("= exactly, 1.5 secs after 5pm"),
            after("by. 1.5 secs after 5pm"),
            after("until\n1.5 secs after 5pm"),
            after("until\n\n1.5 secs after 5pm"),
            after("at least\n\n1.5 secs after 5pm"),
            after("exactly 1.5 secs after 5pm"),
            after("= exactly\n\n1.5 secs after 5pm"),
            after("=\nexactly 1.5 secs after 5pm"),
            after("= about 1.5 secs after 5pm"),
            after("is 1.5 secs after 5pm"),
            after("=\n\n1.5 secs after 5pm"),
            after("!=\n1.5 secs after 5pm"),
            after("~ 1.5 secs after 5pm"),
            after("about 1.5 secs after 5pm"),
            after("-> 1.5 secs after 5pm"),
            after(">> 1.5 secs after 5pm"),
            after("quote\n> 1.5 secs after 5pm"),
            after("<b>1.5 secs after 5pm"),
        ],
    );
}

/// A fraction of a second in a range or a join of lengths reads as a
/// whole length there does. `between` and `entre` keep both ends apart
/// from the clock, while the end after `to`, the end after `tussen` and a
/// clock length joined by `and` move the clock to the second it lands in.
/// Joined parts with the larger unit last move no clock even when whole
/// (`1 sec and 2 minutes after 5pm`), so they read apart. A part after a
/// sentence stop stands alone and moves the clock. A length the profile
/// does not read moves nothing, and a window keeps the length apart, so
/// the clock keeps its bound.
#[test]
fn a_range_or_a_join_reads_a_fraction_as_a_whole_length_there() {
    let len = |text: &'static str| (text, Eq, None, None);
    let before = |text: &'static str| (text, Lt, None, tod("17:00:00"));
    let after = ("after 5pm", Gt, tod("17:00:00"), None);
    check(
        &["en"],
        &[
            want("between 0.5 secs and 1.5 secs after 5pm", vec![len("0.5 secs"), len("1.5 secs"), after], ""),
            want(
                "from 0.5 secs to 1.5 secs after 5pm",
                vec![
                    ("from 0.5 secs", Gte, None, None),
                    ("1.5 secs after 5pm", Range, tod("17:00:01"), tod("17:00:02")),
                ],
                "",
            ),
            want(
                "0.5 secs to 1.5 secs before 5pm",
                vec![len("0.5 secs"), ("1.5 secs before 5pm", Range, tod("16:59:58"), tod("16:59:59"))],
                "",
            ),
            want("0.5 sec and 1.5 minutes after 5pm", vec![len("0.5 sec"), len("1.5 minutes"), after], ""),
            want(
                "1 minute and 0.5 secs before 5pm",
                vec![("1 minute and 0.5 secs before 5pm", Range, tod("16:58:59"), tod("16:59:00"))],
                "",
            ),
            want(
                "between 0.5 secs and. 1.5 secs after 5pm",
                vec![len("0.5 secs"), ("1.5 secs after 5pm", Range, tod("17:00:01"), tod("17:00:02"))],
                "",
            ),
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
    check(
        &["nl"],
        &[
            want(
                "tussen 0,5 seconde en 1,5 seconde na 17:00",
                vec![len("0,5 seconde"), len("1,5 seconde"), ("na 17:00", Gt, tod("17:00:00"), None)],
                "tussen",
            ),
            want(
                "1 minuut en 0,5 seconde na 17:00",
                vec![("1 minuut en 0,5 seconde na 17:00", Range, tod("17:01:00"), tod("17:01:01"))],
                "",
            ),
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
