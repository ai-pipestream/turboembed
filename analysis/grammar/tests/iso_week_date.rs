use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::{DateTime, Relation, TimeGrain, TimeKind};
use turbo_grammar::TimeAnnotator;

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn reference() -> DateTime {
    DateTime::parse("2026-07-14T00:00").unwrap()
}

type Row = (String, TimeKind, TimeGrain, String, Relation, Option<i64>, Option<i64>);

fn rows(a: &TimeAnnotator, text: &str) -> Vec<Row> {
    let found = a.find(text, ViewId::SOURCE, Some(reference()));
    assert_eq!(found.check(), Ok(()), "{text}");
    found
        .spans
        .iter()
        .map(|(i, s)| {
            let r = found.get(i);
            (text[s.range()].to_owned(), r.kind, r.grain, r.timex.to_owned(), r.modifier.relation, r.start, r.end)
        })
        .collect()
}

fn row(
    text: &str,
    kind: TimeKind,
    grain: TimeGrain,
    timex: &str,
    relation: Relation,
    start: Option<&str>,
    end: Option<&str>,
) -> Row {
    (text.to_owned(), kind, grain, timex.to_owned(), relation, start.map(local), end.map(local))
}

#[test]
fn an_iso_week_date_is_that_week_not_its_year() {
    for a in [TimeAnnotator::english(), TimeAnnotator::spanish(), TimeAnnotator::dutch()] {
        assert_eq!(
            rows(&a, "2026-W29"),
            [row(
                "2026-W29",
                TimeKind::DateRange,
                TimeGrain::Week,
                "2026-W29",
                Relation::None,
                Some("2026-07-13T00:00"),
                Some("2026-07-20T00:00"),
            )]
        );
        assert_eq!(
            rows(&a, "2026-W01"),
            [row(
                "2026-W01",
                TimeKind::DateRange,
                TimeGrain::Week,
                "2026-W01",
                Relation::None,
                Some("2025-12-29T00:00"),
                Some("2026-01-05T00:00"),
            )]
        );
    }
}

#[test]
fn a_sign_before_an_iso_week_date_binds_at_the_weeks_edges() {
    let a = TimeAnnotator::english();
    for (text, relation, start, end) in [
        ("> 2026-W29", Relation::After, Some("2026-07-20T00:00"), None),
        (">= 2026-W29", Relation::Since, Some("2026-07-13T00:00"), None),
        ("< 2026-W29", Relation::Before, None, Some("2026-07-13T00:00")),
        ("<= 2026-W29", Relation::Until, None, Some("2026-07-20T00:00")),
    ] {
        assert_eq!(
            rows(&a, text),
            [row(text, TimeKind::DateRange, TimeGrain::Week, "2026-W29", relation, start, end)],
            "{text}"
        );
    }
}

#[test]
fn an_iso_week_date_with_a_weekday_is_that_day() {
    let a = TimeAnnotator::english();
    assert_eq!(
        rows(&a, "2026-W29-2"),
        [row(
            "2026-W29-2",
            TimeKind::Date,
            TimeGrain::Day,
            "2026-W29-2",
            Relation::None,
            Some("2026-07-14T00:00"),
            None
        )]
    );
    assert_eq!(
        rows(&a, "2026-W29-7"),
        [row(
            "2026-W29-7",
            TimeKind::Date,
            TimeGrain::Day,
            "2026-W29-7",
            Relation::None,
            Some("2026-07-19T00:00"),
            None
        )]
    );
    assert_eq!(
        rows(&a, "> 2026-W29-2"),
        [row(
            "> 2026-W29-2",
            TimeKind::DateRange,
            TimeGrain::Day,
            "2026-W29-2",
            Relation::After,
            Some("2026-07-14T00:00"),
            None,
        )]
    );
}

#[test]
fn a_week_no_year_has_reserves_the_whole_form() {
    for a in [TimeAnnotator::english(), TimeAnnotator::spanish(), TimeAnnotator::dutch()] {
        for text in [
            "2026-W54",
            "2026-W00",
            "2019-W53",
            "2026-W29-8",
            "2026-W29-0",
            "> 2026-W54",
            // A glued weekday tail of any length belongs to the weekday
            // form, so an invalid one leaves no week behind.
            "2026-W29-02",
            "2026-W29-22",
            "> 2026-W29-02",
        ] {
            assert_eq!(rows(&a, text), [], "{text}");
        }
    }
}

#[test]
fn plain_years_and_other_iso_dates_are_unchanged() {
    let a = TimeAnnotator::english();
    let year = |text: &str, relation: Relation, start: Option<&str>, end: Option<&str>| {
        row(text, TimeKind::DateRange, TimeGrain::Year, "2026", relation, start, end)
    };
    assert_eq!(rows(&a, "2026"), [year("2026", Relation::None, Some("2026-01-01T00:00"), Some("2027-01-01T00:00"))]);
    assert_eq!(rows(&a, "in 2026"), [year("2026", Relation::None, Some("2026-01-01T00:00"), Some("2027-01-01T00:00"))]);
    assert_eq!(rows(&a, "> 2026"), [year("> 2026", Relation::After, Some("2027-01-01T00:00"), None)]);
    assert_eq!(rows(&a, "< 2026"), [year("< 2026", Relation::Before, None, Some("2026-01-01T00:00"))]);
    assert_eq!(
        rows(&a, "2026-07-14"),
        [row(
            "2026-07-14",
            TimeKind::Date,
            TimeGrain::Day,
            "2026-07-14",
            Relation::None,
            Some("2026-07-14T00:00"),
            None
        )]
    );
}

/// An ISO week date names its own year, so it needs no reference date:
/// without one, the week and the weekday still resolve.
#[test]
fn an_iso_week_date_needs_no_reference_date() {
    for a in [TimeAnnotator::english(), TimeAnnotator::spanish(), TimeAnnotator::dutch()] {
        for (text, start, end) in
            [("2026-W29", "2026-07-13T00:00", Some("2026-07-20T00:00")), ("2026-W29-2", "2026-07-14T00:00", None)]
        {
            let found = a.find(text, ViewId::SOURCE, None);
            let got: Vec<_> = found
                .spans
                .iter()
                .map(|(i, span)| {
                    let r = found.get(i);
                    (&text[span.range()], r.timex, r.start, r.end)
                })
                .collect();
            assert_eq!(got, [(text, text, Some(local(start)), end.map(local))], "{text}");
        }
    }
}

/// Dutch has the English sign rules, so a Dutch document bounds the week
/// at the same edges, as the Dutch query does (#3734).
#[test]
fn dutch_document_signs_the_week_as_english_does() {
    let (dutch, english) = (TimeAnnotator::dutch(), TimeAnnotator::english());
    for text in ["> 2026-W29", ">= 2026-W29", "< 2026-W29", "<= 2026-W29", "\u{2265} 2026-W29", "> 2026-W29-2"] {
        let got = rows(&dutch, text);
        assert_eq!(got, rows(&english, text), "{text}");
        assert_eq!(got.len(), 1, "{text}");
        assert_ne!(got[0].4, Relation::None, "{text}");
    }
}

/// Each mention's surface and timex.
fn timexes(a: &TimeAnnotator, text: &str) -> Vec<(String, String)> {
    rows(a, text).into_iter().map(|(surface, _, _, timex, ..)| (surface, timex)).collect()
}

fn pairs(want: &[(&str, &str)]) -> Vec<(String, String)> {
    want.iter().map(|&(surface, timex)| (surface.to_owned(), timex.to_owned())).collect()
}

/// A number with a time unit after it counts that unit; it is not the
/// number of the week before it: `end of the week 3 days from today` is
/// this week's end and the day three days on, not ISO week 3.
#[test]
fn a_counted_unit_after_the_week_is_no_week_number() {
    let english = TimeAnnotator::english();
    let spanish = TimeAnnotator::spanish();
    let dutch = TimeAnnotator::dutch();
    for (a, text, want) in [
        (
            &english,
            "end of the week 3 days from today",
            &[("end of the week", "2026-W29"), ("3 days from today", "2026-07-17")][..],
        ),
        (
            &english,
            "End Of The Week 3 Days From Today",
            &[("End Of The Week", "2026-W29"), ("3 Days From Today", "2026-07-17")],
        ),
        (
            &english,
            "start of the week 3 days from today",
            &[("start of the week", "2026-W29"), ("3 days from today", "2026-07-17")],
        ),
        (
            &english,
            "end of the week 3 weeks from today",
            &[("end of the week", "2026-W29"), ("3 weeks from today", "2026-08-04")],
        ),
        (&english, "the week 3 days from today", &[("the week", "2026-W29"), ("3 days from today", "2026-07-17")]),
        (
            &english,
            "end of the week 3 business days from today",
            &[("end of the week", "2026-W29"), ("3 business days from today", "2026-07-17")],
        ),
        (
            &english,
            "end of the week 3\ndays from today",
            &[("end of the week", "2026-W29"), ("3\ndays from today", "2026-07-17")],
        ),
        (
            &spanish,
            "fin de la semana 3 días después de hoy",
            &[("fin de la semana", "2026-W29"), ("3 días después de hoy", "2026-07-17")],
        ),
        (
            &dutch,
            "einde van de week 3 dagen vanaf vandaag",
            &[("einde van de week", "2026-W29"), ("3 dagen vanaf vandaag", "2026-07-17")],
        ),
        (&dutch, "de week 3 dagen vanaf vandaag", &[("de week", "2026-W29"), ("3 dagen vanaf vandaag", "2026-07-17")]),
        (
            &english,
            "end of the week 3-days from today",
            &[("end of the week", "2026-W29"), ("3-days from today", "2026-07-17")],
        ),
        (&dutch, "de week 3-dagen vanaf vandaag", &[("de week", "2026-W29"), ("3-dagen vanaf vandaag", "2026-07-17")]),
        (
            &english,
            "end of the week 3d from today",
            &[("end of the week", "2026-W29"), ("3d from today", "2026-07-17")],
        ),
        (&english, "the week 2 hours ago", &[("the week", "2026-W29"), ("2 hours ago", "2026-07-13T22:00:00")]),
        (
            &spanish,
            "fin de la semana 3 días hábiles después de hoy",
            &[("fin de la semana", "2026-W29"), ("3 días hábiles después de hoy", "2026-07-17")],
        ),
        // A week number with no unit after it is still that week.
        (&english, "the week 3", &[("the week 3", "2026-W03")]),
        (&english, "week 12", &[("week 12", "2026-W12")]),
        (&english, "week 52", &[("week 52", "2026-W52")]),
        (&english, "week 53", &[("week 53", "2026-W53")]),
        (&english, "week 10 km", &[("week 10", "2026-W10")]),
        (&english, "week 3 of 2026", &[("week 3 of 2026", "2026-W03")]),
        (&english, "week 3, 2 days later", &[("week 3", "2026-W03"), ("2 days later", "2026-07-16")]),
        (&spanish, "semana 3", &[("semana 3", "2026-W03")]),
        (&spanish, "semana 12", &[("semana 12", "2026-W12")]),
        (&dutch, "week 3", &[("week 3", "2026-W03")]),
        (&dutch, "de week 31", &[("week 31", "2026-W31")]),
    ] {
        assert_eq!(timexes(a, text), pairs(want), "{text}");
    }
}

/// A unit after the week's number takes the number only when a word that
/// moves a point by it follows (`3 days from today`). With no move, or with
/// a paragraph break before it, the number stays the week's: `Week 3 Day 2`
/// is a schedule, `week 12 business review` a heading, and `semana 3-días`
/// no Spanish length.
#[test]
fn a_unit_with_no_move_after_it_keeps_the_week_number() {
    let english = TimeAnnotator::english();
    let spanish = TimeAnnotator::spanish();
    let dutch = TimeAnnotator::dutch();
    let w03 = ("2026-W03", "2026-01-12T00:00", "2026-01-19T00:00");
    let w04 = ("2026-W04", "2026-01-19T00:00", "2026-01-26T00:00");
    let w12 = ("2026-W12", "2026-03-16T00:00", "2026-03-23T00:00");
    for (a, text, surface, (timex, start, end)) in [
        (&english, "Week 3 Day 2", "Week 3", w03),
        (&english, "week 3 days 1 to 5", "week 3", w03),
        (&english, "week 4 year plan", "week 4", w04),
        (&english, "week 3 min read", "week 3", w03),
        (&english, "week 3 days", "week 3", w03),
        (&english, "week 12 business review", "week 12", w12),
        (&english, "week 12 working papers", "week 12", w12),
        (&english, "week 3 working from home", "week 3", w03),
        (&english, "week 3 business trip from home", "week 3", w03),
        (&english, "week 3 working hours from home", "week 3", w03),
        (&english, "week 12\n\ndays later", "week 12", w12),
        (&english, "Week 12\r\n\r\nDays from home were long", "Week 12", w12),
        (&english, "week 12\u{2029}days ago", "week 12", w12),
        (&spanish, "semana 3-días", "semana 3", w03),
        (&spanish, "Semana 3 - días 1 a 5", "Semana 3", w03),
        (&spanish, "semana 12 hora de salida", "semana 12", w12),
        (&spanish, "semana 3 días", "semana 3", w03),
        (&dutch, "week 3 dag 2", "week 3", w03),
    ] {
        let want = row(surface, TimeKind::DateRange, TimeGrain::Week, timex, Relation::None, Some(start), Some(end));
        assert_eq!(rows(a, text), [want], "{text:?}");
    }
}

/// A unit and a move word take the number from the week only when the
/// grammar reads them as a moved date. `3 days from the list`, `after the
/// meeting` and `before lunch` name no date, so the number stays the
/// week's; `3 days from today` is a moved date, so it takes the number.
#[test]
fn a_move_that_names_no_date_keeps_the_week_number() {
    let english = TimeAnnotator::english();
    let spanish = TimeAnnotator::spanish();
    let dutch = TimeAnnotator::dutch();
    let week_3 = |surface: &str| {
        let (start, end) = (Some("2026-01-12T00:00"), Some("2026-01-19T00:00"));
        row(surface, TimeKind::DateRange, TimeGrain::Week, "2026-W03", Relation::None, start, end)
    };
    for (a, text, surface) in [
        (&english, "week 3 days from the list", "week 3"),
        (&english, "week 3 days after the meeting", "week 3"),
        (&english, "the week 3 days from the list", "the week 3"),
        (&spanish, "semana 3 días desde la lista", "semana 3"),
        (&spanish, "semana 3 días antes de la lista", "semana 3"),
    ] {
        assert_eq!(rows(a, text), [week_3(surface)], "{text:?}");
    }
    let [before_lunch] = <[Row; 1]>::try_from(rows(&english, "before lunch")).unwrap();
    assert_eq!(rows(&english, "week 3 days before lunch"), [week_3("week 3"), before_lunch]);
    // A moved date still takes the number.
    for (a, text, want) in [
        (&english, "week 3 days from today", ("3 days from today", "2026-07-17")),
        (&english, "week 3 days later", ("3 days later", "2026-07-17")),
        (&english, "week 3d later", ("3d later", "2026-07-17")),
        (&english, "week 3 business days after christmas", ("3 business days after christmas", "2026-12-30")),
        (&spanish, "semana 3 días después de hoy", ("3 días después de hoy", "2026-07-17")),
        (&spanish, "semana 3 días hábiles después de hoy", ("3 días hábiles después de hoy", "2026-07-17")),
        (&spanish, "semana 3h después", ("3h después", "2026-07-14T03:00:00")),
        (&dutch, "week 3 dagen vanaf vandaag", ("3 dagen vanaf vandaag", "2026-07-17")),
    ] {
        assert_eq!(timexes(a, text), pairs(&[want]), "{text:?}");
    }
}

#[test]
fn a_week_number_keeps_its_boundaries_before_keer() {
    for a in [TimeAnnotator::dutch(), TimeAnnotator::dutch_for_queries()] {
        assert!(rows(&a, "week 2keer").is_empty());
        for text in ["week 2\n\nkeer", "week 2 https://example.com keer"] {
            let found = rows(&a, text);
            assert_eq!(found.len(), 1, "{text}: {found:?}");
            assert_eq!(found[0].0, "week 2", "{text}: {found:?}");
        }
        let found = rows(&a, "week 2 keer");
        assert!(found.is_empty(), "{found:?}");
    }
}

/// A bare `the week`, `the day` or `the weekend` stands unless the next
/// word in the same phrase goes on naming it. An unrelated word across a
/// paragraph break or a skipped address names nothing, and a naming word
/// across that boundary names nothing either.
#[test]
fn a_bare_unit_keeps_its_reading_across_a_phrase_boundary() {
    for a in [TimeAnnotator::english(), TimeAnnotator::english_for_queries()] {
        for (text, surface) in [
            ("the week\n\nnotes", "the week"),
            ("the day\n\nnotes", "the day"),
            ("the weekend\n\nnotes", "the weekend"),
            ("the week https://example.com notes", "the week"),
            ("the day https://example.com notes", "the day"),
            ("the weekend https://example.com notes", "the weekend"),
            ("the week\n\nafter", "the week"),
            ("the weekend https://example.com after", "the weekend"),
        ] {
            let found = rows(&a, text);
            assert_eq!(found.len(), 1, "{text:?}: {found:?}");
            assert_eq!(found[0].0, surface, "{text:?}: {found:?}");
        }
        for text in ["the week after", "the day of the meeting", "the weekend after"] {
            let found = rows(&a, text);
            assert!(
                found.iter().all(|row| !matches!(row.0.as_str(), "the week" | "the day" | "the weekend")),
                "{text:?}: {found:?}"
            );
        }
    }
}

/// A number no rule numbers the unit with does not go on naming it:
/// no year has week 60, a month takes no number, and a year takes four
/// figures. The bare unit keeps the current period it has with no
/// number after it, cued and uncued, in the document and query
/// grammars alike.
#[test]
fn a_number_that_names_no_unit_leaves_the_bare_unit_its_period() {
    let spanish = [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()];
    for a in &spanish {
        for (text, bare) in [
            ("hasta la semana 60", "hasta la semana"),
            ("hasta el mes 10", "hasta el mes"),
            ("hasta el año 200", "hasta el año"),
            ("la semana 60", "la semana"),
            ("el mes 10", "el mes"),
            ("el año 200", "el año"),
        ] {
            let want = rows(a, bare);
            assert!(!want.is_empty(), "{bare}");
            assert_eq!(rows(a, text), want, "{text}");
        }
        let want = rows(a, "hasta la semana");
        let found = rows(a, "hasta la semana 60 días");
        assert_eq!(found.first(), want.first(), "hasta la semana 60 días: {found:?}");
    }
    let dutch = [TimeAnnotator::dutch(), TimeAnnotator::dutch_for_queries()];
    for a in &dutch {
        for (text, bare) in [("tot het jaar 200", "tot het jaar"), ("het jaar 200", "het jaar")] {
            let want = rows(a, bare);
            assert!(!want.is_empty(), "{bare}");
            assert_eq!(rows(a, text), want, "{text}");
        }
    }
}

/// A year and month joined by a dash to a second year and month is the
/// span of months; only a day number after the month makes a full date.
#[test]
fn a_dashed_span_of_months_keeps_its_first_month() {
    for a in [TimeAnnotator::english(), TimeAnnotator::spanish(), TimeAnnotator::dutch()] {
        for (text, span, timex) in [
            ("2024-01-2024-06", "2024-01-2024-06", "(2024-01-01,2024-06-01,P5M)"),
            ("2015-12-2016-01", "2015-12-2016-01", "(2015-12-01,2016-01-01,P1M)"),
            ("orders 2015-3-2015-12", "2015-3-2015-12", "(2015-03-01,2015-12-01,P9M)"),
            ("2015-12-2016-01-15", "2015-12-2016-01-15", "(2015-12-01,2016-01-15,P45D)"),
            ("2015-12-03", "2015-12-03", "2015-12-03"),
            ("2015-12-3", "2015-12-3", "2015-12-03"),
        ] {
            let found: Vec<(String, String)> = rows(&a, text).into_iter().map(|r| (r.0, r.3)).collect();
            assert_eq!(found, [(span.to_owned(), timex.to_owned())], "{text}");
        }
    }
}
