//! Boundaries around Spanish hour 24 and midnight before a calendar period.

use turbo_analysis::Layer;
use turbo_analysis::OffsetTable;
use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeKind};
use turbo_grammar::TimeAnnotator;

type Row = (String, TimeKind, String, Option<i64>, Option<i64>);

fn rows(text: &str, reference: Option<DateTime>) -> Vec<Row> {
    let times = TimeAnnotator::spanish().find(text, ViewId::SOURCE, reference);
    // A document or a query refuses a layer that fails its own check.
    assert_eq!(times.check(), Ok(()), "{text}");
    times
        .spans
        .iter()
        .map(|(i, s)| {
            let m = times.get(i);
            (text[s.range()].to_string(), m.kind, m.timex.to_string(), m.start, m.end)
        })
        .collect()
}

fn round_trip(text: &str, reference: Option<DateTime>) {
    let times = TimeAnnotator::spanish().find(text, ViewId::SOURCE, reference);
    let offsets = OffsetTable::build(text);
    for (_, s) in times.spans.iter() {
        assert_eq!(&text[s.range()], &text[s.start as usize..s.end as usize]);
        for byte in [s.start, s.end] {
            assert!(text.is_char_boundary(byte as usize), "{text:?} @{byte}");
            assert_eq!(offsets.from_utf16(text, offsets.to_utf16(text, byte)).unwrap(), byte, "{text:?}");
            assert_eq!(offsets.from_code_point(text, offsets.to_code_point(text, byte)).unwrap(), byte, "{text:?}");
        }
    }
}

#[test]
fn joined_spaced_and_glued_24_before_a_date_round_trip() {
    let reference = Some(DateTime::parse("2026-05-10T12:00").unwrap());
    let may_16 = DateTime::parse("2026-05-16T00:00").unwrap().local_seconds();
    let tuesday = DateTime::parse("2026-05-12T00:00").unwrap().local_seconds();
    let noche = format!("a las 24 horas de la no{}che", '\u{301}');
    for (text, span, kind, timex, start) in [
        (
            "a las 24h del 15 de mayo de 2026",
            "24h del 15 de mayo de 2026",
            TimeKind::DateTime,
            "2026-05-15T24",
            Some(may_16),
        ),
        ("a las 24 h del lunes", "24 h del lunes", TimeKind::DateTime, "XXXX-WXX-1T24", Some(tuesday)),
        // With no date, a start at hour 24 is midnight: second 0 of the day.
        ("a las 24 horas de la noche", "24 horas de la noche", TimeKind::Time, "T24", Some(0)),
        (noche.as_str(), noche.as_str().trim_start_matches("a las "), TimeKind::Time, "T24", Some(0)),
        (
            "a las 24horas del 15 de mayo de 2026",
            "24horas del 15 de mayo de 2026",
            TimeKind::DateTime,
            "2026-05-15T24",
            Some(may_16),
        ),
        ("las 24h del lunes", "24h del lunes", TimeKind::DateTime, "XXXX-WXX-1T24", Some(tuesday)),
    ] {
        let got = rows(text, reference);
        assert_eq!(got, [(span.to_string(), kind, timex.to_string(), start, None)], "{text}");
        round_trip(text, reference);
        assert!(text.contains('\u{301}') == span.contains('\u{301}'));
    }
}

#[test]
fn bare_and_counted_24h_stay_durations() {
    let reference = Some(DateTime::parse("2026-05-10T12:00").unwrap());
    for text in ["a las 24h", "a las 24 h", "a las 24 horas", "a las 24horas", "a las 24h de la cirugía"] {
        let got = rows(text, reference);
        assert_eq!(got.len(), 1, "{text}: {got:?}");
        assert_eq!((got[0].1, got[0].2.as_str()), (TimeKind::Duration, "PT24H"), "{text}");
    }
}

#[test]
fn hour_24_with_minutes_is_refused_and_a_date_stays_a_date() {
    let reference = Some(DateTime::parse("2026-05-10T12:00").unwrap());
    for text in ["a las 24:01", "a las 24:00:01", "a las 24h01", "a las 24 h 30"] {
        assert!(rows(text, reference).is_empty(), "{text}");
    }
    for text in [
        "a las 24:01 del 15 de mayo de 2026",
        "a las 24:00:01 del 15 de mayo de 2026",
        "a las 24h01 del 15 de mayo de 2026",
        "a las 24 h 30 del 15 de mayo de 2026",
    ] {
        let got = rows(text, reference);
        assert_eq!(
            got,
            [(
                "15 de mayo de 2026".to_string(),
                TimeKind::Date,
                "2026-05-15".to_string(),
                Some(DateTime::parse("2026-05-15T00:00").unwrap().local_seconds()),
                None,
            )],
            "{text}"
        );
    }
    // Exact `24:00` keeps the midnight reading that signed query bounds are
    // pinned to (`> las 24:00`), alone and before a date.
    for (text, span, kind, timex, start) in [
        ("a las 24:00", "24:00", TimeKind::Time, "T00:00", 0),
        ("a las 24:00:00", "24:00:00", TimeKind::Time, "T00:00:00", 0),
        ("> las 24:00", "> las 24:00", TimeKind::TimeRange, "T00:00", 0),
        (
            "a las 24:00 del 15 de mayo de 2026",
            "24:00 del 15 de mayo de 2026",
            TimeKind::DateTime,
            "2026-05-15T00:00",
            DateTime::parse("2026-05-15T00:00").unwrap().local_seconds(),
        ),
    ] {
        assert_eq!(rows(text, reference), [(span.to_string(), kind, timex.to_string(), Some(start), None)], "{text}");
    }
    // A real minute unit is still a duration, and ordinary colon clocks stay.
    assert_eq!(
        rows("a las 24 horas 30 minutos", None),
        [("24 horas 30 minutos".to_string(), TimeKind::Duration, "PT24H30M".to_string(), None, None,)]
    );
    assert_eq!(
        rows("a las 23:00", None),
        [("23:00".to_string(), TimeKind::Time, "T23:00".to_string(), Some(82_800), None)]
    );
    assert_eq!(
        rows("a las 00:30", None),
        [("00:30".to_string(), TimeKind::Time, "T00:30".to_string(), Some(1_800), None)]
    );
}

#[test]
fn hasta_las_24h_is_the_end_of_the_day_and_keeps_the_other_bound() {
    let reference = Some(DateTime::parse("2026-05-10T12:00").unwrap());
    let tuesday = DateTime::parse("2026-05-12T00:00").unwrap().local_seconds();
    assert_eq!(
        rows("hasta las 24h", None),
        [("hasta las 24h".to_string(), TimeKind::TimeRange, "T24".to_string(), None, Some(86_400))]
    );
    assert_eq!(
        rows("hasta las 24 horas", None),
        [("hasta las 24".to_string(), TimeKind::TimeRange, "T24".to_string(), None, Some(86_400))]
    );
    assert_eq!(
        rows("hasta las 24h del lunes", reference),
        [(
            "hasta las 24h del lunes".to_string(),
            TimeKind::DateTimeRange,
            "XXXX-WXX-1T24".to_string(),
            None,
            Some(tuesday),
        )]
    );
    assert_eq!(
        rows("desde las 9h hasta las 24h", None),
        [(
            "desde las 9h hasta las 24h".to_string(),
            TimeKind::TimeRange,
            "(T09,T24,PT15H)".to_string(),
            Some(32_400),
            Some(86_400),
        )]
    );
    // An open start at hour 24 is midnight, second 0, not second 86400.
    for text in ["desde las 24h", "después de las 24h"] {
        assert_eq!(rows(text, None), [(text.to_string(), TimeKind::TimeRange, "T24".to_string(), Some(0), None)]);
    }
    // Only a time of day folds: a date that starts 86400 seconds after the
    // epoch keeps its start.
    assert_eq!(
        rows("el 2 de enero de 1970", None),
        [("2 de enero de 1970".to_string(), TimeKind::Date, "1970-01-02".to_string(), Some(86_400), None)]
    );
    // Spaced hour words in a two-bound range stay durations, as before.
    let got = rows("de las 9 horas a las 24 horas", None);
    assert_eq!(
        got.iter().map(|(s, k, _t, _, _)| (s.as_str(), *k)).collect::<Vec<_>>(),
        [("9 horas", TimeKind::Duration), ("24 horas", TimeKind::Duration)]
    );
    // A later clock is not swallowed by the hour-24 reading.
    let both = rows("a las 15h, a las 24h del lunes", reference);
    assert_eq!(both.len(), 2, "{both:?}");
    assert_eq!(both[0].1, TimeKind::Time);
    assert_eq!(both[0].2, "T15");
    assert_eq!(both[1].2, "XXXX-WXX-1T24");
    let after = rows("a las 24:01 y a las 8h", None);
    assert_eq!(after, [("8h".to_string(), TimeKind::Time, "T08".to_string(), Some(28_800), None)]);
    let follow = rows("a las 24h y a las 8h", None);
    assert_eq!(follow.len(), 2, "{follow:?}");
    assert_eq!((follow[0].1, follow[0].2.as_str()), (TimeKind::Duration, "PT24H"));
    assert_eq!((follow[1].1, follow[1].2.as_str()), (TimeKind::Time, "T08"));
}

#[test]
fn midnight_before_a_month_and_elapsed_zero_hours() {
    let reference = Some(DateTime::parse("2026-05-10T12:00").unwrap());
    let got = rows("a las 00 de enero de 2027", reference);
    assert_eq!(got[0].0, "00");
    assert_eq!((got[0].1, got[0].2.as_str(), got[0].3), (TimeKind::Time, "T00", Some(0)));
    assert_eq!(got[1].0, "enero de 2027");
    assert_eq!(got[1].2, "2027-01");
    for text in ["a las 0 horas antes de", "a las 0 horas antes del partido", "a las 0h antes de la fiesta"] {
        assert!(rows(text, reference).is_empty(), "{text}");
    }
    let before = rows("a las 0 horas antes de navidad", reference);
    assert!(
        before.iter().all(|(_, k, t, _, _)| *k != TimeKind::Time && *k != TimeKind::Duration && t != "T00"),
        "{before:?}"
    );
}

#[test]
fn english_still_folds_hour_24_to_midnight() {
    let en = TimeAnnotator::english();
    for (text, span, kind, timex, start, end) in [
        ("at 24:00", "24:00", TimeKind::Time, "T00:00", Some(0), None),
        ("at 24:01", "24:01", TimeKind::Time, "T00:01", Some(60), None),
        ("until 24:00", "until 24:00", TimeKind::TimeRange, "T00:00", None, Some(0)),
        ("at 24 hours", "24 hours", TimeKind::Duration, "PT24H", None, None),
    ] {
        let times = en.find(text, ViewId::SOURCE, None);
        let got: Vec<_> = times
            .spans
            .iter()
            .map(|(i, s)| {
                (&text[s.range()], times.get(i).kind, times.get(i).timex, times.get(i).start, times.get(i).end)
            })
            .collect();
        assert_eq!(got, [(span, kind, timex, start, end)], "{text}");
    }
}

/// A bare `24` with no hour unit is the upstream midnight reading, alone
/// or on a date: `a las 24` and `27/11 a las 24` read `T00`. End of day
/// is the reading of the unit forms only.
#[test]
fn bare_24_without_a_unit_stays_midnight() {
    let reference = Some(DateTime::parse("2020-05-30T12:00").unwrap());
    for (text, span, kind, timex) in [
        ("a las 24", "24", TimeKind::Time, "T00"),
        ("las 24", "24", TimeKind::Time, "T00"),
        ("el 27/11 a las 24", "27/11 a las 24", TimeKind::DateTime, "XXXX-11-27T00"),
    ] {
        let times = TimeAnnotator::spanish().find(text, ViewId::SOURCE, reference);
        let got: Vec<_> = times
            .spans
            .iter()
            .map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex.to_string()))
            .collect();
        assert_eq!(got, [(span, kind, timex.to_string())], "{text}");
        round_trip(text, reference);
    }
}

/// A dated range that ends at hour 24 keeps the start's date on its end
/// (`WXX-1T24` is Tuesday 00:00); one that runs past midnight to another
/// hour still moves its end to the next day.
#[test]
fn dated_range_ending_at_24_names_the_same_day() {
    let reference = Some(DateTime::parse("2026-05-10T12:00").unwrap());
    let at = |s: &str| Some(DateTime::parse(s).unwrap().local_seconds());
    for (text, timex, start, end) in [
        (
            "de las 22h a las 24h del lunes",
            "(XXXX-WXX-1T22,XXXX-WXX-1T24,PT2H)",
            "2026-05-11T22:00",
            "2026-05-12T00:00",
        ),
        (
            "entre las 22h y las 24h del lunes",
            "(XXXX-WXX-1T22,XXXX-WXX-1T24,PT2H)",
            "2026-05-11T22:00",
            "2026-05-12T00:00",
        ),
        (
            "de las 22h a las 24h del 15 de mayo de 2026",
            "(2026-05-15T22,2026-05-15T24,PT2H)",
            "2026-05-15T22:00",
            "2026-05-16T00:00",
        ),
        ("de las 22h a las 2h del lunes", "(XXXX-WXX-1T22,XXXX-WXX-2T02,PT4H)", "2026-05-11T22:00", "2026-05-12T02:00"),
    ] {
        assert_eq!(
            rows(text, reference),
            [(text.to_string(), TimeKind::DateTimeRange, timex.to_string(), at(start), at(end))],
            "{text}"
        );
    }
}

#[test]
fn hour_24_takes_at_most_two_digits() {
    let reference = Some(DateTime::parse("2026-05-10T12:00").unwrap());
    for text in ["a las 024h del lunes", "a las 024 horas del lunes"] {
        let got = rows(text, reference);
        assert!(got.iter().all(|(_, _, t, _, _)| !t.ends_with("T24")), "{text}: {got:?}");
    }
}
