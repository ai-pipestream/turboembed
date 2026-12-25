//! `a las 24h` right after a date is the end of that day (#3798), as it
//! is before one: `el lunes a las 24h` and `a las 24h el lunes` agree. A
//! bare `a las 24h` still counts a day of hours.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeKind};
use turbo_grammar::TimeAnnotator;

fn rows(text: &str) -> Vec<(String, TimeKind, String, Option<i64>)> {
    let times = TimeAnnotator::spanish().find(text, ViewId::SOURCE, DateTime::parse("2026-05-10T12:00"));
    let mut rows = Vec::new();
    for (i, s) in times.spans.iter() {
        let t = times.get(i);
        rows.push((text[s.range()].to_owned(), t.kind, t.timex.to_string(), t.start));
    }
    rows
}

fn local(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

#[test]
fn a_date_before_the_clock_takes_the_end_of_its_day() {
    for unit in ["24h", "24 h", "24 horas"] {
        let monday = format!("lunes a las {unit}");
        assert_eq!(
            rows(&format!("el {monday}")),
            [(monday, TimeKind::DateTime, "XXXX-WXX-1T24".to_owned(), local("2026-05-12T00:00"))],
            "{unit}"
        );
        let may = format!("15 de mayo a las {unit}");
        assert_eq!(
            rows(&format!("el {may}")),
            [(may, TimeKind::DateTime, "XXXX-05-15T24".to_owned(), local("2026-05-16T00:00"))],
            "{unit}"
        );
    }
    assert_eq!(
        rows("hoy a las 24h"),
        [("hoy a las 24h".to_owned(), TimeKind::DateTime, "2026-05-10T24".to_owned(), local("2026-05-11T00:00"))]
    );
    // The other word order, as before.
    assert_eq!(
        rows("a las 24h el lunes"),
        [("24h el lunes".to_owned(), TimeKind::DateTime, "XXXX-WXX-1T24".to_owned(), local("2026-05-12T00:00"))]
    );
}

#[test]
fn a_bare_hour_24_and_one_on_the_next_line_stay_a_length() {
    assert_eq!(rows("a las 24h"), [("24h".to_owned(), TimeKind::Duration, "PT24H".to_owned(), None)]);
    assert_eq!(rows("a las 24 horas"), [("24 horas".to_owned(), TimeKind::Duration, "PT24H".to_owned(), None)]);
    let split = rows("el lunes\na las 24h");
    assert_eq!(split.len(), 2, "{split:?}");
    assert_eq!((split[0].1, split[1].1), (TimeKind::Date, TimeKind::Duration));
}
