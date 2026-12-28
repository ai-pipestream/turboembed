//! Glued and dotted clock surfaces in the Spanish grammar (#4231): `15h30`
//! and `3.30` read as clocks the way `15:30` does, after `a las` and after
//! a relation cue, without touching plain decimals or dates. English and
//! Dutch keep their own clock shapes: `15h30` stays unread in both.
//! Without a clock cue the glued form is a length, and a dotted figure
//! beside a unit, a currency, a noun or a word of prose is an amount or
//! a version (#4959).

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
fn glued_h_clock_reads_like_a_colon_clock() {
    let reference = Some(DateTime::parse("2026-05-10T12:00").unwrap());
    for (text, span, kind, timex, start, end) in [
        ("El concierto empieza a las 15h30", "15h30", TimeKind::Time, "T15:30", Some(55_800), None),
        ("a las 9h30", "9h30", TimeKind::Time, "T09:30", Some(34_200), None),
        ("a las 07h30", "07h30", TimeKind::Time, "T07:30", Some(27_000), None),
        ("después de 15h30", "después de 15h30", TimeKind::TimeRange, "T15:30", Some(55_800), None),
        ("antes de 9h30", "antes de 9h30", TimeKind::TimeRange, "T09:30", None, Some(34_200)),
        ("hasta 15h30", "hasta 15h30", TimeKind::TimeRange, "T15:30", None, Some(55_800)),
        ("desde 15h30", "desde 15h30", TimeKind::TimeRange, "T15:30", Some(55_800), None),
        (
            "de 15h30 a 16h45",
            "de 15h30 a 16h45",
            TimeKind::TimeRange,
            "(T15:30,T16:45,PT1H15M)",
            Some(55_800),
            Some(60_300),
        ),
    ] {
        let got = rows(text, reference);
        assert_eq!(got, [(span.to_string(), kind, timex.to_string(), start, end)], "{text}");
        round_trip(text, reference);
    }
}

#[test]
fn dotted_clock_takes_a_relation_cue_without_an_article() {
    let reference = Some(DateTime::parse("2026-05-10T12:00").unwrap());
    for (text, span, kind, timex, start, end) in [
        ("después de 3.30", "después de 3.30", TimeKind::TimeRange, "T03:30", Some(12_600), None),
        ("después de 15.30", "después de 15.30", TimeKind::TimeRange, "T15:30", Some(55_800), None),
        ("hasta 3.30", "hasta 3.30", TimeKind::TimeRange, "T03:30", None, Some(12_600)),
        ("desde 3.30", "desde 3.30", TimeKind::TimeRange, "T03:30", Some(12_600), None),
    ] {
        let got = rows(text, reference);
        assert_eq!(got, [(span.to_string(), kind, timex.to_string(), start, end)], "{text}");
        round_trip(text, reference);
    }
    // The article forms read the same as the colon and dotted controls.
    for (text, span, timex, at) in [
        ("a las 15h30", "15h30", "T15:30", 55_800),
        ("a las 15:30", "15:30", "T15:30", 55_800),
        ("a las 15.30", "15.30", "T15:30", 55_800),
        ("a las 3.30 pm", "3.30 pm", "T15:30", 55_800),
    ] {
        assert_eq!(rows(text, None), [(span.to_string(), TimeKind::Time, timex.to_string(), Some(at), None)], "{text}");
    }
}

/// An hour with glued minutes is a length where no clock cue, day or
/// part of the day stands beside it, where the next words count it, and
/// after a sign (#4959).
#[test]
fn glued_hour_and_minutes_without_a_clock_cue_read_nothing() {
    let reference = Some(DateTime::parse("2026-05-10T12:00").unwrap());
    for text in [
        "15h30 personas",
        "película de 1h45",
        "vuelo de 2h30",
        "una película de 2h10 de duración",
        "durante 2h30",
        "hace 2h30",
        "cada 2h30",
        "en menos de 2h30",
        "más de 2h30 de espera",
        "maratón en 2h30",
        "récord de 2h05",
        "las 2h30 de vuelo",
        "a las 2h30 de retraso",
        "después de 2h30 de vuelo",
        "> 2h30",
        "Clase 1h30.",
        "vuelo 11h45",
        "jornada 8h30",
        "reducir la jornada a 7h30",
        "2h30 antes de la cena",
        "hace 2h30 antes de comer",
    ] {
        assert!(rows(text, reference).is_empty(), "{text}");
    }
    // A clock cue, a part of the day or a day beside it keeps the clock,
    // and after `las` so does `antes de`, which opens a new phrase as
    // `después de` does.
    for (text, span, timex) in [
        ("a las 15h30 antes de la cena", "15h30", "T15:30"),
        ("a las 15h30 antes", "15h30", "T15:30"),
        ("desde las 9h30 antes de comer", "desde las 9h30", "T09:30"),
        ("a las 15h30 después de la cena", "15h30", "T15:30"),
        ("a eso de 15h30", "15h30", "T15:30"),
        ("Reunión 15h30.", "15h30", "T15:30"),
        ("tren 15h30 madrid", "15h30", "T15:30"),
        ("reunión a 9h15", "9h15", "T09:15"),
        ("sobre las 15h30", "15h30", "T15:30"),
        ("15h30 de la tarde", "15h30 de la tarde", "T15:30"),
        ("a las 2h30 de la tarde", "2h30 de la tarde", "T14:30"),
        ("> las 15h30", "> las 15h30", "T15:30"),
    ] {
        let got: Vec<(String, String)> = rows(text, None).into_iter().map(|row| (row.0, row.2)).collect();
        assert_eq!(got, [(span.to_string(), timex.to_string())], "{text}");
    }
}

/// A dotted figure after a cue or a sign is a clock only where it ends
/// its phrase: a unit, a currency, a percent sign or a noun after it, or
/// a word of prose before the cue, makes it an amount or a version
/// (#4959).
#[test]
fn a_dotted_figure_beside_a_unit_or_prose_reads_no_clock() {
    let reference = Some(DateTime::parse("2026-05-10T12:00").unwrap());
    for text in [
        "desde 3.30 euros",
        "desde 3.30 €",
        "desde 3.30 kg",
        "desde 3.30 %",
        "después de 3.30 metros",
        "después de 3.30 litros",
        "después de 3.30 dólares",
        "desde 3.30 personas",
        "desde 3.30 por acción",
        "desde 3.30 en euros",
        "desde 3.30 en total",
        "desde 3.30 y 5.30 euros",
        "> 3.30 euros",
        ">= 15.30 %",
        "python desde 3.10",
        "kernel hasta 6.12",
        "El precio bajó desde 3.30",
        "precio > 15.30",
        "reunión > 15.30",
    ] {
        assert!(rows(text, reference).is_empty(), "{text}");
    }
    // A unit of time after it makes a length, as without the cue.
    assert_eq!(
        rows("después de 3.30 horas", None),
        [("3.30 horas".to_string(), TimeKind::Duration, "PT3.3H".to_string(), None, None)]
    );
    // `y` joins no second clock: only the clock after it reads.
    let joined: Vec<String> = rows("desde 3.30 y las 5", None).into_iter().map(|row| row.0).collect();
    assert_eq!(joined, ["5"]);
    // Punctuation, a bracket, a line break, a date or a second bound
    // ends the phrase, and `en punto` and `en adelante` say a clock.
    for (text, span) in [
        ("desde 3.30 en punto", "desde 3.30"),
        ("desde 3.30 en adelante", "desde 3.30"),
        ("desde 3.30 (aprox)", "desde 3.30"),
        ("desde 3.30: precios", "desde 3.30"),
        ("desde 3.30, luego", "desde 3.30"),
        ("Abre (desde 3.30).", "desde 3.30"),
        ("desde 3.30\nsegunda línea", "desde 3.30"),
        ("hasta 3.30; luego", "hasta 3.30"),
        ("desde 3.30 a 16h45", "desde 3.30 a 16h45"),
    ] {
        let got: Vec<String> = rows(text, None).into_iter().map(|row| row.0).collect();
        assert_eq!(got, [span.to_string()], "{text}");
    }
    let dated: Vec<String> = rows("desde 3.30 del lunes", reference).into_iter().map(|row| row.0).collect();
    assert_eq!(dated, ["desde 3.30", "lunes"]);
    // The day after the figure keeps the clock after a word of prose too.
    for (text, spans) in [
        ("reunión desde 15.30 hoy", ["desde 15.30", "hoy"]),
        ("abierto hasta 15.30 el viernes", ["hasta 15.30", "viernes"]),
        ("reunión > 15.30 hoy", ["> 15.30", "hoy"]),
    ] {
        let got: Vec<String> = rows(text, reference).into_iter().map(|row| row.0).collect();
        assert_eq!(got, spans, "{text}");
    }
}

#[test]
fn glued_and_dotted_clocks_stay_clear_of_other_readings() {
    let reference = Some(DateTime::parse("2026-05-10T12:00").unwrap());
    // Hour 24 with minutes stays refused, in every spelling.
    for text in ["a las 24h30", "a las 24h01", "a las 24h00", "después de 24h30"] {
        assert!(rows(text, reference).is_empty(), "{text}");
    }
    // A minute unit keeps the duration: `15h30min` counts, no clock starts.
    assert_eq!(
        rows("15h30min", None),
        [("15h30min".to_string(), TimeKind::Duration, "PT15H30M".to_string(), None, None)]
    );
    // One-digit minutes and plain decimals or counts read as no clock.
    for text in ["a las 9h3", "bajó 3.30 puntos", "costó 3.30 euros", "subió 3.30 grados"] {
        assert!(rows(text, reference).is_empty(), "{text}");
    }
    // After `las` the glued clock stands whatever follows, as the colon
    // clock does.
    assert_eq!(
        rows("a las 15h30 personas", None),
        [("15h30".to_string(), TimeKind::Time, "T15:30".to_string(), Some(55_800), None)]
    );
    // Dates keep their readings beside the new clocks: a dated glued
    // clock composes the way the colon control does.
    let glued = rows("el 3 de mayo a las 15h30", reference);
    let colon = rows("el 3 de mayo a las 15:30", reference);
    assert_eq!(glued.len(), 1, "{glued:?}");
    assert_eq!(colon.len(), 1, "{colon:?}");
    assert_eq!(glued[0].1, colon[0].1);
    assert_eq!(glued[0].2, colon[0].2);
    assert_eq!(glued[0].3, colon[0].3);
    assert_eq!(glued[0].0, "3 de mayo a las 15h30");
}

#[test]
fn english_and_dutch_keep_their_own_clock_shapes() {
    let reference = Some(DateTime::parse("2026-05-10T12:00").unwrap());
    for annotator in [TimeAnnotator::english(), TimeAnnotator::dutch()] {
        for text in ["at 15h30", "om 15h30", "15h30"] {
            let times = annotator.find(text, ViewId::SOURCE, reference);
            assert_eq!(times.check(), Ok(()), "{text}");
            assert!(times.spans.is_empty(), "{text}: {:?}", times.spans);
        }
    }
    // The colon and dotted controls stay as each grammar already reads them.
    let en = TimeAnnotator::english();
    assert_eq!(en.find("at 3:30 pm", ViewId::SOURCE, reference).spans.len(), 1);
    let nl = TimeAnnotator::dutch();
    assert_eq!(nl.find("om 15.30", ViewId::SOURCE, reference).spans.len(), 1);
}
