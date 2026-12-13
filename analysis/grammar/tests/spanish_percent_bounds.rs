//! A percent after a Spanish bare hour counts it in every bound and
//! range slot, as a counted noun does. A written clock keeps its bound
//! with a percent after it. A signed bare hour ends its clause with an
//! exact `por favor` tail.

use turbo_analysis::ViewId;
use turbo_analysis_layers::TimeKind;
use turbo_grammar::TimeAnnotator;

fn rows(text: &str) -> Vec<(String, TimeKind, String, String)> {
    let reference = turbo_analysis_layers::DateTime::parse("2026-07-14T12:00");
    let annotator = TimeAnnotator::spanish();
    let times = annotator.find(text, ViewId::SOURCE, reference);
    times
        .spans
        .iter()
        .map(|(i, s)| {
            (
                text[s.range()].to_owned(),
                times.get(i).kind,
                times.get(i).timex.to_owned(),
                times.get(i).modifier.to_string(),
            )
        })
        .collect()
}

#[test]
fn written_clocks_keep_their_bound_with_a_percent_after() {
    for (text, timex) in [
        ("lunes antes de las 15:30 %", "XXXX-WXX-1T15:30"),
        ("lunes antes de las 3 pm %", "XXXX-WXX-1T15"),
        ("lunes antes de las 3 de la tarde %", "XXXX-WXX-1T15"),
        ("lunes antes de las 15.30 %", "XXXX-WXX-1T15:30"),
        ("lunes antes de las 15h %", "XXXX-WXX-1T15"),
    ] {
        assert_eq!(
            rows(text),
            [(text.trim_end_matches(" %").to_owned(), TimeKind::DateTimeRange, timex.to_owned(), "before".to_owned())],
            "{text}"
        );
    }
    for plain in [
        "lunes antes de las 15:30",
        "lunes antes de las 3 pm",
        "lunes antes de las 3 de la tarde",
        "lunes antes de las 15.30",
        "lunes antes de las 15h",
        "antes de las 3 en punto",
        "lunes hasta las 3 pm",
        "lunes despues de las 15:30",
        "entre las 2 y las 3:00",
        "entre las 2 y las 3 pm",
        "desde las 2 hasta las 3:00",
    ] {
        let plain_rows = rows(plain);
        assert!(!plain_rows.is_empty(), "{plain}");
        assert_eq!(rows(&format!("{plain} %")), plain_rows, "{plain} %");
        assert_eq!(rows(&format!("{plain} por ciento")), plain_rows, "{plain} por ciento");
    }
}

#[test]
fn bare_hour_percent_bounds_match_their_counted_noun_twins() {
    let slots = [
        "antes de las 3",
        "lunes antes de las 3",
        "lunes antes de las tres",
        "hasta las 3",
        "lunes hasta las 3",
        "desde las 3",
        "despues de las 3",
        "anterior a las 3",
        "anterior de las 3",
        "posterior a las 3",
        "posterior de las 3",
        "a partir de las 3",
        "no mas tarde que las 3",
        "mas tarde de las 3",
        "mas tarde que las 3",
        "tan pronto como las 3",
        "tan temprano como las 3",
        "tan tarde como las 3",
        "alrededor de las 3",
        "cerca de las 3",
        "comenzando las 3",
        "empezando las 3",
        "hoy entre las 2 y las 3",
        "entre las 2 y las 3",
        "hoy de las 2 a las 3",
        "de las 2 a las 3",
        "desde las 2 hasta las 3",
        "hoy desde las 2 hasta las 3",
        "a las dos y media",
    ];
    for slot in slots {
        let counted = rows(&format!("{slot} personas"));
        for tail in ["%", "por ciento", "por cien"] {
            assert_eq!(rows(&format!("{slot} {tail}")), counted, "{slot} {tail}");
        }
    }
    // The counted readings themselves: no bound, no range, no partial hour.
    assert_eq!(rows("lunes antes de las 3 por ciento"), rows("lunes"));
    assert_eq!(rows("lunes antes de las 3 por cien"), rows("lunes"));
    assert_eq!(rows("lunes hasta las 3 %"), rows("lunes"));
    assert_eq!(rows("desde las 3 %"), Vec::new());
    assert_eq!(rows("despues de las 3 %"), Vec::new());
    assert_eq!(rows("anterior a las 3 %"), Vec::new());
    assert_eq!(rows("hoy entre las 2 y las 3 %"), rows("hoy"));
    assert_eq!(rows("de las 2 a las 3 %"), Vec::new());
    assert_eq!(rows("desde las 2 hasta las 3 %"), Vec::new());
    // A percent counts a singular hour too, as the agreeing noun does.
    assert_eq!(rows("antes de la una %"), rows("antes de la una persona"));
    assert_eq!(rows("antes de la una %"), Vec::new());
    assert_eq!(rows("hasta la 1 por ciento"), Vec::new());
    // The same slots without a counted tail still read as bounds and ranges.
    assert!(!rows("antes de las 3").is_empty());
    assert!(!rows("hoy entre las 2 y las 3").is_empty());
}

#[test]
fn spelled_minutes_keep_the_percent_refusal_after_them() {
    let slots = [
        "antes de las dos y cuarto",
        "antes de las dos y veinte",
        "antes de las dos y treinta y cinco",
        "antes de las dos menos cuarto",
        "antes de las dos menos diez",
        "hasta las dos y cuarto",
        "desde las dos y veinte",
        "despues de las dos y veinte",
        "antes de las 2 menos cinco",
        "antes de las dos y media",
    ];
    for slot in slots {
        assert!(!rows(slot).is_empty(), "{slot}");
        let counted = rows(&format!("{slot} personas"));
        for tail in ["%", "por ciento", "por cien"] {
            assert_eq!(rows(&format!("{slot} {tail}")), counted, "{slot} {tail}");
        }
    }
    let signed = "lunes > las dos y cuarto";
    assert_eq!(rows(signed).len(), 1, "{signed}");
    let counted = rows(&format!("{signed} personas"));
    assert_eq!(counted, rows("lunes"), "{signed} personas");
    for tail in ["%", "por ciento", "por cien"] {
        assert_eq!(rows(&format!("{signed} {tail}")), counted, "{signed} {tail}");
    }
    // The minutes can sit on the last bound of a range, or on a singular hour.
    for slot in ["hoy entre las dos y las tres y cuarto", "desde las dos hasta las tres y veinte"] {
        assert!(!rows(slot).is_empty(), "{slot}");
        let counted = rows(&format!("{slot} personas"));
        for tail in ["%", "por ciento", "por cien"] {
            assert_eq!(rows(&format!("{slot} {tail}")), counted, "{slot} {tail}");
        }
    }
    let singular = "antes de la una y cuarto";
    assert!(!rows(singular).is_empty(), "{singular}");
    let counted = rows(&format!("{singular} persona"));
    for tail in ["%", "por ciento", "por cien"] {
        assert_eq!(rows(&format!("{singular} {tail}")), counted, "{singular} {tail}");
    }
}

#[test]
fn signed_long_spelled_minutes_read_the_full_minute_and_refuse_a_percent() {
    let lunes = rows("lunes");
    for (minutes, timex) in [
        ("treinta y cinco", "XXXX-WXX-1T02:35"),
        ("cuarenta y cinco", "XXXX-WXX-1T02:45"),
        ("cincuenta y cinco", "XXXX-WXX-1T02:55"),
    ] {
        for (sign, modifier) in [(">", "after"), (">=", "since"), ("<", "before"), ("<=", "until")] {
            let plain = format!("lunes {sign} las dos y {minutes}");
            assert_eq!(
                rows(&plain),
                [(plain.clone(), TimeKind::DateTimeRange, timex.to_owned(), modifier.to_owned())],
                "{plain}"
            );
            let counted = rows(&format!("{plain} personas"));
            assert_eq!(counted, lunes, "{plain} personas");
            for tail in ["%", "por ciento", "por cien"] {
                assert_eq!(rows(&format!("{plain} {tail}")), counted, "{plain} {tail}");
            }
        }
    }
    // The same phrase on a digit hour and on the singular hour.
    for plain in ["lunes > las 2 y treinta y cinco", "lunes > la una y treinta y cinco"] {
        let plain_rows = rows(plain);
        assert_eq!(plain_rows.len(), 1, "{plain}");
        assert_eq!(plain_rows[0].0, plain, "{plain}");
        for tail in ["%", "por ciento", "por cien"] {
            assert_eq!(rows(&format!("{plain} {tail}")), lunes, "{plain} {tail}");
        }
    }
}

#[test]
fn a_signed_bare_hour_accepts_an_exact_por_favor_tail() {
    for plain in ["lunes > las 3", "lunes >= las 3", "lunes < las 3", "lunes <= las 3"] {
        let plain_rows = rows(plain);
        assert_eq!(plain_rows.len(), 1, "{plain}");
        assert_eq!(rows(&format!("{plain} por favor")), plain_rows, "{plain} por favor");
        assert_eq!(rows(&format!("{plain} %")), rows("lunes"), "{plain} %");
        assert_eq!(rows(&format!("{plain} por ciento")), rows("lunes"), "{plain} por ciento");
    }
    // Words after `por favor` are no clause end.
    assert_eq!(rows("lunes > las 3 por favor personas"), rows("lunes"));
    // A written clock after a sign already kept its bound before `por favor`.
    assert_eq!(rows("lunes > las 15:00 por favor"), rows("lunes > las 15:00"));
}

#[test]
fn readings_outside_the_percent_family_stay_as_they_are() {
    assert_eq!(rows("hoy a las 3 por favor"), rows("hoy a las 3"));
    // Left as they are: politeness sits between the hour and the counted tail.
    assert_eq!(rows("hoy a las 3 por favor personas"), rows("hoy a las 3"));
    assert_eq!(rows("hoy a las 3 por favor %"), rows("hoy a las 3"));
    assert_eq!(rows("hoy a las 3 por ciento"), rows("hoy"));
    assert_eq!(rows("50 % hoy a las 3"), rows("hoy a las 3"));
    assert_eq!(rows("hoy a las 3 con 50 % de descuento"), rows("hoy a las 3"));
}
