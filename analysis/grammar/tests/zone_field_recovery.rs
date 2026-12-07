use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::{TimeAnnotator, time::zone::Region};

fn check(make: fn() -> TimeAnnotator, text: &str, on: bool, expected: &[(&str, &str, &str)]) {
    let a = if on { make().with_time_zones(Region::NorthAmerica) } else { make() };
    let times = a.find(text, ViewId::SOURCE, DateTime::parse("2024-01-01T12:00"));
    assert_eq!(times.check(), Ok(()));
    let rows: Vec<_> = times
        .spans
        .iter()
        .map(|(i, s)| {
            let r = s.range();
            (r.clone(), &text[r], times.get(i).kind.name(), times.get(i).timex)
        })
        .collect();
    let want: Vec<_> = expected
        .iter()
        .map(|&(span, kind, timex)| {
            let start = text.find(span).unwrap();
            (start..start + span.len(), span, kind, timex)
        })
        .collect();
    println!("{text:?} {on}: {rows:?}");
    assert_eq!(rows, want, "{text:?}, zones {on}");
}

#[test]
fn independently_labeled_fields_and_named_clock_suffixes() {
    type Make = fn() -> TimeAnnotator;
    for (make, label, name, zone) in [
        (TimeAnnotator::english as Make, "Time zone", "Pacific Standard Time", "-08:00"),
        (TimeAnnotator::spanish as Make, "Zona horaria", "hora de Madrid", "+01:00"),
        (TimeAnnotator::dutch as Make, "Tijdzone", "Amsterdamse tijd", "+01:00"),
    ] {
        let clock = ("02:30", "time", "T02:30");
        let field = (name, "timezone", zone);
        for on in [true, false] {
            for (source, expected) in [
                (format!("{label}: {name}"), if on { vec![field] } else { vec![] }),
                (name.to_string(), if on { vec![field] } else { vec![] }),
                (format!("02:30\n{label}: {name}"), if on { vec![clock, field] } else { vec![clock] }),
                (format!("02:30\n{name}"), vec![clock]),
                // The Spanish duration grammar on main already reads "37" plus "hora".
                (
                    format!("37\n{name}"),
                    if name == "hora de Madrid" { vec![("37\nhora", "duration", "PT37H")] } else { vec![] },
                ),
                ("02:30\nUTC".to_string(), if on { vec![clock, ("UTC", "timezone", "Z")] } else { vec![clock] }),
                ("37\nGMT".to_string(), if on { vec![("GMT", "timezone", "Z")] } else { vec![] }),
            ] {
                check(make, &source, on, &expected);
            }
            let source = format!("02:30 {name}");
            let timex = format!("T02:30{zone}");
            if on {
                check(make, &source, on, &[(&source, "time", &timex)]);
            } else {
                check(make, &source, on, &[clock]);
            }
            let source = "02:30\tGMT-03:30";
            if on {
                check(make, source, on, &[(source, "time", "T02:30-03:30")]);
            }
            if on {
                check(make, "02:30\nCST time zone", on, &[clock, ("CST", "timezone", "-06:00")]);
            } else {
                check(make, "02:30\nCST time zone", on, &[clock]);
            }
        }
    }
}
