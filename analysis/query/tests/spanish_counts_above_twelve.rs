//! A Spanish number above twelve said in words is a count unless the words
//! around it say it is a clock: `quince y treinta años` keeps its thirty
//! years, `las veinte victorias` holds no time at all, and `hasta las
//! catorce semanas` is a length. Where it is a clock, a query reads the
//! hour with its minutes and its bound as the document grammar does. The
//! document grammar, the query grammar and a query agree. Reference:
//! 2026-07-14.

use turbo_analysis::ViewId;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, StructuredFilterPayload};

/// Times as surface and TIMEX.
type Times = &'static [(&'static str, &'static str)];

/// A text, the times both grammars find in it, the filters of a Spanish
/// query where they differ from those times (a bound takes its cue into
/// the surface), and the free text the query keeps.
type Case = (&'static str, Times, Option<Times>, &'static str);

fn check(cases: &[Case]) {
    let date = Date::new(2026, 7, 14).unwrap();
    let grammars = [("document", TimeAnnotator::spanish()), ("query", TimeAnnotator::spanish_for_queries())];
    let analyzer =
        OnePassQueryAnalyzer::builder().with_default_language("es").with_reference_date(date).build().unwrap();
    let mut misses = Vec::new();
    for &(text, want, filters, free) in cases {
        for (mode, grammar) in &grammars {
            let times = grammar.find(text, ViewId::SOURCE, Some(DateTime::midnight(date)));
            let got: Vec<_> = times.spans.iter().map(|(ix, span)| (&text[span.range()], times.get(ix).timex)).collect();
            if got != want {
                misses.push(format!("{mode} grammar {text:?}: got {got:?}"));
            }
        }
        let plan = analyzer.analyze(text).unwrap();
        let got: Vec<_> = plan
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{text:?}: {f:?}") };
                (f.surface.as_str(), t.value_text.as_str())
            })
            .collect();
        if got != filters.unwrap_or(want) || plan.free_text != free {
            misses.push(format!("query {text:?}: got {got:?}, free {:?}", plan.free_text));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn counts_above_twelve_are_no_clocks_on_any_path() {
    check(&[
        ("quince y treinta años", &[("treinta años", "P30Y")], None, "quince"),
        ("entre quince y veinte personas", &[], None, "quince veinte personas"),
        ("las veinte victorias", &[], None, "veinte victorias"),
        // The clock beside a part of the day still reads.
        ("a las quince de la tarde", &[("quince de la tarde", "T15")], None, ""),
    ]);
}

/// After a clock cue and the article the number still counts the word
/// after it: a noun `las` counts, a unit of time other than the hour, an
/// ordinal. A query shows the grammar that word, as it does after `las
/// doce` and `las 15`.
#[test]
fn a_count_after_a_clock_cue_is_no_clock_on_any_path() {
    check(&[
        ("hasta las quince páginas", &[], None, "quince páginas"),
        ("hasta las veinte personas", &[], None, "veinte personas"),
        ("antes de las quince primeras jornadas", &[], None, "quince primeras jornadas"),
        ("de las quince a las veinte páginas", &[], None, "quince veinte páginas"),
        (
            "aborto legal hasta las catorce semanas de gestación",
            &[("catorce semanas", "P14W")],
            Some(&[("hasta las catorce semanas", "P14W")]),
            "aborto legal gestación",
        ),
        (
            "antes de las veinte semanas",
            &[("veinte semanas", "P20W")],
            Some(&[("antes de las veinte semanas", "P20W")]),
            "",
        ),
        ("hasta las veinte mil personas", &[], None, "veinte mil personas"),
        ("entre las doce y las veinte semanas", &[("veinte semanas", "P20W")], None, "doce"),
        ("de las ocho a las catorce semanas", &[("catorce semanas", "P14W")], None, "ocho"),
        ("hasta las trece y catorce semanas", &[("hasta las trece", "T13"), ("catorce semanas", "P14W")], None, ""),
        // Any other word after the hour leaves it a clock.
        ("hasta las quince sin parar", &[("hasta las quince", "T15")], None, "parar"),
        ("cerrado desde las catorce por obras", &[("desde las catorce", "T14")], None, "cerrado obras"),
        ("hasta las quince del viernes", &[("hasta las quince del viernes", "XXXX-WXX-5T15")], None, ""),
        ("antes de las quince de hoy", &[("antes de las quince de hoy", "2026-07-14T15")], None, ""),
    ]);
}

/// A measure after the number makes it an amount and no hour.
#[test]
fn a_measure_after_a_clock_cue_is_an_amount() {
    let analyzer = OnePassQueryAnalyzer::builder().with_default_language("es").build().unwrap();
    for text in ["hasta las veinte toneladas", "desde las quince libras"] {
        let plan = analyzer.analyze(text).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{text:?}: {:?}", plan.filters) };
        assert!(matches!(filter.payload, StructuredFilterPayload::Quantity { .. }), "{text:?}: {filter:?}");
    }
}

/// A number above twelve after `y` or `menos` is the minutes of the hour
/// before it, never an hour of its own. Where a query reads that hour it
/// reads the minutes with it, and where it reads only the part of the
/// day, as it does after `tres y diez`, it makes no clock of the minutes.
#[test]
fn minutes_above_twelve_are_no_hour_on_any_path() {
    check(&[
        (
            "tres y veinte por la noche",
            &[("tres y veinte por la noche", "T03:20")],
            Some(&[("por la noche", "TNI")]),
            "tres veinte",
        ),
        (
            "doce y veinte por la noche",
            &[("doce y veinte por la noche", "T12:20")],
            Some(&[("por la noche", "TNI")]),
            "doce veinte",
        ),
        (
            "cuatro menos veinte por la tarde",
            &[("cuatro menos veinte por la tarde", "T15:40")],
            Some(&[("por la tarde", "TEV")]),
            "cuatro menos veinte",
        ),
        ("tres y veinte de la noche", &[("tres y veinte de la noche", "T03:20")], None, ""),
        ("a las catorce y veinte por la tarde", &[("catorce y veinte por la tarde", "T14:20")], None, ""),
        ("a las catorce y veinte de la tarde", &[("catorce y veinte de la tarde", "T14:20")], None, ""),
        ("catorce y veinte de la tarde", &[("catorce y veinte de la tarde", "T14:20")], None, ""),
    ]);
}

/// A query knows the hours above twelve as it knows `dos` and `15`: a
/// bound takes the minutes of its hour, a bare `a las quince` is a
/// clock, a day said in words after it dates it, and two hours with
/// their articles are a range.
#[test]
fn a_query_reads_an_hour_above_twelve_as_it_reads_a_digit_hour() {
    check(&[
        ("antes de las trece menos cuarto", &[("antes de las trece menos cuarto", "T12:45")], None, ""),
        ("antes de las trece y veinte", &[("antes de las trece y veinte", "T13:20")], None, ""),
        ("a las quince", &[("quince", "T15")], None, ""),
        ("a las quince en punto", &[("quince en punto", "T15")], None, ""),
        ("a las quince del dos de mayo", &[("quince del dos de mayo", "XXXX-05-02T15")], None, ""),
        // An hour up to twelve keeps its minutes before their unit.
        ("a las cinco y veinte minutos", &[("cinco y veinte", "T05:20")], None, "minutos"),
        (
            "de las quince a las veinte",
            &[("de las quince a las veinte", "(T15,T20,PT5H)")],
            Some(&[("quince a las veinte", "(T15,T20,PT5H)")]),
            "",
        ),
    ]);
}
