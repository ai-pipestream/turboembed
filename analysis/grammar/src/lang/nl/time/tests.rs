//! The Dutch time rules on texts of their own. The Recognizers-Text cases
//! are in `tests/spec/dutch.rs`.

use turbo_analysis_layers::DateTime;

use super::*;
use crate::engine::Parser;
use crate::time::resolve;

/// Each mention as `text|kind|timex|modifier`, with its preferred
/// reading, against the reference `at`.
fn found(text: &str, at: &str) -> Vec<String> {
    let now = DateTime::parse(at).unwrap();
    let mut p = Parser::new(&DUTCH_TIMES);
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

const AT: &str = "2021-06-15T10:00:00";

fn check(cases: &[(&str, &[&str])]) {
    for (text, want) in cases {
        assert_eq!(found(text, AT), *want, "{text}");
    }
}

#[test]
fn clock_times_count_from_the_half_and_quarter_hours() {
    check(&[
        ("Ik kom om kwart over drie", &["kwart over drie|time|T03:15|"]),
        ("We vertrekken om tien over half vijf", &["tien over half vijf|time|T04:40|"]),
        ("De trein vertrekt om 7.15 uur", &["om 7.15 uur|time|T07:15|"]),
        ("half acht", &["half acht|time|T07:30|"]),
        ("om half acht 's avonds", &["half acht 's avonds|time|T19:30|"]),
    ]);
}

#[test]
fn a_day_and_its_part_split_from_one_word() {
    check(&[
        ("Zaterdagochtend ga ik zwemmen", &["Zaterdagochtend|datetimerange|XXXX-WXX-6TMO|"]),
        ("Gisterochtend was het koud", &["Gisterochtend|datetimerange|2021-06-14TMO|"]),
        ("Vanmiddag regent het", &["Vanmiddag|datetimerange|2021-06-15TAF|"]),
        ("Morgenochtend om zeven uur", &["Morgenochtend om zeven uur|datetime|2021-06-16T07|"]),
        ("Kom je vrijdagavond om 8 uur?", &["vrijdagavond om 8 uur|datetime|XXXX-WXX-5T20|"]),
    ]);
}

#[test]
fn dates_read_day_first() {
    check(&[
        ("Ze is geboren op 12-03-1985", &["12-03-1985|date|1985-03-12|"]),
        ("dinsdag 4 mei", &["dinsdag 4 mei|date|XXXX-05-04|"]),
        ("op 4 mei om 14.00 uur", &["4 mei om 14.00 uur|datetime|XXXX-05-04T14:00|"]),
        ("Hij kwam eergisteren", &["eergisteren|date|2021-06-13|"]),
        ("Afgelopen zondag", &["Afgelopen zondag|date|2021-06-13|"]),
        ("vorige week dinsdag", &["vorige week dinsdag|date|2021-06-08|"]),
        ("de eerste maandag van september", &["de eerste maandag van september|date|XXXX-09-WXX-1-#1|"]),
    ]);
}

#[test]
fn ranges_and_portions() {
    check(&[
        (
            "Ik ben van 1 tot en met 5 juli op vakantie",
            &["van 1 tot en met 5 juli|daterange|(XXXX-07-01,XXXX-07-05,P4D)|"],
        ),
        ("tussen 3 en 5 uur", &["tussen 3 en 5 uur|timerange|(T03,T05,PT2H)|"]),
        ("maandag tot en met vrijdag", &["maandag tot en met vrijdag|daterange|(2021-06-14,2021-06-18,P4D)|"]),
        ("de komende drie dagen", &["komende drie dagen|daterange|(2021-06-16,2021-06-19,P3D)|"]),
        ("aan het einde van de week", &["aan het einde van de week|daterange|2021-W24|end"]),
        ("het eind van de maand", &["het eind van de maand|daterange|2021-06|end"]),
        ("in de zomer van 2019", &["zomer van 2019|daterange|2019-SU|"]),
    ]);
}

#[test]
fn durations_and_shifts() {
    check(&[
        ("Het duurt twee uur en een kwartier", &["twee uur en een kwartier|duration|PT2H15M|"]),
        ("Over een kwartier begint de film", &["Over een kwartier|datetime|2021-06-15T10:15:00|"]),
        ("een kwartier later", &["een kwartier later|datetime|2021-06-15T10:15:00|"]),
        ("Dat was drie jaar geleden", &["drie jaar geleden|date|2018-06-15|"]),
        ("twee weken na pasen", &["twee weken na pasen|date|2022-05-01|"]),
    ]);
}

#[test]
fn sets() {
    check(&[
        ("We spreken elke dinsdag om half tien af", &["elke dinsdag om half tien|set|XXXX-WXX-2T09:30|"]),
        ("Hij werkt dinsdagen en donderdagen", &["dinsdagen|set|XXXX-WXX-2|", "donderdagen|set|XXXX-WXX-4|"]),
        ("iedere ochtend", &["iedere ochtend|set|TMO|"]),
        ("om de twee weken", &["om de twee weken|set|P2W|"]),
    ]);
}

#[test]
fn words_with_other_meanings_are_no_times() {
    check(&[
        ("We zijn er zo", &[]),
        ("Jan komt morgen", &["morgen|date|2021-06-16|"]),
        ("Hij is vrij op maandag", &["maandag|date|XXXX-WXX-1|"]),
        ("Dit kost 15.00 euro", &[]),
        ("Het kost 3 euro per maand", &[]),
        ("Hij woont op nummer 12", &[]),
        ("Ze heeft 3 kinderen", &[]),
        ("tussen 3 en 5 kinderen", &[]),
        ("van 9 tot 11 leerlingen", &[]),
        ("vanaf 5 kinderen", &[]),
        ("vanaf 15.00 euro", &[]),
    ]);
}

#[test]
fn vanaf_opens_since_ranges_on_dates_weekdays_and_clocks() {
    check(&[
        ("vanaf 1 juli", &["vanaf 1 juli|daterange|XXXX-07-01|since"]),
        ("vanaf 1 juli 2026", &["vanaf 1 juli 2026|daterange|2026-07-01|since"]),
        ("vanaf maandag", &["vanaf maandag|daterange|XXXX-WXX-1|since"]),
        ("vanaf 15:00", &["vanaf 15:00|timerange|T15:00|since"]),
        ("vanaf 15 uur", &["vanaf 15 uur|timerange|T15|since"]),
        ("vanaf 1 juli tot 5 juli", &["vanaf 1 juli tot 5 juli|daterange|(XXXX-07-01,XXXX-07-05,P4D)|"]),
    ]);
}

#[test]
fn niet_later_dan_is_an_inclusive_upper_bound() {
    check(&[
        ("niet later dan vrijdag", &["niet later dan vrijdag|daterange|XXXX-WXX-5|until"]),
        ("niet later dan 15:00", &["niet later dan 15:00|timerange|T15:00|until"]),
        ("niet later dan 1 juli 2026", &["niet later dan 1 juli 2026|daterange|2026-07-01|until"]),
        ("voor vrijdag", &["voor vrijdag|daterange|XXXX-WXX-5|before"]),
    ]);
}

#[test]
fn in_de_morgen_reads_as_morning_while_bare_morgen_stays_tomorrow() {
    check(&[
        ("in de morgen", &["in de morgen|timerange|TMO|"]),
        ("in de vroege morgen", &["in de vroege morgen|timerange|TMO|start"]),
        ("laat in de morgen", &["laat in de morgen|timerange|TMO|end"]),
        ("dinsdag in de morgen", &["dinsdag in de morgen|datetimerange|XXXX-WXX-2TMO|"]),
        ("om 8 uur in de morgen", &["8 uur in de morgen|time|T08|"]),
        ("deze morgen", &["deze morgen|datetimerange|2021-06-15TMO|"]),
        ("elke morgen", &["elke morgen|set|TMO|"]),
        ("morgen", &["morgen|date|2021-06-16|"]),
        ("morgen om 8:00", &["morgen om 8:00|datetime|2021-06-16T08:00|"]),
        ("vanmorgen", &["vanmorgen|datetimerange|2021-06-15TMO|"]),
        ("maandagmorgen", &["maandagmorgen|datetimerange|XXXX-WXX-1TMO|"]),
    ]);
}

#[test]
fn voor_de_nacht_takes_no_before_relation() {
    check(&[
        ("kamer voor de nacht", &["de nacht|date|2021-06-15|"]),
        ("voor de nacht", &["de nacht|date|2021-06-15|"]),
        ("voor vrijdag", &["voor vrijdag|daterange|XXXX-WXX-5|before"]),
        ("voor 15:00", &["voor 15:00|timerange|T15:00|before"]),
        ("voor 1 juli", &["voor 1 juli|daterange|XXXX-07-01|before"]),
        ("voor middernacht", &["voor middernacht|timerange|T00|before"]),
        ("voor vannacht", &["voor vannacht|datetimerange|2021-06-15TNI|before"]),
    ]);
}

/// The article rules answer to the same context guards as the bare rules:
/// `terug tot` is "dates back to", not a deadline, and `vanaf` after a
/// duration or before `per` is no lower bound. So each article form reads
/// exactly like its bare control, while the plain article forms keep
/// their relation.
#[test]
fn article_rules_answer_to_the_bare_rules_context_guards() {
    check(&[
        ("Dit dateert terug tot vorig jaar", &["vorig jaar|daterange|2020|"]),
        ("Dit dateert terug tot het vorige jaar", &["vorige jaar|daterange|2020|"]),
        ("Dit gaat terug tot vorige week", &["vorige week|daterange|2021-W23|"]),
        ("Dit gaat terug tot de vorige week", &["vorige week|daterange|2021-W23|"]),
        ("3 minuten vanaf vorige week", &["3 minuten|duration|PT3M|", "vorige week|daterange|2021-W23|"]),
        ("3 minuten vanaf de vorige week", &["3 minuten|duration|PT3M|", "vorige week|daterange|2021-W23|"]),
        ("prijzen vanaf vorig jaar per maand", &["vorig jaar|daterange|2020|"]),
        ("prijzen vanaf het vorige jaar per maand", &["vorige jaar|daterange|2020|"]),
        ("sinds de vorige week", &["sinds de vorige week|daterange|2021-W23|since"]),
        ("uiterlijk de volgende week", &["uiterlijk de volgende week|daterange|2021-W25|before"]),
        ("later dan de vorige zomer", &["later dan de vorige zomer|daterange|2020-SU|after"]),
        ("sinds het vorige jaar", &["sinds het vorige jaar|daterange|2020|since"]),
        ("vanaf het vorige jaar", &["vanaf het vorige jaar|daterange|2020|since"]),
        ("na het vorige jaar", &["na het vorige jaar|daterange|2020|after"]),
        ("tot het vorige jaar", &["tot het vorige jaar|daterange|2020|before"]),
    ]);
}

#[test]
fn genitive_parts_of_the_day_alone_stay_parts_of_the_day() {
    check(&[
        ("morgens", &["morgens|timerange|TMO|"]),
        ("ochtends", &["ochtends|timerange|TMO|"]),
        ("middags", &["middags|timerange|TAF|"]),
        ("avonds", &["avonds|timerange|TEV|"]),
        ("nachts", &["nachts|timerange|TNI|"]),
        ("ik werk avonds", &["avonds|timerange|TEV|"]),
        ("morgens om 8 uur", &["morgens om 8 uur|time|T08|"]),
    ]);
}

#[test]
fn vanaf_accepts_bare_hours_at_a_clause_boundary() {
    check(&[
        ("open vanaf 10", &["vanaf 10|timerange|T10|since"]),
        ("Geopend vanaf 9.", &["vanaf 9|timerange|T09|since"]),
        ("vanaf 10 tot 12", &["vanaf 10 tot 12|timerange|(T10,T12,PT2H)|"]),
        ("vanaf 9 tot 11 uur", &["vanaf 9 tot 11 uur|timerange|(T09,T11,PT2H)|"]),
        ("vanaf 5 kinderen", &[]),
        ("vanaf 18 jaar", &["18 jaar|duration|P18Y|"]),
        ("vanaf 5 minuten", &["5 minuten|duration|PT5M|"]),
        ("vanaf 15.00 euro", &[]),
        ("vanaf 9 tot 11 leerlingen", &[]),
        ("vanaf 12%", &[]),
        ("vanaf 10/11", &["vanaf 10/11|daterange|XXXX-11-10|since"]),
        ("vanaf 10,50 euro", &[]),
        ("vanaf 25", &[]),
        ("vanaf https://x.example 10", &[]),
        ("vanaf 10 tot https://x.example 12", &[]),
        ("vanaf 10 tot\n12", &[]),
        ("open vanaf\u{a0}10", &["vanaf\u{a0}10|timerange|T10|since"]),
        ("open vanaf tien", &["vanaf tien|timerange|T10|since"]),
        ("vanaf tien", &[]),
        ("Kinderen vanaf 6.", &[]),
        ("Prijzen vanaf 10, inclusief btw.", &[]),
        ("Het boek kost vanaf 10.", &[]),
        ("Hoofdstuk vanaf 3.", &[]),
        ("open\nvanaf 10", &[]),
        ("Kinderen vanaf 6 tot 12.", &[]),
        ("Het boek kost vanaf 10 tot 12.", &[]),
        ("Groepen vanaf 4 tot 8.", &[]),
        ("Hoofdstuk vanaf 3 tot 5.", &[]),
        ("open vanaf 10 tot 12", &["vanaf 10 tot 12|timerange|(T10,T12,PT2H)|"]),
        ("Maandag: vanaf 9 tot 17.", &["Maandag|date|XXXX-WXX-1|", "vanaf 9 tot 17|timerange|(T09,T17,PT8H)|"]),
        ("winkel vanaf 9 tot 17 uur", &["vanaf 9 tot 17 uur|timerange|(T09,T17,PT8H)|"]),
        ("3 minuten vanaf 10", &["3 minuten|duration|PT3M|"]),
    ]);
}

#[test]
fn end_of_day_takes_the_named_day() {
    assert_eq!(
        found("eind van de dag volgende week", AT),
        ["eind van de dag|datetime|2021-06-15T23:59:59|", "volgende week|daterange|2021-W25|"]
    );
    for prefix in ["eind", "einde", "het eind", "het einde", "aan het eind", "aan het einde"] {
        for (suffix, day) in [(" morgen", "2021-06-16"), (" gisteren", "2021-06-14"), ("", "2021-06-15")] {
            let text = format!("{prefix} van de dag{suffix}");
            assert_eq!(found(&text, AT), [format!("{text}|datetime|{day}T23:59:59|")], "{text}");
        }
    }
}

/// A web-address chunk the lexer skips joins no two times: a candidate
/// whose internal gap holds the chunk is dropped, so a moved day and its
/// clock, and a weekday and its part of the day, each read alone, as the
/// no-address controls with a visible word in the gap already do. The
/// no-address rows still compose, a chunk without `://` and a plain word
/// gap change nothing, and a weekday with a clock beside the chunk keeps
/// its two readings.
#[test]
fn a_skipped_address_chunk_does_not_bridge_two_times() {
    check(&[
        (
            "Morgenochtend https://x.example/a om zeven uur",
            &["Morgenochtend|datetimerange|2021-06-16TMO|", "zeven uur|time|T07|"][..],
        ),
        ("dinsdag https://x.example/a in de morgen", &["dinsdag|date|XXXX-WXX-2|", "in de morgen|timerange|TMO|"][..]),
        ("morgen https://x.example/a in de morgen", &["morgen|date|2021-06-16|", "in de morgen|timerange|TMO|"][..]),
        ("vandaag https://x.example/a in de avond", &["vandaag|date|2021-06-15|", "in de avond|timerange|TEV|"][..]),
        (
            "morgenmiddag https://x.example/a om vijf uur",
            &["morgenmiddag|datetimerange|2021-06-16TAF|", "vijf uur|time|T05|"][..],
        ),
        (
            "dinsdagavond https://x.example/a om zes uur",
            &["dinsdagavond|datetimerange|XXXX-WXX-2TEV|", "zes uur|time|T06|"][..],
        ),
        (
            "volgende week maandag https://x.example/a in de ochtend",
            &["volgende week maandag|date|2021-06-21|", "in de ochtend|timerange|TMO|"][..],
        ),
        ("woensdag https://x.example/a om drie uur", &["woensdag|date|XXXX-WXX-3|", "drie uur|time|T03|"][..]),
        (
            "Morgenochtend x.example/a om zeven uur",
            &["Morgenochtend|datetimerange|2021-06-16TMO|", "zeven uur|time|T07|"][..],
        ),
        ("Morgenochtend gap om zeven uur", &["Morgenochtend|datetimerange|2021-06-16TMO|", "zeven uur|time|T07|"][..]),
        ("Morgenochtend om zeven uur", &["Morgenochtend om zeven uur|datetime|2021-06-16T07|"][..]),
        ("dinsdag in de morgen", &["dinsdag in de morgen|datetimerange|XXXX-WXX-2TMO|"][..]),
        ("morgen in de morgen", &["morgen in de morgen|datetimerange|2021-06-16TMO|"][..]),
        ("dinsdag om zeven uur", &["dinsdag om zeven uur|datetime|XXXX-WXX-2T07|"][..]),
    ]);
}

/// A paragraph break joins no two times, as in the English and Spanish
/// keeps: across a blank line or U+2029 a day and its part, a moved day
/// and its clock, and a part and its day each read alone, while one line
/// break or an ordinary space still composes. Skipped-address rows are
/// pinned with the sibling guard.
#[test]
fn a_paragraph_break_does_not_bridge_two_times() {
    let at = "2021-06-15T10:00:00";
    for (text, want) in [
        ("dinsdag\n\nin de morgen", &["dinsdag|date|XXXX-WXX-2|", "in de morgen|timerange|TMO|"][..]),
        ("dinsdag\u{2029}in de morgen", &["dinsdag|date|XXXX-WXX-2|", "in de morgen|timerange|TMO|"][..]),
        ("Morgenochtend\n\nom zeven uur", &["Morgenochtend|datetimerange|2021-06-16TMO|", "zeven uur|time|T07|"][..]),
        (
            "Morgenochtend\u{2029}om zeven uur",
            &["Morgenochtend|datetimerange|2021-06-16TMO|", "zeven uur|time|T07|"][..],
        ),
        ("morgen\n\nin de morgen", &["morgen|date|2021-06-16|", "in de morgen|timerange|TMO|"][..]),
        ("vandaag\n\nin de avond", &["vandaag|date|2021-06-15|", "in de avond|timerange|TEV|"][..]),
        ("woensdag\n\nom drie uur", &["woensdag|date|XXXX-WXX-3|", "drie uur|time|T03|"][..]),
        ("dinsdag\r\n\r\nin de morgen", &["dinsdag|date|XXXX-WXX-2|", "in de morgen|timerange|TMO|"][..]),
        ("dinsdag\n \nin de morgen", &["dinsdag|date|XXXX-WXX-2|", "in de morgen|timerange|TMO|"][..]),
        ("in de morgen\n\ndinsdag", &["in de morgen|timerange|TMO|", "dinsdag|date|XXXX-WXX-2|"][..]),
        ("dinsdag\nin de morgen", &["dinsdag\nin de morgen|datetimerange|XXXX-WXX-2TMO|"][..]),
        ("dinsdag in de morgen", &["dinsdag in de morgen|datetimerange|XXXX-WXX-2TMO|"][..]),
        ("Morgenochtend\nom zeven uur", &["Morgenochtend\nom zeven uur|datetime|2021-06-16T07|"][..]),
    ] {
        let want: Vec<String> = want.iter().map(|row| row.to_string()).collect();
        assert_eq!(found(text, at), want, "{text:?}");
    }
}

/// The bare interval takes an article on either bound, as `van .. tot ..`
/// does, and reads as the form without articles.
#[test]
fn a_bare_interval_takes_an_article_on_either_bound() {
    const WEEKS: &str = "daterange|(2021-06-07,2021-06-21,P14D)|";
    for text in [
        "vorige week tot volgende week",
        "vorige week tot de volgende week",
        "de vorige week tot volgende week",
        "de vorige week tot de volgende week",
        "de vorige week tot en met de volgende week",
    ] {
        assert_eq!(found(text, AT), [format!("{text}|{WEEKS}")], "{text}");
    }
    check(&[("de 5 tot de 10", &[])]);
}

/// `tot` bounds a counted stretch as it bounds a named period, and
/// `voor` and `na` keep their bounds before the same stretch.
#[test]
fn a_relation_before_a_counted_stretch_bounds_it() {
    check(&[
        ("tot volgende 3 dagen", &["tot volgende 3 dagen|daterange|(2021-06-16,2021-06-19,P3D)|before"]),
        ("tot de komende 3 dagen", &["tot de komende 3 dagen|daterange|(2021-06-16,2021-06-19,P3D)|before"]),
        ("tot afgelopen 2 weken", &["tot afgelopen 2 weken|daterange|(2021-06-01,2021-06-15,P2W)|before"]),
        ("tot de afgelopen 2 weken", &["tot de afgelopen 2 weken|daterange|(2021-06-01,2021-06-15,P2W)|before"]),
        ("voor komende 3 dagen", &["voor komende 3 dagen|daterange|(2021-06-16,2021-06-19,P3D)|before"]),
        ("voor afgelopen 2 weken", &["voor afgelopen 2 weken|daterange|(2021-06-01,2021-06-15,P2W)|before"]),
        ("na komende 3 dagen", &["na komende 3 dagen|daterange|(2021-06-16,2021-06-19,P3D)|after"]),
        ("na afgelopen 2 weken", &["na afgelopen 2 weken|daterange|(2021-06-01,2021-06-15,P2W)|after"]),
    ]);
}

/// `na` takes an article before a counted stretch, as `tot` does there
/// and as `na` does before a named period. `voor de` before a period is
/// no bound, so the stretch after it stays a plain range.
#[test]
fn na_takes_an_article_before_a_counted_stretch() {
    check(&[
        ("na de komende 3 dagen", &["na de komende 3 dagen|daterange|(2021-06-16,2021-06-19,P3D)|after"]),
        ("na de afgelopen 2 weken", &["na de afgelopen 2 weken|daterange|(2021-06-01,2021-06-15,P2W)|after"]),
        ("voor de komende 3 dagen", &["komende 3 dagen|daterange|(2021-06-16,2021-06-19,P3D)|"]),
    ]);
}
/// The query grammar reserves an impossible named day ahead of a range
/// and clips a range bound on an impossible month day, so the chart
/// returns both endpoints separately (#4753). The document grammar
/// keeps its own selection.
#[test]
fn impossible_endpoints_split_from_the_query_range() {
    let surfaces = |grammar: &'static DutchTimes, text: &str| -> Vec<String> {
        let mut p = Parser::new(grammar);
        p.parse(text);
        let mut ms = Vec::new();
        p.select(text, Output::Time, &mut ms);
        ms.iter().map(|m| text[m.start as usize..m.end as usize].to_string()).collect()
    };
    for (text, query, document) in [
        (
            "van 29 februari 2027 tot 3 maart",
            &["29 februari 2027", "3 maart"][..],
            &["van 29 februari 2027 tot 3 maart"][..],
        ),
        (
            "tussen 29 februari 2027 en 3 maart",
            &["29 februari 2027", "3 maart"][..],
            &["tussen 29 februari 2027 en 3 maart"][..],
        ),
        ("van 31 april 2026 tot 3 mei", &["april 2026", "3 mei"][..], &["april 2026 tot 3 mei"][..]),
        (
            "van 29 februari 2028 tot 3 maart",
            &["van 29 februari 2028 tot 3 maart"][..],
            &["van 29 februari 2028 tot 3 maart"][..],
        ),
    ] {
        assert_eq!(surfaces(&DUTCH_QUERY_TIMES, text), query, "{text}");
        assert_eq!(surfaces(&DUTCH_TIMES, text), document, "{text}");
    }
}
