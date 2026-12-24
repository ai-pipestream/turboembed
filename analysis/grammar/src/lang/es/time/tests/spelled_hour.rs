//! A number above twelve said in words is an hour only where the words
//! around it say so: it is far more often a count.

use super::{AT, found, none};

fn check(rows: &[(&str, &[&str])]) {
    for (text, want) in rows {
        let want: Vec<String> = want.iter().map(|row| row.to_string()).collect();
        assert_eq!(found(text, AT), want, "{text}");
    }
}

/// Two counts joined by `y` or `a`, and a count after `las` or `entre
/// las`, stay counts: none is a clock, and a duration after them keeps
/// its amount. Ten of these rows are phrases of the UD Spanish AnCora
/// treebank that a clock for every spelled hour had misread.
#[test]
fn a_count_above_twelve_is_no_clock() {
    check(&[
        ("quince y treinta años", &["treinta años|duration|P30Y|"]),
        ("de quince y dieciocho años", &["dieciocho años|duration|P18Y|"]),
        ("los de quince y treinta años", &["treinta años|duration|P30Y|"]),
        ("de quince a veinte años", &["veinte años|duration|P20Y|"]),
    ]);
    for text in [
        "entre quince y veinte personas",
        "quince y veinte euros",
        "trece y quince votos",
        "capítulos veinte y veintiuno",
        "veinticuatro y veintidós delegados",
        "las veinte victorias",
        "las quince medallas",
        "las trece provincias",
        "las quince primeras",
        "las dieciocho que conforman",
        "entre las quince primeras",
        "entre las trece posibilidades",
        "entre las catorce columnas",
        "entre la gente y las quince capitales",
        "más que las quince medallas",
        "tres de las quince",
        "quince menos cinco",
        "quince y treinta",
        "de quince a veinte",
    ] {
        none(text);
    }
}

/// A clock cue and the article before the hour make it a clock, on both
/// bounds of a range too.
#[test]
fn a_clock_cue_before_a_spelled_hour_above_twelve_makes_a_clock() {
    check(&[
        ("desde las quince hasta las veinte", &["desde las quince hasta las veinte|timerange|(T15,T20,PT5H)|"]),
        ("de las quince a las veinte", &["de las quince a las veinte|timerange|(T15,T20,PT5H)|"]),
        ("antes de las quince", &["antes de las quince|timerange|T15|before"]),
        ("después de las dieciocho", &["después de las dieciocho|timerange|T18|after"]),
        ("a partir de las veinte", &["a partir de las veinte|timerange|T20|since"]),
        ("hasta las veintidós", &["hasta las veintidós|timerange|T22|before"]),
        ("<= las quince", &["<= las quince|timerange|T15|until"]),
        ("a las catorce y las quince", &["catorce|time|T14|", "quince|time|T15|"]),
        (
            "entre las trece y diez y las quince",
            &["entre las trece y diez y las quince|timerange|(T13:10,T15,PT1H50M)|"],
        ),
    ]);
}

/// With no article, what follows the hour makes it a clock: a part of
/// the day, also after its minutes or after the second hour of a range,
/// `menos cuarto` and `en punto`.
#[test]
fn what_follows_a_spelled_hour_above_twelve_makes_a_clock() {
    check(&[
        ("quince de la tarde", &["quince de la tarde|time|T15|"]),
        ("quince y treinta de la tarde", &["quince y treinta de la tarde|time|T15:30|"]),
        ("de quince a veinte de la tarde", &["de quince a veinte de la tarde|timerange|(T15,T20,PT5H)|"]),
        ("quince menos cuarto", &["quince menos cuarto|time|T14:45|"]),
        ("veinte en punto", &["veinte en punto|time|T20|"]),
    ]);
}

/// A minute unit after the minutes takes no hour away. Hours up to twelve
/// read as they always did, and an hour above twelve reads as its digit
/// does. Only `veinte y cinco minutos` is one count, the separated
/// spelling of twenty-five.
#[test]
fn a_minute_unit_after_the_minutes_keeps_the_hour() {
    check(&[
        ("a las doce menos cinco minutos", &["doce menos cinco|time|T11:55|"]),
        ("a las doce y veinte minutos", &["doce|time|T12|", "veinte minutos|duration|PT20M|"]),
        ("a las quince menos cinco minutos", &["quince menos cinco|time|T14:55|"]),
        ("a las quince y veinte minutos", &["quince|time|T15|", "veinte minutos|duration|PT20M|"]),
        ("a las veinte y cinco minutos", &["cinco minutos|duration|PT5M|"]),
        ("entre veinte y cinco horas", &["cinco horas|duration|PT5H|"]),
    ]);
}
