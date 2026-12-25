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
/// read as they do on main, with their minutes where main reads them. An
/// hour above twelve reads as its digit does. Only `veinte y cinco
/// minutos` is one count, the separated spelling of twenty-five.
#[test]
fn a_minute_unit_after_the_minutes_keeps_the_hour() {
    check(&[
        ("a las doce menos cinco minutos", &["doce menos cinco|time|T11:55|"]),
        ("a las doce y veinte minutos", &["doce|time|T12|", "veinte minutos|duration|PT20M|"]),
        ("a las cinco y veinte minutos", &["cinco y veinte|time|T05:20|"]),
        ("son las cinco y diez minutos", &["cinco y diez|time|T05:10|"]),
        ("cinco y veinte minutos", &["cinco y veinte|time|T05:20|"]),
        ("a las quince menos cinco minutos", &["quince menos cinco|time|T14:55|"]),
        ("a las quince y veinte minutos", &["quince|time|T15|", "veinte minutos|duration|PT20M|"]),
        ("a las veinte y cinco minutos", &["cinco minutos|duration|PT5M|"]),
        ("entre veinte y cinco horas", &["cinco horas|duration|PT5H|"]),
    ]);
}

/// After a clock cue and the article, a unit of time other than the hour
/// makes a length, and an ordinal, `últimas`, `siguientes`, `próximas`,
/// an adjective such as `mejores` or a plural part of the day makes a
/// count, in a range too. Any other word leaves the hour a clock, and so
/// does `horas`, as after `las 20`.
#[test]
fn a_unit_or_an_ordinal_after_the_hour_counts() {
    check(&[
        ("aborto legal hasta las catorce semanas de gestación", &["catorce semanas|duration|P14W|"]),
        ("antes de las veinte semanas", &["veinte semanas|duration|P20W|"]),
        ("a partir de las trece semanas", &["trece semanas|duration|P13W|"]),
        ("después de las veinticuatro semanas", &["veinticuatro semanas|duration|P24W|"]),
        ("entre las quince y las veinte semanas", &["veinte semanas|duration|P20W|"]),
        ("hasta las quince sin parar", &["hasta las quince|timerange|T15|before"]),
        (
            "abierto hasta las veinte todos los días",
            &["hasta las veinte|timerange|T20|before", "todos los días|set|P1D|"],
        ),
        ("cerrado desde las catorce por obras", &["desde las catorce|timerange|T14|since"]),
        ("hasta las quince del viernes", &["hasta las quince del viernes|datetimerange|XXXX-WXX-5T15|before"]),
        ("antes de las quince de hoy", &["antes de las quince de hoy|datetimerange|2024-05-15T15|before"]),
        ("hasta las veinte horas", &["hasta las veinte|timerange|T20|before"]),
        // Words after `horas` that count them make a length again.
        ("antes de las veinticuatro horas de vida", &["veinticuatro horas|duration|PT24H|"]),
        ("hasta las veinticuatro horas posteriores al parto", &["veinticuatro horas|duration|PT24H|"]),
        // The count takes the first number of its range with it.
        ("entre las doce y las veinte semanas", &["veinte semanas|duration|P20W|"]),
        ("de las ocho a las catorce semanas", &["catorce semanas|duration|P14W|"]),
        // In the singular `próximo` starts a date and counts nothing.
        (
            "hasta las quince próximo lunes",
            &["hasta las quince|timerange|T15|before", "próximo lunes|date|2024-05-20|"],
        ),
        // A counted word after the minutes takes them from the hour.
        (
            "hasta las trece y catorce semanas",
            &["hasta las trece|timerange|T13|before", "catorce semanas|duration|P14W|"],
        ),
        // A measure that does not agree with `las` counts nothing after it:
        // the hour stays, as it does in `hasta las 20 kilos`.
        ("hasta las veinte kilos", &["hasta las veinte|timerange|T20|before"]),
        ("hasta las 20 kilos", &["hasta las 20|timerange|T20|before"]),
    ]);
    for text in [
        "antes de las quince primeras jornadas",
        "hasta las veinte últimas páginas",
        "hasta las quince siguientes",
        "hasta las quince próximas",
        "de las quince a las veinte primeras",
        "a las veinte mejores universidades",
        "hasta las quince principales empresas",
        "después de las veinte tardes",
        "hasta las veinte mil personas",
        "desde las quince millones de copias",
        "hasta las veinte toneladas",
        "antes de las veinte vueltas",
    ] {
        none(text);
    }
}

/// A number after `y` or `menos` is the minutes of the hour before it or
/// a count, never an hour of its own, whatever follows it. Only after
/// `entre` are the two numbers the bounds of a range.
#[test]
fn a_number_after_y_or_menos_is_no_hour() {
    check(&[
        ("tres y veinte por la noche", &["tres y veinte por la noche|time|T03:20|"]),
        ("cuatro menos veinte por la tarde", &["cuatro menos veinte por la tarde|time|T15:40|"]),
        ("catorce y veinte por la tarde", &["catorce y veinte por la tarde|time|T14:20|"]),
        ("a las tres y veinte en punto", &["tres y veinte|time|T03:20|"]),
        ("tres y veinte en punto", &["tres y veinte|time|T03:20|"]),
        ("y veinte por la noche", &["por la noche|timerange|TNI|"]),
        ("menos veinte por la tarde", &["por la tarde|timerange|TEV|"]),
        ("entre quince y veinte de la tarde", &["entre quince y veinte de la tarde|timerange|(T15,T20,PT5H)|"]),
    ]);
}

/// Two hours with their articles, joined by `a` or `hasta`, are a range
/// with no cue before the first: a query window shows `de las quince a
/// las veinte` from its article on. What the second hour counts, the
/// first counts too.
#[test]
fn two_hours_with_their_articles_are_a_range() {
    check(&[
        ("las quince a las veinte", &["quince a las veinte|timerange|(T15,T20,PT5H)|"]),
        ("las catorce hasta las veintidós", &["catorce hasta las veintidós|timerange|(T14,T22,PT8H)|"]),
        ("las quince a las veinte semanas", &["veinte semanas|duration|P20W|"]),
    ]);
    for text in
        ["las quince a las veinte páginas", "las quince a las veinte por ciento", "las quince a las que se refiere"]
    {
        none(text);
    }
}
