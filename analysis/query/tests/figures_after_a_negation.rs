//! A `no`, another negation or an adverb before a Spanish cue and a figure
//! (`no antes de 9.30`, `nunca desde 15.30`, `solo desde 15.30`): the
//! negation is read with its cue or the bound is not read, and the word
//! before an adverb decides whether a dotted figure is a clock (#4968,
//! #4997). Each row is held in both query APIs and in the document
//! annotator. Reference: 2026-07-14.

include!("support/three_paths.rs");

/// A `no` between a word of prose and the cue hides no prose: all three
/// paths read no clock there, as they read none without the `no`,
/// and never the bound with its negation dropped. Where no prose comes
/// before the `no`, the negated clock stays on all three paths.
#[test]
fn a_negated_cue_after_prose_is_no_clock() {
    let paths = Paths::new("es");
    for text in [
        "vuelos no antes de 9.30",
        "vuelos no después de 15.30",
        "python no antes de 3.10",
        "vuelos ya no antes de 9.30",
        "vuelos no desde 15.30",
        "horario no después de 15.30.",
    ] {
        assert_eq!(paths.document(text), Vec::<String>::new(), "{text}");
        assert_eq!(paths.one_pass(text).0, Vec::<String>::new(), "{text}");
        assert_eq!(paths.profile(text).0, Vec::<String>::new(), "{text}");
    }
    let gte: Reading<'_> = (&["no antes de 9.30|Gte|T09:30"], "vuelos");
    let bare: Reading<'_> = (&["no antes de 9.30|T09:30"], "vuelos");
    let since: &[&str] = &["no antes de 9.30|Since|T09:30"];
    check(
        "es",
        &[
            ("no antes de 9.30", (gte.0, ""), (bare.0, ""), since),
            // Punctuation, a conjunction or a line break ends the prose.
            ("vuelos, no antes de 9.30", gte, bare, since),
            ("vuelos pero no antes de 9.30", gte, bare, since),
            ("vuelos\nno antes de 9.30", gte, bare, since),
            // A day before the `no` opens the phrase, as with `9:30`.
            (
                "vuelos hoy no antes de 9.30",
                (&["hoy|Range|2026-07-14", "no antes de 9.30|Gte|T09:30"], "vuelos"),
                (&["hoy|2026-07-14", "no antes de 9.30|T09:30"], "vuelos"),
                &["hoy no antes de 9.30|Since|2026-07-14T09:30"],
            ),
            // The article or a colon makes the clock after any word.
            (
                "vuelos no antes de las 9.30",
                (&["no antes de las 9.30|Gte|T09:30"], "vuelos"),
                (&["no antes de las 9.30|T09:30"], "vuelos"),
                &["no antes de las 9.30|Since|T09:30"],
            ),
            (
                "vuelos no antes de 9:30",
                (&["no antes de 9:30|Gte|T09:30"], "vuelos"),
                (&["no antes de 9:30|T09:30"], "vuelos"),
                &["no antes de 9:30|Since|T09:30"],
            ),
        ],
    );
    // A `no` that ends the line above negates nothing here and hides
    // nothing: the clock on the next line reads as it does alone.
    assert_eq!(paths.document("vuelos no\nantes de 9.30"), ["antes de 9.30|Before|T09:30"]);
}

/// An adverb of the cue is no prose: the clock stands after it, and the
/// word before the adverb decides. Every relation word asks for that word.
#[test]
fn an_adverb_before_the_cue_is_no_prose() {
    check(
        "es",
        &[
            (
                "solo desde 15.30",
                (&["desde 15.30|Gte|T15:30"], "solo"),
                (&["desde 15.30|T15:30"], "solo"),
                &["desde 15.30|Since|T15:30"],
            ),
            (
                "justo antes de 9.30",
                (&["antes de 9.30|Lt|T09:30"], "justo"),
                (&["antes de 9.30|T09:30"], "justo"),
                &["antes de 9.30|Before|T09:30"],
            ),
            ("python solo desde 3.10", (&[], "python solo 3.10"), (&[], "python solo 3.10"), &[]),
            ("vuelos solo > 15.30", (&[], "vuelos solo 15.30"), (&[], "vuelos solo 15.30"), &[]),
            ("vuelos cerca de 15.30", (&[], "vuelos cerca 15.30"), (&[], "vuelos cerca 15.30"), &[]),
            ("vuelos posterior a 15.30", (&[], "vuelos posterior 15.30"), (&[], "vuelos posterior 15.30"), &[]),
            ("vuelos más tarde de 15.30", (&[], "vuelos tarde 15.30"), (&[], "vuelos tarde 15.30"), &[]),
            // A day that opens the phrase says a clock after prose too.
            (
                "abierto ayer desde 15.30",
                (&["ayer desde 15.30|Gte|2026-07-13T15:30"], "abierto"),
                (&["ayer desde 15.30|2026-07-13T15:30"], "abierto"),
                &["ayer desde 15.30|Since|2026-07-13T15:30"],
            ),
        ],
    );
}

/// Every adverb of the cue, with and without its accent, leaves the clock
/// alone at the start of a phrase and hides no prose before it, on all
/// three paths.
#[test]
fn every_adverb_of_the_cue_reads_the_same() {
    let paths = Paths::new("es");
    let accented = ["sólo", "también", "aún", "todavía"];
    for adverb in turbo_grammar::lang::es::CUE_ADVERBS.iter().copied().chain(accented) {
        for (text, prose) in [
            (format!("{adverb} desde 15.30"), false),
            (format!("{adverb} no antes de 9.30"), false),
            (format!("python {adverb} desde 3.10"), true),
            (format!("python {adverb} no antes de 3.10"), true),
            (format!("vuelos {adverb} > 15.30"), true),
        ] {
            let expected = usize::from(!prose);
            let counts = [paths.one_pass(&text).0.len(), paths.profile(&text).0.len(), paths.document(&text).len()];
            assert_eq!(counts, [expected; 3], "{text}");
        }
    }
}

/// Every negation but a `no` right before the cue leaves no bound, alone,
/// after prose and beside a day, for a dotted figure, an hour with glued
/// minutes, a clock with a colon or `las`, and a day. The cue without its
/// negation would state the opposite bound, so no path reads that.
#[test]
fn a_negation_the_cue_does_not_take_in_leaves_no_bound() {
    let paths = Paths::new("es");
    let negations = [
        "nunca",
        "tampoco",
        "jamás",
        "ni",
        "sin",
        "ya nunca",
        "casi nunca",
        "no siempre",
        "no muy",
        "no mucho",
        "no justo",
        "no solo",
        "no es",
        "no son",
        "nunca es",
    ];
    let cues = [
        "antes de",
        "después de",
        "desde",
        "hasta",
        "a partir de",
        "más tarde de",
        "posterior a",
        "anterior a",
        "cerca de",
        "alrededor de",
        ">",
        "<=",
    ];
    for (negation, cue) in negations.iter().flat_map(|n| cues.iter().map(move |c| (n, c))) {
        for (lead, figure, tail) in [
            ("", "15.30", ""),
            ("vuelos ", "9.30", ""),
            ("", "9.30", " hoy"),
            ("vuelos ", "15.30", " el viernes"),
            ("reunión ", "9.30", ", luego"),
            ("", "15h30", ""),
            ("", "15h30", " hoy"),
            ("", "9.30", " este mes"),
            ("", "9:30", ""),
            ("vuelos ", "15:30", ""),
            ("", "9:30", " hoy"),
            ("", "las 9.30", ""),
            ("", "las 15:30", ""),
            ("vuelos ", "las 15:30", " el viernes"),
            ("", "el lunes", ""),
            ("vuelos ", "mañana", ""),
            ("", "el 5 de mayo", ""),
            ("", "2020", ""),
        ] {
            // `cerca de` and `alrededor de` bound nothing: a time after them
            // that needs no cue keeps its own reading.
            if matches!(*cue, "cerca de" | "alrededor de") && !matches!(figure, "15.30" | "9.30" | "15h30") {
                continue;
            }
            // These affirm the bound, so only a dotted figure is unread.
            let affirms = matches!(*negation, "no muy" | "no mucho" | "no solo");
            if affirms && !matches!(figure, "15.30" | "9.30") {
                continue;
            }
            let text = format!("{lead}{negation} {cue} {figure}{tail}");
            // The figure is in no mention. A day beside it may stand alone.
            let unread = |mentions: &[String]| mentions.iter().all(|m| !m.contains(figure));
            assert!(unread(&paths.one_pass(&text).0), "{text}: {:?}", paths.one_pass(&text));
            assert!(unread(&paths.profile(&text).0), "{text}: {:?}", paths.profile(&text));
            assert!(unread(&paths.document(&text)), "{text}: {:?}", paths.document(&text));
        }
    }
    // An hour with glued minutes takes no negation at all.
    for text in
        ["tren no 15h30", "tren nunca 15h30", "no a 15h30", "nunca a 15h30", "jamás a 15h30", "tren no solo a 15h30"]
    {
        assert_eq!(paths.one_pass(text).0, Vec::<String>::new(), "{text}");
        assert_eq!(paths.profile(text).0, Vec::<String>::new(), "{text}");
        assert_eq!(paths.document(text), Vec::<String>::new(), "{text}");
    }
}

/// No part of a barred bound is read as a time of its own. A day after the
/// barred clock, another time and a range from one time to another are.
#[test]
fn a_barred_bound_leaves_no_part_of_itself() {
    let paths = Paths::new("es");
    for (text, left) in [
        ("nunca antes de mayo de 2020", None),
        ("nunca hasta el 5 de mayo de 2020", None),
        ("nunca antes de hoy a las 9:30", None),
        ("nunca a partir del lunes a las 5", None),
        ("nunca más tarde de las 9:30", None),
        ("nunca antes de las 5 de la tarde del lunes", Some("lunes")),
        ("nunca antes de 9:30 hoy por la tarde", Some("hoy")),
        ("nunca antes de 9:30, siempre a las 10:30", Some("10:30")),
        ("no a las 15h30", Some("15h30")),
        ("no es antes de julio", None),
        // Another verb after a negation bars a dotted figure, and an hour
        // with glued minutes under a sign, beside a day too.
        ("no sale antes de 9.30 hoy", Some("hoy")),
        ("no sale > 9h30 hoy", Some("hoy")),
        ("nunca más a partir del lunes", None),
        ("ni siquiera antes de las 15.30", None),
        // `que nunca` compares and negates nothing.
        ("mejor que nunca desde 2020", Some("desde 2020")),
        ("más fuerte que nunca desde el lunes", Some("desde el lunes")),
        ("dice que nunca desde el lunes", None),
        ("reunión sin fecha hasta el lunes", Some("hasta el lunes")),
        ("ni hoy", Some("hoy")),
        ("nunca el lunes", Some("lunes")),
        ("nunca desde el lunes hasta el viernes", Some("desde el lunes hasta el viernes")),
    ] {
        let surfaces = |mentions: Vec<String>| -> Vec<String> {
            mentions.iter().map(|m| m.split('|').next().unwrap_or_default().to_owned()).collect()
        };
        let left: Vec<&str> = left.into_iter().collect();
        assert_eq!(surfaces(paths.one_pass(text).0), left, "{text}");
        assert_eq!(surfaces(paths.profile(text).0), left, "{text}");
        assert_eq!(surfaces(paths.document(text)), left, "{text}");
    }
}

/// The hour of a barred bound goes and its day stays, a day in figures as
/// well as a named one.
#[test]
fn a_barred_hour_leaves_its_day_in_figures() {
    let paths = Paths::new("es");
    for (text, day) in [
        ("nunca antes de las 9 del día 15", Some("del día 15|XXXX-XX-15")),
        ("nunca antes de las 9 del 15", Some("15|XXXX-XX-15")),
        ("tampoco desde las 6 del 15", Some("15|XXXX-XX-15")),
        ("jamás hasta las 20 del 12", Some("12|XXXX-XX-12")),
        ("ni después de las 9:30 del quince", Some("quince|XXXX-XX-15")),
        ("nunca > las 9 del 15", Some("15|XXXX-XX-15")),
        ("nunca antes de las 9 del 15 del mes pasado", Some("15 del mes pasado|2026-06-15")),
        ("nunca antes de las 9 del 15 del mes que viene", Some("15 del mes que viene|2026-08-15")),
        ("nunca antes de las 9 del 15 de este mes", Some("15 de este mes|2026-07-15")),
        // June has no 31st: the month is what is left, as without `nunca`.
        ("nunca antes de las 9 del 31 del mes pasado", Some("31 del mes pasado|2026-06")),
        ("nunca antes de las 9 del 15 de junio", Some("15 de junio|XXXX-06-15")),
        ("nunca antes de las 9 del lunes 15", Some("lunes 15|XXXX-WXX-1")),
        // Neither an amount nor the day of the bound itself is left over.
        ("nunca antes de las 9 del 15 %", None),
        ("nunca antes del 15", None),
        ("nunca > las 9:30", None),
    ] {
        let read = |mentions: Vec<String>| -> Vec<String> {
            let times = mentions.iter().filter(|m| !m.contains('%'));
            times
                .map(|m| {
                    let parts: Vec<&str> = m.split('|').collect();
                    format!("{}|{}", parts[0], parts[parts.len() - 1])
                })
                .collect()
        };
        let day: Vec<&str> = day.into_iter().collect();
        assert_eq!(read(paths.one_pass(text).0), day, "{text}");
        assert_eq!(read(paths.profile(text).0), day, "{text}");
        assert_eq!(read(paths.document(text)), day, "{text}");
    }
    // With no negation the day stays in the bound.
    assert_eq!(paths.document("antes de las 9 del 15"), ["antes de las 9 del 15|Before|XXXX-XX-15T09"]);
}

/// `no solo` is not only, `no mucho` is not long: the bound after them
/// holds, and reads as it does without them.
#[test]
fn a_no_that_affirms_the_bound_keeps_it() {
    let paths = Paths::new("es");
    for (text, bounds) in [
        ("no solo desde el lunes", &[("desde el lunes", "Gte", "Since", "XXXX-WXX-1")][..]),
        (
            "no solo desde el lunes sino también desde el martes",
            &[("desde el lunes", "Gte", "Since", "XXXX-WXX-1"), ("desde el martes", "Gte", "Since", "XXXX-WXX-2")],
        ),
        ("no sólo desde 2020", &[("desde 2020", "Gte", "Since", "2020")]),
        ("no solo antes de las 9", &[("antes de las 9", "Lt", "Before", "T09")]),
        ("no solo antes de 9:30", &[("antes de 9:30", "Lt", "Before", "T09:30")]),
        ("no solo desde 15h30", &[("desde 15h30", "Gte", "Since", "T15:30")]),
        ("no solo > 9:30", &[("> 9:30", "Gt", "After", "T09:30")]),
        ("abierto no solo hasta las 5", &[("hasta las 5", "Lt", "Before", "T05")]),
        ("no solo hasta mañana", &[("hasta mañana", "Lt", "Before", "2026-07-15")]),
        ("no solamente desde el lunes", &[("desde el lunes", "Gte", "Since", "XXXX-WXX-1")]),
        ("no mucho después de las 5", &[("después de las 5", "Gt", "After", "T05")]),
        ("no mucho después del lunes", &[("después del lunes", "Gte", "After", "XXXX-WXX-1")]),
        ("no mucho antes de las 9", &[("antes de las 9", "Lt", "Before", "T09")]),
        ("no mucho antes de mañana", &[("antes de mañana", "Lt", "Before", "2026-07-15")]),
        ("no muy antes de las 9", &[("antes de las 9", "Lt", "Before", "T09")]),
    ] {
        let plan: Vec<String> = bounds.iter().map(|(s, op, _, v)| format!("{s}|{op}|{v}")).collect();
        let profile: Vec<String> = bounds.iter().map(|(s, _, _, v)| format!("{s}|{v}")).collect();
        let document: Vec<String> = bounds.iter().map(|(s, _, relation, v)| format!("{s}|{relation}|{v}")).collect();
        assert_eq!(paths.one_pass(text).0, plan, "{text}");
        assert_eq!(paths.profile(text).0, profile, "{text}");
        assert_eq!(paths.document(text), document, "{text}");
    }
}

/// `sin` and `ni` before a sign are no Spanish words in an English query.
#[test]
fn an_english_query_keeps_the_bound_after_ni_and_sin() {
    let paths = Paths::new("en");
    for text in ["sin > 2020", "ni > 2020"] {
        assert_eq!(paths.one_pass(text).0, ["> 2020|Gte|2020"], "{text}");
    }
}

/// A document takes the `no` of every cue in, as a query does. The bound
/// without it would be the opposite one.
#[test]
fn a_document_reads_the_no_of_every_cue() {
    let paths = Paths::new("es");
    for (text, plan, document) in [
        ("no desde 9:30", "Lt|T09:30", "Before|T09:30"),
        ("no desde 15.30", "Lt|T15:30", "Before|T15:30"),
        ("ya no desde 15.30", "Lt|T15:30", "Before|T15:30"),
        ("no a partir de 9:30", "Lt|T09:30", "Before|T09:30"),
        ("no hasta 9:30", "Gte|T09:30", "Since|T09:30"),
        ("no hasta las 15.30", "Gte|T15:30", "Since|T15:30"),
        ("no más tarde de 9:30", "Lte|T09:30", "Until|T09:30"),
        ("no más tarde de 15.30", "Lte|T15:30", "Until|T15:30"),
        ("no posterior a 15.30", "Lte|T15:30", "Until|T15:30"),
        ("no anterior a 9:30", "Gte|T09:30", "Since|T09:30"),
        ("no desde el lunes", "Lt|XXXX-WXX-1", "Before|XXXX-WXX-1"),
        ("no hasta el lunes", "Gte|XXXX-WXX-1", "Since|XXXX-WXX-1"),
        ("no a partir del 5 de mayo", "Lt|XXXX-05-05", "Before|XXXX-05-05"),
        ("no hasta 2020", "Gte|2020", "Since|2020"),
        ("no antes de 9:30", "Gte|T09:30", "Since|T09:30"),
    ] {
        let mention = text.trim_start_matches("ya ");
        assert_eq!(paths.one_pass(text).0, [format!("{mention}|{plan}")], "{text}");
        assert_eq!(paths.document(text), [format!("{mention}|{document}")], "{text}");
    }
    assert_eq!(paths.one_pass("no antes de 9.30 hoy").0, ["no antes de 9.30|Gte|T09:30", "hoy|Range|2026-07-14"]);
    assert_eq!(paths.document("no antes de 9.30 hoy"), ["no antes de 9.30|Since|T09:30", "hoy|None|2026-07-14"]);
    // The grammar takes no `no` in before a sign, so a document reads none.
    for text in ["no > 15.30", "ya no <= 9.30", "vuelos, no > 15.30", "no > 15.30 hoy", "no <= 15h30 hoy"] {
        assert!(paths.document(text).iter().all(|m| !m.contains("30")), "{text}");
        assert!(paths.one_pass(text).0.iter().any(|m| m.starts_with("no ")), "{text}");
    }
    // Before any other time the document keeps the time and states no bound.
    for (text, document, plan) in [
        ("no > 9:30", "9:30|None|T09:30", "no > 9:30|Lte|T09:30"),
        ("no >= 2020", "2020|None|2020", "no >= 2020|Lt|2020"),
        ("no > 3 días", "3 días|None|P3D", "no > 3 días|Lte|P3D"),
    ] {
        assert_eq!(paths.document(text), [document], "{text}");
        assert_eq!(paths.one_pass(text).0, [plan], "{text}");
    }
}

/// Two adverbs, or a `no` before a sign or before `a partir de`, hide no
/// prose either.
#[test]
fn a_no_and_a_second_adverb_hide_no_prose() {
    let paths = Paths::new("es");
    for text in ["vuelos no > 15.30", "vuelos ya no a partir de 15.30", "vuelos casi siempre antes de 9.30"] {
        assert_eq!(paths.one_pass(text).0, Vec::<String>::new(), "{text}");
        assert_eq!(paths.profile(text).0, Vec::<String>::new(), "{text}");
        assert_eq!(paths.document(text), Vec::<String>::new(), "{text}");
    }
}

/// A counted length before the hour moves it, and a negation before the
/// length is before the move, not before the hour. A document reads the
/// one moved time there, as both query paths do and as it does without
/// the negation, and never the end of the move as a bound of its own
/// (`antes de 9h30 hoy`).
#[test]
fn a_negation_before_a_counted_move_splits_nothing() {
    let paths = Paths::new("es");
    for (text, plain) in [
        ("no 3 días antes de 9h30 hoy", "3 días antes de 9h30 hoy"),
        ("no es 3 días antes de 9h30 hoy", "3 días antes de 9h30 hoy"),
        ("ya no 3 días antes de 9h30 hoy", "3 días antes de 9h30 hoy"),
        ("no 3 horas antes de 9.30", "3 horas antes de 9.30"),
        ("ni 3 horas antes de 9.30", "3 horas antes de 9.30"),
        ("no 3 horas después de 15.30 hoy", "3 horas después de 15.30 hoy"),
        ("no dos horas antes de 9.30", "dos horas antes de 9.30"),
        ("no 3 días a partir de 9h30 hoy", "3 días a partir de 9h30 hoy"),
        ("ni 3 horas a partir de 9.30", "3 horas a partir de 9.30"),
    ] {
        assert_eq!(paths.document(text), paths.document(plain), "{text}");
        assert_eq!(paths.one_pass(text).0, paths.one_pass(plain).0, "{text}");
        assert_eq!(paths.profile(text).0, paths.profile(plain).0, "{text}");
    }
    for text in ["nunca más de 3 días después de 9h30 hoy", "no menos de 3 días desde 9h30 hoy"] {
        let read = paths.document(text);
        assert!(read.iter().all(|m| !m.starts_with("9h30") && !m.starts_with("desde")), "{text}: {read:?}");
        assert_eq!(read.len(), 1, "{text}: {read:?}");
    }
}

/// Right after a word, a length and `desde` or `a partir de` say how long
/// and from when: the length and the bound read on their own on every path,
/// also with a day after the hour and behind `nunca`, `tampoco` or `no
/// solo`. `antes de` and `después de` still move the hour.
#[test]
fn a_length_from_a_dotted_hour_after_a_word_moves_nothing() {
    let paths = Paths::new("es");
    for (text, want) in [
        ("abierto 24 horas desde 9.30", ["24 horas", "desde 9.30"]),
        ("trabaja 8 horas a partir de 9.30", ["8 horas", "a partir de 9.30"]),
        ("cerrado 48 horas a partir de 9.30", ["48 horas", "a partir de 9.30"]),
        ("reunión dos horas a partir de 15.30", ["dos horas", "a partir de 15.30"]),
        ("tampoco 3 horas a partir de 9.30", ["3 horas", "a partir de 9.30"]),
        ("nunca 3 horas desde 9.30", ["3 horas", "desde 9.30"]),
        ("no solo 3 horas a partir de 9.30", ["3 horas", "a partir de 9.30"]),
        ("abierto 3 horas a partir de 9.30 el lunes", ["3 horas", "a partir de 9.30"]),
        ("no abierto 3 horas desde 15.30 hoy", ["3 horas", "desde 15.30"]),
    ] {
        for read in [paths.document(text), paths.one_pass(text).0, paths.profile(text).0] {
            let surfaces: Vec<&str> = read.iter().take(2).map(|m| m.split('|').next().unwrap()).collect();
            assert_eq!(surfaces, want, "{text}: {read:?}");
        }
    }
    for text in ["abierto 3 horas antes de 9.30", "abierto 3 horas después de 9.30"] {
        for read in [paths.document(text), paths.one_pass(text).0, paths.profile(text).0] {
            assert_eq!(read.len(), 1, "{text}: {read:?}");
        }
    }
}

/// The day right after a cue is that cue's day. The bound behind it stands
/// alone on every path and takes no day from the cue: `desde hoy` keeps
/// its bound and a counted move keeps its day. After a word of prose the
/// day opens the bound and makes the figure a clock, as before.
#[test]
fn a_bound_takes_no_day_from_the_cue_before_it() {
    let paths = Paths::new("es");
    let rows: [(&str, &[&str]); 8] = [
        ("desde hoy antes de 9.30", &["desde hoy", "antes de 9.30"]),
        ("desde ayer desde 15.30", &["desde ayer", "desde 15.30"]),
        ("3 días desde hoy antes de 9.30", &["3 días desde hoy", "antes de 9.30"]),
        ("entrega 3 días desde hoy después de 15.30", &["3 días desde hoy", "después de 15.30"]),
        ("una semana desde mañana a partir de 9.30", &["una semana", "desde mañana", "a partir de 9.30"]),
        ("no 3 días desde hoy antes de 9.30", &["3 días desde hoy", "antes de 9.30"]),
        ("entrega mañana antes de 9.30", &["mañana antes de 9.30"]),
        ("abierto ayer desde 15.30", &["ayer desde 15.30"]),
    ];
    for (text, want) in rows {
        for read in [paths.document(text), paths.one_pass(text).0, paths.profile(text).0] {
            let surfaces: Vec<&str> = read.iter().map(|m| m.split('|').next().unwrap()).collect();
            assert_eq!(surfaces, want, "{text}: {read:?}");
        }
    }
}
