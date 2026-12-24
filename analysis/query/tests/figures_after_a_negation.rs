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

/// `nunca`, `tampoco` and a `no` parted from the cue by an adverb negate
/// what follows, and no path reads the bound they state. The cue without
/// its negation would state the opposite one, so no path reads that.
#[test]
fn a_negation_the_cue_does_not_take_in_leaves_no_bound() {
    let paths = Paths::new("es");
    for negation in
        ["nunca", "tampoco", "ya nunca", "casi nunca", "no siempre", "no muy", "no mucho", "no justo", "no solo"]
    {
        for cue in ["antes de 9.30", "después de 15.30", "desde 15.30", "hasta 15.30", "cerca de 15.30", "> 15.30"] {
            for lead in ["", "vuelos "] {
                let text = format!("{lead}{negation} {cue}");
                assert_eq!(paths.one_pass(&text).0, Vec::<String>::new(), "{text}");
                assert_eq!(paths.profile(&text).0, Vec::<String>::new(), "{text}");
                assert_eq!(paths.document(&text), Vec::<String>::new(), "{text}");
            }
        }
    }
    // An hour with glued minutes takes no negation at all.
    for text in ["tren no 15h30", "tren nunca 15h30", "no a 15h30", "nunca a 15h30", "tren no solo a 15h30"] {
        assert_eq!(paths.one_pass(text).0, Vec::<String>::new(), "{text}");
        assert_eq!(paths.profile(text).0, Vec::<String>::new(), "{text}");
        assert_eq!(paths.document(text), Vec::<String>::new(), "{text}");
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
    // The grammar takes no `no` in before a sign, so a document reads none.
    for text in ["no > 15.30", "ya no <= 9.30", "vuelos, no > 15.30", "no > 15.30 hoy"] {
        assert!(paths.document(text).iter().all(|m| !m.contains(".30|")), "{text}");
        assert!(paths.one_pass(text).0.iter().any(|m| m.starts_with("no ")), "{text}");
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
