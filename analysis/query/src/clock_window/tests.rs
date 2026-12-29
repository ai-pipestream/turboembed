use super::spanish_year;
use super::spelled_day_after_clock;

#[test]
fn hasta_after_a_relative_day_still_ends_a_range() {
    for direction in ["anterior", "posterior"] {
        let text = format!("desde el día {direction} hasta hoy a partir de las 3");
        let (starts, ends) = spans(&text);
        let triggers = [false, false, true, false, false, true, false, false, false, false, true];
        let windows = super::split_before_cues(&text, &starts, &ends, vec![(0, 11, 2, 11)], &triggers, true);
        assert_eq!(windows, [(0, 6, 2, 6), (6, 11, 10, 11)], "{direction}");
    }
}

/// Token spans for text whose tokens are separated by single spaces.
fn spans(text: &str) -> (Vec<u32>, Vec<u32>) {
    let mut at = 0;
    text.split(' ')
        .map(|word| {
            let start = at;
            at += word.len() + 1;
            (start as u32, (start + word.len()) as u32)
        })
        .unzip()
}

#[test]
fn an_english_shaped_month_dates_the_clock_only_in_spanish_text() {
    let text = "a las 6 de dos de mar";
    let (starts, ends) = spans(text);
    assert!(spelled_day_after_clock(text, &starts, &ends, 4, false));
    assert!(!spelled_day_after_clock(text, &starts, &ends, 4, true));

    let text = "a las 6 de dos de marzo";
    let (starts, ends) = spans(text);
    assert!(spelled_day_after_clock(text, &starts, &ends, 4, false));
    assert!(spelled_day_after_clock(text, &starts, &ends, 4, true));
}

/// A Spanish length whose count carries a half belongs to the cue after
/// it as `3 semanas` and `3 horas` do, so the window stays whole: `1 y
/// media semanas después de hoy` moves a day, and a window that ends in
/// an hour (`1 y media horas`, `media hora`, `1 hora y media`) is parsed
/// past its end, into the cue a cut would hand to the next window. A half
/// after the unit (`1 semana y media`) keeps the window whole the same way.
#[test]
fn a_cue_after_a_length_with_a_half_does_not_cut_the_window() {
    let (t, f) = (true, false);
    type Window = (usize, usize, usize, usize);
    let cases: [(&str, &[bool], Window, &[Window]); 9] = [
        ("1 y media semanas después de hoy", &[f, f, t, t, t, f, t], (0, 7, 2, 7), &[(0, 7, 2, 7)]),
        ("una y media semanas después de hoy", &[f, f, t, t, t, f, t], (0, 7, 2, 7), &[(0, 7, 2, 7)]),
        ("1 y media horas después de hoy", &[f, f, t, t, t, f, t], (0, 7, 2, 7), &[(0, 7, 2, 7)]),
        ("1 hora y media después de las 3", &[f, t, f, t, t, f, f, f], (0, 8, 1, 5), &[(0, 8, 1, 5)]),
        ("lunes a viernes media hora después de las 3", &[t, f, t, f, t, t, f, f, f], (0, 9, 0, 6), &[(0, 9, 0, 6)]),
        ("1 semana y media después de las 3", &[f, t, f, t, t, f, f, f], (0, 8, 1, 5), &[(0, 8, 1, 5)]),
        // No count before the half, no `y` before it, and an hour with no
        // amount: still cut.
        ("lunes y media semanas después de hoy", &[t, f, t, t, t, f, t], (0, 7, 0, 7), &[(0, 4, 0, 4), (4, 7, 4, 7)]),
        ("3 a media semanas después de hoy", &[f, f, t, t, t, f, t], (0, 7, 2, 7), &[(0, 4, 2, 4), (4, 7, 4, 7)]),
        (
            "lunes a viernes cada hora después de las 3",
            &[t, f, t, f, t, t, f, f, f],
            (0, 9, 0, 6),
            &[(0, 5, 0, 5), (5, 9, 5, 6)],
        ),
    ];
    for (text, triggers, window, want) in cases {
        let (starts, ends) = spans(text);
        let windows = super::split_before_cues(text, &starts, &ends, vec![window], triggers, true);
        assert_eq!(windows, want, "{text}");
    }
}

/// The event after `y 3 días` takes that length alone, so its window
/// starts there, whether the cue is cut (`después del parto`) or the
/// window ends before it (`tras el parto`). A pair under `entre` or in
/// two units stays together, and so does one with no cue after it.
#[test]
fn a_length_before_an_event_starts_its_own_window() {
    let (t, f) = (true, false);
    type Window = (usize, usize, usize, usize);
    let split: &[Window] = &[(0, 5, 3, 4), (5, 7, 6, 7), (7, 9, 7, 8)];
    let cut: &[Window] = &[(0, 7, 3, 7), (7, 9, 7, 8)];
    let cases: [(&str, &[bool], Window, &[Window]); 8] = [
        ("más de 2 días y 3 días después del parto", &[f, f, f, t, f, f, t, t, f, f], (0, 9, 3, 8), split),
        ("más de 2 meses y 1 mes antes de la boda", &[f, f, f, t, f, f, t, t, f, f, f], (0, 9, 3, 8), split),
        ("más de 2 días y 3 días tras el parto", &[f, f, f, t, f, f, t, f, f, f], (0, 7, 3, 7), &split[..2]),
        ("más de 2 días y 3 días tras el lunes", &[f, f, f, t, f, f, t, f, f, t], (0, 7, 3, 7), &split[..2]),
        ("más de 2 días y 3 días, tras el parto", &[f, f, f, t, f, f, t, f, f, f], (0, 7, 3, 7), &[(0, 7, 3, 7)]),
        ("más de 2 días y 3 noches después del parto", &[f, f, f, t, f, f, t, t, f, f], (0, 9, 3, 8), cut),
        (
            "entre 2 días y 3 días después del parto",
            &[f, f, t, f, f, t, t, f, f],
            (0, 8, 2, 7),
            &[(0, 6, 2, 6), (6, 8, 6, 7)],
        ),
        ("más de 2 días y 3 días", &[f, f, f, t, f, f, t], (0, 7, 3, 7), &[(0, 7, 3, 7)]),
    ];
    for (text, triggers, window, want) in cases {
        let (starts, ends) = spans(text);
        let windows = super::split_before_cues(text, &starts, &ends, vec![window], triggers, true);
        assert_eq!(windows, want, "{text}");
    }
}

#[test]
fn a_counted_between_before_a_day_part_starts_at_the_upper_amount() {
    let text = "between 3 and 5 hours from tomorrow morning";
    let (starts, ends) = spans(text);
    let triggers = [false; 8];
    let windows = super::split_before_cues(text, &starts, &ends, vec![(0, 7, 3, 7)], &triggers, false);
    assert_eq!(windows, [(0, 3, 0, 1), (3, 8, 3, 4)]);
}

/// A Spanish four-digit pair opens a window only when no currency or
/// measure word claims the second number and both endpoints lie within
/// a century of the reference year. Quarters keep their unbounded form.
#[test]
fn spanish_year_pair_refuses_amounts_and_far_endpoints() {
    let year_at = |text: &str, token: &str, ref_year: i64| {
        let (starts, ends) = spans(text);
        let i = text.split(' ').position(|w| w == token).unwrap();
        spanish_year(text, &starts, &ends, i, ref_year)
    };
    // The issue's valid forms, reference 2026.
    for text in ["del 2019 al 2020", "de 2019 a 2020", "entre 2019 y 2020"] {
        assert!(year_at(text, "2019", 2026), "{text}");
    }
    // A price or measure word right after the second number refuses the
    // pair, in the lexicon's own vocabulary (`dólares` folds to `dolares`).
    for (text, first) in [
        ("pisos de 1500 a 2000 euros", "1500"),
        ("entre 1200 y 1500 dólares", "1200"),
        ("de 1000 a 2000 metros", "1000"),
        ("de 1500 a 2000 km", "1500"),
    ] {
        assert!(!year_at(text, first, 2026), "{text}");
    }
    // Page, street and wide pairs sit outside the reference century.
    for (text, first) in
        [("páginas de 1200 a 1300", "1200"), ("calle de 1500 a 1600", "1500"), ("del 1000 al 2000", "1000")]
    {
        assert!(!year_at(text, first, 2026), "{text}");
    }
    // The boundary: one century on either side of the reference year.
    assert!(year_at("del 1926 al 2126", "1926", 2026));
    assert!(!year_at("del 1925 al 1926", "1925", 2026));
    assert!(!year_at("del 2126 al 2127", "2126", 2026));
    // A year list joined by `o` is not refused: `o` is no unit word here.
    assert!(year_at("del 2019 al 2020 o 2021", "2019", 2026));
    // Quarters stay unbounded by the century gate.
    assert!(year_at("T3 1492", "1492", 2026));
    assert!(year_at("t4 2019 y t1 2020", "2019", 2026));
}

/// A comparison head that the reach cut off before a spelled length
/// joins the window, and a head the window already holds does not move
/// its start: the window is never shortened to its head.
#[test]
fn only_a_head_before_the_window_moves_its_start() {
    let start = |text: &str, tok_lo: usize| {
        let (starts, ends) = spans(text);
        super::tail::include_word_before_length(text, &starts, &ends, tok_lo, starts.len(), starts[tok_lo] as usize)
    };
    let cut = "up to a couple of hours after today to Friday";
    assert_eq!(start(cut, 2), 0, "`a couple of hours` with `up to` before the window");
    assert_eq!(start(cut, 1), 0, "`to a couple of hours` with `up` before the window");
    let held = "cheap open max two hours after today to Friday";
    assert_eq!(start(held, 1), "cheap ".len(), "`open max two hours`: the head `max` is in the window");
    // No head before the length: the start stays where it is.
    assert_eq!(start("cheap open a couple of hours after today to Friday", 2), "cheap open ".len());
}
