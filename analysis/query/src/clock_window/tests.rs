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

#[test]
fn a_counted_between_before_a_day_part_starts_at_the_upper_amount() {
    let text = "between 3 and 5 hours from tomorrow morning";
    let (starts, ends) = spans(text);
    let triggers = [false; 8];
    let windows = super::split_before_cues(text, &starts, &ends, vec![(0, 7, 3, 7)], &triggers, false);
    assert_eq!(windows, [(0, 3, 0, 1), (3, 8, 3, 4)]);
}
