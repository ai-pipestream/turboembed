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
