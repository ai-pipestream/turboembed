use turbo_tokenize::{TokenizerOptions, simple_spans, whitespace_spans};

#[test]
fn all_seven_line_breaks_have_literal_spans() {
    let text = "a\rb\nc\u{b}d\u{c}e\u{85}f\u{2028}g\u{2029}h";
    let expected = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 8),
        (8, 9),
        (9, 11),
        (11, 12),
        (12, 15),
        (15, 16),
        (16, 19),
        (19, 20),
    ];
    for run in [simple_spans, whitespace_spans] {
        let mut spans = Vec::new();
        run(text, TokenizerOptions { keep_newlines: true }, &mut spans);
        let got: Vec<(u32, u32)> = spans.iter().map(|s| (s.start, s.end)).collect();
        assert_eq!(got, expected);
    }
}
