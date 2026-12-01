//! Inline code keeps its original byte positions across block containers.
use turbo_markdown_parser::for_each_code_span;

fn spans(text: &str) -> Vec<(String, String, usize)> {
    let mut out = Vec::new();
    for_each_code_span(text, |code| {
        out.push((code.text.to_owned(), text[code.source.clone()].to_owned(), code.content_start));
    });
    out
}

#[test]
fn quoted_and_list_content_keeps_original_offsets_across_line_endings() {
    for nl in ["\n", "\r", "\r\n"] {
        let text = ["> - café `", ">   Gone", ">   `.", "> - own `Next`", "", "    `Ignored`"].join(nl);
        let rows = spans(&text);
        assert_eq!(rows.len(), 2, "{text:?}: {rows:?}");
        assert_eq!(rows[0], ("Gone".into(), ["`", ">   Gone", ">   `"].join(nl), text.find("Gone").unwrap()));
        assert_eq!(rows[1], ("Next".into(), "`Next`".into(), text.find("Next").unwrap()));
    }
}

#[test]
fn delimiters_padding_and_literal_contexts() {
    let text = r#"a \`escaped\` and `` a`b `` and `   `.
[`Label`](https://example.org/`Hidden` "`Title`") and <i title="`Attr`">ok</i> <!-- `Comment` -->.

[ref]: /x/`Hidden` "`Title`"

> ~~~
> `Block`
> ~~~
"#;
    let got: Vec<_> = spans(text).into_iter().map(|r| r.0).collect();
    assert_eq!(got, ["a`b", "   ", "Label"]);
}

#[test]
fn blocks_and_table_cells_are_independent() {
    let text = "- literal ``\n- `List` and ``\n\n| A | B |\n|---|---|\n| unmatched `` | `Cell` and `` |\n\n# `Heading`";
    let got: Vec<_> = spans(text).into_iter().map(|r| r.0).collect();
    assert_eq!(got, ["List", "Cell", "Heading"]);
}

#[test]
fn commonmark_inline_code_matches_the_reference() {
    use std::collections::BTreeMap;

    let expected: BTreeMap<_, _> =
        include_str!("data/commonmark-code.tsv").lines().map(|row| row.split_once('\t').unwrap()).collect();
    let mut checked = 0;
    for row in include_str!("data/commonmark.tsv").lines() {
        let mut columns = row.split('\t');
        let id = columns.next().unwrap();
        let section = columns.next().unwrap();
        let hex = columns.next().unwrap();
        let bytes: Vec<u8> =
            (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect();
        let markdown = String::from_utf8(bytes).unwrap();
        let mut actual = Vec::new();
        for_each_code_span(&markdown, |code| {
            assert!(markdown[code.source.clone()].starts_with('`'));
            assert!(markdown[code.source.clone()].ends_with('`'));
            assert!(code.source.contains(&code.content_start));
            actual.push(code.text.as_bytes().iter().map(|byte| format!("{byte:02x}")).collect::<String>());
        });
        assert_eq!(actual.join(","), expected.get(id).copied().unwrap_or(""), "example {id}, {section}: {markdown:?}");
        checked += 1;
    }
    assert_eq!(checked, 652);
}

#[test]
fn rendered_links_and_table_width_control_which_code_is_visible() {
    let cases: &[(&str, &[&str])] = &[
        ("[[a](u)](`Visible`)", &["Visible"]),
        ("[a][`Label`] and [`Shown`](dest)\n\n[`label`]: /u", &["Shown"]),
        ("[a][`Missing`]", &["Missing"]),
        ("|h|\n|-|\n|a|`Hidden`|", &[]),
        ("| `left | right` |\n|---|---|\n| `First` | `Second` | `Discard` |", &["First", "Second"]),
        ("|Header|\n|---|\n| `A\\|B` |", &["A|B"]),
        ("> a `x\r\n>   y`", &["x y"]),
    ];
    for &(text, want) in cases {
        assert_eq!(spans(text).into_iter().map(|r| r.0).collect::<Vec<_>>(), want, "{text:?}");
    }
}

#[test]
fn escaped_pipes_keep_source_positions_and_do_not_add_columns() {
    for inner in [r"\|", r" \| "] {
        let text = format!("| H |\n|---|\n| `{inner}` |");
        let coded = spans(&text);
        assert_eq!(coded, vec![("|".into(), format!("`{inner}`"), text.rfind("\\|").unwrap() + 1)]);
    }
    for count in 1..=5 {
        let slashes = "\\".repeat(count);
        let text = format!("|X|Y|\n|-|-|\n| a{slashes}| `One` | `Two` |");
        let got: Vec<_> = spans(&text).into_iter().map(|r| r.0).collect();
        assert_eq!(got, ["One", "Two"], "{text}");
        let text = format!("|X|\n|-|\n| `a{slashes}|b` |");
        assert_eq!(spans(&text)[0].0, format!("a{}|b", "\\".repeat(count - 1)));
    }
}

#[test]
fn code_after_an_empty_inline_html_comment_is_visible() {
    for empty in ["<!-->", "<!--->", "<!---->"] {
        let text = format!("Before {empty} `Visible` <!-- hidden `No` --> end.");
        assert_eq!(spans(&text), vec![("Visible".into(), "`Visible`".into(), text.find("Visible").unwrap())]);
    }
}

#[test]
fn a_reference_definition_before_a_setext_heading_registers_its_label() {
    for underline in ["=======", "-------"] {
        let text = format!("[`Hidden`]: /reference\nSection\n{underline}\n\n[Read][`Hidden`] and `Visible`.");
        assert_eq!(spans(&text), vec![("Visible".into(), "`Visible`".into(), text.find("Visible").unwrap())]);
    }
}

#[test]
fn reference_like_text_inside_headings_and_table_cells_stays_visible() {
    for prefix in ["# [`Shown`]: /reference", "| Name |\n|---|\n| [`Shown`]: /reference |"] {
        let text = format!("{prefix}\n\n[Read][`Shown`]");
        let positions: Vec<_> = spans(&text).into_iter().map(|row| row.2).collect();
        assert_eq!(positions, [text.find("Shown").unwrap(), text.rfind("Shown").unwrap()]);
    }
}
