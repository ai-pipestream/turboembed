use super::{html, lesson, refused};

#[test]
fn headings_get_stable_ids() {
    let lesson =
        lesson("# T\n\n## The pieces\n\n### What `map` does, exactly?\n\n## The pieces\n\n## Closed ##\n").unwrap();
    let ids: Vec<(u8, &str, &str)> =
        lesson.headings.iter().map(|h| (h.level, h.id.as_str(), h.text.as_str())).collect();
    assert_eq!(
        ids,
        [
            (1, "t", "T"),
            (2, "the-pieces", "The pieces"),
            (3, "what-map-does-exactly", "What map does, exactly?"),
            (2, "the-pieces-1", "The pieces"),
            (2, "closed", "Closed"),
        ]
    );
    assert!(lesson.html.contains("<h3 id=\"what-map-does-exactly\">What <code>map</code> does, exactly?</h3>\n"));
}

#[test]
fn the_title_heading_is_held_to_the_header() {
    let faults = lesson("# Another title\n").unwrap_err();
    assert_eq!((faults[0].line, faults.len()), (4, 1));
    assert!(faults[0].message.contains("`# Another title` and the header's title `T` differ"));
    let faults = lesson("Only a paragraph.\n").unwrap_err();
    assert!(faults[0].message.contains("has no `# T` heading"));
    let faults = lesson("# T\n\n# T\n").unwrap_err();
    assert!(faults[0].message.contains("more than one `#` heading"));
}

#[test]
fn paragraphs_and_lists() {
    assert_eq!(html("one\n\ntwo\n"), "<p>one</p>\n<p>two</p>\n");
    assert_eq!(html("- a\n- b\n"), "<ul>\n<li>a</li>\n<li>b</li>\n</ul>\n");
    assert_eq!(html("1. a\n2. b\n"), "<ol>\n<li>a</li>\n<li>b</li>\n</ol>\n");
    assert_eq!(html("3. a\n4. b\n"), "<ol start=\"3\">\n<li>a</li>\n<li>b</li>\n</ol>\n");
    assert_eq!(html("- a\n\n- b\n"), "<ul>\n<li>\n<p>a</p>\n</li>\n<li>\n<p>b</p>\n</li>\n</ul>\n");
    assert_eq!(
        html("- a\n  - nested *item*\n- b\n"),
        "<ul>\n<li>a<ul>\n<li>nested <em>item</em></li>\n</ul>\n</li>\n<li>b</li>\n</ul>\n"
    );
    assert_eq!(html("- one\n  two\n"), "<ul>\n<li>one\ntwo</li>\n</ul>\n");
}

#[test]
fn quotes_and_alerts() {
    assert_eq!(html("> one\n> two\n"), "<blockquote>\n<p>one\ntwo</p>\n</blockquote>\n");
    assert_eq!(
        html("> [!NOTE]\n> A *note*\n> on two lines.\n"),
        "<aside class=\"alert alert-note\">\n<p class=\"alert-title\">Note</p>\n<p>A <em>note</em>\non two lines.</p>\n</aside>\n"
    );
    assert_eq!(
        html("> [!WARNING]\n> First.\n>\n> - item\n"),
        "<aside class=\"alert alert-warning\">\n<p class=\"alert-title\">Warning</p>\n<p>First.</p>\n<ul>\n<li>item</li>\n</ul>\n</aside>\n"
    );
    for (kind, title) in [("TIP", "Tip"), ("IMPORTANT", "Important"), ("CAUTION", "Caution")] {
        assert!(html(&format!("> [!{kind}]\n> x\n")).contains(&format!("<p class=\"alert-title\">{title}</p>")));
    }
    refused("> [!DANGER]\n> x\n", 6, "`[!DANGER]` is not an alert");
    refused("> [!NOTE]\n", 6, "an alert with no text");
}

#[test]
fn tables() {
    assert_eq!(
        html("| A | B | C |\n|:--|:-:|--:|\n| 1 | `x` | *y* |\n| 2 | | z \\| w |\n"),
        "<div class=\"table\"><table>\n<thead>\n<tr><th>A</th><th class=\"align-center\">B</th><th class=\"align-right\">C</th></tr>\n</thead>\n\
         <tbody>\n<tr><td>1</td><td class=\"align-center\"><code>x</code></td><td class=\"align-right\"><em>y</em></td></tr>\n\
         <tr><td>2</td><td class=\"align-center\"></td><td class=\"align-right\">z | w</td></tr>\n</tbody>\n</table></div>\n"
    );
    assert!(html("| A |\n|---|\n| `a \\| b` |\n").contains("<td><code>a | b</code></td>"));
    refused("| A | B |\n|---|---|\n| 1 | `a | b` |\n", 8, "write `\\|`");
    refused("| A | B |\n|---|---|\n| 1 |\n", 8, "this row has 1 cells and the table's header has 2");
}

#[test]
fn an_ordered_list_starts_where_it_says() {
    assert_eq!(html("123456789. a\n"), "<ol start=\"123456789\">\n<li>a</li>\n</ol>\n");
    // Past nine digits CommonMark reads no list item.
    assert!(!html("12345678901234567890. a\n").contains("<ol>"));
}

#[test]
fn fenced_code() {
    assert_eq!(html("```\na < b\n```\n"), "<pre><code>a &lt; b\n</code></pre>\n");
    assert_eq!(
        html("```sh\ncargo test\n\n  indented\n```\n"),
        "<pre><code class=\"language-sh\">cargo test\n\n  indented\n</code></pre>\n"
    );
    assert_eq!(html("~~~text\n```\n~~~\n"), "<pre><code class=\"language-text\">```\n</code></pre>\n");
    assert_eq!(
        html("````text\n```turbo run nothing\nx\n```\n````\n"),
        "<pre><code class=\"language-text\">```turbo run nothing\nx\n```\n</code></pre>\n"
    );
    // The container's prefix is taken off each line of the code.
    assert_eq!(
        html("1. step\n\n   ```sh\n   run\n     more\n   ```\n"),
        "<ol>\n<li>\n<p>step</p>\n<pre><code class=\"language-sh\">run\n  more\n</code></pre>\n</li>\n</ol>\n"
    );
    assert_eq!(html("> ```\n> quoted\n> ```\n"), "<blockquote>\n<pre><code>quoted\n</code></pre>\n</blockquote>\n");
}

#[test]
fn blocks_outside_the_subset_are_refused_with_their_line() {
    refused("text\n\n<div>html</div>\n", 8, "raw HTML");
    refused("text\n\n    indented code\n", 8, "indented by four spaces");
    refused("Underlined\n==========\n", 6, "underlined with `=` or `-`");
    refused("text\n\n---\n\nmore\n", 8, "no block of the subset");
    refused("text\n\n```sh\nnever closed\n", 8, "never closed");
    refused("- [ ] a task\n", 6, "task list item");
    refused("```sh extra\nx\n```\n", 6, "`extra` on a fence line");
    refused("```<b>\nx\n```\n", 6, "not a language name");
    refused("text[^1]\n\n[^1]: the note\n", 8, "a footnote: put the note in the text, or in a `> [!NOTE]` quote");
}

#[test]
fn every_fault_of_a_lesson_is_reported_in_line_order() {
    let faults = lesson("# T\n\nan *open\n\n<div>\n\n```turbo run nothing\n```\n").unwrap_err();
    let lines: Vec<u32> = faults.iter().map(|fault| fault.line).collect();
    assert_eq!(lines, [6, 8, 10]);
}

#[test]
fn generated_heading_ids_cannot_be_reused_by_explicit_suffixes() {
    let lesson = lesson("# T\n\n## Step\n\n## Step\n\n## Step-1\n\n## Step-2\n\n## Step\n").unwrap();
    let ids: Vec<_> = lesson.headings.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(ids, ["t", "step", "step-1", "step-1-1", "step-2", "step-3"]);
}
