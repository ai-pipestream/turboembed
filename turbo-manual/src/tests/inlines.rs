use super::{html, refused};

fn p(body: &str) -> String {
    let html = html(body);
    html.strip_prefix("<p>").and_then(|rest| rest.strip_suffix("</p>\n")).unwrap_or_else(|| panic!("{html}")).to_owned()
}

#[test]
fn emphasis_and_strong() {
    assert_eq!(p("a *b* c"), "a <em>b</em> c");
    assert_eq!(p("a _b_ c"), "a <em>b</em> c");
    assert_eq!(p("a **b** c"), "a <strong>b</strong> c");
    assert_eq!(p("a __b__ c"), "a <strong>b</strong> c");
    assert_eq!(p("***both***"), "<em><strong>both</strong></em>");
    assert_eq!(p("**bold and _both_**"), "<strong>bold and <em>both</em></strong>");
    assert_eq!(p("*a **b** c*"), "<em>a <strong>b</strong> c</em>");
    assert_eq!(p("*a*b*"), "<em>a</em>b*");
}

#[test]
fn markers_that_are_not_emphasis_stay_text() {
    assert_eq!(p("2 * 3 * 4"), "2 * 3 * 4");
    assert_eq!(p("snake_case_name and a_b"), "snake_case_name and a_b");
    assert_eq!(p("5* and done"), "5* and done");
    assert_eq!(p(r"\*not emphasis\* and \_this\_"), "*not emphasis* and _this_");
}

#[test]
fn ambiguous_emphasis_is_refused_with_a_way_to_write_it() {
    refused("an *open marker", 6, "never closed");
    refused("line one\nthe _open marker", 7, r"`\_`");
    refused("**bold *both***", 6, "overlap or differ in length");
    refused("*a _b* c_", 6, "overlap or differ in length");
    refused("**a*b**", 6, "overlap or differ in length");
    refused("a ****b**** c", 6, "more than three");
}

#[test]
fn code_spans() {
    assert_eq!(p("use `a < b` here"), "use <code>a &lt; b</code> here");
    assert_eq!(p("`` a ` b ``"), "<code>a ` b</code>");
    assert_eq!(p("`*not emphasis*`"), "<code>*not emphasis*</code>");
    assert_eq!(p("`one\n  two`"), "<code>one two</code>");
    refused("an `open span", 6, "never closed");
}

#[test]
fn links() {
    assert_eq!(p("[site](https://example.com/a?b=1&c=2)"), "<a href=\"https://example.com/a?b=1&amp;c=2\">site</a>");
    assert_eq!(p("[t](https://e.com \"the title\")"), "<a href=\"https://e.com\" title=\"the title\">t</a>");
    assert_eq!(p("[*a* `b`](https://e.com)"), "<a href=\"https://e.com\"><em>a</em> <code>b</code></a>");
    assert_eq!(p("<https://e.com/x>"), "<a href=\"https://e.com/x\">https://e.com/x</a>");
    assert_eq!(p("[a](<https://e.com/a b>)"), "<a href=\"https://e.com/a b\">a</a>");
    assert_eq!(p("[a](https://e.com/f_(x))"), "<a href=\"https://e.com/f_(x)\">a</a>");
    assert_eq!(p("a [bracket] and [another]"), "a [bracket] and [another]");
    assert_eq!(p("see [here](#t)"), "see <a href=\"#t\">here</a>");
}

#[test]
fn links_to_the_repository_and_to_lessons() {
    let repo = "https://github.com/ai-pipestream/turboembed/blob/main/";
    assert_eq!(p("[doc](../../docs/grpc.md#flags)"), format!("<a href=\"{repo}docs/grpc.md#flags\">doc</a>"));
    assert_eq!(p("[up](../blocks.md)"), format!("<a href=\"{repo}manual/blocks.md\">up</a>"));
    assert_eq!(p("[next](other.md)"), "<a href=\"/learn/part/other\">next</a>");
    assert_eq!(
        p("[next](../start/first-call.md#the-pieces)"),
        "<a href=\"/learn/start/first-call#the-pieces\">next</a>"
    );
    assert_eq!(p("![The cuts](../figures/cuts.svg)"), "<img src=\"/learn/figures/cuts.svg\" alt=\"The cuts\">");
}

#[test]
fn links_that_are_refused() {
    refused("[a](javascript:alert(1))", 6, "not a link a lesson may carry");
    refused("[a](data:text/html,x)", 6, "not a link a lesson may carry");
    refused("[a](/etc/passwd)", 6, "relative to the lesson's own file");
    refused("[a](../../../outside.md)", 6, "leaves the repository");
    refused("[a][ref]", 6, "reference link");
    refused("[a](https://e.com", 6, "does not close");
    refused("[a]()", 6, "no destination");
    refused("[a [b](https://e.com) c](https://e.com)", 6, "link inside a link");
    refused("text\n\n[ref]: https://e.com", 8, "link reference definition");
    refused("see [here](#nowhere)", 6, "`#nowhere` is no heading of this lesson");
    refused("![x](https://e.com/x.png)", 6, "not under `manual/figures/`");
    refused("![x](../../docs/images/x.png)", 6, "not under `manual/figures/`");
    refused("![](../figures/x.svg)", 6, "say in the brackets what the image shows");
}

#[test]
fn text_cannot_inject_markup() {
    assert_eq!(p("a < b > c & d \"e\""), "a &lt; b &gt; c &amp; d &quot;e&quot;");
    assert_eq!(p(r"\<script\>alert(1)\</script\>"), "&lt;script&gt;alert(1)&lt;/script&gt;");
    assert_eq!(p("[a](https://e.com/\"onmouseover=\"x)"), "<a href=\"https://e.com/&quot;onmouseover=&quot;x\">a</a>");
    assert_eq!(
        p("[a](https://e.com \"t\\\" onclick=\\\"x\")"),
        "<a href=\"https://e.com\" title=\"t&quot; onclick=&quot;x\">a</a>"
    );
    assert_eq!(
        p(r#"![a "b" \<c\>](../figures/x.svg)"#),
        "<img src=\"/learn/figures/x.svg\" alt=\"a &quot;b&quot; &lt;c&gt;\">"
    );
    refused("a <script>alert(1)</script>", 6, "raw HTML");
    refused("a <b>bold</b>", 6, "raw HTML");
    refused("line\n<!-- comment -->", 7, "raw HTML");
    refused("a &lt; b", 6, "entity reference");
    refused("a &#60; b", 6, "entity reference");
}

#[test]
fn line_breaks() {
    assert_eq!(p("one\ntwo"), "one\ntwo");
    assert_eq!(p("one\\\ntwo"), "one<br>\ntwo");
    assert_eq!(p("one  \ntwo"), "one<br>\ntwo");
    assert_eq!(p("one \n   two"), "one\ntwo");
}
