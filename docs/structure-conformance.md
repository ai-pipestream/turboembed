# Markdown structure conformance

Issue #948 adds raw HTML blocks, footnote definitions, list tightness and
aligned-column plain-text tables. No runtime dependency was added.
`StructureAnnotator::VERSION` is 1. New `LooseList` and `Html` block tags
are appended after the 14 existing tags in both graph and server codecs;
existing tag numbers and the `Structure` column layout stay unchanged.

## Reading inline code

`turbo_markdown_parser::for_each_code_span` visits code in headings,
paragraphs, and GFM pipe-table cells in document order. Each value includes
the normalized text, the byte range of its backtick delimiters in the
original UTF-8 input, and the first content byte. Use the content offset
for line diagnostics when the opening delimiter is on another line.

```rust
use turbo_markdown_parser::for_each_code_span;

let input = "> Send `\n> Request.id\n> ` next.";
for_each_code_span(input, |code| {
    assert_eq!(code.text, "Request.id");
    assert_eq!(code.content_start, input.find("Request.id").unwrap());
});
```

Matching backtick runs have equal lengths. A line break inside a span
becomes a space, and one padding space at each end is removed when
the code also contains a non-space character. Inline code in a link label
is visible. Link destinations, titles, raw HTML markup, and fenced or
indented code blocks contribute no spans.

## Reference and scope

The unmodified [CommonMark 0.31.2 examples](https://spec.commonmark.org/0.31.2/spec.json)
come from spec revision `9103e341a973013013bb1a80e13567007c5cef6f`.
The JSON SHA-256 is
`d431b29d97b6f73e69d547109cf5081578fac931e72afe95639ebe766c1b2a20`.
John MacFarlane's spec examples are CC-BY-SA-4.0; the upstream notice is
`analysis/markdown-parser/tests/data/LICENSE.commonmark`. The transformed fixture
keeps that licence. Hex encoding preserves every input byte, including
control characters, without embedding control characters in source files.

The offline oracle is [cmark 0.31.1](https://github.com/commonmark/cmark/tree/bb3678d7a73cb02d35c8876ecd097072636200a8),
revision `bb3678d7a73cb02d35c8876ecd097072636200a8`, BSD-2-Clause.
Its source archive SHA-256 is
`3da93db5469c30588cfeb283d9d62edfc6ded9eb0edc10a4f5bbfb7d722ea802`.
`analysis/markdown-parser/reference/commonmark.py` first requires cmark to render
all 652 published HTML outputs exactly. It then extracts cmark's XML block
trees, heading levels and tightness flags into the committed TSV. The TSV
SHA-256 is `16b52a93d83391f3071d0a30bb4184dc887c75f1bc54982731ee7707f86a5e2c`.
The companion `commonmark-code.tsv` records the inline code text from the
same XML under the fixture's CC-BY-SA-4.0 licence. Supply its path as the
fourth argument to `commonmark.py` to regenerate it. Rust checks the code
values for all 652 examples, including examples with zero inline spans.
Separate tests check byte offsets across nested containers and line endings.
No reference executable or Python package is needed by the Rust tests.

The comparison removes cmark thematic-break nodes, which this layer does
not emit, and our section wrappers, which cmark does not emit. It checks
all remaining parent indexes, kinds, heading levels and list flags. It
does not claim inline rendering or exact agreement with cmark's source
positions. Separate offset tests validate UTF-8 spans and project the new
blocks and table cells through whitespace normalization, then back to the
original text. The graph codec also round-trips the new kinds.

| Corpus section | Matching block trees | Total |
| --- | ---: | ---: |
| HTML blocks | 44 | 44 |
| Block quotes | 25 | 25 |
| List items | 48 | 48 |
| Lists | 25 | 26 |
| ATX headings | 18 | 18 |
| Setext headings | 26 | 27 |
| Indented and fenced code | 41 | 41 |
| All spec examples | 577 | 652 |
| Baseline `0edf2f35`, all examples | 500 | 652 |

The 75 remaining differences are 74 examples containing link reference
definitions, which stay paragraphs, and example 96, where the front-matter
extension consumes the opening YAML-like block. They are actual block-tree
differences. They are not counted as matches or excused as inline-only tests.
Matching an inline-only example means only that its surrounding block tree
matches.

### Recorded block differences

The [difference ledger](../analysis/markdown-parser/tests/data/commonmark-differences.tsv)
records all 75 examples as tab-separated fields: example number, upstream
section, reason, actual tree, and upstream tree. `<empty>` denotes an empty
tree. Trees use `Kind:parent-index:heading-level`; parent `-1` is a root and levels are zero outside headings. The ledger uses the same
CC-BY-SA-4.0 licence and upstream notice as the original fixture.

`commonmark_block_trees` checks the exact ledger contents as well as the
original 577 count and all 75 example numbers. An incorrect tree changing
to a different incorrect tree now fails, even when the pass count and
failing example numbers stay the same. The upstream trees remain the
reference; this ledger does not replace them with the implementation's
output.

| Upstream section | Different examples | Cause |
| --- | ---: | --- |
| Backslash escapes | 1 | Link reference definition remains a block |
| Entity and numeric character references | 1 | Link reference definition remains a block |
| Setext headings | 1 | Front matter takes precedence, example 96 |
| Link reference definitions | 17 | Definition blocks are not consumed |
| Lists | 1 | Definition inside a list remains a paragraph, example 317 |
| Links | 40 | Definition blocks are not consumed |
| Images | 14 | Definition blocks are not consumed |

Reference definitions are a known unsupported block rule, including their
continuation lines, titles, escapes, and effect inside containers. For
example, CommonMark example 207 (`[foo]: /url`) produces no visible block;
the annotator preserves a paragraph. Example 317 retains a definition as a
list paragraph. Supporting this rule later requires block parsing changes,
not merely an inline renderer. The current parser preserves those source
bytes and makes no link-resolution claim.

Example 96 starts with `---`, then `Foo`, then `---`. The annotator treats
that prefix as front matter. CommonMark instead reads thematic-break and
setext-heading syntax. Front matter remains an intentional Markdown
extension; the test retains the CommonMark expectation and records the
difference.

The documentation option for #948 is complete with these limitations
stated. This is **577/652 block-tree agreement**, not complete CommonMark
conformance. No example has been removed, reclassified as a passing test,
or assigned an altered upstream expectation.

Footnotes and plain-text column tables are extensions, outside CommonMark.
Footnote bodies are opaque and indented 4 columns relative to their current
container; footnote references are not resolved. Plain tables need at least
2 aligned rows and 2 columns, separated by multiple spaces or a tab. This
is a conservative text heuristic, not a terminal-width or PDF layout reader.

## Verification

The structure suite includes 652 reference examples, CR/LF/CRLF and Unicode
offset checks, graph round trips, normalization projection and mixed block
combinations. Server codec tests preserve old tag numbers and round-trip
new tags. Grouping continues to classify loose lists as navigation.

`commonmark_blocks_project_through_crlf_and_back` expands line endings in
all 652 upstream inputs through a derived `View`, then runs the actual
`StructureProjector`. It checks unchanged kinds, parents and depths,
forward projection, reverse projection to source bytes, and exact block
text recovery. Both source and projected layers pass document span checks.
This includes the 75 documented block differences: disagreement with
CommonMark does not waive offset correctness. Existing tests separately
cover whitespace collapse, Unicode, tables, HTML and footnotes.

| #948 acceptance | Evidence and limit |
| --- | --- |
| Pinned spec test and documented count | 652 unchanged upstream examples, 577 matches, exact 75-case difference ledger |
| Exact offsets and `StructureProjector` | Full-spec CRLF projection test plus existing normalization, Unicode and extension tests |
| Real inputs, no mocks | Published CommonMark text, existing EWT timing input, actual annotator/projector calls |
| fmt, clippy and source hygiene | Required follow-up PR checks; all touched Rust files remain below 500 lines |
| No slowdown on existing path | Corrected release receipt below, with original binary/source hashes and shared-host limits preserved |

The follow-up only changes tests and this documentation. Parser and
projector code are unchanged, so no new timing result is asserted. The
release measurements below remain historical evidence for the feature
implementation, not measurements of later main revisions.

To regenerate the oracle, pass the downloaded spec JSON, the pinned cmark
executable and an output file to `analysis/markdown-parser/reference/commonmark.py`.
Run `cargo test --locked -p turbo-markdown-parser -p turbo-structure` to
check the committed parser fixtures and their projection through document views.

## Original release timing (blocked head)

This section preserves the original `caaa750960aad8679eec60a6bbb69084300ab6ae`
measurement. The corrected implementation and complete raw paired evidence
are recorded below.

Baseline `0edf2f35` and this branch used the same benchmark example,
release profile, AMD Ryzen 9 9950X3D host and CPU affinity (logical CPU 4).
Each process discarded 3 warmups and reported the median of 201 parses.
There were 24 pairs, alternating baseline/branch order. The table reports
the median of those process medians, in milliseconds. A separate CRF
training process ran during measurement; these are local timing records,
not a hardware-independent speed claim.

| Input and syntax | Baseline ms | Branch ms | Branch / baseline |
| --- | ---: | ---: | ---: |
| Baseline analysis document, Markdown | 0.3309655 | 0.3174495 | 0.9592 |
| Same document, plain text | 0.1989055 | 0.2573960 | 1.2941 |
| UD English EWT training sentences, plain text | 1.4777415 | 1.3932770 | 0.9428 |

At that original head, the no-slowdown gate was **not fully met**. The
Markdown and prose paths improve, but reading Markdown source as plain
text is 29.4% slower. That
input produces no tables; the only output change is one loose-list flag.
This prompted the column-detection optimization recorded below.

The analysis-document input is `docs/analysis.md` at the baseline revision,
324322 bytes, SHA-256
`1b3145c00bcde19da0ba88a49cb3b5eb4ef5c84ec74533374f1318c65309b28c`.
The prose input joins the `# text = ` fields from UD English EWT r2.16
training data with 2 newlines and a final newline. Its SHA-256 is
`f68a568dd94566c9d5b8b207bdd5c9603f281fdea09239136fb3bca76ee14676`.
The EWT source is CC-BY-SA-4.0, SHA-256
`3fb78e2b55482c8ee00caa653af436c88c9e5bc9a73ce26e4ae3ddc79d2b7e7b`.
No corpus copy is added by this change.

Reproduce each process with the release `block_bench` example, passing
`TEXT markdown|plain 201`; alternate the two binaries on the same CPU.
All 57 structure tests, 160 related library tests, 4 tree tests and clippy
with warnings denied passed. The 75 explicit CommonMark gaps remain.

## Corrected column detection

The correction keeps the exact original content bounds and table matcher,
and checks tabs and adjacent spaces together before walking cells. The
x86-64 path uses baseline SSE2 when enabled at compile time, with a
portable fallback. A diagnostic ablation identifies column detection as
the material added cost on the no-table input; removing list tightness
shows no saving, so list behavior remains intact.

Paired release observations show no median slowdown against main on the
three original real inputs: analysis as plain text 0.3845315 versus
0.3972160 ms, Markdown 0.5274720 versus 0.6045485 ms, and EWT prose
2.5604055 versus 2.7318150 ms. Host load and individual ratios vary; these
are local observations without an isolated-host significance claim.
Blocked-feature and corrected-feature full output hashes match in every
case, and all 1,304 CommonMark trees across both syntaxes remain identical.

The [current receipt](receipts/structure-948/README.md) retains raw samples,
paired process order, load, input/build/output hashes, unsuccessful
candidates, diagnostic attribution, and native guard-page checks. The
implementation is normally synchronized with main and rebuilt artifacts
remain byte-identical to those measured. The 652-example expectations,
feature scope and #948 acceptance criteria are unchanged.
