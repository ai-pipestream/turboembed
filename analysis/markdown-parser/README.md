# turbo-markdown-parser

A Rust library for reading Markdown as a block tree, extracting tables, and finding inline code with byte offsets into the original UTF-8 input.

```rust
use turbo_markdown_parser::{Block, for_each_code_span, parse};

let text = "# Client\n\n> Use `Request.id` here.";
let blocks = parse(text);
assert!(blocks.kind.contains(&Block::Heading));

for_each_code_span(text, |code| {
    assert_eq!(code.text, "Request.id");
    assert_eq!(&text[code.source], "`Request.id`");
    assert_eq!(code.content_start, text.find("Request.id").unwrap());
});
```

`parse` returns block kinds, parent relationships and source spans. `detect` also accepts a plain-text mode and a caller-supplied view ID. `detect_tables` reads GFM pipe tables and ASCII grids. `detect_tables_limited` bounds the total cells, including implied empty cells.

`for_each_code_span` visits inline code in document order. Its text applies CommonMark line-ending and padding rules. Its source range includes both delimiters, and `content_start` identifies the first retained source byte. The callback borrows the normalized text for the duration of the call.

Run `cargo test -p turbo-markdown-parser` to check the parser against the pinned CommonMark examples and source-position fixtures.
