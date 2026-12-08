//! Markdown block structure, GFM tables and inline code, with UTF-8 byte offsets.
//!
//! [`parse`] builds the block tree for a source string. [`for_each_code_span`]
//! visits inline code in document order with its original source range.
//!
//! ```
//! use turbo_markdown_parser::{Block, for_each_code_span, parse};
//! let input = "# API\n\nSend `Request.id`.";
//! assert!(parse(input).kind.contains(&Block::Heading));
//! for_each_code_span(input, |code| {
//!     assert_eq!(code.text, "Request.id");
//!     assert_eq!(&input[code.source], "`Request.id`");
//! });
//! ```

mod columns;
mod html;
mod inline;
mod kv;
mod line;
mod marker;
mod parse;
mod table;
mod table_grid;
mod tree;

pub use inline::{InlineCode, for_each_code_span, for_each_inline_destination};
pub use kv::detect_key_values;
pub use table_grid::{DEFAULT_MAX_TABLE_CELLS, detect_tables, detect_tables_limited};
pub use turbo_analysis::{Span, ViewId};
pub use turbo_analysis_layers::{Block, KeyValuePairs, Structure, Tables};

/// Parse Markdown in source coordinates.
///
/// # Panics
///
/// When the source is longer than `u32::MAX` bytes.
pub fn parse(text: &str) -> Structure {
    detect(text, Syntax::Markdown, ViewId::SOURCE)
}

/// Which conventions a text is read with.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum Syntax {
    /// CommonMark blocks and GFM pipe tables.
    #[default]
    Markdown,
    /// Plain text: paragraphs between blank lines, list items (ordered
    /// ones numbered with at most three digits), quotes marked with `>`,
    /// and headings: a line underlined with three or more `=` or `-`, or
    /// a short line in capitals at the top level, either on its own or
    /// over a line with lower case letters, from which it is split off
    /// ("INTRODUCTION", then "This report covers the year."). No `#`
    /// headings or code. Repeated aligned columns form tables; otherwise an indented line is text, as in a
    /// letter or a contract.
    Plain,
}

impl Syntax {
    /// The name a configuration uses: `markdown` or `plain`.
    pub fn name(self) -> &'static str {
        match self {
            Syntax::Markdown => "markdown",
            Syntax::Plain => "plain",
        }
    }

    pub fn from_name(name: &str) -> Option<Syntax> {
        match name {
            "markdown" => Some(Syntax::Markdown),
            "plain" => Some(Syntax::Plain),
            _ => None,
        }
    }
}

/// The structure of `text`, a view of `view`'s, read with `syntax`.
///
/// # Panics
///
/// When `text` is longer than `u32::MAX` bytes, since offsets are `u32`.
pub fn detect(text: &str, syntax: Syntax, view: ViewId) -> Structure {
    assert!(u32::try_from(text.len()).is_ok(), "a text of at most u32::MAX bytes");
    parse::Parser::new(text, syntax).run().into_structure(view)
}
