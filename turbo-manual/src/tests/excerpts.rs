use super::lesson;
use crate::excerpt::{find, verify};
use crate::scan::Lang;

const RUST: &str = r#"//! A file.

/// Splits text.
///
/// Second paragraph.
#[derive(Debug)]
pub struct Chunker {
    budget: usize,
}

impl Chunker {
    /// Makes one.
    pub fn new(budget: usize) -> Chunker {
        let text = "a brace } in a string and a // slash";
        let c = '}';
        Chunker { budget }
    }

    pub(crate) const fn budget(&self) -> usize {
        self.budget
    }
}

impl<T: std::fmt::Debug> Splitter for Wrapper<T> {
    fn new(budget: usize) -> Self {
        todo!()
    }
}

pub trait Splitter {
    fn new(budget: usize) -> Self;
}

/* a block comment with fn hidden() {} inside */
pub const LIMITS: [usize; 2] = [
    1,
    2,
];

pub fn segment_with_trace<'a>(
    text: &'a str,
    fallback: fn(&str) -> usize,
) -> Vec<&'a str>
where
    'a: 'a,
{
    vec![text]
}

pub enum Mode { Fast, Exact }

pub(in crate::chunk) fn scoped(n: usize) -> usize {
    n
}

pub(super) struct Near;

type Callback = (
    fn(u8) -> u8,
    (fn(u8) -> u8),
);
"#;

fn bare(wanted: &str) -> Vec<String> {
    find(RUST, Lang::Rust, wanted).into_iter().map(|item| item.bare).collect()
}

#[test]
fn rust_items_are_found_by_name() {
    assert_eq!(bare("Chunker"), ["pub struct Chunker {\n    budget: usize,\n}"]);
    assert_eq!(bare("Mode"), ["pub enum Mode { Fast, Exact }"]);
    assert_eq!(bare("LIMITS"), ["pub const LIMITS: [usize; 2] = [\n    1,\n    2,\n];"]);
    assert_eq!(bare("Splitter"), ["pub trait Splitter {\n    fn new(budget: usize) -> Self;\n}"]);
    let whole = bare("segment_with_trace");
    assert!(whole[0].starts_with("pub fn segment_with_trace<'a>(\n    text: &'a str,"));
    assert!(whole[0].ends_with("{\n    vec![text]\n}"));
    // Not an item: a `fn` type, a `fn` in a comment, a field.
    assert!(bare("hidden").is_empty());
    assert!(bare("budget").len() == 1);
}

#[test]
fn every_visibility_form_is_found() {
    assert_eq!(bare("scoped"), ["pub(in crate::chunk) fn scoped(n: usize) -> usize {\n    n\n}"]);
    assert_eq!(bare("Near"), ["pub(super) struct Near;"]);
    assert_eq!(bare("Chunker::budget").len(), 1);
    // A `fn` type in parentheses is not an item, whatever opens its line.
    assert_eq!(bare("Callback").len(), 1);
    assert!(find(RUST, Lang::Rust, "u8").is_empty());
}

#[test]
fn an_owner_picks_among_items_of_one_name() {
    assert_eq!(bare("new").len(), 3);
    let own = bare("Chunker::new");
    assert_eq!(own.len(), 1);
    // The item's own indentation is taken off, and the string and the
    // character that hold a brace do not end it early.
    assert_eq!(
        own[0],
        "pub fn new(budget: usize) -> Chunker {\n    let text = \"a brace } in a string and a // slash\";\n    let c = '}';\n    Chunker { budget }\n}"
    );
    assert_eq!(bare("Wrapper::new"), ["fn new(budget: usize) -> Self {\n    todo!()\n}"]);
    assert_eq!(bare("Splitter::new"), ["fn new(budget: usize) -> Self;"]);
    assert_eq!(bare("Chunker::budget"), ["pub(crate) const fn budget(&self) -> usize {\n    self.budget\n}"]);
    // An impl block is named only when asked for by kind.
    assert!(bare("impl:Chunker")[0].starts_with("impl Chunker {\n    /// Makes one."));
    assert!(bare("impl:Wrapper")[0].starts_with("impl<T: std::fmt::Debug> Splitter for Wrapper<T> {"));
    assert_eq!(bare("struct:Chunker").len(), 1);
    assert!(bare("fn:Chunker").is_empty());
}

const NAMED_LIKE_MODIFIERS: &str = r#"pub struct Costs {
    cut: u32,
}

impl Default for Costs {
    fn default() -> Self {
        Costs { cut: 1 }
    }
}

impl Costs {
    pub const fn unsafe_cut(&self) -> u32 {
        self.cut
    }

    pub const unsafe fn raw(&self) -> u32 {
        self.cut
    }
}

static mut COUNT: u32 = 0;
pub const default_cost: u32 = 1;
"#;

/// Names that are also words Rust reads specially before an item:
/// `default`, a trait method every `impl Default` has, and `static mut`.
#[test]
fn an_item_named_like_a_modifier_is_found() {
    let text = NAMED_LIKE_MODIFIERS;
    let bare = |wanted| find(text, Lang::Rust, wanted).into_iter().map(|item| item.bare).collect::<Vec<String>>();
    assert_eq!(bare("Costs::default"), ["fn default() -> Self {\n    Costs { cut: 1 }\n}"]);
    assert_eq!(bare("default").len(), 1);
    assert_eq!(bare("Costs::unsafe_cut").len(), 1);
    assert_eq!(bare("Costs::raw"), ["pub const unsafe fn raw(&self) -> u32 {\n    self.cut\n}"]);
    assert_eq!(bare("COUNT"), ["static mut COUNT: u32 = 0;"]);
    assert_eq!(bare("default_cost"), ["pub const default_cost: u32 = 1;"]);
    // The words themselves name nothing.
    assert!(bare("mut").is_empty() && bare("unsafe").is_empty() && bare("fn").is_empty());
    verify(text, Lang::Rust, "Costs::default", "fn default() -> Self {\n").unwrap();
}

#[test]
fn a_quote_is_the_item_or_its_first_lines() {
    let ok = |wanted: &str, quote: &str| verify(RUST, Lang::Rust, wanted, quote).unwrap();
    ok("Chunker", "pub struct Chunker {\n    budget: usize,\n}\n");
    ok("Chunker", "pub struct Chunker {\n");
    // From the doc comment and the attributes above the item.
    ok("Chunker", "/// Splits text.\n///\n/// Second paragraph.\n#[derive(Debug)]\npub struct Chunker {\n");
    ok("Chunker::new", "/// Makes one.\npub fn new(budget: usize) -> Chunker {\n");
    // Space at the end of a line is not compared.
    ok("segment_with_trace", "pub fn segment_with_trace<'a>(   \n    text: &'a str,\n");
    // Any of the items of one name may be the one quoted.
    ok("new", "fn new(budget: usize) -> Self;\n");
}

#[test]
fn a_drifted_quote_prints_the_item_as_it_reads_now() {
    let why = verify(RUST, Lang::Rust, "Chunker", "pub struct Chunker {\n    size: usize,\n}\n").unwrap_err();
    assert!(why.starts_with("the excerpt is not the text of `Chunker`, or its first lines. The item now reads:\n"));
    assert!(why.ends_with("pub struct Chunker {\n    budget: usize,\n}"), "{why}");
    // A quote that skips a line is not a leading run.
    assert!(verify(RUST, Lang::Rust, "Chunker", "pub struct Chunker {\n}\n").is_err());
    // More lines than the item has.
    assert!(verify(RUST, Lang::Rust, "Mode", "pub enum Mode { Fast, Exact }\nmore\n").is_err());
    assert!(verify(RUST, Lang::Rust, "Chunker", "\n").is_err());
    let why = verify(RUST, Lang::Rust, "new", "fn new() {}\n").unwrap_err();
    assert!(why.contains("the first of 3 items of that name"), "{why}");
    assert_eq!(verify(RUST, Lang::Rust, "missing", "x\n").unwrap_err(), "there is no item `missing` in the file");
}

const PROTO: &str = r#"syntax = "proto3";

// The service.
service AnalysisService
{
  // What the server serves.
  rpc Capabilities(CapabilitiesRequest) returns (CapabilitiesResponse);
  rpc Stream(stream A) returns (stream B) {}
}

message CapabilitiesResponse
{
  // A string with a brace: "}".
  string message = 1;
  message Inner { bool on = 1; }
  enum Level
  {
    LEVEL_UNSPECIFIED = 0;
  }
}
"#;

#[test]
fn proto_items_are_found() {
    let bare =
        |wanted: &str| -> Vec<String> { find(PROTO, Lang::Proto, wanted).into_iter().map(|item| item.bare).collect() };
    assert_eq!(bare("Capabilities"), ["rpc Capabilities(CapabilitiesRequest) returns (CapabilitiesResponse);"]);
    assert_eq!(bare("AnalysisService.Stream"), ["rpc Stream(stream A) returns (stream B) {}"]);
    assert_eq!(bare("CapabilitiesResponse.Inner"), ["message Inner { bool on = 1; }"]);
    assert_eq!(bare("Level"), ["enum Level\n{\n  LEVEL_UNSPECIFIED = 0;\n}"]);
    assert!(bare("CapabilitiesResponse")[0].ends_with("  }\n}"));
    assert!(bare("AnalysisService")[0].starts_with("service AnalysisService\n{"));
    verify(
        PROTO,
        Lang::Proto,
        "AnalysisService.Capabilities",
        "// What the server serves.\nrpc Capabilities(CapabilitiesRequest) returns (CapabilitiesResponse);\n",
    )
    .unwrap();
}

#[test]
fn an_excerpt_block_is_recorded_and_linked_to_its_file() {
    let lesson =
        lesson("# T\n\n```rust source=analysis/chunker/src/lib.rs item=Chunker::new\npub fn new() {\n```\n").unwrap();
    let quote = &lesson.excerpts[0];
    assert_eq!(
        (quote.source.as_str(), quote.item.as_str(), quote.line),
        ("analysis/chunker/src/lib.rs", "Chunker::new", 6)
    );
    assert_eq!(quote.text, "pub fn new() {\n");
    assert!(lesson.html.contains(
        "<figure class=\"excerpt\">\n<figcaption><a href=\"https://github.com/ai-pipestream/turboembed/blob/main/analysis/chunker/src/lib.rs\">\
         <code>analysis/chunker/src/lib.rs</code></a>, <code>Chunker::new</code></figcaption>\n\
         <pre><code class=\"language-rust\">pub fn new() {\n</code></pre>\n</figure>\n"
    ));
}

#[test]
fn a_malformed_excerpt_is_refused() {
    use super::refused;
    refused("```rust source=a.rs\nx\n```\n", 6, "names both its file and its item");
    refused("```rust item=f\nx\n```\n", 6, "names both its file and its item");
    refused("```rust source=a.rs source=b.rs item=f\nx\n```\n", 6, "given twice");
    refused("```rust source=../a.rs item=f\nx\n```\n", 6, "from the root of the repository");
    refused("```rust source=/a.rs item=f\nx\n```\n", 6, "from the root of the repository");
    refused("```rust source=C:/a.rs item=f\nx\n```\n", 6, "from the root of the repository");
    refused("```rust source=src//a.rs item=f\nx\n```\n", 6, "from the root of the repository");
    refused("```rust source=src\\a.rs item=f\nx\n```\n", 6, "from the root of the repository");
    refused("```rust source=a.rs item=f\n```\n", 6, "an excerpt with no text");
    refused("```rust source=src/./a.rs item=f\nx\n```\n", 6, "from the root of the repository");
    refused("```rust source=src/a.rs/ item=f\nx\n```\n", 6, "from the root of the repository");
}

#[test]
fn an_attribute_on_the_declaration_line_does_not_hide_the_item() {
    let text = "#[repr(C)] pub struct Foo;
#[derive(Debug)]
#[cfg(test)] pub(crate) fn bar() {}
fn f() { let a = #[allow(x)] 1; }
";
    let bare = |wanted: &str| -> Vec<String> { find(text, Lang::Rust, wanted).into_iter().map(|i| i.bare).collect() };
    assert_eq!(bare("Foo"), ["#[repr(C)] pub struct Foo;"]);
    assert_eq!(bare("bar"), ["#[cfg(test)] pub(crate) fn bar() {}"]);
}

#[test]
fn a_long_item_is_printed_cut_and_says_so() {
    let body: String = (0..80).map(|n| format!("    a{n}: u8,\n")).collect();
    let text = format!("pub struct Long {{\n{body}}}\n");
    let why = verify(&text, Lang::Rust, "Long", "pub struct Long {\n    other: u8,\n").unwrap_err();
    assert!(why.contains("    a58: u8,\n"), "{why}");
    assert!(!why.contains("a59: u8"), "{why}");
    assert!(why.ends_with("(cut after 60 of its 82 lines)"), "{why}");
}
