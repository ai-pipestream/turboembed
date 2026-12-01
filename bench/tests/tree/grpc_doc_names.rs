//! The names the gRPC pages give (issue #2901). A name set in code font
//! in docs/grpc*.md as `Name` or `Name.member` is a message, an enum, a
//! service or an rpc of server/proto, and the member is a field, a oneof
//! or a value declared in it. A name of something that is not protobuf,
//! such as a Rust type or a layer, is listed in `NOT_PROTOBUF`. Code
//! blocks, and code font holding anything else (`Evidence<Entities>`,
//! `step_ids`, `HEAD_TOKEN_SPLIT`), are not read.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// The names the pages give to what server/proto does not define: Rust
/// types, layers, heatmap lanes, training parameter keys and the like.
/// A name the protos define does not belong here, nor one no page uses.
const NOT_PROTOBUF: &[&str] = &[
    "AesGcmEncryptor",
    "Algorithm",
    "Answers",
    "ChunkCitations",
    "ChunkScore",
    "Chunks",
    "ColBERT",
    "CollectionState",
    "CorefHead",
    "CorefTagger",
    "Cutoff",
    "Dates",
    "Debug",
    "Decisions",
    "DelimitedReader",
    "Dictionary",
    "DictionaryLemmatizer",
    "Document",
    "DocumentGraph",
    "Edit",
    "Embeddings",
    "EmotionIntensity",
    "Entities",
    "EntityDensity",
    "HeadGroup",
    "HybridIndex",
    "IncivilityScore",
    "Iterations",
    "LayerCodec",
    "LayoutBoxes",
    "Lemmas",
    "Levels",
    "Limits",
    "MappedGlossaryMatcher",
    "MappedGlossaryWriter",
    "Money",
    "MultiTask",
    "PiiDensity",
    "PolicyDigest",
    "PolicyError",
    "PolicyFlag",
    "PolicyResolver",
    "PosTags",
    "ProjectView",
    "ProjectionHead",
    "QueryAnalysisProfile",
    "RedactedView",
    "RelationHead",
    "RelationTagger",
    "Relations",
    "Reranked",
    "Sensitive",
    "SentenceTagger",
    "Sentences",
    "SentimentPolarity",
    "Space",
    "SpanHead",
    "SpanTagger",
    "SparseAnnotator",
    "SparseTerms",
    "SubwordVectors",
    "Subwords",
    "TagDictionary",
    "TbxReader",
    "TokenDensity",
    "TokenVectorWindows",
    "Tokens",
    "Tolerance",
    "TurboQuant",
    "TurboSpanData",
    "VectorAnnotator",
    "WireChain",
    "WithheldLengths",
    "WnLmfReader",
    "WordTagger",
    "WordTokenizer",
    "Words",
];

/// What the protos define: each message, enum, service and rpc by name,
/// with the fields, oneofs, values and nested types declared in it.
type Protos = BTreeMap<String, BTreeSet<String>>;

/// The words and punctuation of a proto file, without its comments.
/// A string literal is one `"` token.
fn tokens(text: &str) -> Vec<&str> {
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '.';
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if c.is_whitespace() {
            rest = &rest[c.len_utf8()..];
        } else if let Some(comment) = rest.strip_prefix("//") {
            rest = comment.split_once('\n').map_or("", |(_, after)| after);
        } else if let Some(comment) = rest.strip_prefix("/*") {
            rest = comment.split_once("*/").map_or("", |(_, after)| after);
        } else if c == '"' {
            let mut end = 1;
            let mut escaped = false;
            for b in rest[1..].chars() {
                end += b.len_utf8();
                if b == '"' && !escaped {
                    break;
                }
                escaped = b == '\\' && !escaped;
            }
            out.push("\"");
            rest = &rest[end..];
        } else {
            let end = if word(c) { rest.find(|c: char| !word(c)).unwrap_or(rest.len()) } else { c.len_utf8() };
            out.push(&rest[..end]);
            rest = &rest[end..];
        }
    }
    out
}

/// Adds what one proto file defines.
fn define(text: &str, protos: &mut Protos) {
    let tokens = tokens(text);
    // The definition each open brace belongs to, and the one a coming
    // brace opens. A oneof's fields are its message's.
    let mut owners: Vec<Option<String>> = Vec::new();
    let mut opening: Option<String> = None;
    let mut brackets = 0usize;
    let mut first = "";
    for (i, &token) in tokens.iter().enumerate() {
        let next = tokens.get(i + 1).copied().unwrap_or("");
        let owner = owners.last().cloned().flatten();
        if first.is_empty() {
            first = token;
        }
        match token {
            "message" | "enum" | "service" | "rpc" if first == token => {
                protos.entry(next.to_owned()).or_default();
                if let Some(owner) = &owner {
                    protos.get_mut(owner).unwrap().insert(next.to_owned());
                }
                opening = (token != "rpc").then(|| next.to_owned());
            }
            "oneof" if first == token => {
                let owner = owner.expect("a oneof is inside a message");
                protos.get_mut(&owner).unwrap().insert(next.to_owned());
                opening = Some(owner);
            }
            "{" => owners.push(opening.take().or(owner)),
            "}" => drop(owners.pop()),
            "[" => brackets += 1,
            "]" => brackets -= 1,
            "=" if brackets == 0 && first != "option" => {
                let numbered = next == "-" || next.bytes().all(|b| b.is_ascii_digit());
                if let (Some(owner), true) = (owner, numbered && i > 0) {
                    protos.get_mut(&owner).unwrap().insert(tokens[i - 1].to_owned());
                }
            }
            _ => {}
        }
        if matches!(token, ";" | "{" | "}") {
            first = "";
        }
    }
    assert!(owners.is_empty() && brackets == 0, "a proto file closes what it opens");
}

/// What the files of `dir` define.
fn protos(dir: &Path) -> Protos {
    let mut protos = Protos::new();
    let mut files = 0;
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "proto") {
            define(&std::fs::read_to_string(&path).unwrap(), &mut protos);
            files += 1;
        }
    }
    assert!(files > 5 && protos.len() > 300, "{files} proto files, {} names", protos.len());
    protos
}

/// `Name`: an ASCII word that begins with a capital and has a small
/// letter, so not `UTF8` and not `HEAD_TOKEN_SPLIT`.
fn is_name(word: &str) -> bool {
    word.starts_with(|c: char| c.is_ascii_uppercase())
        && word.bytes().all(|b| b.is_ascii_alphanumeric())
        && word.bytes().any(|b| b.is_ascii_lowercase())
}

/// The name and the member of code font that reads `Name` or
/// `Name.member`, and nothing for any other.
fn named(span: &str) -> Option<(&str, Option<&str>)> {
    let (name, member) = match span.split_once('.') {
        Some((name, member)) => (name, Some(member)),
        None => (span, None),
    };
    let ident = |m: &str| {
        !m.is_empty()
            && !m.starts_with(|c: char| c.is_ascii_digit())
            && m.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    };
    (is_name(name) && member.is_none_or(ident)).then_some((name, member))
}

/// The fence a line opens or closes: its character, a backtick or a
/// tilde, how many of it the line begins with, three at least, and what
/// follows them. A line of backticks that holds another backtick after
/// them is code font and no fence.
fn fence(line: &str) -> Option<(u8, usize, &str)> {
    let line = line.trim_start();
    let mark = *line.as_bytes().first().filter(|b| matches!(b, b'`' | b'~'))?;
    let run = line.bytes().take_while(|&b| b == mark).count();
    let rest = &line[run..];
    (run >= 3 && !(mark == b'`' && rest.contains('`'))).then_some((mark, run, rest))
}

/// The code font of one block of lines outside a code block: each span
/// is given to `found`, with the byte of the block its text begins at. A
/// run of backticks opens a span when a run of as many follows it in the
/// block, and that run closes it. A run with no such run after it is
/// text and opens nothing, and so is a run of another length inside a
/// span. One space at each end of a span's text goes with the backticks.
/// A backtick after a backslash, outside code font, opens nothing.
fn code_spans<'a>(block: &'a str, mut found: impl FnMut(usize, &'a str)) {
    let bytes = block.as_bytes();
    let run_at = |at: usize| bytes[at..].iter().take_while(|&&b| b == b'`').count();
    let mut at = 0;
    while at < bytes.len() {
        let run = run_at(at);
        if run == 0 {
            at += if bytes[at] == b'\\' { 2 } else { 1 };
            continue;
        }
        let from = at + run;
        // The next run of as many backticks, when the block has one.
        let mut next = from;
        let close = loop {
            let Some(to) = block[next..].find('`').map(|i| next + i) else { break None };
            if run_at(to) == run {
                break Some(to);
            }
            next = to + run_at(to);
        };
        at = from;
        if let Some(to) = close {
            let text = &block[from..to];
            let inner = text.strip_prefix(' ').and_then(|t| t.strip_suffix(' '));
            found(from, inner.filter(|t| !t.trim().is_empty()).unwrap_or(text));
            at = to + run;
        }
    }
}

fn atx_heading(line: &str) -> bool {
    let text = line.trim_start_matches(' ');
    let marks = text.bytes().take_while(|&byte| byte == b'#').count();
    line.len() - text.len() <= 3
        && (1..=6).contains(&marks)
        && (text[marks..].is_empty() || text[marks..].starts_with([' ', '\t', '\r']))
}

/// Collects inline protobuf names and their line numbers, skipping fenced blocks.
/// ATX headings form separate blocks. A multiline code span cannot be a name.
fn names(page: &str) -> Vec<(usize, &str, Option<&str>)> {
    let mut fenced: Option<(u8, usize)> = None;
    let mut out = Vec::new();
    // The block being read: the line it begins on and the bytes of the
    // page it holds.
    let mut block: Option<(usize, std::ops::Range<usize>)> = None;
    let mut read = |block: &mut Option<(usize, std::ops::Range<usize>)>| {
        let Some((first, bytes)) = block.take() else { return };
        let text = &page[bytes];
        code_spans(text, |from, span| {
            let line = first + text[..from].matches('\n').count();
            out.extend(named(span).map(|(name, member)| (line, name, member)));
        });
    };
    let mut start = 0;
    for (at, line) in page.split('\n').enumerate() {
        let end = start + line.len();
        match (fenced, fence(line)) {
            (Some((mark, run)), Some((m, r, rest))) if m == mark && r >= run && rest.trim().is_empty() => fenced = None,
            (Some(_), _) => {}
            (None, Some((mark, run, _))) => {
                read(&mut block);
                fenced = Some((mark, run));
            }
            (None, _) if line.trim().is_empty() => read(&mut block),
            (None, _) if atx_heading(line) => {
                read(&mut block);
                read(&mut Some((at + 1, start..end)));
            }
            (None, _) => {
                let (first, from) = block.take().map_or((at + 1, start), |(first, bytes)| (first, bytes.start));
                block = Some((first, from..end));
            }
        }
        start = end + 1;
    }
    read(&mut block);
    assert!(fenced.is_none(), "the page closes its code blocks");
    out
}

/// What a page names that the protos do not define, as `line: what`.
fn undefined(page: &str, protos: &Protos, used: &mut BTreeSet<String>) -> Vec<String> {
    let mut found = Vec::new();
    for (line, name, member) in names(page) {
        used.insert(name.to_owned());
        if NOT_PROTOBUF.contains(&name) {
            continue;
        }
        match (protos.get(name), member) {
            (None, _) => found.push(format!("{line}: `{name}` is not in server/proto")),
            (Some(members), Some(member)) if !members.contains(member) => {
                found.push(format!("{line}: `{name}` has no `{member}` in server/proto"));
            }
            _ => {}
        }
    }
    found
}

/// The gRPC pages by their path under the workspace, sorted.
fn pages(root: &Path) -> Vec<(String, String)> {
    let mut pages = Vec::new();
    for entry in std::fs::read_dir(root.join("docs")).unwrap() {
        let name = entry.unwrap().file_name().into_string().unwrap();
        if name.starts_with("grpc") && name.ends_with(".md") {
            let text = std::fs::read_to_string(root.join("docs").join(&name)).unwrap();
            pages.push((format!("docs/{name}"), text));
        }
    }
    pages.sort();
    assert!(pages.len() >= 8, "the gRPC pages are read: {}", pages.len());
    pages
}

#[test]
fn the_grpc_pages_name_what_the_protos_define() {
    let root = crate::common::workspace();
    let protos = protos(&root.join("server/proto"));
    let (mut found, mut used) = (Vec::new(), BTreeSet::new());
    for (path, text) in pages(&root) {
        found.extend(undefined(&text, &protos, &mut used).into_iter().map(|what| format!("{path}:{what}")));
    }
    assert!(used.len() > 200, "the pages' names are read: {}", used.len());
    assert!(
        found.is_empty(),
        "write the name as server/proto has it, or list in NOT_PROTOBUF (bench/tests/tree/grpc_doc_names.rs) \
         a name of something that is not protobuf:\n  {}",
        found.join("\n  ")
    );
    assert!(NOT_PROTOBUF.is_sorted(), "NOT_PROTOBUF is kept sorted");
    let stale: Vec<_> = NOT_PROTOBUF.iter().filter(|n| protos.contains_key(**n) || !used.contains(**n)).collect();
    assert!(stale.is_empty(), "NOT_PROTOBUF lists names the protos define or no page uses: {stale:?}");
}

/// The two names of issue #2901, put back into the page that had them,
/// are found, each on its line.
#[test]
fn a_page_that_names_a_message_the_protos_do_not_have_is_found() {
    let root = crate::common::workspace();
    let protos = protos(&root.join("server/proto"));
    let page = std::fs::read_to_string(root.join("docs/grpc-analysis.md")).unwrap();
    assert_eq!(undefined(&page, &protos, &mut BTreeSet::new()), [""; 0]);
    for (now, before) in [
        ("`AnalyzeProgressiveEvent` messages", "`ProgressiveAnalysisEvent` messages"),
        ("`AnalyzePipelineRequest.profile`", "`AnalyzeDocumentProgressiveRequest.profile`"),
    ] {
        let line = 1 + page.lines().position(|l| l.contains(now)).unwrap_or_else(|| panic!("the page has {now}"));
        let old = page.replacen(now, before, 1);
        let name = before.trim_start_matches('`').split(['`', '.']).next().unwrap();
        let found = undefined(&old, &protos, &mut BTreeSet::new());
        assert_eq!(found, [format!("{line}: `{name}` is not in server/proto")]);
    }
}

#[test]
fn a_member_is_looked_up_in_its_message_and_other_code_font_is_left() {
    let mut protos = Protos::new();
    let proto = "// message Gone {}\nmessage Outer\n{\n  option depth = 2;\n  string id = 1 [json_name = \"x\", weight = 3];\n  \
                 oneof kind { Inner inner = 2; }\n  message Inner { map<string, Kind> by_name = 1; }\n}\n\
                 enum Kind { KIND_UNSPECIFIED = 0; KIND_LOW = -1; }\n\
                 service Calls { rpc Ask(Outer) returns (stream Outer) {} }\n";
    define(proto, &mut protos);
    let defined: Vec<(&str, Vec<&str>)> =
        protos.iter().map(|(name, members)| (name.as_str(), members.iter().map(String::as_str).collect())).collect();
    assert_eq!(
        defined,
        [
            ("Ask", vec![]),
            ("Calls", vec!["Ask"]),
            ("Inner", vec!["by_name"]),
            ("Kind", vec!["KIND_LOW", "KIND_UNSPECIFIED"]),
            ("Outer", vec!["Inner", "id", "inner", "kind"]),
        ]
    );

    let page = "`Outer`, `Outer.id`, `Outer.kind`, `Kind.KIND_LOW`, `Ask`, `Calls` and a `Gone\nOuter` span.\n\
                ```\n`Missing`\n```\n`Outer<Kind>`, `inner`, `KIND_LOW`, `UTF8`, `Outer.Inner.by_name`, `Outer()`.\n\
                `Gone`, `Outer.depth`, `Outer.weight`, `Inner.id` and `Kind.json_name`.\n";
    assert_eq!(
        undefined(page, &protos, &mut BTreeSet::new()),
        [
            "7: `Gone` is not in server/proto",
            "7: `Outer` has no `depth` in server/proto",
            "7: `Outer` has no `weight` in server/proto",
            "7: `Inner` has no `id` in server/proto",
            "7: `Kind` has no `json_name` in server/proto",
        ]
    );
}

/// Code blocks fenced with tildes or with more than three backticks are
/// left unread to their own closing fence, and code font in more than one
/// backtick is read as code font in one is.
#[test]
fn tilde_fences_and_code_font_of_several_backticks_are_read_as_markdown_has_them() {
    let mut protos = Protos::new();
    define("message Outer { string id = 1; }\n", &mut protos);
    let found = |page: &str| undefined(page, &protos, &mut BTreeSet::new());
    let gone = |line: usize| vec![format!("{line}: `Gone` is not in server/proto")];

    // A tilde fence, and one of four backticks that holds a line of three:
    // nothing inside is read, and reading goes on after the closing fence.
    assert_eq!(found("~~~text\n`Gone`\n```\n`Gone`\n~~~\n`Gone` and `Outer`\n"), gone(6));
    assert_eq!(found("````\n`Gone`\n```\n~~~~\n`Gone`\n`````\n``Gone``\n"), gone(7));
    // A tilde fence closes on tildes alone, as many as opened it at least,
    // with nothing after them.
    assert_eq!(found("~~~~\n~~~\n`Gone`\n~~~~ x\n`Gone`\n~~~~~\n`Gone`\n"), gone(7));
    // Three backticks with code font after them on the line are no fence.
    assert_eq!(found("```Outer``` and `Gone`\n`Gone`\n"), [gone(1), gone(2)].concat());

    // Two backticks, with and without the spaces that go with them.
    assert_eq!(found("``Gone`` and ``Outer.id``\n`` Gone `` and ``Outer.gone``\n"), {
        let mut all = gone(1);
        all.extend(gone(2));
        all.push("2: `Outer` has no `gone` in server/proto".to_owned());
        all
    });
    // A backtick inside code font of two is its text, and so no name; the
    // font closes on two, and what follows is read.
    assert_eq!(found("`` `Gone` `` and ``Gone`x`` then `Gone`\n"), gone(1));
    assert_eq!(names("`` `Gone` `` and ``Gone`x`` then `Gone`\n").len(), 1);
    // A backtick after a backslash is text and opens nothing.
    assert_eq!(found("a \\` then `Gone` and \\`Outer\n"), gone(1));
    // Code font over a line end is no name, and the lines after it are
    // read as before.
    assert_eq!(found("``Gone\nGone`` and `Gone`\n"), gone(2));
}

/// A run of backticks with no run of as many after it in its block is
/// text, as Markdown has it, and the code font after it is read.
#[test]
fn a_run_of_backticks_that_nothing_closes_is_text() {
    let mut protos = Protos::new();
    define("message Outer { string id = 1; }\n", &mut protos);
    let found = |page: &str| undefined(page, &protos, &mut BTreeSet::new());
    let gone = |line: usize| vec![format!("{line}: `Gone` is not in server/proto")];

    assert_eq!(found("a `` run and `Gone`\n"), gone(1));
    assert_eq!(found("``` three, `` two, `Gone` and a last `\n"), gone(1));
    assert_eq!(found("`Gone` then `` and ` alone\n"), gone(1));
    // A run closes on a later line of its block: the name inside is the
    // text of that code font, and no name.
    assert_eq!(found("``Outer\n`Gone` x``\n"), [""; 0]);
    // It does not close in another block, past an empty line or a code
    // block: there it is text, and the name is read.
    assert_eq!(found("``Outer\n\n`Gone` x``\n"), gone(3));
    assert_eq!(found("`` a\n```\n`Outer.gone`\n```\n`Gone` ``\n"), gone(5));
    // A page that does not end in a line end is read to its last word.
    assert_eq!(found("`Outer`\n`Gone`"), gone(2));
    // The run that opens is the first that something closes.
    assert_eq!(found("``` `` `Gone` `` and `Outer.gone`\n"), ["1: `Outer` has no `gone` in server/proto"]);
}

#[test]
fn heading_keeps_its_code_spans_separate() {
    let check = |page| undefined(page, &Protos::new(), &mut BTreeSet::new());
    assert_eq!(check("Literal ``\n## `Gone` and ``\n"), ["2: `Gone` is not in server/proto"]);
    assert_eq!(check("   ###### Literal ``\n`Gone` and ``\n"), ["2: `Gone` is not in server/proto"]);
    assert!(check("``Outer\n##literal `Gone` x``\n").is_empty());
}
