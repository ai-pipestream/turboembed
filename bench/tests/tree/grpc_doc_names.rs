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

/// Every `Name` and `Name.member` a page sets in code font outside its
/// code blocks, with the line it begins on.
fn names(page: &str) -> Vec<(usize, &str, Option<&str>)> {
    let mut fenced = false;
    let mut out = Vec::new();
    let mut open = false;
    for (at, line) in page.lines().enumerate() {
        if line.trim_start().starts_with("```") {
            fenced = !fenced;
            assert!(!open, "line {}: code font runs into a code block", at + 1);
        } else if !fenced {
            // Code font that runs over a line end holds a space and is no
            // name, so only a piece between two backticks of a line is read.
            let pieces: Vec<&str> = line.split('`').collect();
            for (i, piece) in pieces.iter().enumerate().take(pieces.len() - 1).skip(1) {
                let code = open != (i % 2 == 1);
                if let (true, Some((name, member))) = (code, named(piece)) {
                    out.push((at + 1, name, member));
                }
            }
            open ^= pieces.len().is_multiple_of(2);
        }
    }
    assert!(!open && !fenced, "the page closes its code font and its code blocks");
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
    let proto = "// message Gone {}\nmessage Outer\n{\n  option deprecated = true;\n  string id = 1 [json_name = \"x\"];\n  \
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
                `Gone`, `Outer.deprecated`, `Inner.id` and `Kind.json_name`.\n";
    assert_eq!(
        undefined(page, &protos, &mut BTreeSet::new()),
        [
            "7: `Gone` is not in server/proto",
            "7: `Outer` has no `deprecated` in server/proto",
            "7: `Inner` has no `id` in server/proto",
            "7: `Kind` has no `json_name` in server/proto",
        ]
    );
}
