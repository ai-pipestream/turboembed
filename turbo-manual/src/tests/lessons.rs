use super::{lesson, refused, registry};
use crate::header::{self, Need, NeedKind};
use crate::lesson::render;
use crate::links::Options;
use crate::live::{BlockKind, Registry};
use crate::summary;

fn header_faults(text: &str) -> Vec<(u32, String)> {
    header::parse(text).unwrap_err().into_iter().map(|fault| (fault.line, fault.message)).collect()
}

fn header_refused(text: &str, line: u32, words: &str) {
    let faults = header_faults(text);
    assert!(faults.iter().any(|(at, message)| *at == line && message.contains(words)), "{text:?}: {faults:?}");
}

#[test]
fn the_header_is_read() {
    let text = "---\ntitle: Chunking as an exact optimization\nsummary: Why the cuts are exact.\ntime: 15 min\nneeds: profile default-v1, task embed, step turbo:chunker, write IndexDocuments\n---\n\n# Chunking as an exact optimization\n";
    let lesson = render("chunking/exact-cuts.md", text, &registry(), &Options::default()).unwrap();
    assert_eq!(
        (lesson.slug.as_str(), lesson.title.as_str()),
        ("chunking/exact-cuts", "Chunking as an exact optimization")
    );
    assert_eq!((lesson.summary.as_str(), lesson.time.as_str()), ("Why the cuts are exact.", "15 min"));
    let needs: Vec<(NeedKind, &str)> = lesson.needs.iter().map(|need| (need.kind, need.name.as_str())).collect();
    assert_eq!(
        needs,
        [
            (NeedKind::Profile, "default-v1"),
            (NeedKind::Task, "embed"),
            (NeedKind::Step, "turbo:chunker"),
            (NeedKind::Write, "IndexDocuments")
        ]
    );
    assert_eq!(lesson.needs[0], Need { kind: NeedKind::Profile, name: "default-v1".into() });
}

#[test]
fn a_bad_header_is_refused_with_its_line() {
    header_refused("# No header\n", 1, "starts with its header");
    header_refused("---\nsummary: s\n---\n", 1, "has no `title`");
    header_refused("---\ntitle: T\nauthor: me\n---\n", 3, "`author` is not a header key");
    header_refused("---\ntitle: T\ntitle: U\n---\n", 3, "`title` is given twice");
    header_refused("---\ntitle: T\njust words\n---\n", 3, "`key: value`");
    header_refused("---\ntitle: T\nsummary:\n---\n", 3, "is empty");
    header_refused("---\ntitle: T\nsummary: s\n", 3, "never closed");
    // What YAML would read as structure, GitHub would show differently.
    header_refused("---\ntitle: Chunking: an exact optimization\n---\n", 2, "YAML reads as structure");
    header_refused("---\ntitle: \"Quoted\"\n---\n", 2, "starts with `\"`");
    header_refused("---\ntitle: [T]\n---\n", 2, "starts with `[`");
}

#[test]
fn malformed_needs_are_refused() {
    header_refused("---\ntitle: T\nneeds: default-v1\n---\n", 3, "list of `kind name` pairs");
    header_refused("---\ntitle: T\nneeds: profile a b\n---\n", 3, "list of `kind name` pairs");
    header_refused("---\ntitle: T\nneeds: model tiny\n---\n", 3, "`model` is not a kind of need");
    header_refused("---\ntitle: T\nneeds: task embed, task embed\n---\n", 3, "listed twice");
    header_refused("---\ntitle: T\nneeds: task <b>\n---\n", 3, "not a name");
    header_refused("---\ntitle: T\nneeds: task embed,\n---\n", 3, "list of `kind name` pairs");
}

#[test]
fn a_live_block_becomes_a_placeholder_with_its_settings() {
    let lesson = lesson(
        "# T\n\n```turbo run embed\nmodel: tiny\ntext: The cat sat.\n\ntext: A \"kitten\" <rested>.\ncaption: Two texts & one model.\nimage: figures/embed.svg\n```\n",
    )
    .unwrap();
    let block = &lesson.blocks[0];
    assert_eq!((block.kind, block.name.as_str(), block.line), (BlockKind::Run, "embed", 6));
    let settings: Vec<(&str, &str)> = block.settings.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    assert_eq!(settings, [("model", "tiny"), ("text", "The cat sat."), ("text", "A \"kitten\" <rested>.")]);
    assert_eq!(block.caption.as_deref(), Some("Two texts & one model."));
    assert_eq!(block.image.as_deref(), Some("figures/embed.svg"));
    let html = lesson.html.split_once("</h1>\n").unwrap().1;
    assert_eq!(
        html,
        "<figure class=\"turbo-block\" data-turbo-kind=\"run\" data-turbo-name=\"embed\" data-set-model=\"tiny\" \
         data-set-text=\"The cat sat.\nA &quot;kitten&quot; &lt;rested&gt;.\">\n<div class=\"turbo-fallback\">\n\
         <img src=\"/learn/figures/embed.svg\" alt=\"Two texts &amp; one model.\">\n\
         <pre><code>turbo run embed\nmodel: tiny\ntext: The cat sat.\n\ntext: A &quot;kitten&quot; &lt;rested&gt;.\n\
         caption: Two texts &amp; one model.\nimage: figures/embed.svg\n</code></pre>\n</div>\n\
         <figcaption>Two texts &amp; one model.</figcaption>\n</figure>\n"
    );
}

#[test]
fn an_unknown_block_or_setting_is_refused_with_its_line() {
    refused(
        "```turbo run embedd\ntext: a\n```\n",
        6,
        "`embedd` is not a run block in `manual/blocks.md`: the run blocks are embed",
    );
    refused("```turbo figure embed\n```\n", 6, "`embed` is not a figure block");
    refused("```turbo show embed\n```\n", 6, "`turbo show` is not a kind of live block");
    refused("```turbo run\n```\n", 6, "`turbo run NAME` or `turbo figure NAME`");
    refused("```turbo run embed now\n```\n", 6, "`turbo run NAME` or `turbo figure NAME`");
    refused(
        "text\n\n```turbo run embed\ntext: a\ntexts: b\n```\n",
        10,
        "`texts` is not a setting of `run embed`: its settings are model, text, caption, image",
    );
    refused("```turbo run embed\nmodel: a\nmodel: b\n```\n", 8, "`model` is given twice");
    refused("```turbo run embed\njust words\n```\n", 7, "a setting is `key: value`");
    refused("```turbo run embed\ntext:\n```\n", 7, "has no value");
    refused("```turbo run embed\nimage: figures/x.svg\n```\n", 6, "needs a `caption`");
    refused("```turbo run embed\ncaption: c\nimage: ../x.svg\n```\n", 6, "starts with `figures/`");
}

#[test]
fn the_registry_is_read_from_its_table() {
    let registry = registry();
    let embed = registry.find(BlockKind::Run, "embed").unwrap();
    let settings: Vec<(&str, bool)> = embed.settings.iter().map(|s| (s.name.as_str(), s.repeats)).collect();
    assert_eq!(settings, [("model", false), ("text", true)]);
    assert_eq!(embed.shows, "Embeds each text.");
    assert!(registry.find(BlockKind::Figure, "embed").is_none());
    assert!(registry.find(BlockKind::Figure, "chunk-cuts").is_some());

    let refused = |row: &str, words: &str| {
        let faults =
            Registry::parse(&format!("prose\n\n| Block | Settings | Gets |\n|---|---|---|\n{row}\n")).unwrap_err();
        assert_eq!(faults[0].line, 5, "{row}");
        assert!(faults[0].message.contains(words), "{row}: {}", faults[0].message);
    };
    refused("| `run embed` | `text` |", "three cells");
    refused("| `show embed` | | x |", "`show` is not a kind of block");
    refused("| `run Embed` | | x |", "not a block name");
    refused("| `run embed` | text | x |", "write each setting in backticks");
    refused("| `run embed` | `caption` | x |", "a setting every block has");
    refused("| `run embed` | `a`, `a` | x |", "listed twice");
    refused("| `run embed` | `a` | |", "it is empty");
    let twice = Registry::parse("| `run a` | | x |\n| `run a` | | y |\n").unwrap_err();
    assert_eq!((twice[0].line, twice[0].message.as_str()), (2, "`run a` is listed twice"));
}

#[test]
fn the_index_is_read() {
    let parts = summary::parse(
        "# Summary\n\n# Getting started\n\n- [First call](start/first-call.md)\n- [Later]()\n\n# Text\n",
    )
    .unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!((parts[0].title.as_str(), parts[1].title.as_str()), ("Getting started", "Text"));
    let entries: Vec<(&str, Option<&str>)> =
        parts[0].entries.iter().map(|e| (e.title.as_str(), e.path.as_deref())).collect();
    assert_eq!(entries, [("First call", Some("start/first-call.md")), ("Later", None)]);

    let refused = |text: &str, line: u32, words: &str| {
        let faults = summary::parse(text).unwrap_err();
        assert!(faults.iter().any(|f| f.line == line && f.message.contains(words)), "{text:?}: {faults:?}");
    };
    refused("- [A](a.md)\n", 1, "before the first part");
    refused("# P\n\nprose\n", 3, "a line here is");
    refused("# P\n- [A](../a.md)\n", 2, "not a lesson file");
    refused("# P\n- [A](a.txt)\n", 2, "not a lesson file");
    refused("# P\n- [](a.md)\n", 2, "no title");
    refused("# P\n- [A](a.md)\n- [B](a.md)\n", 3, "`a.md` is listed twice");
}

#[test]
fn only_a_blocks_exercise_carries_its_escaped_source() {
    let registry = Registry::parse(
        "| Block | Settings | What the reader gets |\n|---|---|---|\n| `run blocks` | `sample` | Blocks. |\n",
    )
    .unwrap();
    let text = "---\ntitle: T\n---\n# T\n\n```turbo run blocks\nsample: a\n```\n\n```\n</template><i>&\n```\n";
    let page = render("part/t.md", text, &registry, &Options::default()).unwrap();
    let (_, source) = page.html.split_once(r#"<template class="lesson-markdown">"#).unwrap();
    assert!(source.contains("&lt;/template&gt;&lt;i&gt;&amp;"));
    assert_eq!(source.matches("</template>").count(), 1);
    assert!(!lesson("# T").unwrap().html.contains("lesson-markdown"));
}
