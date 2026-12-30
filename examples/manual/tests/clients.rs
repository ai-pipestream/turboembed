//! Rust excerpts are checked by turbo-manual. For the two generated-stub
//! clients, compare the entire functions that the packaging smoke test runs.
const LESSON: &str = include_str!("../../../manual/integration/clients.md");

#[test]
fn packaged_clients_match_the_lesson() {
    let python = include_str!("../../../clients/python/embedding_smoke.py");
    let java = include_str!("../../../clients/java/src/test/java/ai/pipestream/turboembed/EmbeddingSmoke.java");
    for (lang, source, start, end, indent) in [
        ("python", python, "def infer(", "\n\n\ndef main", ""),
        ("java", java, "    static ModelInferResponse infer(", "\n\n    public static void main", "    "),
    ] {
        let fence = format!("```{lang}\n");
        let (_, block) = LESSON.split_once(&fence).unwrap();
        let (quote, _) = block.split_once("\n```").unwrap();
        let (function, _) = source[source.find(start).unwrap()..].split_once(end).unwrap();
        let lines: Vec<_> = function.lines().map(|line| line.strip_prefix(indent).unwrap()).collect();
        assert_eq!(quote, lines.join("\n"), "{lang}");
    }
}
