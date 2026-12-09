//! The server's HTTP/JSON edge is for callers outside the system
//! (AGENTS.md, docs/http-json.md): services talk gRPC. So nothing
//! committed outside the edge and its own tests names one of its routes:
//! no crate, client, script, page or workflow calls one. The routes are
//! read from the edge's own constants, so a new route is covered when it
//! is written, and each must be on the page that documents the edge.
//! Markdown may name a route; it calls nothing.

/// Where the routes are declared.
const EDGE: &str = "server/src/edge.rs";

/// The page every route is documented on.
const PAGE: &str = "docs/http-json.md";

/// Where a route's path may be written: the edge, its tests, this check.
const HOMES: [&str; 5] =
    [EDGE, "server/src/edge/", "server/tests/json_edge.rs", "server/tests/json_edge/", "bench/tests/tree/json_edge.rs"];

/// The paths the edge declares: each `pub const NAME: &str = "/...";` of
/// its module.
pub fn routes(edge: &str) -> Vec<String> {
    edge.lines()
        .filter_map(|l| l.strip_prefix("pub const ")?.split_once(": &str = \"")?.1.strip_suffix("\";"))
        .filter(|path| path.starts_with('/'))
        .map(str::to_owned)
        .collect()
}

fn home(path: &str) -> bool {
    HOMES.iter().any(|h| if h.ends_with('/') { path.starts_with(h) } else { path == *h })
}

/// Each file of `files` (path and text) outside the edge's homes that
/// names one of `routes`, with the route. Markdown is not searched.
pub fn callers(files: &[(&str, &str)], routes: &[String]) -> Vec<String> {
    let mut found = Vec::new();
    for &(path, text) in files {
        if home(path) || path.ends_with(".md") {
            continue;
        }
        found.extend(routes.iter().filter(|r| text.contains(r.as_str())).map(|r| format!("{path}: {r}")));
    }
    found.sort();
    found
}

#[test]
fn nothing_in_the_workspace_calls_the_json_edge() {
    let root = crate::common::workspace();
    let read = |path: &str| std::fs::read_to_string(root.join(path));
    let routes = routes(&read(EDGE).expect("the edge module"));
    for known in ["/v1/embeddings", "/v1/models", "/v1/rerank", "/v1/chunks"] {
        assert!(routes.iter().any(|r| r == known), "{known} is not among {routes:?}; the scan is too narrow");
    }
    let listed = crate::common::git(&root, &["ls-files", "-z"]);
    let paths: Vec<&str> = listed.split('\0').filter(|p| !p.is_empty()).collect();
    assert!(
        paths.len() > 1000 && HOMES.iter().all(|h| paths.iter().any(|p| p.starts_with(h))),
        "the file list is short"
    );
    // A file that is not text names no route.
    let texts: Vec<(&str, String)> = paths.iter().filter_map(|p| Some((*p, read(p).ok()?))).collect();
    let files: Vec<(&str, &str)> = texts.iter().map(|(p, t)| (*p, t.as_str())).collect();
    let found = callers(&files, &routes);
    assert!(
        found.is_empty(),
        "the JSON edge is for callers outside the system; inside it, call the gRPC API (AGENTS.md):\n  {}",
        found.join("\n  ")
    );
    let page = read(PAGE).expect("the edge's page");
    for route in &routes {
        assert!(page.contains(route.as_str()), "{PAGE} does not document {route}");
    }
}

#[test]
fn a_planted_caller_of_the_json_edge_is_found() {
    let edge = "//! Not a route: \"/v1/comment\".\n\
                pub const EMBEDDINGS: &str = \"/v1/embeddings\";\n\
                pub const MODELS: &str = \"/v1/models\";\n\
                pub const ROUTES: [&str; 2] = [EMBEDDINGS, MODELS];\n\
                const MODEL_INFER: &str = \"/inference.GRPCInferenceService/ModelInfer\";\n\
                pub(crate) const JSON: &str = \"application/json\";\n\
                pub const NAME: &str = \"not-a-path\";\n";
    let routes = routes(edge);
    assert_eq!(routes, ["/v1/embeddings", "/v1/models"]);
    let clean = [
        (EDGE, edge),
        ("server/src/edge/embeddings.rs", "//! `POST /v1/embeddings`"),
        ("server/tests/json_edge/parity.rs", "get(addr, \"/v1/models/alpha\")"),
        ("docs/http-json.md", "curl localhost:8080/v1/embeddings"),
        ("README.md", "`/v1/models` lists the models"),
        ("clients/rust/src/lib.rs", "const INFER: &str = \"/inference.GRPCInferenceService/ModelInfer\";"),
        ("server/proto/health.proto", "package grpc.health.v1;"),
    ];
    assert_eq!(callers(&clean, &routes), Vec::<String>::new());
    for (path, text, route) in [
        ("demo/src/upstream.rs", "let url = format!(\"{base}/v1/embeddings\");", "/v1/embeddings"),
        ("clients/java/src/Models.java", "URI.create(base + \"/v1/models\")", "/v1/models"),
        ("scripts/smoke.sh", "curl -s \"$HOST/v1/models/tiny\"", "/v1/models"),
        (".github/workflows/ci.yml", "run: curl -d @body.json localhost:8080/v1/embeddings", "/v1/embeddings"),
        ("demo/web/src/tabs/embed.ts", "await post(\"/v1/embeddings\", body)", "/v1/embeddings"),
        ("server/src/edgecase.rs", "const R: &str = \"/v1/models\";", "/v1/models"),
        ("server/tests/json_edge_client.rs", "\"/v1/models\"", "/v1/models"),
    ] {
        let mut files = clean.to_vec();
        files.push((path, text));
        assert_eq!(callers(&files, &routes), [format!("{path}: {route}")]);
    }
}
