//! The Learn area (docs/demo.md): the manual's lessons as pages under
//! `/learn/`, rendered on the server and read with no script and no
//! server behind the demo; and `--manual-dir`, an author's folder read
//! again on each request.

mod common;

use std::path::Path;

use common::*;
use turbo_kserve_demo::{Demo, Options};

/// A demo whose gRPC server is not there: no page of the Learn area
/// needs it.
async fn alone(options: Options) -> Demo {
    let upstream = unavailable_upstream();
    demo_with(upstream.local_addr().unwrap(), options).await
}

struct Page {
    status: u16,
    kind: String,
    text: String,
}

async fn get(d: &Demo, path: &str) -> Page {
    let r = http(d, "GET", path, &[], b"").await;
    let (status, kind) = (r.status, r.header("content-type").unwrap_or("").to_owned());
    assert_eq!(r.header("cache-control"), Some("no-cache"), "{path}");
    assert_eq!(r.header("x-content-type-options"), Some("nosniff"), "{path}");
    // Every page, the ones for no lesson and for a broken manual too,
    // runs its own listener's script and no other.
    if kind == HTML {
        assert_eq!(r.header("content-security-policy"), Some(PAGE_POLICY), "{path}");
    }
    Page { status, kind, text: String::from_utf8(r.all().await).unwrap() }
}

const HTML: &str = "text/html; charset=utf-8";
const PAGE_POLICY: &str = "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self'; \
                           connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

#[tokio::test]
async fn the_index_lists_the_lessons_in_summary_order() {
    let d = alone(Options::default()).await;
    let index = get(&d, "/learn/").await;
    assert_eq!((index.status, index.kind.as_str()), (200, HTML));
    let at = |what: &str| index.text.find(what).unwrap_or_else(|| panic!("{what}: {}", index.text));
    // The parts and the lessons, in the order of manual/SUMMARY.md. A
    // lesson that is planned is listed and is no link.
    let summary = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../manual/SUMMARY.md")).unwrap();
    let mut last = 0;
    let (mut parts, mut lessons) = (0, 0);
    for line in summary.lines().skip(1) {
        let entry = line.strip_prefix("- [").and_then(|l| l.strip_suffix(')')).and_then(|l| l.split_once("]("));
        let shown = match (line.strip_prefix("# "), entry) {
            (Some(part), _) => format!("<h2>{part}</h2>"),
            (None, Some((title, ""))) => format!("<li class=\"planned\">{title} "),
            (None, Some((title, file))) => format!("<a href=\"/learn/{}\">{title}</a>", file.trim_end_matches(".md")),
            (None, None) => continue,
        };
        let here = at(&shown);
        assert!(here > last, "{shown} is out of order");
        last = here;
        if entry.is_some() { lessons += 1 } else { parts += 1 }
    }
    assert!(parts >= 2 && lessons >= 2, "{summary}");
    // The way back to the workbench, and no script.
    assert!(index.text.contains("<a class=\"manual-workbench\" href=\"/\">Workbench</a>"));
    assert!(!index.text.contains("<script"), "{}", index.text);
    // The workbench page links the index.
    let home = String::from_utf8(http(&d, "GET", "/", &[], b"").await.all().await).unwrap();
    assert!(home.contains("<a class=\"learn\" href=\"/learn/\">Learn</a>"), "the workbench page links the Learn area");
}

#[tokio::test]
async fn a_lesson_reads_with_no_script_run_and_no_server() {
    let d = alone(Options::default()).await;
    let lesson = get(&d, "/learn/start/first-call").await;
    assert_eq!((lesson.status, lesson.kind.as_str()), (200, HTML));
    let text = &lesson.text;
    assert!(text.contains("<h1 id=\"your-first-call\">Your first call</h1>"), "{text}");
    let exercise = text.find("<figure class=\"turbo-block\"").expect("browser exercise");
    let scores = text.find("id=\"read-the-scores\"").expect("how to read the scores");
    let setup = text.find("id=\"start-a-local-workbench\"").expect("local setup");
    let rpc = text.find("grpcurl -plaintext").expect("optional command line example");
    assert!(exercise < scores && scores < setup && setup < rpc);
    assert!(text.contains("href=\"#start-a-local-workbench\""));
    assert!(text.contains("--workbench-listen 127.0.0.1:8080"));
    assert!(text.contains("data-need-kind=\"task\" data-need-name=\"embed\""), "what the lesson needs");
    // The live block is a figure that already says what it would run.
    let block = &text[exercise..exercise + text[exercise..].find("</figure>").unwrap()];
    assert!(block.contains("data-turbo-kind=\"run\"") && block.contains("data-turbo-name=\"embed\""), "{block}");
    assert!(block.contains("turbo-fallback") && block.contains("The cat sat on the mat."), "{block}");
    // All of that is in the page as served. The one script it names is
    // the workbench's own, last in the body, and it only adds to the page.
    assert_eq!(text.matches("<script").count(), 1, "{text}");
    assert!(text.ends_with("<script type=\"module\" src=\"/app.js\"></script>\n</body>\n</html>\n"), "{text}");
    assert_eq!(http(&d, "GET", "/app.js", &[], b"").await.status, 200, "the script the lesson names is served");
    assert!(text.contains("<link rel=\"stylesheet\" href=\"/learn/manual.css\">"));
    let style = get(&d, "/learn/manual.css").await;
    assert_eq!((style.status, style.kind.as_str()), (200, "text/css; charset=utf-8"));
    assert!(style.text.contains(".turbo-block"), "the stylesheet the pages link");
}

#[tokio::test]
async fn an_address_that_is_no_lesson_says_so_and_only_get_is_answered() {
    let d = alone(Options { token: Some("s3cret".into()), ..Options::default() }).await;
    let r = http(&d, "GET", "/learn", &[], b"").await;
    assert_eq!((r.status, r.header("location")), (308, Some("/learn/")));
    for path in ["/learn/start", "/learn/start/first-call/", "/learn/start/first-call.md", "/learn/SUMMARY.md"] {
        let missing = get(&d, path).await;
        assert_eq!((missing.status, missing.kind.as_str()), (404, HTML), "{path}");
        assert!(missing.text.contains("<a href=\"/learn/\">index</a>"), "{path}: {}", missing.text);
    }
    // The pages are the page's files: they need no token, as `/` needs none.
    assert_eq!(get(&d, "/learn/").await.status, 200);
    for (method, path) in [("POST", "/learn/"), ("POST", "/learn/start/first-call"), ("PUT", "/learn/manual.css")] {
        let r = http(&d, method, path, &[("Content-Type", UNARY)], b"").await;
        assert_eq!((r.status, r.header("allow")), (405, Some("GET,HEAD")), "{method} {path}");
    }
    // The gate's Host rule covers the lessons too.
    let r = http(&d, "GET", "/learn/start/first-call", &[("Host", "other.example")], b"").await;
    assert_eq!(r.status, 403);
}

const SUMMARY: &str = "# Summary\n\n# Start\n\n- [One](start/one.md)\n";
const BLOCKS: &str = "# Live blocks\n\n| Block | Settings | What the reader gets |\n|---|---|---|\n\
                      | `run embed` | `text+` | Vectors. |\n";

fn lesson(body: &str) -> String {
    format!("---\ntitle: One\n---\n\n# One\n\n{body}\n")
}

fn write(dir: &Path, file: &str, text: &str) {
    let path = dir.join(file);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

#[tokio::test]
async fn a_manual_folder_is_read_again_on_each_request() {
    let dir = scratch("learn-dir");
    write(&dir, "SUMMARY.md", SUMMARY);
    write(&dir, "blocks.md", BLOCKS);
    write(&dir, "start/one.md", &lesson("The first draft.\n\n![A cut](../figures/cut.svg)"));
    write(&dir, "figures/cut.svg", "<svg xmlns=\"http://www.w3.org/2000/svg\"/>");
    let d = alone(Options { manual_dir: Some(dir.clone()), ..Options::default() }).await;
    let index = get(&d, "/learn/").await;
    assert!(index.text.contains("<a href=\"/learn/start/one\">One</a>"), "{}", index.text);
    assert!(!index.text.contains("Your first call"), "the folder stands in place of the lessons built in");
    let page = get(&d, "/learn/start/one").await;
    assert!(page.status == 200 && page.text.contains("The first draft."), "{}", page.text);
    assert!(page.text.contains("src=\"/learn/figures/cut.svg\""), "{}", page.text);
    // The image, as an image that runs nothing when opened by itself.
    let r = http(&d, "GET", "/learn/figures/cut.svg", &[], b"").await;
    assert_eq!((r.status, r.header("content-type")), (200, Some("image/svg+xml")));
    assert!(r.header("content-security-policy").is_some_and(|p| p.contains("sandbox")), "{:?}", r.headers);
    assert_eq!(r.all().await, b"<svg xmlns=\"http://www.w3.org/2000/svg\"/>");

    // The author saves the file and reloads.
    write(&dir, "start/one.md", &lesson("The second draft."));
    let page = get(&d, "/learn/start/one").await;
    assert!(page.text.contains("The second draft.") && !page.text.contains("The first draft."), "{}", page.text);

    // A lesson that does not render: every page says where and why, and
    // the stylesheet still loads.
    write(&dir, "start/one.md", &lesson("```turbo run nothing\ntext: a\n```"));
    for path in ["/learn/", "/learn/start/one"] {
        let broken = get(&d, path).await;
        assert_eq!((broken.status, broken.kind.as_str()), (500, HTML), "{path}");
        assert!(broken.text.contains("<h1>The manual does not render</h1>"), "{}", broken.text);
        assert!(broken.text.contains("<code>start/one.md:7: "), "the file and the line: {}", broken.text);
        assert!(broken.text.contains("`nothing` is not a run block"), "the reason: {}", broken.text);
    }
    assert_eq!(get(&d, "/learn/manual.css").await.status, 200);

    // Fixed, it renders again with no restart.
    write(&dir, "start/one.md", &lesson("```turbo run embed\ntext: a\n```"));
    let page = get(&d, "/learn/start/one").await;
    assert!(page.status == 200 && page.text.contains("data-turbo-name=\"embed\""), "{}", page.text);
    drop(d);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[tokio::test]
async fn a_folder_that_is_no_manual_stops_the_demo_at_start() {
    let dir = scratch("learn-empty");
    let upstream = unavailable_upstream();
    let server = format!("http://{}", upstream.local_addr().unwrap());
    let options = Options { manual_dir: Some(dir.clone()), ..Options::default() };
    let Err(said) = Demo::start_with("127.0.0.1:0".parse().unwrap(), &server, options).await else {
        panic!("a folder with no SUMMARY.md is no manual")
    };
    assert!(said.starts_with("the manual folder ") && said.contains("has no SUMMARY.md"), "{said}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[tokio::test]
async fn a_lesson_cannot_take_the_stylesheet_address() {
    let dir = scratch("learn-stylesheet");
    write(&dir, "SUMMARY.md", "# Start\n- [One](manual.css.md)\n");
    write(&dir, "manual.css.md", &lesson("One"));
    let d = alone(Options { manual_dir: Some(dir.clone()), ..Options::default() }).await;
    let index = get(&d, "/learn/").await;
    assert_eq!(index.status, 500);
    assert!(index.text.contains("manual.css.md") && index.text.contains("stylesheet"), "{}", index.text);
    let css = get(&d, "/learn/manual.css").await;
    assert_eq!((css.status, css.kind.as_str()), (200, "text/css; charset=utf-8"));
    drop(d);
    std::fs::remove_dir_all(dir).unwrap();
}
