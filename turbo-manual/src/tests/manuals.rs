use crate::links::Options;
use crate::manual::{Files, Manual};
#[cfg(unix)]
use crate::manual::{files_in, has_index};
use crate::page::{index_page, lesson_page, missing_page, problems_page};
use crate::problem::Problem;

const BLOCKS: &str = "| `run embed` | `text+` | Embeds each text. |\n";
const FIRST: &str = "---\ntitle: First call\nsummary: The first lesson.\ntime: 10 min\nneeds: task embed\n---\n\n# First call\n\n## Next\n\nSee [the second](../text/second.md#deep) and ![The cuts](../figures/cuts.svg).\n";
const SECOND: &str = "---\ntitle: Second <call>\n---\n\n# Second \\<call\\>\n\n## Deep\n\nBack to [the first](../start/first-call.md).\n";

fn files(entries: &[(&str, &str)]) -> Files {
    entries.iter().map(|(path, text)| ((*path).to_owned(), text.as_bytes().to_vec())).collect()
}

fn sound() -> Vec<(&'static str, &'static str)> {
    vec![
        (
            "SUMMARY.md",
            "# Summary\n\n# Start\n\n- [First call](start/first-call.md)\n- [Planned]()\n\n# Text\n\n- [Second <call>](text/second.md)\n",
        ),
        ("blocks.md", BLOCKS),
        ("start/first-call.md", FIRST),
        ("text/second.md", SECOND),
        ("figures/cuts.svg", "<svg/>"),
        ("recorded/first-call/embed.bin", "bytes"),
    ]
}

fn problems(entries: &[(&str, &str)]) -> Vec<String> {
    Manual::load(&files(entries), &Options::default()).unwrap_err().iter().map(Problem::to_string).collect()
}

#[test]
fn a_sound_manual_loads_in_index_order() {
    let manual = Manual::load(&files(&sound()), &Options::default()).unwrap();
    let slugs: Vec<&str> = manual.lessons.iter().map(|lesson| lesson.slug.as_str()).collect();
    assert_eq!(slugs, ["start/first-call", "text/second"]);
    assert_eq!(manual.parts.len(), 2);
    assert!(manual.figures.contains_key("figures/cuts.svg"));
    assert!(manual.recorded.contains_key("recorded/first-call/embed.bin"));
    assert_eq!(manual.lesson("text/second").unwrap().title, "Second <call>");
    assert!(
        manual.lesson("start/first-call").unwrap().html.contains("<a href=\"/learn/text/second#deep\">the second</a>")
    );
}

#[test]
fn a_checkout_with_windows_line_endings_renders_the_same_pages() {
    let unix = Manual::load(&files(&sound()), &Options::default()).unwrap();
    let crlf: Vec<(&str, String)> = sound()
        .into_iter()
        .map(|(path, text)| (path, if path.ends_with(".md") { text.replace('\n', "\r\n") } else { text.to_owned() }))
        .collect();
    let crlf: Vec<(&str, &str)> = crlf.iter().map(|(path, text)| (*path, text.as_str())).collect();
    let windows = Manual::load(&files(&crlf), &Options::default()).unwrap();
    assert_eq!(windows.lessons.len(), 2);
    for (a, b) in unix.lessons.iter().zip(&windows.lessons) {
        assert_eq!(a.html, b.html, "{}", a.path);
        assert!(!b.html.contains('\r'));
    }
    // A hard break written as two spaces survives the carriage return.
    let broken = "---\r\ntitle: T\r\n---\r\n\r\n# T\r\n\r\none  \r\ntwo\r\n";
    let one = [("SUMMARY.md", "# Summary\n\n# P\n\n- [T](p/t.md)\n"), ("p/t.md", broken)];
    let manual = Manual::load(&files(&one), &Options::default()).unwrap();
    assert!(manual.lessons[0].html.contains("<p>one<br>\ntwo</p>"), "{}", manual.lessons[0].html);
}

#[test]
fn the_index_and_the_files_are_held_to_each_other() {
    let mut entries = sound();
    entries.push(("text/orphan.md", "---\ntitle: Orphan\n---\n\n# Orphan\n"));
    assert_eq!(problems(&entries), ["text/orphan.md: is not listed in SUMMARY.md, so no reader would find it"]);

    let mut entries = sound();
    entries.retain(|(path, _)| *path != "text/second.md");
    assert_eq!(
        problems(&entries),
        [
            "SUMMARY.md:10: `text/second.md` is listed and there is no such file",
            "start/first-call.md:12: `text/second.md` is not a lesson of the manual",
        ]
    );

    let mut entries = sound();
    entries[0].1 = "# Start\n\n- [The first call](start/first-call.md)\n- [Second <call>](text/second.md)\n";
    assert_eq!(
        problems(&entries),
        ["SUMMARY.md:3: the index calls this lesson `The first call` and its own title is `First call`"]
    );

    let mut entries = sound();
    entries.remove(0);
    assert!(problems(&entries)[0].starts_with("SUMMARY.md: is missing"));
}

#[test]
fn links_between_lessons_and_to_images_are_checked() {
    let mut entries = sound();
    entries.retain(|(path, _)| *path != "figures/cuts.svg");
    assert_eq!(problems(&entries), ["start/first-call.md:12: there is no image `figures/cuts.svg` in the manual"]);

    let mut entries = sound();
    entries[3].1 = "---\ntitle: Second <call>\n---\n\n# Second \\<call\\>\n";
    assert_eq!(problems(&entries), ["start/first-call.md:12: `#deep` is no heading of `text/second.md`"]);

    // A lesson with a fault of its own is still a lesson: the fault is
    // reported where it is, and the link to that lesson is not blamed too.
    let mut entries = sound();
    entries[3].1 = "---\ntitle: Second <call>\n---\n\n# Second \\<call\\>\n\nan *open\n";
    assert_eq!(
        problems(&entries),
        ["text/second.md:7: emphasis that is never closed: close it, or write `\\*` for a literal marker"]
    );
}

#[test]
fn files_the_manual_does_not_read_are_refused() {
    let mut entries = sound();
    entries.push(("notes.txt", "x"));
    entries.push(("figures/script.js", "x"));
    assert_eq!(
        problems(&entries),
        [
            "figures/script.js: is not an image: `figures/` holds .svg, .png, .jpg, .jpeg and .webp files",
            "notes.txt: is not a file the manual reads: lessons are `.md`, images go in `figures/`, recorded answers in `recorded/`, the run blocks' programs in `examples/`",
        ]
    );
}

/// A link would be read through to a file outside the folder, and its
/// bytes served as one of the manual's own images.
#[cfg(unix)]
#[test]
fn a_folder_with_a_symbolic_link_in_it_is_refused() {
    let root = std::env::temp_dir().join(format!("turbo-manual-link-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let dir = root.join("manual");
    for (path, text) in sound() {
        let file = dir.join(path);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(file, text).unwrap();
    }
    let read = || {
        Manual::from_dir(&dir, &Options::default()).map_err(|p| p.iter().map(Problem::to_string).collect::<Vec<_>>())
    };
    assert!(read().is_ok());
    std::fs::write(root.join("outside.svg"), "<svg>not the manual's</svg>").unwrap();
    std::os::unix::fs::symlink(root.join("outside.svg"), dir.join("figures/link.svg")).unwrap();
    let said = read().err().unwrap();
    assert_eq!(said.len(), 1, "{said:?}");
    assert!(
        said[0].ends_with("cannot be read: `figures/link.svg` is a symbolic link, and a manual holds its own files"),
        "{said:?}"
    );
    // A linked folder is no way in either.
    std::fs::remove_file(dir.join("figures/link.svg")).unwrap();
    std::fs::create_dir_all(root.join("more")).unwrap();
    std::fs::write(root.join("more/far.svg"), "<svg/>").unwrap();
    std::os::unix::fs::symlink(root.join("more"), dir.join("figures/more")).unwrap();
    let said = read().err().unwrap();
    assert!(said[0].ends_with("`figures/more` is a symbolic link, and a manual holds its own files"), "{said:?}");
    std::fs::remove_dir_all(&root).unwrap();
}

/// A pipe would hold the read forever, and a name that is not UTF-8
/// could collide with another once spelled lossily.
#[cfg(unix)]
#[test]
fn a_folder_with_a_pipe_or_a_name_that_is_not_utf8_is_refused() {
    use std::os::unix::ffi::OsStrExt;
    let root = std::env::temp_dir().join(format!("turbo-manual-odd-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let dir = root.join("manual");
    for (path, text) in sound() {
        let file = dir.join(path);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(file, text).unwrap();
    }
    let read = || files_in(&dir).map(|_| ()).map_err(|e| e.to_string());
    let odd = dir.join("figures").join(std::ffi::OsStr::from_bytes(b"a\xff.svg"));
    std::fs::write(&odd, "<svg/>").unwrap();
    assert_eq!(read().unwrap_err(), "`figures/a\u{fffd}.svg`: a file name in a manual is UTF-8");
    std::fs::remove_file(&odd).unwrap();
    let made = std::process::Command::new("mkfifo").arg(dir.join("figures/pipe.svg")).status().unwrap();
    assert!(made.success());
    assert_eq!(
        read().unwrap_err(),
        "`figures/pipe.svg` is not a plain file or folder, and a manual holds its own files"
    );
    std::fs::remove_dir_all(&root).unwrap();
}

/// The index itself must be a file of the folder: a linked one would be
/// accepted at start and then refused on every page.
#[cfg(unix)]
#[test]
fn a_folder_whose_index_is_a_link_has_no_index() {
    let root = std::env::temp_dir().join(format!("turbo-manual-index-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("manual")).unwrap();
    assert!(!has_index(&root.join("manual")));
    std::fs::write(root.join("SUMMARY.md"), "# P\n").unwrap();
    std::os::unix::fs::symlink(root.join("SUMMARY.md"), root.join("manual/SUMMARY.md")).unwrap();
    assert!(!has_index(&root.join("manual")));
    assert!(has_index(&root));
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn problems_of_every_file_come_back_together() {
    let mut entries = sound();
    entries[1].1 = "| `run embed` | `text+` |\n";
    entries[2].1 = "---\ntitle: First call\n---\n\n# First call\n\nan *open\n";
    entries[3].1 = "no header\n";
    assert_eq!(
        problems(&entries),
        [
            "blocks.md:1: a block's row has three cells: the block, its settings and what the reader gets",
            "start/first-call.md:7: emphasis that is never closed: close it, or write `\\*` for a literal marker",
            "text/second.md:1: a lesson starts with its header: a line of `---`, then `title: ...`",
        ]
    );
}

#[test]
fn pages_carry_the_index_the_needs_and_the_turns() {
    let options = Options { base: "/m/".into(), page_suffix: "/".into(), ..Options::default() };
    let manual = Manual::load(&files(&sound()), &options).unwrap();
    let first = lesson_page(&manual, &manual.lessons[0], &options);
    assert!(first.starts_with("<!doctype html>\n<html lang=\"en\">"));
    assert!(first.contains("<title>First call - TurboEmbed manual</title>"));
    assert!(first.contains("<link rel=\"stylesheet\" href=\"/m/manual.css\">"));
    assert!(first.contains("<li><a href=\"/m/start/first-call/\" aria-current=\"page\">First call</a></li>"));
    assert!(first.contains("<li class=\"planned\">Planned <span class=\"planned-note\">(not written yet)</span></li>"));
    assert!(first.contains("<h1 id=\"first-call\">First call</h1>\n<p class=\"lesson-summary\">The first lesson.</p>\n<ul class=\"lesson-about\">\n<li class=\"lesson-time\">10 min</li>\n<li class=\"lesson-need\" data-need-kind=\"task\" data-need-name=\"embed\">Needs task <code>embed</code></li>\n</ul>\n"));
    assert!(first.contains("<a class=\"next\" href=\"/m/text/second/\"><span>Next:</span> Second &lt;call&gt;</a>"));
    assert!(!first.contains("class=\"previous\""));
    assert!(!first.contains("<script"));
    let second = lesson_page(&manual, &manual.lessons[1], &options);
    assert!(second.contains("<title>Second &lt;call&gt; - TurboEmbed manual</title>"));
    assert!(
        second.contains("<a class=\"previous\" href=\"/m/start/first-call/\"><span>Previous:</span> First call</a>")
    );
    let index = index_page(&manual, &options);
    assert!(index.contains("<h2>Start</h2>\n<ol>\n<li><a href=\"/m/start/first-call/\">First call</a> <span class=\"lesson-time\">10 min</span>\n<p>The first lesson.</p></li>"));
    assert!(index.contains("<li><a href=\"/m/text/second/\">Second &lt;call&gt;</a></li>"));
}

#[test]
fn the_manual_built_into_the_library_is_sound() {
    let manual = Manual::embedded(&Options::default()).unwrap_or_else(|problems| {
        panic!("{}", problems.iter().map(Problem::to_string).collect::<Vec<_>>().join("\n"))
    });
    let first = manual.lesson("start/first-call").expect("the first lesson");
    assert_eq!(first.title, "Your first call");
    assert!(!first.blocks.is_empty(), "the first lesson carries a live block");
    assert!(!first.excerpts.is_empty(), "the first lesson quotes the call it makes");
}

#[test]
fn export_writes_one_page_per_lesson_with_the_index_and_the_images() {
    let options = Options { base: "/m/".into(), page_suffix: "/".into(), ..Options::default() };
    let manual = Manual::load(&files(&sound()), &options).unwrap();
    let out = std::env::temp_dir().join(format!("turbo-manual-export-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out);
    let written = crate::export(&manual, &options, &out).unwrap();
    let names: Vec<String> =
        written.iter().map(|path| path.strip_prefix(&out).unwrap().to_string_lossy().replace('\\', "/")).collect();
    assert_eq!(
        names,
        ["index.html", "manual.css", "start/first-call/index.html", "text/second/index.html", "figures/cuts.svg"]
    );
    assert_eq!(std::fs::read_to_string(out.join("figures/cuts.svg")).unwrap(), "<svg/>");
    assert_eq!(
        std::fs::read_to_string(out.join("text/second/index.html")).unwrap(),
        lesson_page(&manual, &manual.lessons[1], &options)
    );
    std::fs::remove_dir_all(&out).unwrap();
}

#[test]
fn the_top_bar_links_the_workbench_only_where_there_is_one() {
    let manual = Manual::load(&files(&sound()), &Options::default()).unwrap();
    let alone = index_page(&manual, &Options::default());
    assert!(!alone.contains("manual-workbench"), "{alone}");
    let beside = Options { workbench: Some("/?a=1&b=\"2\"".into()), ..Options::default() };
    for page in [index_page(&manual, &beside), lesson_page(&manual, &manual.lessons[0], &beside), missing_page(&beside)]
    {
        assert!(
            page.contains("<a class=\"manual-workbench\" href=\"/?a=1&amp;b=&quot;2&quot;\">Workbench</a></header>"),
            "{page}"
        );
    }
}

#[test]
fn only_a_lesson_page_loads_the_script_and_only_where_one_is_named() {
    let manual = Manual::load(&files(&sound()), &Options::default()).unwrap();
    assert!(!lesson_page(&manual, &manual.lessons[0], &Options::default()).contains("<script"));
    let live = Options { script: Some("/app.js?a=1&b=2".into()), ..Options::default() };
    let lesson = lesson_page(&manual, &manual.lessons[0], &live);
    assert!(
        lesson.ends_with("</div>\n<script type=\"module\" src=\"/app.js?a=1&amp;b=2\"></script>\n</body>\n</html>\n"),
        "{lesson}"
    );
    assert_eq!(lesson.matches("<script").count(), 1);
    for page in [index_page(&manual, &live), missing_page(&live), problems_page(&[], &live)] {
        assert!(!page.contains("<script"), "{page}");
    }
}

#[test]
fn the_pages_for_no_lesson_and_for_a_broken_manual_say_what_to_do() {
    let options = Options { base: "/m/".into(), ..Options::default() };
    let missing = missing_page(&options);
    assert!(missing.contains("<h1>No such lesson</h1>") && missing.contains("<a href=\"/m/\">index</a>"), "{missing}");
    let found = [
        Problem { file: "start/a<b>.md".into(), line: 3, message: "`<b>` & more".into() },
        Problem { file: "SUMMARY.md".into(), line: 0, message: "lists nothing".into() },
    ];
    let page = problems_page(&found, &options);
    assert!(page.contains("<h1>The manual does not render</h1>"), "{page}");
    assert!(page.contains("<li><code>start/a&lt;b&gt;.md:3: `&lt;b&gt;` &amp; more</code></li>"), "{page}");
    assert!(page.contains("<li><code>SUMMARY.md: lists nothing</code></li>"), "{page}");
}

const RUNS: &str = "---\ntitle: First call\n---\n\n# First call\n\n```turbo run embed\ntext: The cat's mat.\ntext: a <b> & \"c\"\ncaption: Two texts.\n```\n";

fn with_block(more: &[(&'static str, &'static str)]) -> Vec<(&'static str, &'static str)> {
    let mut entries = vec![
        ("SUMMARY.md", "# Summary\n\n# Start\n\n- [First call](first.md)\n"),
        ("blocks.md", BLOCKS),
        ("first.md", RUNS),
    ];
    entries.extend_from_slice(more);
    entries
}

#[test]
fn a_run_block_shows_its_program_and_the_command_that_runs_it() {
    let program = "//! Embeds.\r\nfn main() {\r\n    let a: Vec<&str> = vec![\"x\"];\r\n}\r\n";
    let manual = Manual::load(&files(&with_block(&[("examples/embed.rs", program)])), &Options::default()).unwrap();
    assert_eq!(manual.registry.blocks[0].example.as_deref(), Some(program.replace("\r\n", "\n").as_str()));
    let html = &manual.lessons[0].html;
    let at = |what: &str| html.find(what).unwrap_or_else(|| panic!("{what}: {html}"));
    // After what the block would send, before its caption: the program, as text.
    let example = at(
        "<details class=\"turbo-example\">\n<summary>The same call in Rust</summary>\n<pre><code class=\"language-rust\">//! Embeds.\nfn main() {\n    let a: Vec&lt;&amp;str&gt; = vec![&quot;x&quot;];\n}\n</code></pre>",
    );
    assert!(at("</code></pre>\n</div>\n") < example && example < at("<figcaption>"), "{html}");
    // The command gives each of the block's settings, in order, quoted for a shell; the caption is no setting of the call.
    at(
        "<p>Run it with this block's settings, in a POSIX shell such as bash or zsh: <code>cargo run -p turbo-manual-examples --example embed -- --text 'The cat'\\''s mat.' --text 'a &lt;b&gt; &amp; &quot;c&quot;'</code></p>\n</details>\n<figcaption>",
    );
    assert!(!html.contains("--caption"), "{html}");
}

#[test]
fn a_program_reads_its_line_endings_as_a_lesson_does() {
    // A lone carriage return ends a line in a program too, not a stray character in the page.
    let manual =
        Manual::load(&files(&with_block(&[("examples/embed.rs", "//! A.\rfn main() {}\r\n")])), &Options::default());
    assert_eq!(manual.unwrap().registry.blocks[0].example.as_deref(), Some("//! A.\nfn main() {}\n"));
}

#[test]
fn the_command_groups_a_repeated_setting_as_the_page_does() {
    // The page script prints the command from the block's attributes, one per setting in the order
    // each first appears, so the server-written command groups the same way.
    let blocks = "| `run embed` | `text+`, `model` | Embeds each text. |\n";
    let lesson = "---\ntitle: First call\n---\n\n# First call\n\n```turbo run embed\ntext: a\nmodel: m\ntext: b\n```\n";
    let entries = [
        ("SUMMARY.md", "# Summary\n\n# Start\n\n- [First call](first.md)\n"),
        ("blocks.md", blocks),
        ("first.md", lesson),
        ("examples/embed.rs", "fn main() {}"),
    ];
    let manual = Manual::load(&files(&entries), &Options::default()).unwrap();
    let html = &manual.lessons[0].html;
    assert!(html.contains("data-set-text=\"a\nb\" data-set-model=\"m\""), "{html}");
    assert!(html.contains("--example embed -- --text 'a' --text 'b' --model 'm'</code>"), "{html}");
}

#[test]
fn a_folder_without_the_programs_still_renders_its_blocks() {
    let manual = Manual::load(&files(&with_block(&[])), &Options::default()).unwrap();
    assert_eq!(manual.registry.blocks[0].example, None);
    let html = &manual.lessons[0].html;
    assert!(html.contains("<figure class=\"turbo-block\"") && !html.contains("turbo-example"), "{html}");
}

#[test]
fn a_program_belongs_to_a_run_block_by_its_name() {
    assert_eq!(
        problems(&with_block(&[("examples/embed.rs", "fn main() {}"), ("examples/rerank.rs", "fn main() {}")])),
        ["examples/rerank.rs: is the example of no block: `manual/blocks.md` has no `run rerank`"]
    );
    let not_one = "is not an example: `examples/` holds one `.rs` file per run block, named as the block is";
    assert_eq!(
        problems(&with_block(&[
            ("examples/embed.py", "pass"),
            ("examples/deep/embed.rs", ""),
            ("examples/README.md", "")
        ])),
        [
            format!("examples/README.md: {not_one}"),
            format!("examples/deep/embed.rs: {not_one}"),
            format!("examples/embed.py: {not_one}"),
        ]
    );
    let mut bytes = files(&with_block(&[]));
    bytes.insert("examples/embed.rs".into(), vec![0xff, 0xfe]);
    let found = Manual::load(&bytes, &Options::default()).unwrap_err();
    assert_eq!(found.iter().map(Problem::to_string).collect::<Vec<_>>(), ["examples/embed.rs: is not UTF-8 text"]);
}

#[test]
fn a_file_path_that_leaves_its_folder_is_refused() {
    for path in ["figures/../../x.svg", "/figures/x.svg", "figures//x.svg", "figures/./x.svg", "recorded/../../x.bin"] {
        let mut entries = sound();
        entries.push((path, "x"));
        assert_eq!(problems(&entries), [format!("{path}: is not a plain path under the manual folder")], "{path}");
    }
}

#[test]
fn a_lone_carriage_return_ends_a_line() {
    let old_mac = "---\rtitle: T\r---\r\r# T\r\rone\rtwo\r";
    let one = [("SUMMARY.md", "# Summary\r\r# P\r\r- [T](p/t.md)\r"), ("p/t.md", old_mac)];
    let manual = Manual::load(&files(&one), &Options::default()).unwrap();
    assert_eq!(manual.lessons[0].html, "<h1 id=\"t\">T</h1>\n<p>one\ntwo</p>\n");
}

#[test]
fn the_index_lists_lessons_and_only_lessons() {
    let index = |text: &'static str| {
        let mut entries = sound();
        entries[0].1 = text;
        problems(&entries)
    };
    for name in ["SUMMARY.md", "blocks.md"] {
        let text: &'static str = format!("# P\n\n- [X]({name})\n").leak();
        assert!(
            index(text).iter().any(|p| p
                == &format!(
                    "SUMMARY.md:3: `{name}` is not a lesson file: the index and the block registry are not lessons"
                )),
            "{:?}",
            index(text)
        );
    }
    let empty = index("# Summary\n");
    assert!(empty[0].starts_with("SUMMARY.md:1: the index lists no lesson"), "{empty:?}");
}

#[test]
fn an_excerpt_whose_file_cannot_be_read_is_reported() {
    let root = std::env::temp_dir().join(format!("turbo-manual-unreadable-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let dir = root.join("manual");
    std::fs::create_dir_all(dir.join("p")).unwrap();
    std::fs::create_dir_all(root.join("src/x.rs")).unwrap();
    std::fs::write(root.join("src/latin1.rs"), b"fn f() { \xe9 }\n").unwrap();
    std::fs::write(dir.join("SUMMARY.md"), "# P\n\n- [T](p/t.md)\n").unwrap();
    let lesson = "---\ntitle: T\n---\n\n# T\n\n```rust source=src/x.rs item=f\nfn f() {}\n```\n\n```rust source=src/latin1.rs item=f\nfn f() {\n```\n";
    std::fs::write(dir.join("p/t.md"), lesson).unwrap();
    let found: Vec<String> = crate::check_dir(&root, &dir).iter().map(Problem::to_string).collect();
    std::fs::remove_dir_all(&root).unwrap();
    assert_eq!(found.len(), 2, "{found:?}");
    assert!(found[0].starts_with("p/t.md:7: `src/x.rs` cannot be read: "), "{found:?}");
    assert!(found[1].starts_with("p/t.md:11: `src/latin1.rs` cannot be read: "), "{found:?}");
}

#[test]
fn lesson_routes_are_safe_after_the_markdown_extension_is_removed() {
    for path in [".md", "..md", "...md", "start/...md", "manual.css.md", "manual.css/a.md", "index.html.md"] {
        let index = format!("# Start\n- [Lesson]({path})\n");
        assert!(crate::summary::parse(&index).is_err(), "{path}");
    }
    assert!(crate::summary::parse("# Start\n- [Lesson](start/a.v2.md)\n").is_ok());
}

#[test]
fn export_checks_the_destination_even_for_an_edited_manual() {
    let options = Options::default();
    let mut manual = Manual::load(&files(&sound()), &options).unwrap();
    let parent = std::env::temp_dir().join(format!("turbo-manual-boundary-{}", std::process::id()));
    std::fs::create_dir_all(&parent).unwrap();
    let sentinel = parent.join("index.html");
    std::fs::write(&sentinel, "outside").unwrap();
    manual.lessons[0].slug = "..".into();
    let result = crate::export(&manual, &options, &parent.join("out"));
    assert_eq!(std::fs::read_to_string(sentinel).unwrap(), "outside");
    assert_eq!(result.unwrap_err().kind(), std::io::ErrorKind::InvalidInput);
    std::fs::remove_dir_all(parent).unwrap();
}

#[test]
fn portable_pages_link_to_files_from_each_lesson() {
    let options = Options {
        base: "./".into(),
        page_suffix: "/index.html".into(),
        script: Some("./replay.js".into()),
        ..Options::default()
    };
    let manual = Manual::load(&files(&sound()), &options).unwrap();
    let index = index_page(&manual, &options);
    assert!(index.contains("href=\"./manual.css\""));
    assert!(index.contains("href=\"./start/first-call/index.html\""));
    let first = lesson_page(&manual, &manual.lessons[0], &options);
    for link in ["../../index.html", "../../manual.css", "../../text/second/index.html", "../../replay.js"] {
        assert!(first.contains(&format!("=\"{link}\"")), "{link}: {first}");
    }
    assert!(!first.contains("type=\"module\""));
    assert!(manual.lessons.iter().any(|lesson| lesson.html.contains("../../figures/cuts.svg")));
}
