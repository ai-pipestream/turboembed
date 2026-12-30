//! The manual under `manual/` is sound: every lesson is in `SUMMARY.md`
//! and every entry has its file, every lesson renders, every link leads
//! somewhere, every live block and setting is in `manual/blocks.md`, and
//! every code excerpt is still the text of the item it quotes
//! (`turbo-manual`, docs/manual.md). The lessons carry no host path
//! either. Each check is also seen to fail: a copy of the manual with one
//! fault planted is refused, with the fault's file and line.

use std::path::Path;

use turbo::record::HOST_PATHS;
use turbo_manual::{MANUAL_DIR, Options, check_dir, check_tree, embedded_files, files_in};

use crate::common::{scratch, workspace};

fn messages(root: &Path, dir: &Path) -> Vec<String> {
    check_dir(root, dir).iter().map(ToString::to_string).collect()
}

#[test]
fn the_manual_passes_every_check() {
    let problems: Vec<String> = check_tree(&workspace()).iter().map(ToString::to_string).collect();
    assert!(problems.is_empty(), "problems in the manual:\n  {}", problems.join("\n  "));
    let manual = turbo_manual::Manual::from_dir(&workspace().join(MANUAL_DIR), &Options::default()).unwrap();
    assert!(!manual.lessons.is_empty(), "the manual has no lesson");
    assert!(manual.lessons.iter().any(|lesson| !lesson.blocks.is_empty()), "no lesson carries a live block");
    assert!(manual.lessons.iter().any(|lesson| !lesson.excerpts.is_empty()), "no lesson quotes any code");
}

/// The lessons a binary carries are the lessons in the tree: the build
/// script that lists them has not gone stale.
#[test]
fn the_library_carries_the_lessons_of_the_tree() {
    let tree = files_in(&workspace().join(MANUAL_DIR)).unwrap();
    let built = embedded_files();
    assert_eq!(built.keys().collect::<Vec<_>>(), tree.keys().collect::<Vec<_>>());
    for (path, bytes) in &tree {
        assert!(built[path] == *bytes, "{path} in the library is not the file in the tree");
    }
}

#[test]
fn the_lessons_carry_no_host_path() {
    let mut hits = Vec::new();
    for (path, bytes) in files_in(&workspace().join(MANUAL_DIR)).unwrap() {
        let Ok(text) = std::str::from_utf8(&bytes) else { continue };
        for (n, line) in text.lines().enumerate() {
            if let Some(host) = HOST_PATHS.iter().find(|host| line.contains(*host)) {
                hits.push(format!("{MANUAL_DIR}/{path}:{}: {host}", n + 1));
            }
        }
    }
    assert!(hits.is_empty(), "host paths in the manual:\n  {}", hits.join("\n  "));
}

/// A copy of the manual in a scratch directory, with `change` applied to
/// the first lesson's text, checked against the real tree.
fn planted(name: &str, change: impl Fn(&Path, String) -> String) -> Vec<String> {
    let dir = scratch(name);
    let copy = dir.join(MANUAL_DIR);
    for (path, bytes) in files_in(&workspace().join(MANUAL_DIR)).unwrap() {
        std::fs::create_dir_all(copy.join(&path).parent().unwrap()).unwrap();
        std::fs::write(copy.join(&path), bytes).unwrap();
    }
    assert_eq!(messages(&workspace(), &copy), Vec::<String>::new(), "the copy is sound before the fault");
    let lesson = copy.join("start/first-call.md");
    let text = std::fs::read_to_string(&lesson).unwrap();
    std::fs::write(&lesson, change(&copy, text)).unwrap();
    messages(&workspace(), &copy)
}

fn lines(text: &str) -> usize {
    text.lines().count()
}

#[test]
fn a_lesson_missing_from_the_summary_fails() {
    let problems = planted("manual-unlisted", |copy, text| {
        std::fs::write(copy.join("start/unlisted.md"), "---\ntitle: Unlisted\n---\n\n# Unlisted\n").unwrap();
        text
    });
    assert_eq!(problems, ["start/unlisted.md: is not listed in SUMMARY.md, so no reader would find it"]);
}

#[test]
fn a_summary_entry_without_its_file_fails() {
    let problems = planted("manual-no-file", |copy, text| {
        let summary = copy.join("SUMMARY.md");
        // An entry of its own, so the test does not lean on which lessons are still to be written.
        let listed = std::fs::read_to_string(&summary).unwrap() + "- [A lesson nobody wrote](start/unwritten.md)\n";
        std::fs::write(summary, listed).unwrap();
        text
    });
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(problems[0].starts_with("SUMMARY.md:"), "{problems:?}");
    assert!(problems[0].ends_with("`start/unwritten.md` is listed and there is no such file"), "{problems:?}");
}

#[test]
fn a_broken_link_fails() {
    let at = std::cell::Cell::new(0);
    let problems = planted("manual-lesson-link", |_, text| {
        at.set(lines(&text) + 2);
        format!("{text}\nSee [the next lesson](no-such-lesson.md).\n")
    });
    let at = at.get();
    assert_eq!(
        problems,
        [format!("start/first-call.md:{at}: `start/no-such-lesson.md` is not a lesson of the manual")]
    );
    let problems =
        planted("manual-repo-link", |_, text| format!("{text}\nSee [the flags](../../docs/no-such-page.md).\n"));
    assert_eq!(
        problems,
        [format!("start/first-call.md:{at}: `docs/no-such-page.md` does not exist in the repository")]
    );
    let problems = planted("manual-heading-link", |_, text| format!("{text}\nSee [above](#no-such-heading).\n"));
    assert_eq!(problems, [format!("start/first-call.md:{at}: `#no-such-heading` is no heading of this lesson")]);
}

#[test]
fn a_drifted_excerpt_fails_and_prints_the_item() {
    let problems = planted("manual-excerpt", |_, text| {
        let drifted = text.replace(
            "rpc ModelInfer(ModelInferRequest) returns (ModelInferResponse) {}",
            "rpc ModelInfer(InferRequest) returns (InferResponse) {}",
        );
        assert_ne!(drifted, text, "the first lesson quotes ModelInfer");
        drifted
    });
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(problems[0].contains(
        "`server/proto/open_inference_grpc.proto`: the excerpt is not the text of `GRPCInferenceService.ModelInfer`"
    ));
    assert!(
        problems[0].ends_with("The item now reads:\nrpc ModelInfer(ModelInferRequest) returns (ModelInferResponse) {}"),
        "{problems:?}"
    );
}

#[test]
fn an_unknown_block_or_setting_fails() {
    let at = std::cell::Cell::new(0);
    let problems = planted("manual-block", |_, text| {
        at.set(lines(&text) + 2);
        format!("{text}\n```turbo figure no-such-figure\n```\n\n```turbo run embed\ntexts: plural\n```\n")
    });
    let at = at.get();
    assert_eq!(problems.len(), 2, "{problems:?}");
    assert!(problems[0].starts_with(&format!(
        "start/first-call.md:{at}: `no-such-figure` is not a figure block in `manual/blocks.md`"
    )));
    assert!(
        problems[1].starts_with(&format!("start/first-call.md:{}: `texts` is not a setting of `run embed`", at + 4))
    );
}

/// The repository's manual carries every run block as a Rust program
/// (`manual/examples/`), which a lesson page shows under the block.
#[test]
fn a_run_block_without_its_program_fails() {
    let problems = planted("manual-no-example", |copy, text| {
        std::fs::remove_file(copy.join("examples/embed.rs")).unwrap();
        text
    });
    assert_eq!(
        problems,
        [
            "blocks.md: `run embed` has no example: add `examples/embed.rs`, the block as a Rust program, and its target in `examples/manual/Cargo.toml`"
        ]
    );
}

/// What a lesson says is checked in a browser on the model the lesson
/// names (`demo/web/e2e/learn*.test.ts`), and that check skips where no
/// folder of real bundles is named. A skip nobody notices would pass for
/// ever, so the workflow makes the bundles and names the folder in every
/// browser run, and a change to a lesson starts those runs.
#[test]
fn the_browser_runs_check_the_lessons_on_their_real_models() {
    const VARIABLE: &str = "TURBO_E2E_LESSON_BUNDLES";
    let read = |path: &str| std::fs::read_to_string(workspace().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"));
    // The lessons' browser tests: learn.test.ts, and one file more for a lesson that has its own.
    let mut tests: Vec<String> = std::fs::read_dir(workspace().join("demo/web/e2e"))
        .expect("demo/web/e2e")
        .map(|entry| entry.expect("an entry of demo/web/e2e").file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with("learn") && name.ends_with(".test.ts"))
        .collect();
    tests.sort();
    assert!(tests.iter().any(|name| name == "learn.test.ts"), "demo/web/e2e/learn.test.ts is gone: {tests:?}");
    let mut served = std::collections::BTreeSet::new();
    for name in &tests {
        let test = read(&format!("demo/web/e2e/{name}"));
        // A lesson test that starts no real model names no bundle, and has nothing to skip.
        if !test.contains("${BUNDLES}/") {
            assert_ne!(name, "learn.test.ts", "learn.test.ts serves no real bundle");
            continue;
        }
        assert!(test.contains(&format!("process.env.{VARIABLE}")), "{name} no longer reads {VARIABLE}");
        assert!(
            test.contains("{ skip: !BUNDLES }"),
            "{name}: the real-model check no longer skips by the folder alone"
        );
        for (at, _) in test.match_indices("${BUNDLES}/") {
            let model: String =
                test[at + 11..].chars().take_while(|c| c.is_ascii_alphanumeric() || "-_.".contains(*c)).collect();
            served.insert(model);
        }
    }
    assert!(!served.is_empty(), "no lesson test serves a real bundle");
    // A model a lesson's block names is one a lesson test serves: what the lesson says about it is checked.
    // A line with a sentence after the name is a card of the catalog (`ID sentence`, or `ID=NAME sentence`
    // when the model serves under another name): its id is an entry of the built-in catalog, and a name it
    // serves under is one a lesson test serves.
    let index: serde_json::Value =
        serde_json::from_str(&read("analysis/zoo/index/zoo.json")).expect("the built-in catalog index");
    let catalog: std::collections::BTreeSet<&str> = index["artifacts"]
        .as_array()
        .expect("the catalog's entries")
        .iter()
        .filter_map(|entry| entry["id"].as_str())
        .collect();
    for (path, bytes) in files_in(&workspace().join(MANUAL_DIR)).expect("the manual's files") {
        if !path.ends_with(".md") {
            continue;
        }
        for line in String::from_utf8_lossy(&bytes).lines() {
            let Some(model) = line.strip_prefix("model: ") else { continue };
            let model = model.trim();
            let Some((card, _sentence)) = model.split_once(' ') else {
                assert!(
                    served.contains(model),
                    "{path} names the model {model} in a block, and no lesson test under demo/web/e2e serves it"
                );
                continue;
            };
            let (id, name) = card.split_once('=').map_or((card, None), |(id, name)| (id, Some(name)));
            assert!(catalog.contains(id), "{path} has a card for {id}, which the built-in catalog does not list");
            if let Some(name) = name {
                assert!(
                    served.contains(name),
                    "{path} says {id} serves as {name}, and no lesson test under demo/web/e2e serves {name}"
                );
            }
        }
    }

    let workflow = read(".github/workflows/ci.yml");
    let steps: Vec<&str> = workflow.split("\n      - ").collect();
    let runs: Vec<&&str> = steps.iter().filter(|step| step.contains("bash scripts/e2e-web.sh")).collect();
    let [run] = runs[..] else { panic!("ci.yml starts the browser tests in {} steps, not in one", runs.len()) };
    assert!(run.contains(&format!("{VARIABLE}=\"$PWD/.lessons/bundles\"")), "the browser run names no bundles:\n{run}");
    // That step runs with a demo and with the server's own workbench, and each round's parts are all there.
    let job = &workflow[workflow.find("\n  pages:\n").expect("the pages job")..];
    let job = &job[..job.find(run).expect("the pages job starts the browser tests")];
    assert!(job.contains("page: [demo, workbench]\n"), "a round of the browser tests is missing:\n{job}");
    assert!(run.contains("TURBO_E2E_WORKBENCH: ${{ matrix.page == 'workbench' && '1' || '' }}\n"), "{run}");
    let shards = job.split("shard: [").nth(1).and_then(|s| s.split(']').next()).expect("the parts of a round");
    let shards: Vec<usize> = shards.split(',').map(|n| n.trim().parse().expect("a part's number")).collect();
    assert_eq!(shards, (1..=shards.len()).collect::<Vec<_>>(), "a part of a round is missing");
    assert!(run.contains(&format!("TURBO_E2E_SHARD: ${{{{ matrix.shard }}}}/{}\n", shards.len())), "{run}");
    // Every model a lesson's check starts is made before the runs, from its pinned recipe.
    let made = workflow.find("-p turbo-bundle -- make minishlab/").expect("ci.yml makes the lessons' bundles");
    assert!(
        made < workflow.find("bash scripts/e2e-web.sh").unwrap(),
        "the browser run starts before the bundles exist"
    );
    // An imported checkpoint has its pins in the script that builds
    // the bundle. The Potion recipes carry their own file digests.
    let builder = |name: &str| {
        if name == "snowflake-arctic-embed-m-v1.5" {
            ("scripts/lesson-widths.sh".to_owned(), "bash scripts/lesson-widths.sh".to_owned())
        } else if name == "all-minilm-l6-v2" {
            ("scripts/lesson-pooled.sh".to_owned(), "bash scripts/lesson-pooled.sh".to_owned())
        } else {
            (format!("bundle/recipes/potion/{name}.json"), format!("make minishlab/{name}"))
        }
    };
    for name in &served {
        let (recipe, command) = builder(name);
        let make = format!("{command} .lessons/upstream/{name} .lessons/bundles/{name}");
        let at =
            workflow.find(&make).unwrap_or_else(|| panic!("ci.yml does not make {name}, which a lesson test serves"));
        assert!(at < workflow.find("bash scripts/e2e-web.sh").unwrap(), "{name} is built after the tests");
        assert!(workflow.contains(&format!("hashFiles('{recipe}')")), "the cache is not keyed by {name}'s recipe");
        assert!(workspace().join(recipe).is_file(), "{name} has no recipe");
    }
    // A lesson, the renderer or a recipe that changes starts the browser run.
    assert!(workflow.contains("run: scripts/page-tests-needed.sh "), "ci.yml asks whether the browser tests run");
    let needed = read("scripts/page-tests-needed.sh");
    let trigger = needed.lines().find(|line| line.starts_with("paths='"));
    let trigger = trigger.expect("the paths that start the browser tests");
    // The run blocks' programs are run there too, so their crate starts it as well.
    for path in ["manual/", "turbo-manual/", "turbo-web/", "examples/manual/"] {
        assert!(
            trigger.contains(&format!("|{path}|")),
            "a change under {path} does not start the browser run:\n{trigger}"
        );
    }
    for name in &served {
        let recipe = format!("{}$", builder(name).0.replace('.', "\\."));
        assert!(
            trigger.contains(&format!("|{recipe}|")),
            "a change to {name}'s recipe does not start the browser run:\n{trigger}"
        );
    }
    // MiniLM's import uses the pinned files in the recipe as well as the script.
    assert!(workflow.contains("hashFiles('bundle/recipes/all-minilm-l6-v2.json')"));
    assert!(trigger.contains(r"|bundle/recipes/all-minilm-l6-v2\.json$|"));
    // docs/demo.md says what starts the run, the manual's parts included.
    let docs = read("docs/demo.md").replace('\n', " ");
    let start = docs.find("in the merge queue it runs when").expect("docs/demo.md says when the browser run starts");
    let said = &docs[start..start + docs[start..].find("always runs it").expect("the end of that sentence")];
    for path in ["`demo/`", "`turbo-web/`", "`server/`", "`manual/`", "`turbo-manual/`", "`examples/manual/`"] {
        assert!(said.contains(path), "docs/demo.md does not name {path} among what starts the browser run:\n{said}");
    }
    for name in &served {
        assert!(
            said.contains(name.as_str()),
            "docs/demo.md does not name {name}'s recipe among what starts the browser run:\n{said}"
        );
    }
}

#[test]
fn recorded_answers_fit_the_page_limit() {
    let manual = turbo_manual::Manual::embedded(&Options::default()).unwrap();
    for (path, bytes) in manual.recorded {
        if path.ends_with(".pb") || path.ends_with(".pb.gz") {
            assert!((1..=65536).contains(&bytes.len()), "{path} must be at most 64 KiB and nonempty");
        }
    }
}
