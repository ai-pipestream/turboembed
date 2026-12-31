//! Every step of ci.yml and compile.yml that fetches a tool has a time
//! limit of its own.
//!
//! These steps download a toolchain and take seconds. Without a limit, a
//! download that stops half way leaves its step running until GitHub ends
//! the whole job after six hours, and one of our machines runs nothing else
//! for that long (first seen on the java-jni job's second setup-java). The
//! limit ends the step, the job fails, and it can be run again. Steps that
//! build or test have no such limit: how long they take depends on the
//! machine. The other workflows that run on our machines limit whole jobs.

use crate::common::workspace;

/// The workflows whose jobs run on our machines with no limit on the job.
const WORKFLOWS: [&str; 2] = [".github/workflows/ci.yml", ".github/workflows/compile.yml"];

/// Whether `action` only fetches a tool: `actions/setup-java@v6`,
/// `dtolnay/rust-toolchain@stable`, `taiki-e/install-action@v2`,
/// `./.github/actions/setup-buf`, and the two that install the CUDA
/// toolkit, `./.github/actions/apt-install` and `windows-cuda`.
fn fetches_a_tool(action: &str) -> bool {
    let path = action.split('@').next().unwrap_or(action);
    let name = path.rsplit('/').next().unwrap_or(path);
    name.starts_with("setup-") || ["rust-toolchain", "install-action", "apt-install", "windows-cuda"].contains(&name)
}

/// How many steps of `text` fetch a tool, and those of them without a
/// `timeout-minutes` of their own, each as `line: action`.
fn tool_steps(text: &str) -> (usize, Vec<String>) {
    // A step starts at the dash of the `steps:` list, six spaces in, and its
    // keys stand two further in. Anything deeper belongs to `with:` or `run:`.
    let mut steps: Vec<(Option<(usize, &str)>, bool)> = Vec::new();
    for (at, line) in text.lines().enumerate() {
        let key = if let Some(first) = line.strip_prefix("      - ") {
            steps.push((None, false));
            first
        } else if let Some(key) = line.strip_prefix("        ") {
            key
        } else {
            continue;
        };
        let Some(step) = steps.last_mut() else { continue };
        if let Some(action) = key.strip_prefix("uses:") {
            step.0 = Some((at + 1, action.split('#').next().unwrap_or(action).trim()));
        }
        step.1 |= key.starts_with("timeout-minutes:");
    }
    let tools = steps.iter().filter_map(|(uses, limited)| uses.map(|(at, action)| (at, action, limited)));
    let tools: Vec<_> = tools.filter(|(_, action, _)| fetches_a_tool(action)).collect();
    let unlimited = tools.iter().filter(|(_, _, limited)| !**limited);
    (tools.len(), unlimited.map(|(at, action, _)| format!("{at}: {action}")).collect())
}

#[test]
fn every_step_that_fetches_a_tool_has_a_time_limit() {
    let mut found = Vec::new();
    for path in WORKFLOWS {
        let text = std::fs::read_to_string(workspace().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"));
        let (steps, unlimited) = tool_steps(&text);
        assert!(steps > 0, "{path}: no step that fetches a tool was found");
        found.extend(unlimited.iter().map(|step| format!("{path}:{step}")));
    }
    assert!(
        found.is_empty(),
        "a stalled download holds the machine for six hours; give these steps `timeout-minutes`:\n  {}",
        found.join("\n  ")
    );
}

#[test]
fn a_tool_step_without_a_limit_is_found_and_the_other_steps_are_not() {
    let java = "      - uses: actions/setup-java@v6\n        with:\n          java-version: \"25\"\n";
    assert_eq!(tool_steps(java), (1, vec!["1: actions/setup-java@v6".to_string()]));
    let named = "      - name: Rust\n        uses: dtolnay/rust-toolchain@stable # pinned\n";
    assert_eq!(tool_steps(named), (1, vec!["2: dtolnay/rust-toolchain@stable".to_string()]));
    // A limit on the next step, or an input of that name, is not this step's.
    let next = format!("{java}      - run: cargo test\n        timeout-minutes: 10\n");
    assert_eq!(tool_steps(&next).1.len(), 1);
    let input = "      - uses: ./.github/actions/setup-buf\n        with:\n          timeout-minutes: 10\n";
    assert_eq!(tool_steps(input).1.len(), 1);
    let limited =
        "      - uses: taiki-e/install-action@v2\n        timeout-minutes: 10\n        with:\n          tool: a\n";
    assert_eq!(tool_steps(limited), (1, Vec::new()));
    let cuda = "      - uses: ./.github/actions/windows-cuda\n      - uses: ./.github/actions/apt-install\n";
    assert_eq!(tool_steps(cuda).1.len(), 2);
    // Checking out and restoring a cache are not tools.
    let other = "      - uses: actions/checkout@v7\n      - uses: Swatinem/rust-cache@v2\n      - run: cargo test\n";
    assert_eq!(tool_steps(other), (0, Vec::new()));
}
