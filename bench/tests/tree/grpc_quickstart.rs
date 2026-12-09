//! The gRPC quick start replay (server/tests/grpc_quickstart_doc.rs) runs
//! the guide's commands with the real `grpcurl` and skips that part where
//! no packaged proto archive is named. A skip that nothing notices would
//! pass for ever, so the workflow's proto job must run the test in a step
//! that names the archive with the variable the test reads, and the check
//! stays a Rust test: no script stands in for it.

use crate::common::workspace;

const TEST: &str = "server/tests/grpc_quickstart_doc.rs";
const VARIABLE: &str = "TURBO_TEST_GRPC_QUICKSTART_ARCHIVE";

fn read(path: &str) -> String {
    std::fs::read_to_string(workspace().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

#[test]
fn the_proto_job_runs_the_quick_start_replay_with_a_packaged_archive() {
    assert!(read(TEST).contains(&format!("\"{VARIABLE}\"")), "{TEST} no longer reads {VARIABLE}");

    let workflow = read(".github/workflows/ci.yml");
    let steps: Vec<&str> =
        workflow.split("\n      - ").filter(|step| step.contains("--test grpc_quickstart_doc")).collect();
    let [step] = steps[..] else { panic!("ci.yml runs the quick start replay in {} steps, not one", steps.len()) };
    assert!(step.contains("cargo test --locked -p turbo-kserve --test grpc_quickstart_doc"), "{step}");
    assert!(
        step.contains(&format!("{VARIABLE}=\"$RUNNER_TEMP/proto-stubs-dist/")),
        "the step names no archive:\n{step}"
    );
    assert!(step.contains("grpcurl@"), "the step does not install grpcurl:\n{step}");

    let packaged = workflow.find("scripts/package-proto-stubs.sh").expect("ci.yml packages the proto archive");
    assert!(
        packaged < workflow.find("--test grpc_quickstart_doc").unwrap(),
        "the replay runs before the archive exists"
    );
    assert!(!workflow.contains("test-grpc-quickstart"), "ci.yml runs the quick start check from a script");
}
