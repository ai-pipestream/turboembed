"""Exercise the PR selector against Cargo metadata and actual Git comparisons."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SELECTOR = Path(__file__).with_name("pr-tests.py").resolve()

# The fixture workspace. turbo -> mid -> deep is a multi-hop normal
# dependency chain, deep dev-depends on suffix, and shared dev-depends on
# leaf and is turbo's own dev-dependency, so reverse dependency propagation
# has a multi-hop path, a dev hop, and an unrelated crate to exercise every
# selector branch. The CROSS_CRATE_INPUTS consumers are stubs with no
# dependency edges of their own.
CRATES = {
    "core": "turbo",
    "analysis/bpe-trainer": "turbo-bpe-trainer",
    "analysis/shared": "shared",
    "analysis/leaf": "leaf",
    "analysis/mid": "mid",
    "analysis/builder": "builder",
    "analysis/vector-index": "turbo-vector-index",
    "analysis/deep": "deep",
    "analysis/suffix": "suffix",
    "analysis/fuzz": "turbo-fuzz",
    "analysis/structure": "turbo-structure",
    "analysis/markdown-parser": "turbo-markdown-parser",
    "analysis/pii": "turbo-pii",
    "analysis/normalize": "turbo-normalize",
    "analysis/eval": "turbo-eval",
    "analysis/matcher": "turbo-matcher",
    "analysis/tokenize": "turbo-tokenize",
    "analysis/pins": "turbo-pins",
    "analysis/goldens-tool": "turbo-goldens-tool",
    "analysis/hunspell": "turbo-hunspell",
    "analysis/coref": "turbo-coref",
    "analysis/geo": "turbo-geo",
    "turbo-manual": "turbo-manual",
    "analysis/phrase-chunker": "turbo-phrase-chunker",
    "trainer": "turbo-trainer",
    "trainer/recipes": "recipes",
    "server": "turbo-kserve",
    "analysis/server-input": "server-input",
    "clients/rust": "turbo-client",
    "zoo-remote": "turbo-zoo-remote",
    "demo": "turbo-kserve-demo",
    "turbo-web": "turbo-web",
    "examples/docling": "turbo-example-docling",
    "examples/manual": "turbo-manual-examples",
    "bundle": "turbo-bundle",
}
ALL = sorted(CRATES.values())


class PullRequestTests(unittest.TestCase):
    def setUp(self):
        self.make_repo()

    def make_repo(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.repo = Path(temp.name)
        self.git("init", "-q")
        self.git("config", "user.name", "test")
        self.git("config", "user.email", "test@example.invalid")
        self.write("Cargo.toml", '[workspace]\nresolver = "2"\nmembers = '
                   + json.dumps(list(CRATES)))
        for directory, name in CRATES.items():
            manifest = f'[package]\nname = "{name}"\nversion = "0.1.0"\nedition = "2021"\n'
            if name == "turbo":
                manifest += ('[dependencies]\nmid = { path = "../analysis/mid" }\n'
                             '[dev-dependencies]\nshared = { path = "../analysis/shared" }\n')
            if name == "turbo-kserve":
                manifest += '[dependencies]\nserver-input = { path = "../analysis/server-input" }\n'
            if name == "mid":
                manifest += ('[dependencies]\ndeep = { path = "../deep" }\n'
                             '[build-dependencies]\nbuilder = { path = "../builder" }\n')
            if name == "deep":
                manifest += '[dev-dependencies]\nsuffix = { path = "../suffix" }\n'
            if name == "shared":
                manifest += '[dev-dependencies]\nleaf = { path = "../leaf" }\n'
            self.write(directory + "/Cargo.toml", manifest)
            self.write(directory + "/src/lib.rs", "")
        self.write("trainer/inner/Cargo.toml",
                   '[package]\nname = "inner"\nversion = "0.1.0"\nedition = "2021"\n')
        self.write("trainer/inner/src/lib.rs")
        self.write("analysis/leaf/src/moving.rs")
        self.write("docs/guide.md", "Guide\n")
        self.git("add", ".")
        self.git("commit", "-qm", "base")
        self.base = self.git("rev-parse", "HEAD").strip()

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.repo, text=True)

    def write(self, name, content="changed\n"):
        file = self.repo / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content)

    def plan(self, base=None):
        self.git("add", "-A")
        self.git("commit", "-qm", "change")
        result = subprocess.check_output([sys.executable, SELECTOR, base or self.base, "HEAD"], cwd=self.repo, text=True)
        return {k: json.loads(v) for k, v in (line.split("=", 1) for line in result.splitlines())}

    def test_docs_use_common_checks(self):
        self.write("docs/guide.md")
        self.assertEqual(self.plan(), dict(packages=[], lanes=[], ordinary=False, features=False, shards=[1]))

    def test_nearest_crate_and_rename_select_both_owners(self):
        self.git("mv", "analysis/leaf/src/moving.rs", "trainer/recipes/src/moved file\nwith newline.rs")
        # leaf's dev-dependent shared is one reverse hop; the hop is not
        # transitive, so turbo stays out.
        self.assertEqual(self.plan()["packages"], ["leaf", "recipes", "shared"])

    def test_dev_dependency_triggers_backend_checks(self):
        self.write("analysis/shared/src/lib.rs")
        plan = self.plan()
        self.assertEqual(plan["packages"], ["shared", "turbo"])
        self.assertEqual(plan["lanes"], ["backend-linux", "java", "static"])

    def test_core_test_fixture_requires_the_linux_backend_only(self):
        self.write("testdata/quantize/sentence-transformers-145ef47d.txt")
        plan = self.plan()
        paths = subprocess.check_output(
            [SELECTOR.with_name("backend-lanes.sh"), "pull_request", self.base, "HEAD"],
            cwd=self.repo, text=True,
        )
        outputs = dict(line.split("=", 1) for line in paths.splitlines())
        outputs.update((key, json.dumps(value)) for key, value in plan.items())
        jobs = ("shortcuts changes lint windows-lint backends-linux backends-macos test features "
                "fuzz bench-throughput proto java-jni static-parity").split()
        results = {name: {"result": "success"} for name in jobs}
        results["changes"]["outputs"] = outputs
        results["proto"]["outputs"] = {"pages": "false"}
        results["pages"] = {"result": "skipped"}
        checker = SELECTOR.with_name("check-ci-lanes.sh")
        subprocess.run([checker, json.dumps(results), "pull_request"], capture_output=True, check=True)
        self.assertIn("backend-linux", plan["lanes"])
        # The macOS backend lane is an hourly eval: a pull request never
        # selects or waits for it.
        self.assertNotIn("backend-macos", plan["lanes"])
        for job, required in (("backends-linux", True), ("backends-macos", False)):
            with self.subTest(job=job):
                missing = results | {job: {"result": "skipped"}}
                skipped = subprocess.run([checker, json.dumps(missing), "pull_request"], capture_output=True, text=True)
                if required:
                    self.assertNotEqual(skipped.returncode, 0)
                    self.assertIn(f"Required CI lane did not succeed: {job}", skipped.stderr)
                else:
                    self.assertEqual(skipped.returncode, 0, skipped.stderr)

    def test_reverse_dependencies_propagate_transitively(self):
        self.write("analysis/deep/src/lib.rs")
        plan = self.plan()
        self.assertEqual(plan["packages"], ["deep", "mid", "turbo"])
        self.assertEqual(plan["lanes"], ["backend-linux", "java", "static"])
        self.assertTrue(plan["features"])

    def test_build_dependency_reaches_transitive_consumers(self):
        self.write("analysis/builder/src/lib.rs")
        self.assertEqual(self.plan()["packages"], ["builder", "mid", "turbo"])

    def test_feature_jobs_for_individual_crates(self):
        for directory in ("analysis/pii", "analysis/vector-index", "analysis/goldens-tool", "trainer", "core", "server"):
            with self.subTest(directory=directory):
                self.write(directory + "/src/lib.rs")
                plan = self.plan("HEAD^")
                self.assertEqual(plan["packages"], [CRATES[directory]])
                self.assertTrue(plan["features"])

    def test_common_and_client_paths_in_isolation(self):
        cases = [
            (("README.md", "AGENTS.md", "CHANGELOG.md", "rustfmt.toml", "docs/usage.md",
              ".github/runner/supervise.sh", "scripts/runner-supervise-test.sh"), [], []),
            (("clients/java-jni/build.gradle", "clients/java/build.gradle", "clients/build.gradle",
              "clients/settings.gradle", "clients/gradle.properties", "clients/gradle/libs.versions.toml",
              "clients/gradle/wrapper/gradle-wrapper.properties", "clients/gradlew", "clients/gradlew.bat"),
             [], ["java", "proto"]),
            (("LICENSE", "clients/python/example.py", ".github/actions/setup-buf/action.yml", "scripts/package-proto-stubs.sh",
              "scripts/build-web.sh", "scripts/e2e-web.sh", "scripts/generate-web-stubs.sh"), [], ["proto"]),
            (("examples/docling/clients/java/DoclingClient.java", "examples/docling/clients/python/docling_client.py",
              "examples/docling/data/report.docling.json"), ["turbo-example-docling"], ["proto"]),
            (("examples/manual/ecb-rates.csv", "examples/manual/src/lib.rs"), ["turbo-manual-examples"], ["proto"]),
            (("demo/src/lib.rs",), ["turbo-kserve-demo"], ["proto"]),
        ]
        for paths, packages, lanes in cases:
            for path in paths:
                with self.subTest(path=path):
                    self.write(path)
                    plan = self.plan("HEAD^")
                    self.assertEqual(plan["packages"], packages)
                    self.assertEqual(plan["lanes"], lanes)
                    self.assertEqual(plan["shards"], [1])

    def test_reverse_dev_dependency_reaches_core_inputs(self):
        self.write("analysis/suffix/src/lib.rs")
        plan = self.plan()
        self.assertEqual(plan["packages"], ["deep", "suffix"])
        self.assertEqual(plan["lanes"], ["backend-linux"])

    def test_deleted_manifest_falls_back_to_everything(self):
        # A manifest deleted from a directory another crate now owns selects
        # the whole workspace: the files left behind changed crates.
        self.git("rm", "-r", "--quiet", "trainer/inner")
        plan = self.plan()
        self.assertEqual(plan["packages"], ALL)
        self.assertEqual(plan["shards"], [1, 2, 3, 4])

    def test_unrelated_crate_uses_one_shard(self):
        self.write("analysis/structure/src/lib.rs")
        plan = self.plan()
        self.assertEqual(plan["packages"], ["turbo-structure"])
        self.assertEqual(plan["shards"], [1])
        self.assertEqual(plan["lanes"], [])
        self.assertTrue(plan["ordinary"])
        self.assertFalse(plan["features"])

    def test_shared_input_selects_all_packages(self):
        self.write("testdata/shared.bin")
        plan = self.plan()
        self.assertEqual(plan["packages"], ALL)
        self.assertEqual(plan["lanes"], ["backend-linux", "java", "proto", "static"])
        self.assertEqual(plan["shards"], [1, 2, 3, 4])

    def test_java_and_python_share_proto_tests(self):
        self.write("clients/java-api/src/Example.java")
        self.write("clients/python/client.py")
        plan = self.plan()
        self.assertEqual(plan["packages"], ["turbo-kserve"])
        self.assertEqual(plan["lanes"], ["java", "proto"])

    def test_core_and_fuzz_have_dedicated_tests(self):
        self.write("include/turbo/turbo.h")
        self.write("analysis/fuzz/src/lib.rs")
        plan = self.plan()
        self.assertEqual(plan["packages"], ["turbo", "turbo-fuzz"])
        self.assertTrue(plan["features"])
        self.assertFalse(plan["ordinary"])

    def test_core_change_runs_java_and_static_lanes(self):
        self.write("core/src/lib.rs")
        plan = self.plan()
        self.assertEqual(plan["packages"], ["turbo"])
        self.assertEqual(plan["lanes"], ["backend-linux", "java", "static"])

    def test_bundle_change_runs_the_static_lane(self):
        self.write("bundle/src/lib.rs")
        plan = self.plan()
        self.assertEqual(plan["packages"], ["turbo-bundle"])
        self.assertEqual(plan["lanes"], ["static"])

    def test_apt_install_action_selects_backend_linux(self):
        self.write(".github/actions/apt-install/action.yml")
        plan = self.plan()
        self.assertEqual(plan["packages"], [])
        self.assertEqual(plan["lanes"], ["backend-linux"])

    CROSS = [
        # (path, packages, lanes): cross-crate non-Rust inputs, each read by
        # crates that have no Cargo.toml edge to the file's owner.
        ("server/proto/turbo_analysis.proto",
         ["turbo-client", "turbo-kserve", "turbo-kserve-demo", "turbo-zoo-remote"], ["proto"]),
        ("server/src/lib.rs", ["turbo-kserve"], ["proto"]),
        ("demo/static/app.js", ["turbo-kserve-demo", "turbo-web"], ["proto"]),
        ("turbo-web/src/lib.rs", ["turbo-web"], ["proto"]),
        ("docs/analysis.md", ["turbo-bpe-trainer", "turbo-markdown-parser", "turbo-structure"], []),
        ("docs/normalizers.md", ["turbo-normalize"], []),
        ("docs/grpc-quickstart.md", [], ["proto"]),
        ("docs/grpc.md", ["turbo-kserve"], ["proto"]),
        ("docs/pii.md", ["turbo-pii"], []),
        ("docs/licences.md", ["turbo-normalize"], []),
        ("docs/splate.md", ["turbo-eval"], []),
        ("NOTICE", ["turbo-matcher"], ["proto"]),
        ("clients/java/src/test/resources/mapping-cases.txt", ["turbo-kserve"], ["java", "proto"]),
        ("clients/java-api/src/main/java/TurboPiiKind.java", ["turbo-kserve"], ["java", "proto"]),
        ("include/turbo/turbo.h", ["turbo"], ["backend-linux", "java", "static"]),
        ("bundle/recipes/bge-m3.json", ["turbo", "turbo-bundle", "turbo-eval"],
         ["backend-linux", "java", "static"]),
        ("analysis/sat/tests/data/texts.jsonl", ["turbo"], ["backend-linux", "java", "static"]),
        ("analysis/goldens/data/example.golden", ["turbo-hunspell", "turbo-phrase-chunker"], []),
        ("analysis/zoo/index/zoo.json", ["turbo-pins"], []),
        ("analysis/train-recipes/masc-references.txt", ["turbo-pins"], []),
        ("analysis/normalize/tests/data/WordBreakTest-18.0.0.txt",
         ["turbo-normalize", "turbo-tokenize"], []),
        ("analysis/hunspell/tests/snapshot-pairs.txt", ["turbo-goldens-tool", "turbo-hunspell"], []),
        ("analysis/coref/src/lexicon/first-names-en.txt", ["turbo-coref", "turbo-geo"], []),
        ("manual/start/first-call.md", ["turbo-manual"], []),
        ("manual/examples/embed.rs", ["turbo-manual", "turbo-manual-examples"], []),
    ]

    def test_cross_crate_non_rust_inputs_map_to_consumers(self):
        for path, packages, lanes in self.CROSS:
            with self.subTest(path=path):
                # A fresh repository per case: the plan's diff is everything
                # between the base and the head, so cases must not stack.
                self.make_repo()
                self.write(path)
                plan = self.plan()
                self.assertEqual(plan["packages"], packages)
                self.assertEqual(plan["lanes"], lanes)
                self.assertEqual(plan["shards"], [1])

    def test_server_dependency_runs_client_smoke_tests(self):
        self.write("analysis/server-input/src/lib.rs")
        plan = self.plan()
        self.assertEqual(plan["packages"], ["server-input", "turbo-kserve"])
        self.assertEqual(plan["lanes"], ["proto"])

    def test_shard_uses_managed_python(self):
        workflow = (SELECTOR.parent.parent / ".github/workflows/ci.yml").read_text()
        shard = workflow.split("\n  test:\n", 1)[1].split("\n  # turbo-fuzz", 1)[0]
        self.assertIn("- uses: astral-sh/setup-uv@v7", shard)
        self.assertIn("uv run --no-project --isolated --managed-python --python 3.13 scripts/ci-test-shard.py", shard)
        self.assertNotIn("run: python3 scripts/ci-test-shard.py", shard)

    def test_shard_only_requests_doctests_for_eligible_targets(self):
        # Cargo exits 101 if a bin-only selection is passed to cargo test --doc.
        (self.repo / "analysis/leaf/src/lib.rs").unlink()
        self.write("analysis/leaf/src/main.rs", "fn main() {}")
        for selected, docs in ((["leaf"], ""), (["leaf", "mid"], "-p mid"), (["mid"], "-p mid")):
            with self.subTest(selected=selected):
                result = subprocess.check_output(
                    [sys.executable, SELECTOR.with_name("ci-test-shard.py")], cwd=self.repo, text=True,
                    env=dict(os.environ, EVENT="pull_request", SELECTED=json.dumps(selected), SHARD="1", COUNT="1"),
                )
                args = " ".join("-p " + name for name in selected)
                self.assertEqual(result.splitlines(), ["PACKAGES=" + args, "DOC_PACKAGES=" + docs])

    def test_unreadable_diff_fails_the_selection_job(self):
        result = subprocess.run([sys.executable, SELECTOR, "missing-ref", "HEAD"], cwd=self.repo, capture_output=True)
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
