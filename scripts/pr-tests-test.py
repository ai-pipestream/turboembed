"""Exercise the PR selector against Cargo metadata and actual Git comparisons."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SELECTOR = Path(__file__).with_name("pr-tests.py").resolve()


class PullRequestTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.repo = Path(temp.name)
        self.git("init", "-q")
        self.git("config", "user.name", "test")
        self.git("config", "user.email", "test@example.invalid")
        crates = {"core": "turbo", "analysis/shared": "shared", "analysis/leaf": "leaf",
                  "analysis/fuzz": "turbo-fuzz", "trainer": "turbo-trainer", "trainer/recipes": "recipes"}
        self.write("Cargo.toml", '[workspace]\nresolver = "2"\nmembers = ' + json.dumps(list(crates)))
        for directory, name in crates.items():
            manifest = f'[package]\nname = "{name}"\nversion = "0.1.0"\nedition = "2021"\n'
            if name == "turbo":
                manifest += '[dev-dependencies]\nshared = { path = "../analysis/shared" }\n'
            if name == "shared":
                manifest += '[dev-dependencies]\nleaf = { path = "../leaf" }\n'
            self.write(directory + "/Cargo.toml", manifest)
            self.write(directory + "/src/lib.rs", "")
        self.write("analysis/leaf/src/moving.rs", "")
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

    def plan(self):
        self.git("add", "-A")
        self.git("commit", "-qm", "change")
        result = subprocess.check_output([sys.executable, SELECTOR, self.base, "HEAD"], cwd=self.repo, text=True)
        return {k: json.loads(v) for k, v in (line.split("=", 1) for line in result.splitlines())}

    def test_docs_use_common_checks(self):
        self.write("docs/guide.md")
        self.assertEqual(self.plan(), dict(packages=[], lanes=[], ordinary=False, features=False, shards=[1]))

    def test_nearest_crate_and_rename_select_both_owners(self):
        self.git("mv", "analysis/leaf/src/moving.rs", "trainer/recipes/src/moved file\nwith newline.rs")
        self.assertEqual(self.plan()["packages"], ["leaf", "recipes"])

    def test_dev_dependency_triggers_backend_checks(self):
        self.write("analysis/shared/src/lib.rs")
        plan = self.plan()
        self.assertEqual(plan["packages"], ["shared"])
        self.assertEqual(plan["lanes"], ["backend-linux", "backend-macos"])

    def test_unrelated_leaf_uses_one_shard(self):
        self.write("analysis/leaf/src/lib.rs")
        plan = self.plan()
        self.assertEqual(plan["shards"], [1])
        self.assertEqual(plan["lanes"], [])
        self.assertTrue(plan["ordinary"])
        self.assertFalse(plan["features"])

    def test_shared_input_selects_all_packages(self):
        self.write("testdata/shared.bin")
        plan = self.plan()
        self.assertEqual(plan["packages"], ["leaf", "recipes", "shared", "turbo", "turbo-fuzz", "turbo-trainer"])
        self.assertEqual(plan["shards"], [1, 2, 3, 4])

    def test_java_and_python_share_proto_tests(self):
        self.write("clients/java-api/src/Example.java")
        self.write("clients/python/client.py")
        plan = self.plan()
        self.assertEqual(plan["packages"], [])
        self.assertEqual(plan["lanes"], ["java", "proto"])

    def test_core_and_fuzz_have_dedicated_tests(self):
        self.write("include/turbo/turbo.h")
        self.write("analysis/fuzz/src/lib.rs")
        plan = self.plan()
        self.assertEqual(plan["packages"], ["turbo", "turbo-fuzz"])
        self.assertTrue(plan["features"])
        self.assertFalse(plan["ordinary"])

    def test_unreadable_diff_fails_the_selection_job(self):
        result = subprocess.run([sys.executable, SELECTOR, "missing-ref", "HEAD"], cwd=self.repo, capture_output=True)
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
