import assert from "node:assert/strict";
import { test } from "node:test";
import { create } from "@bufbuild/protobuf";
import { CatalogEntrySchema, InstalledModelSchema } from "../src/gen/turbo_training_pb.js";
import { installed } from "../src/learn/runs/catalog.js";

test("an installed older version is not the version the reader selected", () => {
  const e = create(CatalogEntrySchema, { id: "a", version: "2" });
  const files = [create(InstalledModelSchema, { id: "a", version: "1" }), create(InstalledModelSchema, { id: "b", version: "2" })];
  assert.equal(installed(e, files), false);
  files[0].version = "2";
  assert.equal(installed(e, files), true);
});
