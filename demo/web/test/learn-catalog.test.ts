import assert from "node:assert/strict";
import { test } from "node:test";
import { create } from "@bufbuild/protobuf";
import { CatalogEntrySchema, InstalledModelSchema } from "../src/gen/turbo_training_pb.js";
import { settingsOf, type Context } from "../src/learn/contract.js";
import { carrying, catalog, installed } from "../src/learn/runs/catalog.js";

test("an installed older version is not the version the reader selected", () => {
  const e = create(CatalogEntrySchema, { id: "a", version: "2" });
  const files = [create(InstalledModelSchema, { id: "a", version: "1" }), create(InstalledModelSchema, { id: "b", version: "2" })];
  assert.equal(installed(e, files), false);
  files[0].version = "2";
  assert.equal(installed(e, files), true);
});

test("an explicit revision can differ from the latest entry while a plain version follows it", async () => {
  const row = create(CatalogEntrySchema, { id: "a", version: "1-revision-2026-05-01", licence: "MIT" });
  const entry = create(CatalogEntrySchema, { id: "a", version: "1-revision-2026-03-01", licence: "MIT" });
  const ctx = {
    clients: { catalog: {
      listModelCatalog: async () => ({ entries: [row] }),
      describeModel: async () => ({ entry }),
      listInstalledModels: async () => ({ models: [] }),
    } },
  } as unknown as Context;
  const run = (ref: string) => catalog.call(catalog.request(settingsOf([], {artifact: [ref]}), ctx), ctx);
  await run("a@1-revision-2026-03-01");
  await assert.rejects(run("a"), /catalog changed/);
  await assert.rejects(run("a@1"), /catalog changed/);
  await assert.rejects(run("a@1-revision-2026-04-01"), /catalog changed/);
  entry.version = "1-no-revision";
  await run("a@1-no-revision");
  entry.licence = "CC-BY-4.0";
  await assert.rejects(run("a@1-no-revision"), /catalog changed/);
});

test("a loaded model is found under the name it is served by, whoever publishes it", () => {
  const served = { bundles: [
    { name: "potion", model: { id: "minishlab/potion-base-8M" } },
    { name: "potion-fast", model: { id: "minishlab/potion-base-8M" } },
    { name: "minilm", model: { id: "sentence-transformers/all-MiniLM-L6-v2" } },
    { name: "unnamed" },
  ] } as unknown as Context["served"];
  assert.deepEqual(carrying("minishlab-potion-base-8m", served), ["potion", "potion-fast"]);
  assert.deepEqual(carrying("urchade-gliner-small-v2.1", served), []);
  assert.deepEqual(carrying("minishlab-potion-base-8m", undefined as unknown as Context["served"]), []);
});
