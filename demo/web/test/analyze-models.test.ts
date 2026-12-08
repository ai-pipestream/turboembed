import assert from "node:assert/strict";
import { test } from "node:test";
import { create } from "@bufbuild/protobuf";
import { BundleCapabilitiesSchema } from "../src/gen/turbo_analysis_pb.js";
import { analyzeModels } from "../src/tabs/analyze-models.js";

test("Analyze offers the models its profile can use, including vocabulary-only bindings", () => {
  const models = [
    create(BundleCapabilitiesSchema, { name: "MiniLM", task: "TASK_EMBED", sparseEmbeddings: false }),
    create(BundleCapabilitiesSchema, { name: "sparse", task: "TASK_EMBED", sparseEmbeddings: true }),
    create(BundleCapabilitiesSchema, { name: "tagger", task: "TASK_EMBED", headSteps: ["turbo-tagger:pos"], sparseEmbeddings: false }),
    create(BundleCapabilitiesSchema, { name: "dictionary", task: "TASK_EMBED", vocabulary: { stopwords: { artifactId: "words" } }, sparseEmbeddings: false }),
    create(BundleCapabilitiesSchema, { name: "GLiNER", task: "TASK_OPEN_SPAN" }),
  ];
  assert.deepEqual(analyzeModels(models, []), ["dictionary", "GLiNER"]);
  assert.deepEqual(analyzeModels(models, ["TASK_EMBED"]), models.map(m => m.name));
  assert.deepEqual(analyzeModels(models, ["TASK_EMBED", "embed.sparse"]), ["sparse", "GLiNER"]);
  assert.deepEqual(analyzeModels(models, ["TASK_EMBED", "head.any"]), ["tagger", "GLiNER"]);
});
