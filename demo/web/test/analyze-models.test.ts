import assert from "node:assert/strict";
import { test } from "node:test";
import { create } from "@bufbuild/protobuf";
import { BundleCapabilitiesSchema, OutputFormatDescriptorProtoSchema } from "../src/gen/turbo_analysis_pb.js";
import { analyzeFormats, analyzeModels } from "../src/tabs/analyze-models.js";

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

test("Analyze filters output formats against the active document's completed layers", () => {
  const formats = [
    create(OutputFormatDescriptorProtoSchema, { formatId: "jsonld", requiredLayers: [] }),
    create(OutputFormatDescriptorProtoSchema, { formatId: "conllu", requiredLayers: ["turbo:tokens"] }),
    create(OutputFormatDescriptorProtoSchema, { formatId: "concepts-csv", requiredLayers: ["turbo:concepts"] }),
    create(OutputFormatDescriptorProtoSchema, { formatId: "concepts-jsonl", requiredLayers: ["turbo:concepts"] }),
  ];
  assert.deepEqual(analyzeFormats(formats, null).map((f) => f.formatId), ["jsonld", "conllu", "concepts-csv", "concepts-jsonl"]);
  assert.deepEqual(analyzeFormats(formats, new Set(["turbo:tokens"])).map((f) => f.formatId), ["jsonld", "conllu"]);
  assert.deepEqual(
    analyzeFormats(formats, new Set(["turbo:tokens", "turbo:concepts"])).map((f) => f.formatId),
    ["jsonld", "conllu", "concepts-csv", "concepts-jsonl"],
  );
  assert.deepEqual(analyzeFormats(formats, new Set()).map((f) => f.formatId), ["jsonld"]);
});
