// The browser and manual/examples/widths.rs use the same model when a block omits it.
import assert from "node:assert/strict";
import { test } from "node:test";
import { create } from "@bufbuild/protobuf";
import type { ModelInferRequest } from "../src/gen/open_inference_grpc_pb.js";
import { CapabilitiesResponseSchema } from "../src/gen/turbo_analysis_pb.js";
import type { Context } from "../src/learn/contract.js";
import { widths } from "../src/learn/runs/widths.js";
import { settings } from "./bookfixture.js";

const model = "snowflake-arctic-embed-m-v1.5";
const prompt = { query: ["Who?"], text: ["Fogg", "Passepartout"] };

function serving(name: string, dims = [768, 256]): Context {
  const bundles = [{ name, task: "TASK_EMBED", widths: dims, roles: ["PROMPT_QUERY"] }];
  return { served: create(CapabilitiesResponseSchema, { bundles }) } as Context;
}

test("without a model setting the width comparison uses the lesson model", () => {
  const s = settings(prompt);
  assert.equal(widths.off(s, serving(model)), "");
  assert.ok(widths.off(s, serving("other")).includes(model));
  assert.ok(widths.off(s, serving(model, [768])).includes(model));
  assert.equal((widths.request(s, serving(model)) as ModelInferRequest).modelName, model);
});

test("an explicit name is checked and sent even when the default model is available", () => {
  const s = settings({ ...prompt, model: ["other"] });
  assert.equal(widths.off(s, serving("other")), "");
  assert.ok(widths.off(s, serving(model)).includes("other"));
  assert.equal((widths.request(s, serving("other")) as ModelInferRequest).modelName, "other");
});
