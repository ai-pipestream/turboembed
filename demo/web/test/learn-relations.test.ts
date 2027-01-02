// Settings fixed by a lesson must survive the choice of a model on the page.
import assert from "node:assert/strict";
import { test } from "node:test";
import { create } from "@bufbuild/protobuf";
import { CapabilitiesResponseSchema, type AnalyzePipelineRequest } from "../src/gen/turbo_analysis_pb.js";
import type { Context } from "../src/learn/contract.js";
import { relations } from "../src/learn/runs/relations.js";
import { settings } from "./bookfixture.js";

const bundles = [
  ...["first", "people"].map((name) => ({ name, headSteps: ["turbo:gliner"] })),
  ...["other", "links"].map((name) => ({ name, headSteps: ["turbo:zero-shot-relations"] })),
];
const ctx = { served: create(CapabilitiesResponseSchema, { bundles }) } as Context;
const text = { text: ["Chen founded Birch Labs."], labels: ["founded"] };

for (const entity of [false, true]) {
  for (const relation of [false, true]) {
    test(`relation choices with fixed entity ${entity}, fixed relation ${relation}`, () => {
      const s = settings({ ...text, model: entity ? ["people"] : [], "relation-model": relation ? ["links"] : [] });
      assert.equal(relations.off(s, ctx), "");
      const choices = relations.picks(s, ctx).filter((p) => p.kind === "choice").map((p) => p.key);
      assert.deepEqual(choices, [...(entity ? [] : ["model"]), ...(relation ? [] : ["relation-model"])]);
      if (!entity || !relation) assert.throws(() => relations.request(s, ctx), /^Error: Choose a model\.$/);
      const req = relations.request(settings({ ...text, model: ["people"], "relation-model": ["links"] }), ctx) as AnalyzePipelineRequest;
      assert.deepEqual([req.model, req.relationModel], ["people", "links"]);
    });
  }
}

test("a listed model that serves the wrong step cannot replace a requested one", () => {
  for (const [key, want, step] of [["model", "links", "turbo:gliner"], ["relation-model", "people", "turbo:zero-shot-relations"]]) {
    for (const name of [want, "missing"]) {
      const reason = relations.off(settings({ ...text, [key]: [name] }), ctx);
      assert.ok(reason.includes(name) && reason.includes(step), reason);
    }
  }
});
