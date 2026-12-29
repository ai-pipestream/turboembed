import assert from "node:assert/strict";
import { test } from "node:test";
import { create } from "@bufbuild/protobuf";
import { StaticModelDescriptorSchema, TeacherSchema, TrainStage, TrainStaticModelProgressSchema } from "../src/gen/turbo_training_pb.js";
import { owns, stage } from "../src/learn/runs/distill.js";

test("the reduced stage describes variance, and the model receipt must match the name and the teacher", () => {
  const p = create(TrainStaticModelProgressSchema, { stage: TrainStage.REDUCED, completedItems: 16n, explainedVariance: .22817978 });
  assert.deepEqual(stage(p), ["Reduced", "16 dimensions, 22.8% of variance"]);
  const model = create(StaticModelDescriptorSchema, { name: "table-1", teacher: { manifestSha256: "abc" } });
  const teacher = create(TeacherSchema, { manifestSha256: "abc" });
  assert.ok(owns(model, "table-1", teacher));
  assert.ok(!owns(model, "table-2", teacher));
  teacher.manifestSha256 = "def";
  assert.ok(!owns(model, "table-1", teacher));
});
