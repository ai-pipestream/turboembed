import assert from "node:assert/strict";
import { test } from "node:test";
import { create } from "@bufbuild/protobuf";
import { BundleCapabilitiesSchema, BundleExecutionSchema, DeviceBackend } from "../src/gen/turbo_analysis_pb.js";
import { ModelRefSchema } from "../src/gen/turbo_typed_annotations_pb.js";
import { checkpoints } from "../src/tabs/ensemble.js";

test("choose the longest served accelerator per verified NER checkpoint", () => {
  const bundle = (name: string, sha256: string, backend: DeviceBackend, contextLimit: number) =>
    create(BundleCapabilitiesSchema, { name, task: "TASK_OPEN_SPAN", model: create(ModelRefSchema, { sha256: name }), checkpointSha256: sha256, execution: create(BundleExecutionSchema, { backend }), contextLimit });
  const cpu = bundle("gliner-small-v2.1-cpu-control", "same", DeviceBackend.CPU, 512), short = bundle("gliner-small-v2.1-hailo8-s32", "same", DeviceBackend.HAILO, 32);
  const long = bundle("gliner-small-v2.1-hailo8-s64", "same", DeviceBackend.HAILO, 64), other = bundle("other", "different", DeviceBackend.CPU, 512);
  const unknown = bundle("unknown", "", DeviceBackend.UNSPECIFIED, 512);
  for (const list of [[cpu, short, long, other], [long, other, short, cpu]]) {
    assert.deepEqual(checkpoints([...list, unknown]).map(m => m.name), ["gliner-small-v2.1-hailo8-s64", "other"]);
  }
});
