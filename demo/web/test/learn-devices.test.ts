// The server's detected hardware, in the words a lesson page shows.

import { test } from "node:test";
import assert from "node:assert/strict";
import { create } from "@bufbuild/protobuf";
import { CapabilitiesResponseSchema, DeviceBackend, DeviceKind, Dtype } from "../src/gen/turbo_analysis_pb.js";
import { absentLines, backendName, deviceLines, runsOn, where } from "../src/learn/devices.js";

const served = create(CapabilitiesResponseSchema, {
  devices: [
    { backend: DeviceBackend.CPU, kind: DeviceKind.CPU, deviceName: "Intel(R) Xeon(R) w5-2445", arch: "x86_64" },
    { backend: DeviceBackend.CUDA, kind: DeviceKind.GPU, deviceName: "NVIDIA GeForce RTX 4080", ordinal: 0, memoryTotal: 17_179_869_184n },
    { backend: DeviceBackend.LEVELZERO, kind: DeviceKind.IGPU, ordinal: 1 },
  ],
  backends: [
    { backend: DeviceBackend.CPU, linked: true, devices: 1 },
    { backend: DeviceBackend.CUDA, linked: true, devices: 1, probeFailure: "device 1: out of memory" },
    { backend: DeviceBackend.LEVELZERO, linked: true, devices: 1 },
    { backend: DeviceBackend.NPU, linked: true, devices: 0 },
    { backend: DeviceBackend.METAL, linked: false },
    { backend: DeviceBackend.HAILO, linked: false },
  ],
  bundles: [
    { name: "potion-base-8M", execution: { backend: DeviceBackend.CUDA, deviceName: "NVIDIA GeForce RTX 4080" } },
    { name: "plain", execution: { backend: DeviceBackend.CPU } },
    { name: "silent" },
  ],
});

test("every backend has the name a reader knows", () => {
  assert.deepEqual(
    [1, 2, 3, 4, 5, 6].map(backendName),
    ["CPU", "CUDA", "Intel Level Zero", "Apple Metal", "Hailo", "Intel NPU"],
  );
  assert.equal(backendName(99), "an unknown backend");
});

test("one line per device: backend, the driver's name, kind when it adds something, memory when known", () => {
  assert.deepEqual(deviceLines(served), [
    "CPU: Intel(R) Xeon(R) w5-2445, x86_64",
    "CUDA: NVIDIA GeForce RTX 4080, GPU, 16.00 GiB of memory",
    "Intel Level Zero: device 1, integrated GPU",
  ]);
});

test("what is absent says why: a failed probe, no device, or not in the build", () => {
  assert.deepEqual(absentLines(served), [
    "CUDA could not be probed: device 1: out of memory",
    "No device found for: Intel NPU.",
    "Not in this build: Apple Metal, Hailo.",
  ]);
});

test("a server with nothing absent has no such lines", () => {
  const whole = create(CapabilitiesResponseSchema, { backends: [{ backend: DeviceBackend.CPU, linked: true, devices: 1 }] });
  assert.deepEqual(absentLines(whole), []);
});

test("where a served model runs, and nothing when the server does not say", () => {
  assert.equal(where(served, "potion-base-8M"), "CUDA, NVIDIA GeForce RTX 4080");
  assert.equal(where(served, "plain"), "CPU");
  assert.equal(where(served, "silent"), "");
  assert.equal(where(served, "not-served"), "");
  assert.equal(where(null, "potion-base-8M"), "");
});

test("a backend the page cannot name is left out of where a model runs", () => {
  const odd = create(CapabilitiesResponseSchema, {
    bundles: [
      { name: "none", execution: { backend: DeviceBackend.UNSPECIFIED } },
      { name: "named", execution: { backend: 99 as DeviceBackend, deviceName: "Future GPU" } },
    ],
  });
  assert.equal(where(odd, "none"), "");
  assert.equal(where(odd, "named"), "Future GPU");
});

test("what a served model runs on, and the type it computes in by the name a reader knows", () => {
  const types = [Dtype.I8, Dtype.F16, Dtype.F32];
  const run = create(CapabilitiesResponseSchema, {
    bundles: [
      ...types.map((computeDtype, i) => ({ name: `m${i}`, execution: { backend: DeviceBackend.CPU, kind: DeviceKind.GPU, computeDtype } })),
      { name: "odd", execution: { computeDtype: Dtype.I64 } },
      { name: "silent" },
    ],
  });
  assert.deepEqual(types.map((_, i) => runsOn(run, `m${i}`)), ["int8", "float16", "float32"].map((type) => ({ on: "GPU", type })));
  const unknown = { on: "server", type: "a type this page has no name for" };
  assert.deepEqual([runsOn(run, "odd"), runsOn(run, "silent"), runsOn(run, "nobody"), runsOn(null, "m0")], [unknown, unknown, unknown, unknown]);
});
