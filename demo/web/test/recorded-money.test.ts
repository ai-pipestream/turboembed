// Check the stream decoder independently of the recorded digests.
// A valid gzip file can still be an incomplete or reordered stream.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { settingsOf } from "../src/learn/contract.js";
import { MAX_STREAM } from "../src/learn/recorded-events.js";
import { currencyExercise } from "../src/learn/recorded-money.js";

const text = "Shares rose in Toronto. Canadian retailer Orex closed at C$142.10. In New York, Apple added $3.20.";
const exercise = currencyExercise(settingsOf([], {
  text: [text], step: ["turbo-numeric:converted-money"], "publication-date": ["2026-12-24"], "target-currency": ["USD"],
}));
const file = readFileSync("manual/recorded/values/currencies/money-5.pb.gz");

async function transform(bytes: Uint8Array, codec: CompressionStream | DecompressionStream) {
  const body = new Blob([new Uint8Array(bytes)]).stream().pipeThrough(codec);
  return new Uint8Array(await new Response(body).arrayBuffer());
}

test("currency playback reads both calls and keeps the second dollar undecided", async () => {
  const doc = await exercise.decode(file);
  assert.equal(exercise.requests.length, 2);
  assert.equal(doc.amounts[0].converted?.value, "98.93");
  assert.equal(doc.amounts[1].source, "undecided");
  assert.equal(doc.amounts[1].converted, undefined);
  assert.equal(doc.amounts[1].why, "OTHER_COUNTRY");
});

test("invalid frames, missing events and excess data never give a partial answer", async () => {
  const frames = await transform(file, new DecompressionStream("gzip"));
  const second = new DataView(frames.buffer).getUint32(0, true) + 8;
  const decode = async (raw: Uint8Array) => exercise.decode(await transform(raw, new CompressionStream("gzip")));
  await assert.rejects(decode(frames.subarray(second)), /Missing or reordered/);
  await assert.rejects(decode(frames.subarray(0, second)), /Incomplete/);
  await assert.rejects(decode(frames.subarray(0, frames.length - 1)), /Broken stream frame/);
  const reversed = frames.slice();
  new DataView(reversed.buffer).setUint32(4, 0xffffffff, true);
  await assert.rejects(decode(reversed), /Broken stream frame/);
  const extra = new Uint8Array(frames.length + 1);
  extra.set(frames);
  await assert.rejects(decode(extra), /Extra recorded events/);
  await assert.rejects(decode(new Uint8Array(MAX_STREAM + 1)), /too large/);
  await assert.rejects(exercise.decode(new Uint8Array(65537)), /Invalid recording size/);
});
