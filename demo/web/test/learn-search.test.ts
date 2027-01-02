import assert from "node:assert/strict";
import { test } from "node:test";
import type { Context } from "../src/learn/contract.js";
import { parts, search } from "../src/learn/runs/search.js";
import { settings } from "./bookfixture.js";

test("read double addends, round once and refuse missing or misleading attribution", () => {
  assert.deepEqual(parts(Math.fround(.3), { 0: .2, 1: .1 }), [.2, .1]);
  assert.deepEqual(parts(1, { 0: 1 }), [1, 0]);
  const bad: (Record<number, number> | undefined)[] = [undefined, {}, { 2: 1 }, { 0: .7 }, { 0: -1, 1: 2 }, { 0: NaN }];
  for (const values of bad) {
    assert.throws(() => parts(1, values));
  }
});

test("a failed create never authorizes deletion, Stop after creation always tries it", async () => {
  for (const fail of [true, false]) {
    const control = new AbortController();
    const events: string[] = [];
    const ctx = {
      signal: control.signal,
      served: { defaultEmbedModel: "m", bundles: [{ name: "m", task: "TASK_EMBED", model: { id: "id" }, widths: [16] }] },
      put: async () => { throw new Error("unexpected upload"); },
      clients: { search: {
        async listCollections() { return { collections: [] }; },
        async createIndex({ spec }: { spec: { indexName: string } }) {
          events.push(spec.indexName);
          if (fail) throw new Error("exists");
          control.abort();
        },
        async deleteIndex({ indexName }: { indexName: string }) { events.push(indexName); },
      } },
    } as unknown as Context;
    const req = search.request(settings({ query: ["red kite"], text: ["red kite"] }), ctx);
    await assert.rejects(search.call(req, ctx), fail ? /exists/ : /abort/i);
    assert.match(events[0], /^lesson-[a-f0-9]{32}$/);
    assert.deepEqual(events, fail ? [events[0]] : [events[0], events[0]]);
  }
});
