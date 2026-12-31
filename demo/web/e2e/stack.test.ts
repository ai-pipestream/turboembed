// The stop wait in stack.ts, on real processes: one that exits on
// SIGTERM ends the wait, and one that ignores it is killed and named
// instead of hanging the run. And its start: a server whose port is
// taken has not started.

import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createServer } from "node:net";
import { test } from "node:test";
import { ended, Stack } from "./stack.js";

/** A shell that waits forever, ignoring SIGTERM when `stubborn`. */
function waiting(stubborn: boolean) {
  const trap = stubborn ? `trap "" TERM; ` : "";
  return spawn("sh", ["-c", `${trap}while :; do sleep 0.1; done`], { stdio: ["ignore", "pipe", "pipe"] });
}

test("a process that exits on SIGTERM ends the wait", async () => {
  const child = waiting(false);
  await ended(child, "polite", 5_000);
  assert.equal(child.signalCode, "SIGTERM");
});

test("a process that ignores SIGTERM is killed and named", async () => {
  const child = waiting(true);
  // Let the shell set its trap before it is signalled.
  await new Promise((resolve) => setTimeout(resolve, 200));
  const started = Date.now();
  await assert.rejects(ended(child, "stubborn", 500), /^Error: stubborn did not stop within 500 ms of SIGTERM and was killed\./);
  assert.equal(child.signalCode, "SIGKILL");
  assert.equal(Date.now() - started < 5_000, true);
});

test("a server whose port is taken has not started, and starts once the port is free", async () => {
  const stack = await Stack.start();
  const holder = createServer();
  try {
    await stack.stopServer();
    const port = Number(new URL(stack.grpc).port);
    await new Promise<void>((resolve, reject) => {
      holder.once("error", reject);
      holder.listen(port, "127.0.0.1", resolve);
    });
    await assert.rejects(stack.startServer(), /^Error: turbo-kserve stopped \(1\) before it was ready:\n[^]*Address already in use/);
    await new Promise<void>((resolve) => holder.close(resolve));
    await stack.startServer();
    assert.equal((await fetch(stack.url)).status, 200);
  } finally {
    holder.close();
    await stack.close();
  }
});
