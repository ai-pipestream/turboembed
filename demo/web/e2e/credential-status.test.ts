// Exercise the shipped page with synthetic credentials and controlled replies.
import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright";
import { create, toBinary } from "@bufbuild/protobuf";
import { DescribeResponseSchema } from "../src/gen/turbo_demo_pb.js";
import { ServerLiveResponseSchema, ServerMetadataResponseSchema, ServerReadyResponseSchema } from "../src/gen/open_inference_grpc_pb.js";

test("stale credential refusals cannot replace current health or write permissions", async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    const wrong = "synthetic-wrong";
    const good = "synthetic-good";
    let metadataReads = 0;
    let descriptions = 0;
    await page.route("**/*", async (route) => {
      const req = route.request();
      const path = new URL(req.url()).pathname;
      if (req.method() === "GET") {
        const file = path === "/" ? "/index.html" : path;
        if (["/index.html", "/app.js", "/style.css", "/samples/catalog.json"].includes(file)) {
          return route.fulfill({ path: "demo/static" + file });
        }
        return route.fulfill({ status: 404 });
      }
      const method = path.split("/").at(-1)!;
      const auth = req.headers().authorization;
      if (auth !== "Bearer " + good) {
        const message = auth ? "the bearer token is wrong" : "a bearer token is required";
        return route.fulfill({ status: 401, json: { code: "unauthenticated", message } });
      }
      let body: Uint8Array = new Uint8Array(0);
      if (method === "Describe") {
        const forwardedWrites = ++descriptions === 1 ? ["/turbo.result.v1.AnalysisService/LoadBundle"] : [];
        body = toBinary(DescribeResponseSchema, create(DescribeResponseSchema, { forwardedWrites }));
      }
      if (method === "ServerLive") body = toBinary(ServerLiveResponseSchema, create(ServerLiveResponseSchema, { live: true }));
      if (method === "ServerReady") body = toBinary(ServerReadyResponseSchema, create(ServerReadyResponseSchema, { ready: true }));
      if (method === "ServerMetadata") {
        const name = "workbench-" + ++metadataReads;
        body = toBinary(ServerMetadataResponseSchema, create(ServerMetadataResponseSchema, { name }));
      }
      return route.fulfill({ contentType: "application/proto", body: Buffer.from(body) });
    });
    // Freeze polling. Only the credential change can start the replacement check.
    await page.clock.install({ time: new Date("2026-01-01T00:00:00Z") });
    await page.clock.pauseAt(new Date("2026-01-01T00:00:01Z"));
    await page.goto("http://workbench.invalid/#server");
    const status = page.locator("#server");
    const enter = async (value: string) => {
      await page.fill("#token", value);
      await page.locator("#token").dispatchEvent("change");
    };
    const checkMessages = async () => {
      const text = await page.locator("body").textContent();
      assert.ok(text && !text.includes(wrong) && !text.includes(good));
    };
    const ready = (n: number) => page.locator(`#server.status.up:has-text('workbench-${n}')`).waitFor({ timeout: 3000 });
    await page.locator("#server:has-text('Enter the bearer token')").waitFor();
    await enter(wrong);
    await page.locator("#server:has-text('rejected the token')").waitFor();
    await checkMessages();
    await enter(good);
    await ready(1);

    // Hold already-read error bodies, even if the underlying fetch is later cancelled.
    // Releasing the handle resolves them in the page, without a network timing race.
    const held = await page.evaluateHandle(() => {
      const json = Response.prototype.json;
      let release!: () => void;
      const gate = new Promise<void>((resolve) => { release = resolve; });
      let count = 0;
      Response.prototype.json = async function () {
        const body = await json.call(this);
        if (/\/(Describe|Server(Live|Ready|Metadata))$/.test(this.url) && this.status === 401) {
          count++;
          await gate;
        }
        return body;
      };
      return { count: () => count, release };
    });
    await enter(wrong);
    await page.waitForFunction((h) => h.count() === 4, held, { timeout: 3000 });
    await enter(good);
    await ready(2);
    await page.locator("#server-load[inert]").waitFor();
    await held.evaluate((h) => h.release());
    // A separate page task observes the header after the released promise handlers.
    assert.match(await status.innerText(), /workbench-2.*ready/);
    assert.equal(await page.locator("#server-load").evaluate((e) => (e as HTMLElement).inert), true);
    await checkMessages();
  } finally {
    await browser.close();
  }
});
