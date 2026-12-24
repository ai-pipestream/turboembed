// The lesson "Streaming analysis" in a real browser against the runner's
// own server (scripts/e2e-web.sh). Its three blocks name potion-base-8M,
// which the runner's tiny stack does not serve, so all three are off with
// the reason, and a block that names its model has no Model menu to run
// it with another: these tests hold how the page opens, what an off block
// shows and that it sends nothing. How the figure behaves and the
// lesson's numbers need the real model, and are held in
// learn-stream-figures.test.ts and learn-stream-numbers.test.ts.

import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium, type Browser, type Page } from "playwright";
import { open, outsideBlocks, widths, type Opened } from "./lesson-page.js";
import { lessonBlocks, LESSON, MODEL, type Blocks } from "./stream-page.js";

const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";

/** What the page asks of the network while `body` runs: each request's path, in order. */
async function onLesson(o: Opened, body: (page: Page, blocks: Blocks, asked: string[]) => Promise<void>): Promise<void> {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    const asked: string[] = [];
    page.on("request", (r) => asked.push(new URL(r.url()).pathname));
    await body(page, await lessonBlocks(page, BASE), asked);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

test("the lesson's three blocks are run stream on the whole book, cancelled after event 4 and with a deadline of 50 ms", () => {
  assert.deepEqual(
    LESSON.runs.map((r) => r.name),
    ["stream", "stream", "stream"],
  );
  for (const r of LESSON.runs) {
    assert.deepEqual(r.lines.get("sample"), ["alice_in_wonderland.txt"]);
    assert.deepEqual(r.lines.get("model"), [MODEL]);
  }
  assert.deepEqual(LESSON.runs[1].lines.get("stop-after"), ["4"]);
  assert.deepEqual(LESSON.runs[2].lines.get("deadline-ms"), ["50"]);
  assert.equal(LESSON.runs[0].lines.get("stop-after") ?? LESSON.runs[0].lines.get("deadline-ms"), undefined, "the first block runs the whole stream");
  LESSON.says("Four rows are filled and the rest stay empty.");
});

for (const [name, width, height] of [["desktop", 1280, 800], ["phone", 390, 844]] as [string, number, number][]) {
  for (const colorScheme of ["light", "dark"] as const) {
    test(`the streaming lesson opens with its three blocks off for a model this server does not serve, and no error (${name}, ${colorScheme})`, async () => {
      await onLesson({ width, height, colorScheme }, async (page, { whole, cancel, deadline }) => {
        assert.equal(await page.locator("article.lesson h1").textContent(), "Streaming analysis");
        assert.equal(await page.locator("figure.turbo-block[data-turbo-kind=run]").count(), 3);
        for (const block of [whole, cancel, deadline]) {
          assert.equal(await block.getAttribute("data-set-model"), MODEL);
          assert.equal(await block.getAttribute("data-turbo-live"), "off");
        }
        const [page_, window_] = await widths(page);
        assert.ok(page_ <= window_, `the page is ${page_} px wide in a window of ${window_} px`);
        assert.deepEqual(await outsideBlocks(page), []);
      });
    });
  }
}

test("an off block says why in plain words, keeps the lesson's own words, offers no menu and cannot run", async () => {
  await onLesson({ width: 1280, height: 900 }, async (_page, blocks) => {
    for (const [i, block] of [blocks.whole, blocks.cancel, blocks.deadline].entries()) {
      assert.equal(await block.locator(".turbo-off").textContent(), `Off: The server does not serve the embedding model ${MODEL}. Load it in the workbench's Models tab.`);
      assert.equal(await block.locator("button.turbo-run").isDisabled(), true);
      assert.equal(await block.locator("select").count(), 0, "an off block offers no choice");
      const fallback = block.locator(".turbo-fallback");
      assert.equal(await fallback.isVisible(), true, "the lesson's own words stay while the block is off");
      // The fallback is the block as the lesson writes it, settings and caption.
      const text = (await fallback.textContent()) ?? "";
      assert.ok(text.includes(`turbo run stream\nsample: alice_in_wonderland.txt\nmodel: ${MODEL}\n`), text);
      assert.ok(text.includes(`caption: ${LESSON.captions[i]}`), `block ${i + 1}'s caption in ${text}`);
      // And the picture the lesson gives it, loaded, with the caption as its words.
      const image = LESSON.runs[i].lines.get("image")?.[0] ?? "";
      assert.match(image, /^figures\/stream-[a-z-]+\.webp$/);
      const img = fallback.locator("img");
      assert.ok(((await img.getAttribute("src")) ?? "").endsWith(`/learn/${image}`), `block ${i + 1}'s picture: ${await img.getAttribute("src")}`);
      assert.equal(await img.getAttribute("alt"), LESSON.captions[i]);
      await img.evaluate((e) => (e as HTMLImageElement).decode());
      assert.ok((await img.evaluate((e) => (e as HTMLImageElement).naturalWidth)) > 0, `block ${i + 1}'s picture is loaded`);
      assert.equal(await block.locator(".turbo-answer").textContent(), "", "an off block draws nothing");
    }
  });
});

test("an off block sends no call, and clicking its Run sends nothing at all", async () => {
  await onLesson({ width: 1280, height: 900 }, async (page, blocks, asked) => {
    // What the page loads as it opens. The lesson's needs (task embed, profile default-v1) are met here, so the
    // page loads what the blocks' menus are made of before each block decides it is off for its model: the
    // catalog and the one sample the three blocks name, and no other sample.
    await page.waitForLoadState("networkidle");
    const opened = asked.filter((p) => p.startsWith("/samples/"));
    assert.deepEqual([...new Set(opened)].sort(), ["/samples/catalog.json", "/samples/texts/alice_in_wonderland.txt"]);
    const before = asked.length;
    for (const block of [blocks.whole, blocks.cancel, blocks.deadline]) await block.locator("button.turbo-run").click({ force: true });
    await page.waitForTimeout(1500);
    assert.deepEqual(asked.slice(before), [], "Run on an off block asks for nothing");
    assert.deepEqual(
      asked.filter((p) => p.endsWith("/AnalyzeDocumentProgressive")),
      [],
      "no call to the method",
    );
    for (const block of [blocks.whole, blocks.cancel, blocks.deadline]) {
      assert.equal(await block.getAttribute("aria-busy"), null, "an off block never runs");
      assert.equal(await block.locator(".turbo-controls .turbo-status").textContent(), "");
    }
  });
});
