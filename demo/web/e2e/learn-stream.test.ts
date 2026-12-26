// The lesson "Streaming analysis" in a real browser against the runner's
// own server (scripts/e2e-web.sh). Its three blocks name potion-base-8M,
// which the runner's tiny stack does not serve, so all three are off with
// the reason, and a block that names its model has no Model menu to run
// it with another: these tests hold how the page opens, what an off block
// shows and that it sends nothing, and that the lesson's pictures agree
// with its text. How the figure behaves and the lesson's numbers need the
// real model, and are held in learn-stream-figures.test.ts and
// learn-stream-numbers.test.ts.

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { chromium, type Browser, type Page } from "playwright";
import { open, outsideBlocks, widths, type Opened } from "./lesson-page.js";
import { DEADLINE, lessonBlocks, LESSON, MODEL, PICTURES, SAMPLES, type Blocks } from "./stream-page.js";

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

test("the lesson's three blocks are run stream on a whole book, on the same book cancelled after event 4, and on a longer one with a deadline of 75 ms", () => {
  assert.deepEqual(
    LESSON.runs.map((r) => r.name),
    ["stream", "stream", "stream"],
  );
  for (const r of LESSON.runs) assert.deepEqual(r.lines.get("model"), [MODEL]);
  assert.deepEqual(SAMPLES, ["alice_in_wonderland.txt", "alice_in_wonderland.txt", "pride_and_prejudice.txt"]);
  assert.deepEqual(LESSON.runs[1].lines.get("stop-after"), ["4"]);
  assert.deepEqual(LESSON.runs[2].lines.get("deadline-ms"), ["75"]);
  assert.equal(LESSON.runs[0].lines.get("stop-after") ?? LESSON.runs[0].lines.get("deadline-ms"), undefined, "the first block runs the whole stream");
  LESSON.says("Four rows are filled and the rest stay empty.");
});

test("the lesson's three pictures are the files whose rows were read, and what was read agrees with the lesson", () => {
  // What stands beside each row's mark in a picture of the first book, as the lesson's table gives it.
  const wrote = LESSON.table("One request, twelve messages", 1).map((r) => r.map((cell) => cell.replaceAll("`", "")));
  const beside = new Map(wrote.map(([step, layer, what]) => [step, `${layer} ${/^[\d,]+/.exec(what)?.[0]}`]));
  beside.set("started", "9 steps").set("complete", "9 layers").set("receipt", "COMPLETE");
  assert.equal(PICTURES.length, LESSON.runs.length);
  for (const [i, { sha256, filled, never }] of PICTURES.entries()) {
    const file = `manual/${LESSON.runs[i].lines.get("image")?.[0]}`;
    const now = createHash("sha256").update(readFileSync(file)).digest("hex");
    assert.equal(now, sha256, `${file} is not the picture that was read: look at it, and give PICTURES (stream-page.ts) its SHA-256 and what it shows`);
    assert.deepEqual([...filled.map(([row]) => row), ...never].sort(), [...beside.keys()].sort(), `${file} has the plan's rows`);
  }
  const [whole, cancel, { filled, never, cut }] = PICTURES;
  // The last step's row has no room for its label.
  for (const [row, label] of [...whole.filled, ...cancel.filled]) if (label) assert.equal(label, beside.get(row), row);
  assert.deepEqual([...whole.filled, ...cancel.filled].filter(([, label]) => !label), [["turbo:chunk-vectors", ""]]);
  assert.equal(whole.filled.length, 12);
  assert.equal(String(cancel.filled.length), LESSON.runs[1].lines.get("stop-after")?.[0]);
  // The third picture is a run as the lesson describes it. Its counts are held in learn-stream-numbers.test.ts, on the real model.
  LESSON.says("The solid one usually comes later, often with a few more rows filled in between.");
  if (!cut) throw new Error("the third picture's two lines were not read");
  const late = filled.length - cut.before;
  assert.equal(cut.deadline, DEADLINE);
  assert.ok(cut.before > 0 && late > 0 && late < 5 && never.length > 0 && cut.ended > cut.deadline, `${cut.before} rows before the deadline, ${late} after it, the end at ${cut.ended} ms`);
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
      assert.ok(text.includes(`turbo run stream\nsample: ${SAMPLES[i]}\nmodel: ${MODEL}\n`), text);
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
    // catalog and the samples the three blocks name, and no other sample.
    await page.waitForLoadState("networkidle");
    const opened = asked.filter((p) => p.startsWith("/samples/"));
    assert.deepEqual([...new Set(opened)].sort(), ["/samples/catalog.json", ...[...new Set(SAMPLES)].sort().map((s) => `/samples/texts/${s}`)]);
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
