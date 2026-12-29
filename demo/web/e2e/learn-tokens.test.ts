// The lesson "Tokens, sentences and subwords" in a real browser against
// the runner's own server (scripts/e2e-web.sh). Its tiny test models are
// not the lesson's: both blocks name a model the runner does not serve
// (potion-base-8M and potion-multilingual-128M), so both are off with
// the reason, and the lesson's own words stay in their place (an off
// block has no box and no Run to press, so the box and the first screen
// are held on the real models). These tests hold how the page opens and
// how it shows an off block. How the
// figure behaves and the lesson's numbers need the real models, and are
// held in learn-tokens-figures.test.ts and learn-tokens-numbers.test.ts.

import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import {
  boxes,
  lessonText,
  open,
  openLesson,
  outsideBlocks,
  widths,
  type Find,
  type Opened,
} from "./lesson-page.js";

const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";
const PATH = "/learn/text/tokens-sentences-subwords";
const LESSON = lessonText(PATH);

interface Blocks {
  english: Locator;
  japanese: Locator;
}

/** A browser, a page of `o` and the lesson on it; the page records no error by the end of `body`. */
async function onLesson(
  o: Opened,
  body: (page: Page, blocks: Blocks) => Promise<void>,
): Promise<void> {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    const find: Find = await openLesson(page, BASE, PATH, 2);
    await body(page, {
      english: find("tokens", 0),
      japanese: find("tokens", 1),
    });
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

/** Each block's model and text, as the lesson's Markdown sets them. */
const SET = LESSON.runs.map((r) => ({
  name: r.name,
  model: r.lines.get("model")?.[0] ?? "",
  text: (r.lines.get("text") ?? []).join("\n"),
}));

test("the lesson's two blocks are run tokens, the paragraph on potion-base-8M and the Japanese sentences on potion-multilingual-128M", () => {
  assert.deepEqual(
    SET.map((s) => [s.name, s.model]),
    [
      ["tokens", "potion-base-8M"],
      ["tokens", "potion-multilingual-128M"],
    ],
  );
  assert.ok(
    SET[0].text.startsWith("Mr. Phileas Fogg lived at No. 7, Saville Row."),
    SET[0].text,
  );
  assert.ok(SET[1].text.startsWith("フォッグ氏は"), SET[1].text);
});

for (const [name, width, height] of [
  ["desktop", 1280, 800],
  ["phone", 390, 844],
] as [string, number, number][]) {
  for (const colorScheme of ["light", "dark"] as const) {
    test(`the tokens lesson opens with its two run blocks set up and no error (${name}, ${colorScheme})`, async () => {
      await onLesson(
        { width, height, colorScheme },
        async (page, { english, japanese }) => {
          assert.equal(
            await page.locator("article.lesson h1").textContent(),
            "Tokens, sentences and subwords",
          );
          assert.equal(
            await page
              .locator("figure.turbo-block[data-turbo-kind=run]")
              .count(),
            2,
          );
          for (const block of [english, japanese])
            assert.match(
              (await block.getAttribute("data-turbo-live")) ?? "",
              /^(on|off)$/,
            );
          const [wide, inner] = await widths(page);
          assert.ok(
            wide <= inner,
            `the page is ${wide} px wide in a window of ${inner} px`,
          );
          assert.deepEqual(await outsideBlocks(page), []);
        },
      );
    });
  }
}

test("each block that names a model the runner does not serve is off, with that reason and the lesson's own text", async () => {
  await onLesson(
    { width: 1280, height: 900 },
    async (_page, { english, japanese }) => {
      for (const [k, block] of [english, japanese].entries()) {
        const { model, text } = SET[k];
        assert.equal(await block.getAttribute("data-set-model"), model);
        assert.equal(
          await block.getAttribute("data-set-text"),
          text,
          `block ${k + 1} carries the lesson's text`,
        );
        assert.equal(
          await block.getAttribute("data-turbo-live"),
          "off",
          `the runner serves no ${model}`,
        );
        assert.equal(
          await block.locator("button.turbo-run").isDisabled(),
          true,
        );
        // The reason names the model and says where to load it, in the words of learn/runs/tokens.ts.
        assert.equal(
          ((await block.locator(".turbo-off").textContent()) ?? "").trim(),
          `Off: The server does not serve the embedding model ${model}. Load it in the workbench's Models tab.`,
        );
        // The lesson's own words stay: the block as the lesson writes it, its text and its caption.
        const fallback = block.locator(".turbo-fallback");
        assert.equal(
          await fallback.isVisible(),
          true,
          "the lesson's own words stay while the block is off",
        );
        const shown = (await fallback.textContent()) ?? "";
        assert.ok(shown.includes(`model: ${model}`), shown);
        assert.ok(shown.includes(`text: ${text}`), shown);
        assert.ok(shown.includes(`caption: ${LESSON.captions[k]}`), shown);
        // An off block has no box to type in and nothing drawn: the text is in the lesson's words above.
        assert.equal(await boxes(block).count(), 0, "an off block has no box");
        assert.equal(
          await block
            .locator(
              ".turbo-answer svg, .turbo-answer table, .turbo-answer .turbo-clock",
            )
            .count(),
          0,
          "nothing is drawn",
        );
      }
    },
  );
});
