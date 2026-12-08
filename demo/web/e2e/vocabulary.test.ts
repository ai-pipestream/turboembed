// The Vocabulary tab's learning (#2354) and the Search tab's collection
// form (#2353), in a real browser against a server and demo of this
// file's own (stack.ts) that forward the learning; nothing is stubbed.

import assert from "node:assert/strict";
import { mkdirSync, rmSync } from "node:fs";
import { test } from "node:test";
import { chromium, type Browser, type Page } from "playwright";
import { Stack } from "./stack.js";

async function opened(browser: Browser, url: string, tab: string): Promise<Page> {
  const page = await (await browser.newContext({ viewport: { width: 1280, height: 900 } })).newPage();
  await page.goto(`${url}/#${tab}`);
  await page.waitForSelector("#server.status.up");
  return page;
}

/** Learns from the typed documents and gives the count of terms the note reports. */
async function learned(page: Page): Promise<number> {
  await page.evaluate(() => (document.getElementById("vocab-note") as HTMLElement).replaceChildren());
  await page.click("#vocab-learn button[type=submit]");
  await page.waitForFunction(() => {
    const note = document.getElementById("vocab-note") as HTMLElement;
    return !note.hidden && !note.classList.contains("busy") && (note.textContent ?? "").length > 0;
  });
  const note = (await page.textContent("#vocab-note")) ?? "";
  const terms = /^Learned \S+: (\d+) terms /.exec(note);
  assert.notEqual(terms, null, `the note reports what was learned: ${note}`);
  return Number(terms?.[1]);
}

test("drop stopwords learns without the language's stopwords", async () => {
  const stack = await Stack.start({ admin: true, allow: ["/turbo.vocabulary.v1.TurboVocabularyService/LearnVocabulary"] });
  const browser = await chromium.launch();
  try {
    const page = await opened(browser, stack.url, "vocabulary");
    await page.waitForSelector("#vocab-learn:not(.off)");
    // Six words, three of them English stopwords.
    await page.fill("#vocab-docs", "the engine and the loom\n\nthe loom weaves and the engine");
    assert.equal(await page.inputValue("#vocab-learn-language"), "en");
    const all = await learned(page);
    assert.equal(all, 5);
    await page.check("#vocab-stopwords");
    const kept = await learned(page);
    assert.equal(kept, 3, "the, and are dropped: engine, loom, weaves stay");

    // A language with no bundled list is the server's refusal, by name.
    await page.fill("#vocab-learn-language", "tlh");
    await page.click("#vocab-learn button[type=submit]");
    await page.waitForSelector("#vocab-note.error:has-text('no bundled stopword list for language')");
    // Without a language there is no list to drop: the page says so and sends nothing.
    await page.fill("#vocab-learn-language", "");
    await page.click("#vocab-learn button[type=submit]");
    await page.waitForSelector("#vocab-note.error:has-text('Dropping stopwords needs a language')");
  } finally {
    await browser.close();
    await stack.close();
  }
});

test("the collection form's fields do not run into each other", async () => {
  const stack = await Stack.start();
  const browser = await chromium.launch();
  try {
    for (const width of [1280, 1024, 700, 390]) {
      const page = await (await browser.newContext({ viewport: { width, height: 900 } })).newPage();
      await page.goto(`${stack.url}/#search`);
      await page.waitForSelector("#tab-search:not([hidden]) #coll-set");
      // Each label's own box, and the box of every control in it: a label
      // holds its control, and no two labels share any of the page.
      const boxes = await page.locator("#coll-set > label, #coll-set > button").evaluateAll((els) =>
        els.map((el) => {
          const r = el.getBoundingClientRect();
          const inner = [...el.querySelectorAll("input")].map((i) => i.getBoundingClientRect());
          const right = Math.max(r.right, ...inner.map((i) => i.right));
          const range = document.createRange();
          range.selectNodeContents(el);
          const text = range.getBoundingClientRect();
          return { name: (el.textContent ?? "").trim(), left: Math.min(r.left, text.left), right: Math.max(right, text.right), top: r.top, bottom: r.bottom };
        }),
      );
      for (const [i, a] of boxes.entries()) {
        for (const b of boxes.slice(i + 1)) {
          const apart = a.right <= b.left + 0.5 || b.right <= a.left + 0.5 || a.bottom <= b.top + 0.5 || b.bottom <= a.top + 0.5;
          assert.equal(apart, true, `at ${width} px "${a.name}" and "${b.name}" overlap: ${JSON.stringify([a, b])}`);
        }
      }
      await page.close();
    }
  } finally {
    await browser.close();
    await stack.close();
  }
});

const SERVICE = "/turbo.vocabulary.v1.TurboVocabularyService";

/** Imports a plain word list of `name` alone (ids follow the bytes) and gives its artifact id from the store table. */
async function imported(page: Page, name: string): Promise<string> {
  await page.waitForSelector("#vocab-import:not(.off)");
  await page.selectOption("#vocab-format", "plain-word-list");
  await page.fill("#vocab-name", name);
  await page.setInputFiles("#vocab-file", { name: `${name}.txt`, mimeType: "text/plain", buffer: Buffer.from(`${name}\n`) });
  await page.click("#vocab-import button[type=submit]");
  await page.waitForSelector(`#vocab-note:has-text("Imported ${name}")`);
  const row = page.locator("#vocab-lists tr", { hasText: name });
  const id = (await row.locator("td").nth(5).textContent())?.trim() ?? "";
  assert.notEqual(id, "", `the store lists ${name} with an id`);
  return id;
}

const dictionaryRow = (page: Page, id: string) =>
  page.locator("#vocab-lists table").first().locator("tr", { hasText: id });

/** Confirms deletion and waits for a fresh render of the dictionary table. */
async function deleted(page: Page, id: string): Promise<void> {
  const table = await page.locator("#vocab-lists table").first().elementHandle();
  try {
    const row = dictionaryRow(page, id);
    await row.getByRole("button", { name: "Delete", exact: true }).click();
    await row.getByRole("button", { name: "Yes", exact: true }).click();
    await page.waitForSelector("#vocab-note.error");
    await page.waitForFunction((old) => {
      const current = document.querySelector("#vocab-lists table");
      return current !== null && current !== old;
    }, table, { timeout: 5_000 });
  } finally {
    await table.dispose();
  }
}

const seeds = (page: Page) => page.locator("#vocab-seed option").evaluateAll((os) => os.map((o) => (o as HTMLOptionElement).value));

test("a delete that fails still refreshes the store and shows the error", async () => {
  const stack = await Stack.start({ admin: true, allow: [`${SERVICE}/ImportDictionary`, `${SERVICE}/DeleteVocabularyArtifact`] });
  let browser: Browser | undefined;
  try {
    browser = await chromium.launch();
    const page = await opened(browser, stack.url, "vocabulary");
    const dictionaries = `${stack.vocabularyDir}/dictionaries`;

    const gone = await imported(page, "payload-blocked");
    const kept = await imported(page, "meta-blocked");
    const initialSeeds = await seeds(page);
    assert.equal(initialSeeds.includes(gone), true, "the target starts as a seed");
    assert.equal(initialSeeds.includes(kept), true, "the control starts as a seed");

    // The payload cannot be removed (a directory in its place), after the
    // descriptor already was: the server answers INTERNAL with the
    // artifact unlisted, and the page drops the row and the seed option.
    rmSync(`${dictionaries}/${gone}.data`, { recursive: false, force: false });
    mkdirSync(`${dictionaries}/${gone}.data`);
    await deleted(page, gone);
    assert.match((await page.textContent("#vocab-note")) ?? "", /payload cleanup failed/);
    assert.equal(await dictionaryRow(page, gone).count(), 0, "the unlisted dictionary leaves the table");
    assert.equal(await dictionaryRow(page, kept).count(), 1, "the other dictionary stays in the table");
    const refreshedSeeds = await seeds(page);
    assert.equal(refreshedSeeds.includes(gone), false, "the unlisted dictionary leaves the seed options");
    assert.equal(refreshedSeeds.includes(kept), true, "the other dictionary stays in the seed options");

    // The descriptor cannot be removed: nothing is unlisted, the row and
    // the seed option stay, and the note shows the error.
    rmSync(`${dictionaries}/${kept}.meta`, { recursive: false, force: false });
    mkdirSync(`${dictionaries}/${kept}.meta`);
    await deleted(page, kept);
    assert.match((await page.textContent("#vocab-note")) ?? "", new RegExp(`${kept}\\.meta`));
    assert.equal(await dictionaryRow(page, kept).count(), 1, "the dictionary stays in the redrawn table");
    assert.equal(await dictionaryRow(page, gone).count(), 0, "the unlisted dictionary stays out of the table");
    const retainedSeeds = await seeds(page);
    assert.equal(retainedSeeds.includes(kept), true, "the dictionary stays in the redrawn seed options");
    assert.equal(retainedSeeds.includes(gone), false, "the unlisted dictionary stays out of the seed options");
  } finally {
    try {
      await browser?.close();
    } finally {
      await stack.close();
    }
  }
});
