// The rules always run. The model blocks follow the server's advertised
// steps. A local package is optional and is never fetched by the test.
import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright";
import { boxes, firstScreen, open, openLesson, press, run } from "./lesson-page.js";
import { Stack } from "./stack.js";

const PATH = "/learn/entities/three-ways";
const TAGGER = process.env.TURBO_E2E_WNUT17_MINILM;
const HEAD = `name=wnut17-minilm,bundle=${TAGGER},device=cpu,sessions=1`;
const GLINER = process.env.TURBO_E2E_GLINER_SMALL_21;
const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";

for (const size of [{ width: 1280, height: 800 }, { width: 390, height: 844 }]) {
  test(`rules and the WNUT-17 head at ${size.width}, with no open-label model`, { skip: !TAGGER }, async () => {
    const stack = await Stack.start({ models: [HEAD] });
    const browser = await chromium.launch();
    try {
      const errors: string[] = [];
      const page = await open(browser, { ...size, reducedMotion: "reduce" }, errors);
      const find = await openLesson(page, stack.url, PATH, 3);
      const [rules, head, gliner] = [0, 1, 2].map((i) => find("entities", i));
      const at = await firstScreen(page, rules);
      assert.ok(at.scrollY === 0 && at.top >= 0 && at.bottom + at.room <= at.high);
      assert.ok(await gliner.locator(".turbo-run").isDisabled());
      assert.match(await gliner.locator(".turbo-off").innerText(), /GLiNER.*terms/);
      assert.equal(await gliner.locator("img").count(), 1);
      await run(rules, ".annotated");
      assert.deepEqual(await rules.locator(".doc mark").allTextContents(), ["October 2, 1872", "£2,000"]);
      await rules.locator(".doc mark").last().focus();
      assert.match(await rules.locator(".inspect").innerText(), /money/);
      assert.equal(await rules.locator(".node").count(), 2);
      assert.equal(await rules.locator(".together").count(), 0);
      await boxes(rules).fill("On October 2, 1872 he paid £2,000.");
      await run(rules, ".annotated");
      const line = rules.locator("line.together");
      assert.equal(await line.count(), 1);
      assert.notEqual(await line.evaluate((l) => getComputedStyle(l).stroke), "none");
      await rules.locator(".node").first().focus();
      assert.match(await rules.locator(".info").innerText(), /In a sentence with/);
      await boxes(rules).fill("He walked.");
      await run(rules, ".doc");
      assert.equal(await rules.locator(".inspect").count(), 0);
      assert.match(await rules.locator(".turbo-answer").innerText(), /no mentions/);
      assert.equal(await rules.locator(".node").count(), 0);
      await run(head, ".annotated");
      assert.deepEqual(await head.locator(".doc mark").allTextContents(), ["Phileas Fogg"]);
      assert.match(await head.locator(".found").innerText(), /person/);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      assert.deepEqual(errors, []);
    } finally {
      await browser.close();
      await stack.close();
    }
  });
}

test("without either model the rules stay live and both other blocks explain what is missing", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 390, height: 844 }, errors);
    const find = await openLesson(page, BASE, PATH, 3);
    await run(find("entities"), ".annotated");
    for (const i of [1, 2]) {
      const block = find("entities", i);
      assert.ok(await block.locator(".turbo-run").isDisabled());
      assert.match(await block.locator(".turbo-off").innerText(), i === 1 ? /entity tagger/ : /GLiNER/);
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("GLiNER small v2.1 marks the digits but misses the sign and the second Fogg", { skip: !GLINER }, async () => {
  const stack = await Stack.start({ models: [`name=gliner-small,bundle=${GLINER},device=cpu,sessions=1`] });
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 390, height: 844, reducedMotion: "reduce" }, errors);
    const find = await openLesson(page, stack.url, PATH, 3);
    const block = find("entities", 2);
    await run(block, ".annotated");
    assert.deepEqual(await block.locator(".doc mark").allTextContents(), ["Phileas Fogg", "London", "October 2, 1872", "Bombay", "2,000"]);
    assert.equal(await block.locator(".node").count(), 5);
    assert.ok(await block.locator(".entity-pan").isVisible());
    assert.equal(await block.locator(".together").count(), 4);
    await block.locator(".turbo-line").fill("city");
    await press(block);
    assert.deepEqual(await block.locator(".doc mark").allTextContents(), ["London", "Bombay"]);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
    await stack.close();
  }
});
