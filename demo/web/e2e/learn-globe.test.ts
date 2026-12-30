import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright";
import { lesson, open, run } from "./centroids-page.js";

test("after Run replaces a globe, only the visible globe redraws when the theme changes", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 1280, height: 900, reducedMotion: "reduce", colorScheme: "light" }, errors);
    const { first } = await lesson(page, process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080");
    await run(first);
    const canvas = first.locator(".turbo-globe canvas");
    const old = await canvas.evaluateHandle((c) => c as HTMLCanvasElement);
    await run(first);
    assert.equal(await old.evaluate((c) => c.isConnected), false);
    // Keep both pictures in the page so Playwright need only return the comparison.
    const pictures = await canvas.evaluateHandle((element, old) => {
      const live = element as HTMLCanvasElement;
      return { live, before: live.toDataURL(), old, retired: old.toDataURL() };
    }, old);
    await page.emulateMedia({ colorScheme: "dark" });
    await page.waitForFunction(({ live, before }) => live.toDataURL() !== before, pictures);
    assert.ok(await pictures.evaluate(({ old, retired }) => old.toDataURL() === retired), "the replaced globe was repainted");
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});
