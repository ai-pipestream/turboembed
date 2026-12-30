// Exercise the download as a reader would, with no server or routes.
import assert from "node:assert/strict";
import { access } from "node:fs/promises";
import { resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { chromium } from "playwright";

const root = pathToFileURL(resolve(process.argv[2], "index.html"));
const folder = new URL(".", root).href;
const css = new URL("manual.css", root).href;
const browser = await chromium.launch();
try {
  const page = await browser.newPage({ offline: true, serviceWorkers: "block" });
  page.setDefaultTimeout(5000);
  const errors = [];
  page.on("requestfailed", r => errors.push([r.url(), r.failure()?.errorText]));
  page.on("pageerror", e => errors.push(e.message));
  page.on("request", r => { if (!r.url().startsWith(folder)) errors.push(r.url()); });
  const local = new Set();
  async function checkPage() {
    assert.ok(page.url().startsWith(folder), page.url());
    assert.equal(await page.locator('link[rel="stylesheet"]').evaluate(link => link.href), css);
    assert.ok(await page.evaluate(() => getComputedStyle(document.body).getPropertyValue("--manual-sans").trim()),
      "manual.css did not apply to " + page.url());
    for (const link of await page.locator("a").evaluateAll(links => links.map(a => a.href))) {
      if (/^https?:/.test(link)) continue;
      assert.ok(link.startsWith(folder), link);
      const url = new URL(link);
      url.hash = "";
      assert.ok(url.pathname.endsWith(".html") || url.href.startsWith(folder + "figures/"), link);
      local.add(url.href);
    }
    await page.evaluate(() => Promise.all(Array.from(document.images, img => img.decode())));
    assert.deepEqual(errors, []);
  }
  await page.goto(root.href);
  await checkPage();
  const links = page.locator(".manual-index a");
  const total = await links.count();
  assert.ok(total > 0);
  assert.equal(await links.first().innerText(), "Your first call");
  let runs = 0;
  for (let i = 0; i < total; i++) {
    const target = await links.nth(i).evaluate(a => a.href);
    await links.nth(i).click();
    assert.equal(page.url(), target);
    await checkPage();
    const buttons = page.locator("button.turbo-run");
    for (const run of await buttons.all()) {
      await run.click();
      await run.locator("xpath=ancestor::figure[1][@data-turbo-live='on']").waitFor();
      runs++;
    }
    if (i === 0) {
      assert.match(await page.locator(".turbo-answer").innerText(), /0\.400/);
      await page.locator(".lesson-turn .next").click();
      await checkPage();
      await page.locator(".lesson-turn .previous").click();
      assert.equal(page.url(), target);
    }
    await page.locator(".manual-top a").first().click();
    assert.equal(page.url(), root.href);
  }
  assert.equal(runs, 27);
  for (const url of local) await access(fileURLToPath(url));
  assert.deepEqual(errors, []);
  console.log(total, "lessons and", runs, "recordings opened from local files with the network off.");
} finally {
  await browser.close();
}
