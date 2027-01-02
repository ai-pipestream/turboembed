// The relation arrows of the entity views in Analyze, over graphs with
// an entity layer and a relation layer that server/examples/
// inspect_layer_fixture.rs writes through the production export codecs.
// No test bundle carries a relation model, so the graph is opened from
// a file. A real server and a real demo; nothing is stubbed.

import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright";

const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";
const OUT = "#entities-out";

test("the entity graph draws a labelled arrow per relation and names them for a pointed-at entity", async () => {
  const browser = await chromium.launch();
  try {
    const page = await (await browser.newContext({ viewport: { width: 1400, height: 1000 } })).newPage();
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(e.message));
    await page.goto(`${BASE}/#analyze`);
    await page.click("#analyze-wire summary");
    assert.equal(Boolean(process.env.TURBO_E2E_RELATION_GRAPH), true, "scripts/e2e-web.sh supplies the Rust-generated graph");
    await page.setInputFiles("#wire-file", process.env.TURBO_E2E_RELATION_GRAPH!);
    await page.waitForSelector(`${OUT} svg .edge`);
    if (process.env.TURBO_E2E_SHOTS) await page.screenshot({ path: `${process.env.TURBO_E2E_SHOTS}/entity-relations.png`, fullPage: true });

    // London is named twice and is one entity; "Babbage" alone is not "Charles Babbage".
    const summary = (await page.locator(`${OUT} > p`).first().textContent()) ?? "";
    assert.equal(summary.startsWith("4 entities from 5 mentions"), true, summary);
    assert.equal(summary.includes(", 3 relations."), true, summary);
    assert.equal(await page.locator(`${OUT} svg .node`).count(), 4);

    // An arrow per relation, named, pointing from subject to object. The graph says
    // twice that Charles Babbage is in London: one arrow, with the better score.
    assert.equal(await page.locator(`${OUT} svg .edge`).count(), 3);
    assert.deepEqual((await page.locator(`${OUT} svg .edge .edge-name`).allTextContents()).sort(), ["born in", "located in", "works for"]);
    assert.equal(await page.locator(`${OUT} svg .edge path[marker-end="url(#arrow)"]`).count(), 3);
    assert.deepEqual((await page.locator(`${OUT} svg .edge title`).allTextContents()).sort(), [
      "Ada Lovelace works for Charles Babbage, score 0.900",
      "Babbage born in London, score 0.500",
      "Charles Babbage located in London, score 0.750, found 2 times",
    ]);
    assert.equal(((await page.locator(`${OUT} .legend .arrow-key`).textContent()) ?? "").trim(), "a relation, from subject to object");

    // Pointing at an entity lights its arrows and names its relations.
    await page.locator(`${OUT} svg .node[aria-label^="Charles Babbage,"]`).hover();
    await page.waitForSelector(`${OUT} svg .edge.lit`);
    assert.equal(await page.locator(`${OUT} svg .edge.lit`).count(), 2);
    const info = (await page.locator(`${OUT} .info`).textContent()) ?? "";
    assert.equal(info.startsWith("Charles Babbage (person), 1 mention: Ada Lovelace works for Charles Babbage; Charles Babbage located in London."), true, info);

    // The relations as a table, after the entity table.
    await page.locator(`${OUT} details.tables summary`).click();
    const tables = page.locator(`${OUT} details.tables table`);
    assert.equal(await tables.count(), 2);
    assert.deepEqual(await tables.nth(1).locator("th").allTextContents(), ["subject", "relation", "object", "score", "found"]);
    const rows = await tables.nth(1).locator("tr").evaluateAll((all) => all.map((r) => [...r.querySelectorAll("td")].map((c) => c.textContent)).filter((r) => r.length > 0));
    assert.deepEqual(rows.sort(), [
      ["Ada Lovelace", "works for", "Charles Babbage", "0.900", "1"],
      ["Babbage", "born in", "London", "0.500", "1"],
      ["Charles Babbage", "located in", "London", "0.750", "2"],
    ]);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("relations between two mentions of one name are loops, and a table keeps each with its spans", async () => {
  const browser = await chromium.launch();
  try {
    const page = await (await browser.newContext({ viewport: { width: 1400, height: 1000 } })).newPage();
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(e.message));
    await page.goto(`${BASE}/#relationships`);
    assert.equal(Boolean(process.env.TURBO_E2E_LOOP_GRAPH), true, "scripts/e2e-web.sh supplies the Rust-generated graph");
    await page.setInputFiles("#relationships-file", process.env.TURBO_E2E_LOOP_GRAPH!);
    await page.waitForSelector(`${OUT} svg .edge`);

    const summary = (await page.locator(`${OUT} > p`).first().textContent()) ?? "";
    assert.equal(summary.startsWith("2 entities from 5 mentions"), true, summary);
    assert.equal(summary.includes(", 3 relations."), true, summary);
    assert.deepEqual((await page.locator(`${OUT} svg .edge title`).allTextContents()).sort(), [
      "Ada knows Ada, score 0.900, found 2 times",
      "Ada teaches Ada, score 0.600",
      "Rome hosts Ada, score 0.800",
    ]);
    assert.deepEqual((await page.locator(`${OUT} svg .edge .edge-name`).allTextContents()).sort(), ["hosts", "knows", "teaches"]);

    // Each loop has a size of its own and lies inside the figure with its name.
    const drawn = await page.locator(`${OUT} svg .edge`).evaluateAll((all) => all.map((g) => {
      const path = g.querySelector("path")!;
      const { width, height } = path.ownerSVGElement!.viewBox.baseVal;
      const inside = [path, g.querySelector("text")!].every((e) => {
        const b = e.getBBox();
        return b.x >= 0 && b.y >= 0 && b.x + b.width <= width && b.y + b.height <= height;
      });
      const b = path.getBBox();
      return { loop: path.getAttribute("d")!.includes("C"), inside, size: Math.min(b.width, b.height) };
    }));
    assert.equal(drawn.filter((d) => d.loop).length, 2);
    assert.equal(drawn.every((d) => d.inside), true);
    assert.equal(drawn.filter((d) => d.loop).every((d) => d.size > 10), true);
    if (process.env.TURBO_E2E_SHOTS) await page.screenshot({ path: `${process.env.TURBO_E2E_SHOTS}/entity-loops.png`, fullPage: true });

    await page.locator(`${OUT} svg .node[aria-label^="Ada,"]`).hover();
    await page.waitForSelector(`${OUT} svg .edge.lit`);
    assert.equal(await page.locator(`${OUT} svg .edge.lit`).count(), 3);
    assert.equal(((await page.locator(`${OUT} .info`).textContent()) ?? "").includes("Ada teaches Ada"), true);

    await page.locator(`${OUT} details.tables summary`).click();
    assert.equal(await page.locator(`${OUT} details.tables h4`).textContent(), "Relations between mentions grouped under one name");
    const tables = page.locator(`${OUT} details.tables table`);
    assert.equal(await tables.count(), 3);
    assert.deepEqual(await tables.nth(2).locator("th").allTextContents(), ["subject (UTF-16 span)", "relation", "object (UTF-16 span)", "score"]);
    const rows = await tables.nth(2).locator("tr").evaluateAll((all) => all.map((r) => [...r.querySelectorAll("td")].map((c) => c.textContent)).filter((r) => r.length > 0));
    assert.deepEqual(rows, [
      ["Ada [3, 6)", "knows", "Ada [11, 14)", "0.900"],
      ["Ada [11, 14)", "knows", "Ada [3, 6)", "0.700"],
      ["Ada [24, 27)", "teaches", "Ada [35, 38)", "0.600"],
    ]);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});
