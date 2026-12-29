// An exported site under a prefix, with the network otherwise unavailable.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { resolve, sep } from "node:path";
import { chromium } from "playwright";

const root = resolve(process.argv[2]);
const base = "http://127.0.0.1:3000/book/";
const browser = await chromium.launch();
try {
  const page = await browser.newPage({ serviceWorkers: "block" });
  const problems = [];
  const requests = [];
  let substitute;
  page.on("pageerror", (e) => problems.push(e.message));
  await page.route("**/*", async (route) => {
    const request = route.request();
    const url = request.url();
    requests.push(url);
    if (!url.startsWith(base) || request.method() !== "GET") {
      problems.push(request.method() + " " + url);
      return route.abort();
    }
    if (url === substitute?.url) return route.fulfill({body: substitute.body});
    const path = resolve(root, url.slice(base.length) + (url.endsWith("/") ? "index.html" : ""));
    assert.ok(path.startsWith(root + sep));
    return route.fulfill({ path });
  });
  for (const [slug, kind, expected, index = 0] of [
    ["start/first-call", "embed", "0.400"],
    ["vectors/embeddings-and-similarity", "embed", "0.565"],
    ["vectors/embeddings-and-similarity", "nearest", "8 vectors of 256"],
    ["vectors/embeddings-and-similarity", "nearest", "potion-multilingual-128M answered", 1],
    ["vectors/embeddings-and-similarity", "cosine", "2 vectors of 256"],
    ["vectors/centroids", "centroids", "18 vectors of 256"],
    ["vectors/centroids", "centroids", "20 vectors of 256", 1],
    ["vectors/centroids", "kmeans", "24 vectors of 256"],
    ...["traveller", "voyageait", "junassa", "question"].map((word, index) => ["text/stems-lemmas-stopwords", "stems", word, index]),
    ["text/tokens-sentences-subwords", "tokens", "3 sentences, 29 words and 51 subwords"],
    ["text/tokens-sentences-subwords", "tokens", "2 sentences, 24 words and 27 subwords", 1],
    ["text/normalization", "normalize", "All 6 queries are found in the last view"],
    ["text/normalization", "pairs", "5 of the 8 pairs are equal after the last step"],
    ["start/views-and-offsets", "views", "217 bytes sent, a view of 201 bytes"],
    ["start/views-and-offsets", "offsets", "14 words in 44 UTF-16 units"],
    ["values/numbers-dates-money", "values", "12 mentions in 414 bytes"],
    ["values/numbers-dates-money", "filters", "1872-12-21"],
    ...["the sign", "the document", "49,534.13", "undecided", "98.93", "9.25"].map((word, index) => ["values/currencies", "money", word, index]),
    ["integration/clients", "clients", "potion-base-8M [1, 256] first -0.081742"],
  ]) {
    for (const width of [390, 1280]) {
      await page.setViewportSize({width, height: 850});
      await page.goto(base + slug + "/");
      const figures = page.locator(`figure[data-turbo-name="${kind}"]`);
      const block = figures.nth(index);
      assert.equal(await figures.count(), kind === "money" ? 6 : kind === "stems" ? 4 : ["centroids", "nearest", "tokens"].includes(kind) ? 2 : 1);
      assert.equal(await block.locator("input, select, textarea").count(), 0);
      requests.length = 0;
      await block.locator("button.turbo-run").click();
      await block.locator(kind === "stems" ? ".st-table" : kind === "filters" ? ".vc-table" : kind === "money" ? ".mo-table" : ".turbo-live").getByText(expected, {exact: false}).first().waitFor({timeout: 5000});
      if (kind === "normalize" || kind === "pairs") {
        const table = block.getByRole("group", { name: kind === "normalize" ? "The queries, one per row" : "The pairs, one per row" });
        assert.equal(await table.locator("tbody tr").count(), kind === "normalize" ? 6 : 8);
        const totals = await table.locator("tfoot tr").first().locator("td.num").allTextContents();
        assert.deepEqual(totals, kind === "normalize"
          ? ["0 of 6", "1 of 6", "4 of 6", "5 of 6", "6 of 6"]
          : ["0 of 8", "1 of 8", "3 of 8", "5 of 8"]);
        assert.match(await table.innerText(), kind === "normalize" ? /détective/ : /Straße/);
      }
      if (kind === "tokens") {
        const model = index ? "potion-multilingual-128M" : "potion-base-8M";
        assert.ok((await block.locator(".turbo-live > .turbo-note").innerText()).includes(model + ", revision 1 on CPU"));
        const tables = block.locator("table.tk-table");
        assert.equal(await tables.count(), 2);
        assert.equal(await tables.last().locator("tbody tr").count(), index ? 24 : 29);
        assert.match(await tables.last().innerText(), index ? /フォッグ/ : /Passepartout/);
      }
      if (kind === "views") {
        assert.match(await block.locator(".turbo-where").innerText(), /10 changes, 36 words/);
        assert.equal(await block.locator(".vt-table").count(), 2);
      }
      if (kind === "offsets") {
        const table = block.locator(".turbo-offsets-table");
        assert.equal(await table.locator("th.asked").textContent(), "UTF-16 units (from the server)");
        const rows = await table.locator("tr:has(td)").evaluateAll((rs) => rs.map((r) => [...r.cells].map((c) => c.textContent)));
        assert.equal(rows.length, 14);
        assert.deepEqual(rows[5], ["🐘", "29..33", "28..30", "28..29"]);
        assert.deepEqual(rows[6], ["フォッグ", "35..47", "32..36", "31..35"]);
      }
      if (kind === "values") {
        assert.match(await block.locator(".turbo-where").innerText(), /13 numbers, 4 amounts of money, 3 quantities, 2 dates and 5 times.*1872-10-02/);
      }
      if (kind === "filters") {
        const rows = await block.locator(".vc-table tr:has(td)").allInnerTexts();
        assert.equal(rows.length, 2);
        assert.match(rows[0], /over £10,000.*10000 GBP/);
        assert.match(rows[1], /in 80 days.*1872-12-21/);
      }
      if (kind === "money") {
        const table = block.locator(".mo-table tbody");
        const rows = await table.locator("tr").evaluateAll((rs) => rs.map((r) => [...r.cells].map((c) => c.textContent)));
        if (index < 3) {
          assert.equal(rows.length, 9);
          assert.equal(rows[0][0], "A$50,000");
          assert.equal(rows[0][1], "AUD");
          assert.ok(rows.slice(1).every((r) => r[1] === (index ? "AUD" : "USD")));
          assert.match(await block.locator(".mo-credit").innerText(), /Wikinews.*CC BY 2.5/);
          if (index === 2) {
            // Keep the explanation in sight when the last amount is far below it.
            await page.setViewportSize({width, height: 360});
            await block.locator(".turbo-scroll:has(.mo-table)").press("End", {timeout: 3000});
            const last = table.locator("tr.lit");
            await last.waitFor({timeout: 3000});
            assert.equal(await last.locator("th").innerText(), "$5");
            await last.evaluate((row) => row.scrollIntoView({block: "center", behavior: "instant"}));
            const bar = page.locator(".turbo-readbar.on");
            await bar.waitFor({timeout: 3000});
            assert.equal(await bar.innerText(), await block.locator(".vt-reads").innerText());
          }
        } else {
          assert.equal(rows.length, index === 3 ? 1 : 2);
          assert.deepEqual(rows.at(-1), [["$5", "$3.20", "$118"][index - 3], "undecided", "not converted", "nothing", "0"]);
        }
      }
      if (["money", "values", "filters", "tokens", "stems", "views", "offsets", "normalize", "pairs"].includes(kind)) {
        const slider = block.locator(".turbo-live input[type=range]").first();
        await slider.press("End", {timeout: 3000});
        assert.equal(await slider.inputValue(), await slider.getAttribute("max"));
        if (kind === "stems") {
          const sentence = await block.locator(".st-stage .vt-says").innerText();
          assert.match(sentence, [
            /3 words: travel, traveller and travelled/,
            /3 words: voyagé, voyageait and voyage/,
            /9 words: juna, junan, junaa/,
            /All 6 words of the search are stopwords.*finds nothing/,
          ][index]);
        }
        await slider.press("Home");
        assert.equal(await slider.inputValue(), "0");
      }
      if (["nearest", "cosine", "centroids", "kmeans"].includes(kind)) {
        const slider = block.locator(".turbo-live .turbo-clock input").first();
        await slider.press("End", {timeout: 3000});
        assert.equal(await slider.inputValue(), await slider.getAttribute("max"));
        if (kind === "nearest" || kind === "cosine") {
          assert.match(await block.locator(".turbo-live").innerText(), index ? /0\.483/ : /0\.748/);
        } else {
          assert.equal(await block.locator(".turbo-live .turbo-globe").isVisible(), true);
          if (kind === "centroids") {
            assert.match(await block.locator(".turbo-live").innerText(), index ? /0\.518/ : /0\.739/);
          }
        }
        await slider.press("Home");
        assert.equal(await slider.inputValue(), "0");
      }
      if (kind === "kmeans") {
        await block.locator(".turbo-seed-many").click({timeout: 3000});
        assert.match(await block.locator(".turbo-live").innerText(), /0\.588/);
      }
      assert.equal(requests.length, 1);
      assert.ok(requests[0].endsWith(["money", "values", "tokens", "views", "offsets", "normalize", "pairs"].includes(kind) ? ".pb.gz" : ".pb"));
      assert.equal(await block.getAttribute("data-turbo-live"), "on");
    }
  }
  // A growing reading line used to make a resting pointer continually
  // enter and leave the row. Keyboard readings also need the answer box
  // to stay visible when the line itself has scrolled away.
  await page.emulateMedia({ reducedMotion: "reduce" });
  for (const width of [360, 390, 1280]) {
    await page.setViewportSize({width, height: 850});
    await page.goto(base + "text/tokens-sentences-subwords/");
    for (const index of [0, 1]) {
      const block = page.locator('figure[data-turbo-name="tokens"]').nth(index);
      await page.mouse.move(1, 1);
      await block.locator("button.turbo-run").click();
      await block.locator("input[type=range]").first().press("End", {timeout: 3000});
      await page.evaluate(() => document.fonts.ready);
      const row = block.locator("table.tk-table").last().locator("tbody tr").first();
      await row.evaluate((r) => r.scrollIntoView({block: "center", behavior: "instant"}));
      const cell = await row.locator("th").boundingBox();
      await page.mouse.move(cell.x + cell.width / 2, cell.y + cell.height / 2);
      const tops = await row.evaluate(async (r) => {
        const positions = [];
        for (let i = 0; i < 12; i++) {
          await new Promise(requestAnimationFrame);
          positions.push(r.getBoundingClientRect().top);
        }
        return positions;
      });
      assert.deepEqual(tops, Array(12).fill(cell.y), "a token close-up must not move the word under the pointer");
      assert.ok(await row.evaluate((r) => r.classList.contains("lit")));
      assert.match(await block.locator(".tk-reads").innerText(), /is word 1 of /);
    }
    await page.goto(base + "values/numbers-dates-money/");
    await page.mouse.move(1, 1);
    const calendar = page.locator('figure[data-turbo-name="filters"]');
    await calendar.locator("button.turbo-run").click({timeout: 3000});
    const row = calendar.locator(".vc-table tr:has(td)").first();
    await row.waitFor({timeout: 3000});
    await row.evaluate((r) => r.scrollIntoView({block: "center"}));
    const cell = await row.locator("td").first().boundingBox();
    await page.mouse.move(cell.x + cell.width / 2, cell.y + cell.height / 2);
    const tops = await row.evaluate(async (r) => {
      const positions = [];
      for (let i = 0; i < 16; i++) {
        await new Promise(requestAnimationFrame);
        positions.push(r.getBoundingClientRect().top);
      }
      return positions;
    });
    assert.equal(new Set(tops).size, 1, "the filter row must stay under a resting pointer");
    assert.equal(tops[0], cell.y);
    assert.ok(await row.evaluate((r) => r.classList.contains("lit")));
    await page.mouse.move(1, 1);
    await page.setViewportSize({width, height: 170});
    const scroller = calendar.locator(".turbo-scroll:has(.vc-table)");
    await scroller.press("End", {timeout: 3000});
    await calendar.locator(".vc-table tr.lit").waitFor({timeout: 3000});
    await calendar.locator(".vc-table tr.lit").evaluate((r) => r.scrollIntoView({block: "start"}));
    const bar = page.locator(".turbo-readbar.on");
    await bar.waitFor({timeout: 3000});
    assert.equal(await bar.innerText(), await calendar.locator(".vc-pointed").innerText());
  }
  await page.setViewportSize({width: 1280, height: 850});
  await page.emulateMedia({ reducedMotion: "no-preference" });
  const site = base + "start/first-call/";
  const bytes = await readFile(resolve(root, "start/first-call/embedding-1.pb"));
  // Both responses hold two valid FP32 vectors from the same model.
  const swapped = await readFile(resolve(root, "vectors/embeddings-and-similarity/embedding-2.pb"));
  function corrupt(value) {
    const pos = bytes.indexOf(value);
    assert.notEqual(pos, -1);
    const changed = Buffer.from(bytes);
    changed[pos] ^= 1;
    return changed;
  }
  // The export must reject substituted bytes before decompression. Observe
  // the real decoder instead of matching an engine's error message.
  await page.addInitScript(() => {
    window.inflations = 0;
    window.DecompressionStream = class extends DecompressionStream {
      constructor(format) {
        super(format);
        window.inflations++;
      }
    };
  });

  // Fail on the selected figure, then retry it without reloading. Each failure
  // after the first must clear the table left by the previous successful Run.
  async function checkRetry(block, url, bodies, table, expected, timeout) {
    const run = block.getByRole("button", {name: "Run", exact: true});
    const fallback = block.locator(".turbo-fallback");
    for (const body of bodies) {
      requests.length = 0;
      const before = await page.evaluate(() => window.inflations);
      substitute = {url, body};
      await run.click({timeout});
      await block.locator(':scope[data-turbo-live="off"]').waitFor({timeout});
      substitute = undefined;
      assert.deepEqual(requests, [url]);
      assert.equal(await page.evaluate(() => window.inflations), before, "decompressed a rejected recording");
      const error = block.locator('.turbo-live > [aria-live="polite"]');
      assert.ok(await error.isVisible());
      assert.match(await error.innerText(), /\S/);
      assert.equal(await block.locator(table).count(), 0);
      assert.ok(await fallback.isVisible());
      assert.ok(await run.isEnabled());

      requests.length = 0;
      await run.click({timeout});
      await block.locator(table).getByText(expected, {exact: false}).first().waitFor({timeout});
      assert.deepEqual(requests, [url]);
      assert.equal(await block.getAttribute("data-turbo-live"), "on");
      assert.ok(await fallback.isHidden());
    }
  }
  await page.goto(site);
  await checkRetry(page.locator('figure[data-turbo-name="embed"]'), site + "embedding-1.pb",
    [swapped, bytes.subarray(0, bytes.length - 1), Buffer.alloc(65537),
     corrupt("cpu"), corrupt("246591f84bb8"), corrupt("vectors"), corrupt("DTYPE_F32")],
    "table.turbo-matrix", "0.400", 5000);

  const money = base + "values/currencies/";
  const wrong = await readFile(resolve(root, "values/currencies/money-6.pb.gz"));
  await page.goto(money);
  const invalid = [wrong, wrong.subarray(0, 8), Buffer.alloc(65537)];
  await checkRetry(page.locator('figure[data-turbo-name="money"]').nth(4), money + "money-5.pb.gz",
    invalid, ".mo-table", "98.93", 3000);
  assert.equal(await page.evaluate(() => window.inflations), invalid.length, "each valid currency retry decompresses once");
  assert.deepEqual(problems, []);
  console.log("CPU recordings replayed at both widths. Invalid responses kept the static figure.");
} finally {
  await browser.close();
}
