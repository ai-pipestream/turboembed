// The lesson "Embeddings and similarity" in a real browser against the
// runner's own server (scripts/e2e-web.sh), whose tiny test models give
// numbers that mean nothing: these tests hold the page's behaviour, never
// a number that depends on the model. The lesson's numbers are held on
// the real models in learn-similarity-numbers.test.ts.

import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import {
  boxes,
  clockButton,
  counter,
  frameCount,
  htmlTable,
  lessonText,
  narration,
  narrations,
  notePresses,
  oneTableStop,
  open,
  openLesson,
  pointed,
  press,
  restingPointer,
  run,
  scrolled,
  scrubber,
  seek,
  status,
  ticked,
  type Find,
  type Opened,
} from "./lesson-page.js";

const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";
const SHOTS = process.env.TURBO_E2E_SHOTS ?? "";
const PATH = "/learn/vectors/embeddings-and-similarity";
const LESSON = lessonText(PATH);

/** The settings of each `turbo run` block of the lesson, in order: its name and its lines by key. */
const SETTINGS = [...LESSON.text.matchAll(/```turbo run (\S+)\n([\s\S]*?)```/g)].map((m) => {
  const lines = new Map<string, string[]>();
  for (const line of m[2].split("\n").filter(Boolean)) {
    const at = line.indexOf(": ");
    lines.set(line.slice(0, at), [...(lines.get(line.slice(0, at)) ?? []), line.slice(at + 2)]);
  }
  return { name: m[1], lines };
});
/** The texts the first block ranks, and its frames: the rule of viz/neareststory.ts, the query and its circles, one per text, then the ranking. */
const TEXTS = SETTINGS[0].lines.get("text") ?? [];
const NEAREST_FRAMES = TEXTS.length + 2;
/** The frames of the cosine figure for a vector of 8 or more numbers (viz/sumstory.ts): the bars, the products, 8 groups, the cosine, the sorted products. */
const COSINE_FRAMES = 12;

interface Blocks {
  nearest: Locator;
  cosine: Locator;
  embed: Locator;
  languages: Locator;
}

/** Opens the lesson and finds its four blocks. */
async function lesson(page: Page): Promise<Blocks> {
  const find: Find = await openLesson(page, BASE, PATH, 4);
  return { nearest: find("nearest", 0), cosine: find("cosine"), embed: find("embed"), languages: find("nearest", 1) };
}

/** A browser, a page of `o` and the lesson on it; the page records no error by the end of `body`. */
async function onLesson(o: Opened, body: (page: Page, blocks: Blocks) => Promise<void>): Promise<void> {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    await body(page, await lesson(page));
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

/** Numbers to three decimals, as the page shows them, read back. */
const num = (s: string): number => Number(s.replace("\u2212", "-").replace("\u00b0", ""));

/** The ranking table of a `run nearest` block: rank, sentence, cosine and angle per row. */
const ranking = (block: Locator): Promise<string[][]> => htmlTable(block.locator("table.turbo-nearest-table"));

for (const [name, width, height] of [["desktop", 1280, 800], ["phone", 390, 844]] as [string, number, number][]) {
  for (const colorScheme of ["light", "dark"] as const) {
    test(`the similarity lesson opens with its four run blocks and no error (${name}, ${colorScheme})`, async () => {
      await onLesson({ width, height, colorScheme }, async (page, { nearest, cosine, embed }) => {
        assert.equal(await page.locator("article.lesson h1").textContent(), "Embeddings and similarity");
        assert.equal(await page.locator("figure.turbo-block[data-turbo-kind=run]").count(), 4);
        for (const block of [nearest, cosine, embed]) {
          assert.equal(await block.getAttribute("data-turbo-live"), "on");
          assert.equal(await block.locator("button.turbo-run").isDisabled(), false);
        }
      });
    });
  }
}

test("each block's boxes hold the lesson's lines, and the block for a model not served is off with its reason", async () => {
  await onLesson({ width: 1280, height: 900 }, async (_page, { nearest, cosine, embed, languages }) => {
    assert.deepEqual(SETTINGS.map((s) => s.name), ["nearest", "cosine", "embed", "nearest"]);
    assert.equal(await boxes(nearest).count(), 2);
    assert.equal(await boxes(nearest).nth(0).inputValue(), (SETTINGS[0].lines.get("query") ?? []).join("\n"));
    assert.equal(await boxes(nearest).nth(1).inputValue(), TEXTS.join("\n"));
    assert.equal(TEXTS.length, 7);
    assert.equal(await boxes(cosine).count(), 1);
    assert.equal(await boxes(cosine).inputValue(), (SETTINGS[1].lines.get("text") ?? []).join("\n"));
    assert.equal(await boxes(embed).count(), 1);
    assert.equal(await boxes(embed).inputValue(), (SETTINGS[2].lines.get("text") ?? []).join("\n"));
    // The fourth block names potion-multilingual-128M, which this server does not serve.
    assert.deepEqual(SETTINGS[3].lines.get("model"), ["potion-multilingual-128M"]);
    assert.equal(await languages.getAttribute("data-set-model"), "potion-multilingual-128M");
    assert.equal(await languages.getAttribute("data-turbo-live"), "off");
    assert.equal(await languages.locator("button.turbo-run").isDisabled(), true);
    assert.match((await languages.locator(".turbo-off").textContent()) ?? "", /^Off: The server does not serve the embedding model potion-multilingual-128M\./);
    assert.equal(await languages.locator(".turbo-fallback").isVisible(), true, "the lesson's own words stay while the block is off");
  });
});

test("the first Run button is on the first screen at 1280 by 800", async () => {
  await onLesson({ width: 1280, height: 800 }, async (page, { nearest }) => {
    // The line that lists the server's devices is as long as the machine's own names, so it is taken out
    // and given the room two lines of it need: what one processor's name takes at this width.
    const devices = page.locator(".lesson-server");
    await devices.waitFor();
    const two = await devices.evaluate((d) => {
      const line = parseFloat(getComputedStyle(d).lineHeight) || 22;
      (d as HTMLElement).style.display = "none";
      return 2 * line + 24;
    });
    const button = await nearest.locator("button.turbo-run").boundingBox();
    if (!button) throw new Error("the first Run button has no box");
    const [top, high] = await page.evaluate(() => [window.scrollY, window.innerHeight]);
    assert.equal(top, 0);
    assert.ok(button.y >= 0 && button.y + button.height + two <= high, `the first Run button runs from ${button.y} to ${button.y + button.height} px, with ${two} px for the devices' line, in a window ${high} px high`);
  });
});

for (const reducedMotion of ["no-preference", "reduce"] as const) {
  for (const which of ["nearest", "cosine", "embed"] as const) {
    test(`Run on the ${which} block answers and brings the answer into view, never past its first line (${reducedMotion === "reduce" ? "reduced motion" : "with motion"})`, async () => {
      await onLesson({ width: 1280, height: 800, reducedMotion }, async (page, blocks) => {
        const block = blocks[which];
        await run(block, which === "embed" ? ".turbo-answer table.turbo-matrix" : undefined);
        assert.match((await status(block).textContent()) ?? "", /^Answered in /);
        await scrolled(page);
        const answer = await block.locator(".turbo-answer").boundingBox();
        if (!answer) throw new Error("the answer has no box");
        const high = await page.evaluate(() => window.innerHeight);
        // In view: all of it, or as much as fits with its first line at the top.
        assert.ok(answer.y >= 0, `the answer's top is ${answer.y} px, above the screen`);
        assert.ok(answer.y + answer.height <= high || answer.y <= 40, `the answer runs from ${answer.y} to ${answer.y + answer.height} px in a window ${high} px high`);
        if (which !== "embed") {
          const clock = await block.locator(".turbo-answer .turbo-clock").boundingBox();
          if (!clock) throw new Error("the clock has no box");
          assert.ok(clock.y >= 0 && clock.y + clock.height <= high, `the clock runs from ${clock.y} to ${clock.y + clock.height} px in a window ${high} px high`);
        }
      });
    });
  }
}

test("the nearest block plays by itself, and Pause, Step, Back and the scrubber move it a frame at a time, its narration with it", async () => {
  await onLesson({ width: 1280, height: 900 }, async (_page, { nearest }) => {
    await run(nearest);
    assert.equal(await frameCount(nearest), NEAREST_FRAMES, "n + 2 frames for n texts");
    const play = clockButton(nearest, "play");
    assert.equal(await play.textContent(), "Pause");
    assert.equal(await counter(nearest).textContent(), `Frame 1 of ${NEAREST_FRAMES}`);
    // It moves on by itself, once the first frame's 28 words have had their time: 1.4 s for the move and 260 ms a word (learn/clock.ts).
    assert.equal(await ticked(nearest, `Frame 1 of ${NEAREST_FRAMES}`, 20000), `Frame 2 of ${NEAREST_FRAMES}`);
    await play.click();
    assert.equal(await play.textContent(), "Play");
    const paused = (await counter(nearest).textContent()) ?? "";
    await nearest.page().waitForTimeout(4000);
    assert.equal(await counter(nearest).textContent(), paused, "paused, the clock stays");
    await seek(nearest, 3);
    await clockButton(nearest, "step").click();
    assert.equal(await counter(nearest).textContent(), `Frame 5 of ${NEAREST_FRAMES}`);
    await clockButton(nearest, "back").click();
    await clockButton(nearest, "back").click();
    assert.equal(await counter(nearest).textContent(), `Frame 3 of ${NEAREST_FRAMES}`);
    // The narration is a status a screen reader reads, follows the frame, and is never empty nor the same twice running.
    const said = await narrations(nearest);
    said.forEach((s, n) => assert.notEqual(s, "", `frame ${n + 1} has no narration`));
    for (let n = 1; n < said.length; n++) assert.notEqual(said[n], said[n - 1], `frames ${n} and ${n + 1} say the same`);
    assert.match(said[0], /^The query is at the top of the globe\./);
    TEXTS.forEach((_, i) => assert.match(said[i + 1], / lands \d+\.\d° from the query(, beyond the widest circle)?: cosine -?\d\.\d{3}\.$/, `frame ${i + 2}`));
    assert.match(said[NEAREST_FRAMES - 1], /^The nearest is "/);
    await seek(nearest, 2);
    assert.equal(await narration(nearest).textContent(), said[2]);
    await seek(nearest, 0);
    assert.equal(await clockButton(nearest, "back").isDisabled(), true);
    await seek(nearest, NEAREST_FRAMES - 1);
    assert.equal(await clockButton(nearest, "step").isDisabled(), true);
  });
});

test("the nearest block's table ranks every text 1 to n by a cosine that never rises, its angle is the arccosine, and a row and its dot point at each other", async () => {
  await onLesson({ width: 1280, height: 900 }, async (page, { nearest }) => {
    await run(nearest);
    await seek(nearest, NEAREST_FRAMES - 1);
    const rows = await ranking(nearest);
    assert.equal(rows.length, TEXTS.length, "a row per text");
    assert.deepEqual(rows.map((r) => r[0]), TEXTS.map((_, i) => String(i + 1)));
    assert.deepEqual(rows.map((r) => r[1]).sort(), [...TEXTS].sort(), "every text once");
    const cosines = rows.map((r) => num(r[2]));
    for (let i = 1; i < cosines.length; i++) assert.ok(cosines[i] <= cosines[i - 1], `rank ${i + 1}'s cosine ${cosines[i]} is above rank ${i}'s ${cosines[i - 1]}`);
    // The angle is the arccosine of the cosine, to the precision shown: a cosine to 3 places, an angle to 1.
    for (const [rank, , c, a] of rows) {
      assert.match(a, /^\d+\.\d°$/);
      const deg = (x: number): number => (Math.acos(Math.max(-1, Math.min(1, x))) * 180) / Math.PI;
      const [lo, hi] = [deg(num(c) + 0.0005), deg(num(c) - 0.0005)];
      assert.ok(num(a) >= lo - 0.05 && num(a) <= hi + 0.05, `rank ${rank}: ${a} is not the arccosine of ${c} (${lo.toFixed(2)} to ${hi.toFixed(2)})`);
    }
    // Pointing at a row lights its dot, and the line under the globe reads that sentence.
    const trs = nearest.locator("table.turbo-nearest-table tr:has(td)");
    await trs.nth(2).hover();
    const lit = nearest.locator(".turbo-globe svg g.dot.lit");
    assert.equal(await lit.count(), 1);
    assert.match((await trs.nth(2).getAttribute("class")) ?? "", /(^| )lit( |$)/);
    const reads = (await lit.getAttribute("aria-label")) ?? "";
    // A dot reads by its rank first, as its row does.
    assert.ok(reads.includes(rows[2][1]) && reads.startsWith(`Rank 3 of ${TEXTS.length}: `), reads);
    assert.equal(await pointed(nearest).textContent(), reads);
    await page.mouse.move(2, 2);
    assert.equal(await nearest.locator(".turbo-globe svg g.dot.lit").count(), 0);
    // And the other way round: a dot reached marks its row.
    const dots = nearest.locator(".turbo-globe svg g.dot");
    assert.equal(await dots.count(), TEXTS.length);
    for (let i = 0; i < TEXTS.length; i++) {
      await dots.nth(i).focus();
      const label = (await dots.nth(i).getAttribute("aria-label")) ?? "";
      const rank = Number(/Rank (\d+) of/.exec(label)?.[1]);
      const marked = await nearest.locator("table.turbo-nearest-table tr.lit").evaluateAll((r) => r.map((x) => x.querySelector("td")?.textContent ?? ""));
      assert.deepEqual(marked, [String(rank)], `dot ${i + 1} (${label}) marks row ${marked.join(", ")}`);
      assert.equal(await pointed(nearest).textContent(), label);
    }
  });
});

test("the nearest block's table is one Tab stop whose arrow keys walk the ranking, lighting each row's dot, and Escape lets go", async () => {
  await onLesson({ width: 1280, height: 900 }, async (page, { nearest }) => {
    await run(nearest);
    await seek(nearest, NEAREST_FRAMES - 1);
    const box = nearest.locator("div.turbo-scroll:has(> table.turbo-nearest-table)");
    await oneTableStop(page, box, "nearest");
    const rows = await ranking(nearest);
    // Where Run was pressed the mouse may have a row under it once the page has scrolled.
    await page.mouse.move(1, 1);
    const idle = (await pointed(nearest).textContent()) ?? "";
    const lit = nearest.locator(".turbo-globe svg g.dot.lit");
    const walked = async (i: number): Promise<void> => {
      const reads = (await pointed(nearest).textContent()) ?? "";
      assert.ok(reads.startsWith(`Rank ${rows[i][0]} of ${TEXTS.length}: `) && reads.includes(rows[i][1]), `row ${i + 1} walked to, the line reads: ${reads}`);
      assert.equal(await lit.count(), 1);
      assert.equal(await lit.getAttribute("aria-label"), reads, "the lit dot is the row's");
      const marked = await nearest.locator("table.turbo-nearest-table tr.lit").evaluateAll((r) => r.map((x) => x.querySelector("td")?.textContent ?? ""));
      assert.deepEqual(marked, [rows[i][0]]);
    };
    await box.focus();
    await page.keyboard.press("ArrowDown");
    await walked(0);
    await page.keyboard.press("ArrowDown");
    await walked(1);
    await page.keyboard.press("End");
    await walked(rows.length - 1);
    await page.keyboard.press("Home");
    await walked(0);
    await page.keyboard.press("Escape");
    assert.equal(await pointed(nearest).textContent(), idle, "Escape lets go");
    assert.equal(await lit.count(), 0);
    assert.equal(await nearest.locator("table.turbo-nearest-table tr.lit").count(), 0);
  });
});

test("the cosine block's table of products is one Tab stop whose arrow keys walk its rows, putting the strip's cursor on each dimension", async () => {
  await onLesson({ width: 1280, height: 900 }, async (page, { cosine }) => {
    await run(cosine);
    // The frame before the sorted one: the strip's columns stand in order of dimension, so its value is the dimension.
    await seek(cosine, COSINE_FRAMES - 2);
    const box = cosine.locator("div.turbo-scroll:has(> table.turbo-sum-tops)");
    await oneTableStop(page, box, "products");
    const tops = await htmlTable(cosine.locator("table.turbo-sum-tops"));
    const strip = cosine.locator("svg.turbo-sum-strip");
    const walked = async (i: number): Promise<void> => {
      const [place, a, b, product] = tops[i];
      const line = (await pointed(cosine).textContent()) ?? "";
      reading(line);
      assert.ok(line.startsWith(`Dimension ${place}: ${a} × ${b} = ${product}. `), `row ${i + 1} (${tops[i].join(" | ")}) walked to, the line reads: ${line}`);
      assert.equal(await strip.getAttribute("aria-valuenow"), place, "the strip's cursor stands on the row's dimension");
      assert.deepEqual(await cosine.locator("table.turbo-sum-tops tr.lit").evaluateAll((rs) => rs.map((x) => x.querySelector("th")?.textContent ?? "")), [place]);
    };
    await box.focus();
    await page.keyboard.press("ArrowDown");
    await walked(0);
    await page.keyboard.press("ArrowDown");
    await walked(1);
    await page.keyboard.press("End");
    await walked(tops.length - 1);
    await page.keyboard.press("Home");
    await walked(0);
    await page.keyboard.press("Escape");
    assert.match((await pointed(cosine).textContent()) ?? "", /^Point at a bar/, "Escape lets go");
    assert.equal(await strip.getAttribute("aria-valuenow"), null);
    assert.equal(await cosine.locator("table.turbo-sum-tops tr.lit").count(), 0);
  });
});

test("the nearest block draws a new answer for an edited query and texts, and refuses an empty query in plain words", async () => {
  await onLesson({ width: 1280, height: 900 }, async (_page, { nearest }) => {
    await run(nearest);
    const [query, texts] = [boxes(nearest).nth(0), boxes(nearest).nth(1)];
    await query.fill("A ship crossing the sea.");
    await texts.fill(`${TEXTS.join("\n")}\nThe Rangoon steamed across the China Sea.`);
    assert.equal(await nearest.locator(".turbo-answer table").count(), 0, "the old answer goes when the boxes change");
    assert.equal(await status(nearest).textContent(), "Changed. Press Run.");
    await run(nearest);
    assert.equal(await frameCount(nearest), TEXTS.length + 3);
    const rows = await ranking(nearest);
    assert.equal(rows.length, TEXTS.length + 1);
    assert.ok(rows.some((r) => r[1] === "The Rangoon steamed across the China Sea."));
    assert.match((await nearest.locator(".turbo-globe svg g.pin").getAttribute("aria-label")) ?? "", /^The query: A ship crossing the sea\.$/);
    // An empty query: Run is off and the status says why, in words.
    await query.fill("");
    assert.equal(await nearest.locator("button.turbo-run").isDisabled(), true);
    assert.equal(await status(nearest).textContent(), "Write at least one line to run.");
    assert.equal(await nearest.locator(".turbo-answer table").count(), 0);
    await query.fill("   ");
    assert.equal(await nearest.locator("button.turbo-run").isDisabled(), true, "a query of spaces is empty");
    // Run works again once there is a query.
    await nearest.locator("button.turbo-reset").first().click();
    assert.equal(await query.inputValue(), (SETTINGS[0].lines.get("query") ?? []).join("\n"));
    await run(nearest);
    assert.equal((await ranking(nearest)).length, TEXTS.length + 1);
  });
});

test("the cosine block plays 12 frames, its eight parts add to the cosine the last frames state, and Back leaves the sorted frame", async () => {
  await onLesson({ width: 1280, height: 900 }, async (_page, { cosine }) => {
    await run(cosine);
    assert.equal(await frameCount(cosine), COSINE_FRAMES);
    assert.equal(await clockButton(cosine, "play").textContent(), "Pause", "it plays after Run");
    const said = await narrations(cosine);
    said.forEach((s, n) => assert.notEqual(s, "", `frame ${n + 1} has no narration`));
    for (let n = 1; n < said.length; n++) assert.notEqual(said[n], said[n - 1], `frames ${n} and ${n + 1} say the same`);
    const parts = await htmlTable(cosine.locator("table.turbo-sum-parts"));
    assert.equal(parts.length, 8, "the sum in eight parts");
    const total = parts[7][2];
    const adds = parts.reduce((t, r) => t + num(r[1]), 0);
    assert.ok(Math.abs(adds - num(total)) <= 8 * 0.0005 + 0.0005, `the parts add ${adds.toFixed(4)}, the total is ${total}`);
    // Each part's total so far is the one before it and what it adds, to the precision shown.
    parts.forEach((r, i) => assert.ok(Math.abs((i ? num(parts[i - 1][2]) : 0) + num(r[1]) - num(r[2])) <= 0.0015, `part ${i + 1}: ${r.join(" | ")}`));
    // The frame of each group says what the table's row says.
    parts.forEach((r, i) => assert.equal(said[2 + i], `Dimensions ${r[0]} add ${r[1]}. The total so far is ${r[2]}.`));
    assert.match(said[10], new RegExp(`^All \\d+ products add up to ${total.replace(".", "\\.")}\\. That sum is the cosine of the two sentences\\.$`));
    assert.match(said[11], /^The same products, largest first\./, "the sorted frame comes last");
    assert.equal(await cosine.locator("svg.turbo-sum-strip text.cosine-name").textContent(), `cosine ${total}`);
    // Back from the sorted frame returns to the sum.
    await seek(cosine, COSINE_FRAMES - 1);
    await clockButton(cosine, "back").click();
    assert.equal(await counter(cosine).textContent(), `Frame ${COSINE_FRAMES - 1} of ${COSINE_FRAMES}`);
    assert.equal(await narration(cosine).textContent(), said[10]);
  });
});

/** What the cosine strip's reading line says, split into its dimension (`place` here), its three numbers and its total. */
function reading(line: string): { place: number; a: number; b: number; product: number; total: number } {
  const m = /^Dimension (\d+): (-?\d\.\d{3}) × (-?\d\.\d{3}) = (-?\d\.\d{3})\. The total up to here is (-?\d\.\d{3})\.$/.exec(line);
  if (!m) throw new Error(`the reading line does not read a dimension: ${line}`);
  return { place: Number(m[1]), a: Number(m[2]), b: Number(m[3]), product: Number(m[4]), total: Number(m[5]) };
}

test("the cosine strip is one Tab stop, its keys move the cursor, and the line that reads a dimension multiplies out", async () => {
  await onLesson({ width: 1280, height: 900 }, async (page, { cosine }) => {
    await run(cosine);
    await seek(cosine, COSINE_FRAMES - 2);
    const strip = cosine.locator("svg.turbo-sum-strip");
    const line = pointed(cosine);
    for (const width of [1280, 390]) {
      await page.setViewportSize({ width, height: 900 });
      // One stop: the strip itself, and Tab from it leaves the strip's frame.
      const stops = await cosine.locator(".turbo-sum-wrap").evaluate(
        (w) =>
          [w, ...w.querySelectorAll("*")].filter((e) => {
            const t = e.getAttribute("tabindex");
            return t === null ? e.matches("a[href], button, input, select, textarea") : Number(t) >= 0;
          }).length,
      );
      assert.equal(stops, 1, `the strip's frame holds ${stops} Tab stops at ${width} px`);
      await strip.focus();
      await page.keyboard.press("Tab");
      assert.equal(await cosine.locator(".turbo-sum-wrap").evaluate((w) => w.contains(document.activeElement)), false, `Tab from the strip stays in its frame at ${width} px`);
      await page.keyboard.press("Shift+Tab");
      assert.equal(await strip.evaluate((s) => document.activeElement === s), true, `Shift+Tab does not come back to the strip at ${width} px`);
    }
    await page.setViewportSize({ width: 1280, height: 900 });
    await strip.focus();
    const d = Number(await strip.getAttribute("aria-valuemax"));
    await page.keyboard.press("Home");
    const first = reading((await line.textContent()) ?? "");
    assert.equal(first.place, 1);
    assert.equal(await strip.getAttribute("aria-valuenow"), "1");
    assert.equal(await strip.getAttribute("aria-valuetext"), await line.textContent());
    await page.keyboard.press("ArrowRight");
    assert.equal(reading((await line.textContent()) ?? "").place, 2);
    await page.keyboard.press("ArrowRight");
    await page.keyboard.press("ArrowLeft");
    assert.equal(reading((await line.textContent()) ?? "").place, 2);
    await page.keyboard.press("End");
    const last = reading((await line.textContent()) ?? "");
    assert.equal(last.place, d);
    // Every reading multiplies out to the precision shown, and the last dimension's total is the cosine.
    for (const r of [first, last]) assert.ok(Math.abs(r.a * r.b - r.product) <= 0.0005 * (Math.abs(r.a) + Math.abs(r.b)) + 0.0006, `${r.a} × ${r.b} is not ${r.product}`);
    const parts = await htmlTable(cosine.locator("table.turbo-sum-parts"));
    assert.equal(last.total.toFixed(3), parts[7][2]);
    // Walk every dimension: each reading multiplies out.
    await page.keyboard.press("Home");
    for (let p = 1; p <= d; p++) {
      const r = reading((await line.textContent()) ?? "");
      assert.equal(r.place, p);
      assert.ok(Math.abs(r.a * r.b - r.product) <= 0.0005 * (Math.abs(r.a) + Math.abs(r.b)) + 0.0006, `dimension ${p}: ${r.a} × ${r.b} is not ${r.product}`);
      await page.keyboard.press("ArrowRight");
    }
    // In the sorted frame the keys walk the products largest first.
    await seek(cosine, COSINE_FRAMES - 1);
    await strip.focus();
    await page.keyboard.press("Home");
    const largest = reading((await line.textContent()) ?? "");
    await page.keyboard.press("ArrowRight");
    const next = reading((await line.textContent()) ?? "");
    assert.ok(largest.product >= next.product, `the first product in the sorted order, ${largest.product}, is below the second, ${next.product}`);
    const tops = await htmlTable(cosine.locator("table.turbo-sum-tops"));
    assert.equal(String(largest.place), tops[0][0], "the largest product is the first row of the table of the largest");
    await page.keyboard.press("End");
    assert.equal(reading((await line.textContent()) ?? "").total.toFixed(3), parts[7][2], "the sorted total ends at the cosine too");
  });
});

test("the cosine block refuses three lines in plain words, and draws two again", async () => {
  await onLesson({ width: 1280, height: 900 }, async (_page, { cosine }) => {
    const box = boxes(cosine);
    const two = await box.inputValue();
    await box.fill(`${two}\nThe Mongolia is an iron steamer of 2,800 tons.`);
    await press(cosine);
    // The refusal comes before the call: nothing is sent for three lines.
    assert.equal((await status(cosine).textContent()) ?? "", "This block could not make its call, and nothing was sent: This example compares two sentences. Put exactly two lines in the box.");
    assert.equal(await cosine.locator(".turbo-answer svg").count(), 0, "nothing is drawn");
    await box.fill(two);
    await run(cosine);
    assert.equal(await frameCount(cosine), COSINE_FRAMES);
  });
});

test("the embed block still answers with a 5 by 5 table", async () => {
  await onLesson({ width: 1280, height: 900 }, async (_page, { embed }) => {
    await run(embed, ".turbo-answer table.turbo-matrix");
    const rows = await embed.locator("table.turbo-matrix tr").evaluateAll((trs) => trs.slice(1).map((r) => [...r.querySelectorAll("td.cell")].map((c) => c.textContent ?? "")));
    assert.equal(rows.length, 5);
    rows.forEach((r, i) => {
      assert.equal(r.length, 5, `row ${i + 1}`);
      assert.equal(r[i], "1.000", `row ${i + 1}'s own cell`);
    });
  });
});

test("with reduced motion each moving figure opens on its last frame, with no Play", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { nearest, cosine }) => {
    for (const [block, frames] of [[nearest, NEAREST_FRAMES], [cosine, COSINE_FRAMES]] as [Locator, number][]) {
      await run(block);
      assert.equal(await counter(block).textContent(), `Frame ${frames} of ${frames}`);
      assert.equal(await clockButton(block, "play").isVisible(), false);
      assert.equal(await clockButton(block, "step").isDisabled(), true);
      assert.equal(await scrubber(block).inputValue(), String(frames - 1));
    }
  });
});

for (const colorScheme of ["light", "dark"] as const) {
  test(`at 390 px the lesson does not scroll sideways after every block has run, and every tag and label is on the page (${colorScheme})`, async () => {
    await onLesson({ width: 390, height: 844, colorScheme, reducedMotion: "reduce" }, async (page, { nearest, cosine, embed }) => {
      await run(nearest);
      await run(cosine);
      await run(embed, ".turbo-answer table.turbo-matrix");
      const wide = await page.evaluate(() => [document.documentElement.scrollWidth, innerWidth]);
      assert.ok(wide[0] <= wide[1], `the page is ${wide[0]} px wide in a window of ${wide[1]} px`);
      // Every control stays inside its block.
      const out = await page.evaluate(() => {
        const found: string[] = [];
        for (const block of document.querySelectorAll("figure.turbo-block")) {
          const b = block.getBoundingClientRect();
          for (const c of block.querySelectorAll("button, select, textarea, input, .turbo-scroll, .turbo-globe, details")) {
            const r = c.getBoundingClientRect();
            if (!r.width || !r.height) continue;
            if (r.left < b.left - 0.5 || r.right > b.right + 0.5) found.push(`${c.tagName.toLowerCase()}.${c.className} leaves its block by ${Math.round(Math.max(b.left - r.left, r.right - b.right))} px`);
          }
        }
        return found;
      });
      assert.deepEqual(out, []);
      // The cosine block's two tables show every column, with nothing to scroll sideways.
      for (const name of ["parts", "tops"]) {
        const [full, shown] = await cosine.locator(`div.turbo-scroll:has(> table.turbo-sum-${name})`).evaluate((b) => [b.scrollWidth, b.clientWidth]);
        assert.ok(full <= shown, `the table turbo-sum-${name} is ${full} px wide in a box of ${shown} px`);
      }
      // The globe's rank tags, 1 to n, and its circles' labels, each drawn with a box of its own.
      const drawn = (texts: Locator): Promise<string[]> =>
        texts.evaluateAll((ts) => ts.filter((t) => (t.textContent ?? "") !== "" && (t as SVGGraphicsElement).getBBox().width > 0 && getComputedStyle(t).visibility !== "hidden").map((t) => t.textContent ?? ""));
      assert.deepEqual((await drawn(nearest.locator(".turbo-globe svg g.dot text.tag"))).sort((a, b) => Number(a) - Number(b)), TEXTS.map((_, i) => String(i + 1)));
      assert.deepEqual((await drawn(nearest.locator(".turbo-globe svg text.ring-label"))).sort(), ["0", "0.25", "0.5", "0.75"]);
      // The strip's row names, the cosine's name and the total's number.
      const strip = cosine.locator("svg.turbo-sum-strip");
      assert.deepEqual(await drawn(strip.locator("text.row-name")), ["sentence 1", "sentence 2", "products", "total so far"]);
      const total = (await htmlTable(cosine.locator("table.turbo-sum-parts")))[7][2];
      assert.deepEqual(await drawn(strip.locator("text.cosine-name")), [`cosine ${total}`]);
      assert.deepEqual(await drawn(strip.locator("text.end-says")), [total]);
      if (SHOTS) {
        for (const [part, block] of [["nearest", nearest], ["cosine", cosine], ["embed", embed]] as [string, Locator][]) {
          await block.screenshot({ path: `${SHOTS}/learn-similarity-${part}-phone-${colorScheme}.png` });
        }
      }
    });
  });
}

test("at 390 by 844 the cosine block's box shows all of its text, with nothing to scroll inside it", async () => {
  await onLesson({ width: 390, height: 844 }, async (_page, { cosine }) => {
    const box = boxes(cosine);
    const [scroll, client, rows] = await box.evaluate((t) => [t.scrollHeight, t.clientHeight, (t as HTMLTextAreaElement).rows]);
    assert.ok(scroll <= client, `the box holds ${scroll} px of text in ${client} px (${rows} rows)`);
    assert.ok(rows <= 12, `the box has ${rows} rows, at most 12`);
  });
});

test("with the pointer left where Run was clicked, ArrowDown on the nearest block's table reads the first rank, and a real move onto a row reads that row", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { nearest }) => {
    await notePresses(page);
    await run(nearest);
    const box = nearest.locator("div.turbo-scroll:has(> table.turbo-nearest-table)");
    await restingPointer(page, box, nearest.locator("table.turbo-nearest-table tr:has(td)"), pointed(nearest), "nearest");
  });
});
