// The centroids lesson in a real browser against the runner's own server
// (scripts/e2e-web.sh), whose tiny test models give numbers that mean
// nothing: these tests hold the page's behaviour, never a number that
// depends on the model. The lesson's numbers are held on the real models
// in learn-centroids-numbers.test.ts. The circle figure makes no call,
// so its numbers are arithmetic and are held here.

import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium, type Locator, type Page } from "playwright";
import { counter, LESSON, LESSON_TEXT, lesson, marks, narration, open, run, scrolled, scrubber, seek, still, verdicts } from "./centroids-page.js";
import { byHand, firstScreen, oneTableStop } from "./lesson-page.js";

const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";
const SHOTS = process.env.TURBO_E2E_SHOTS ?? "";

/** The frames of the first block: the rule of viz/centroidstory.ts for 3 labels of 4 examples and 6 texts. */
const FRAMES = 1 + 2 + 2 + 1 + 6 + 1;

/** Waits until the clock of `block` reads something other than `was`, for up to `ms`; gives what it reads then. */
async function ticked(page: Page, block: Locator, was: string, ms: number): Promise<string> {
  const handle = await counter(block).elementHandle();
  await page.waitForFunction(([c, w]) => (c as Element).textContent !== w, [handle, was] as const, { timeout: ms });
  return (await counter(block).textContent()) ?? "";
}

/** The probability column and the label column of the first table. */
async function columns(block: Locator): Promise<{ probabilities: string[]; labels: string[] }> {
  const rows = await verdicts(block);
  return { probabilities: rows.map((r) => r.probability), labels: rows.map((r) => r.label) };
}

test("the centroids lesson opens with its three run blocks and its figure, and a block for a model not served is off", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 1280, height: 900 }, errors);
    const { first, circle, kmeans, languages } = await lesson(page, BASE);
    assert.equal(await page.locator("article.lesson h1").textContent(), "Centroids");
    assert.equal(await page.locator("figure.turbo-block[data-turbo-kind=run]").count(), 3);
    assert.equal(await page.locator("figure.turbo-block[data-turbo-kind=figure]").count(), 1);
    assert.equal(await first.getAttribute("data-turbo-live"), "on");
    assert.equal(await kmeans.getAttribute("data-turbo-live"), "on");
    assert.equal(await circle.getAttribute("data-turbo-live"), "on");
    assert.equal(await first.locator("button.turbo-run").isDisabled(), false);
    assert.equal(await kmeans.locator("button.turbo-run").isDisabled(), false);
    // The second run centroids block names potion-multilingual-128M, which this server does not serve.
    assert.equal(await languages.getAttribute("data-set-model"), "potion-multilingual-128M");
    assert.equal(await languages.getAttribute("data-turbo-live"), "off");
    assert.equal(await languages.locator("button.turbo-run").isDisabled(), true);
    assert.match((await languages.locator(".turbo-off").textContent()) ?? "", /^Off: The server does not serve the embedding model potion-multilingual-128M\./);
    assert.equal(await languages.locator(".turbo-fallback").isVisible(), true, "the lesson's own words stay while the block is off");
    // The lesson's sentences are in the first block's boxes.
    const boxes = first.locator("textarea");
    assert.equal(await boxes.count(), 2);
    assert.equal((await boxes.nth(0).inputValue()).split("\n").length, 12);
    assert.equal((await boxes.nth(1).inputValue()).split("\n").length, 6);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("the first Run button fits the phone screen", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 390, height: 844 }, errors);
    const { first } = await lesson(page, BASE);
    const at = await firstScreen(page, first);
    assert.equal(at.scrollY, 0);
    assert.ok(at.top >= 0 && at.bottom + at.room <= at.high);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("the first Run button is on the first screen, above the first block's boxes, and a short block keeps its boxes first", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 1280, height: 800 }, errors);
    const { first } = await lesson(page, BASE);
    // The line that lists the server's devices is as long as the machine's own names, so it is taken out
    // and given the room two lines of it need: what one processor's name takes at this width.
    const devices = page.locator(".lesson-server");
    await devices.waitFor();
    const two = await devices.evaluate((d) => {
      const line = parseFloat(getComputedStyle(d).lineHeight) || 22;
      (d as HTMLElement).style.display = "none";
      return 2 * line + 24;
    });
    const button = await first.locator("button.turbo-run").boundingBox();
    if (!button) throw new Error("the first Run button has no box");
    const [top, high] = await page.evaluate(() => [window.scrollY, window.innerHeight]);
    assert.equal(top, 0);
    assert.ok(button.y >= 0 && button.y + button.height + two <= high, `the first Run button runs from ${button.y} to ${button.y + button.height} px, with ${two} px for the devices' line, in a window ${high} px high`);
    // Eighteen lines: the controls lead, before the boxes.
    const before = (live: Locator): Promise<boolean> =>
      live.evaluate((l) => {
        const [controls, box] = [l.querySelector(".turbo-controls"), l.querySelector("textarea")];
        if (!controls || !box) throw new Error("the block has no controls or no box");
        return Boolean(controls.compareDocumentPosition(box) & Node.DOCUMENT_POSITION_FOLLOWING);
      });
    const live = first.locator(":scope > .turbo-live");
    assert.match((await live.getAttribute("class")) ?? "", /(^| )turbo-lead( |$)/);
    assert.equal(await before(live), true, "the controls come before the first box");
    // The two lines of Your first call: the box first, then the controls.
    await page.goto(`${BASE}/learn/start/first-call`);
    const embed = page.locator("figure.turbo-block[data-turbo-name=embed][data-turbo-live=on] > .turbo-live");
    await embed.waitFor();
    assert.equal(/turbo-lead/.test((await embed.getAttribute("class")) ?? ""), false, "a block of two lines does not lead with its controls");
    assert.equal(await before(embed), false, "the box comes before the controls");
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

for (const reducedMotion of ["no-preference", "reduce"] as const) {
  test(`pressing Run brings the answer into view (${reducedMotion === "reduce" ? "reduced motion" : "with motion"})`, async () => {
    const browser = await chromium.launch();
    try {
      const errors: string[] = [];
      const page = await open(browser, { width: 1280, height: 900, reducedMotion }, errors);
      const { first } = await lesson(page, BASE);
      await first.locator("button.turbo-run").click();
      await first.locator(".turbo-answer .turbo-stage .turbo-clock").waitFor();
      const y = await scrolled(page);
      assert.ok(y > 0, "the page scrolled to the answer");
      const answer = await first.locator(".turbo-answer").boundingBox();
      const clock = await first.locator(".turbo-answer .turbo-clock").boundingBox();
      if (!answer || !clock) throw new Error("the answer or its clock has no box");
      assert.ok(answer.y >= 0 && answer.y <= 40, `the answer's top is ${answer.y} px from the top of the screen`);
      const high = await page.evaluate(() => window.innerHeight);
      assert.ok(clock.y + clock.height <= high, `the clock's bottom is at ${clock.y + clock.height} px in a window ${high} px high`);
      assert.deepEqual(errors, []);
    } finally {
      await browser.close();
    }
  });
}

test("the first block's answer opens playing, and Pause, Step, Back and the scrubber move it a frame at a time", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 1280, height: 900 }, errors);
    const { first } = await lesson(page, BASE);
    await run(first);
    assert.equal(await first.locator("table.turbo-verdicts tr:has(td)").count(), 6, "a row for each new sentence");
    assert.match((await first.locator(".turbo-status").textContent()) ?? "", /^Answered in /);
    // A figure that answers the reader's own Run opens playing.
    const play = first.locator(".turbo-clock button.turbo-play");
    assert.equal(await play.textContent(), "Pause");
    assert.equal(await counter(first).textContent(), `Frame 1 of ${FRAMES}`);
    assert.equal(await scrubber(first).getAttribute("max"), String(FRAMES - 1));
    // It moves on by itself: a frame stays 3.2 s, or longer when its sentence needs it.
    assert.equal(await ticked(page, first, `Frame 1 of ${FRAMES}`, 20000), `Frame 2 of ${FRAMES}`);
    await play.click();
    assert.equal(await play.textContent(), "Play");
    const paused = (await counter(first).textContent()) ?? "";
    // Paused, it stays: longer than a frame passes and the clock reads the same.
    await page.waitForTimeout(4500);
    assert.equal(await counter(first).textContent(), paused);
    // Step and Back move one frame.
    const at = Number(/^Frame (\d+)/.exec(paused)?.[1]);
    await first.locator(".turbo-clock button.turbo-step").click();
    assert.equal(await counter(first).textContent(), `Frame ${at + 1} of ${FRAMES}`);
    await first.locator(".turbo-clock button.turbo-back").click();
    await first.locator(".turbo-clock button.turbo-back").click();
    assert.equal(await counter(first).textContent(), `Frame ${at - 1} of ${FRAMES}`);
    // The scrubber reaches any frame, and the narration follows: never empty, never the same twice running.
    const said: string[] = [];
    for (let n = 0; n < FRAMES; n++) {
      await seek(first, n);
      said.push(((await narration(first).textContent()) ?? "").trim());
    }
    said.forEach((s, n) => assert.notEqual(s, "", `frame ${n + 1} has no narration`));
    for (let n = 1; n < FRAMES; n++) assert.notEqual(said[n], said[n - 1], `frames ${n} and ${n + 1} say the same`);
    await seek(first, 4);
    assert.equal(await first.locator(".turbo-clock button.turbo-back").isDisabled(), false);
    assert.equal(await narration(first).textContent(), said[4]);
    // At the ends, Back and Step are off.
    await seek(first, 0);
    assert.equal(await first.locator(".turbo-clock button.turbo-back").isDisabled(), true);
    await seek(first, FRAMES - 1);
    assert.equal(await first.locator(".turbo-clock button.turbo-step").isDisabled(), true);
    assert.equal(await play.textContent(), "Play", "the scrubber stops the play");
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("with reduced motion the first block opens on its last frame with no Play, and its globe is coloured", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 1280, height: 900, reducedMotion: "reduce" }, errors);
    const { first } = await lesson(page, BASE);
    await run(first);
    assert.equal(await counter(first).textContent(), `Frame ${FRAMES} of ${FRAMES}`);
    assert.equal(await first.locator(".turbo-clock button.turbo-play").isVisible(), false);
    assert.equal(await first.locator(".turbo-clock button.turbo-step").isDisabled(), true);
    // The regions: some pixel well inside the ball has a colour, not a grey.
    const canvas = first.locator(".turbo-globe canvas");
    const colour = (): Promise<number> =>
      canvas.evaluate((c) => {
        const canvas = c as HTMLCanvasElement;
        const ctx = canvas.getContext("2d");
        if (!ctx || !canvas.width) return 0;
        const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
        // The ball's centre and radius in the drawing's units: 210 and 160 of 420.
        const unit = canvas.width / 420;
        let most = 0;
        for (let y = -0.75; y <= 0.75; y += 0.05) {
          for (let x = -0.75; x <= 0.75; x += 0.05) {
            if (x * x + y * y > 0.75 * 0.75) continue;
            const at = (Math.round((210 + 160 * y) * unit) * canvas.width + Math.round((210 + 160 * x) * unit)) * 4;
            const rgb = [data[at], data[at + 1], data[at + 2]];
            most = Math.max(most, Math.max(...rgb) - Math.min(...rgb));
          }
        }
        return most;
      });
    let spread = 0;
    for (let i = 0; i < 50 && spread <= 40; i++) {
      spread = await colour();
      if (spread <= 40) await page.waitForTimeout(100);
    }
    assert.ok(spread > 40, `the most a pixel inside the ball differs between its colour channels is ${spread}: the regions are grey`);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("the temperature changes only the probabilities, and the threshold takes labels away", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 1280, height: 900 }, errors);
    const { first } = await lesson(page, BASE);
    await run(first);
    const [heat, threshold] = [first.locator(".turbo-dials input[type=range]").nth(0), first.locator(".turbo-dials input[type=range]").nth(1)];
    assert.equal(await first.locator(".turbo-dials label").nth(0).locator("span").textContent(), "Temperature");
    assert.equal(await first.locator(".turbo-dials label").nth(1).locator("span").textContent(), "Threshold");
    const before = await columns(first);
    for (const place of ["0", "100", "70"]) {
      await heat.fill(place);
      const now = await columns(first);
      assert.notEqual(now.probabilities.join(" "), before.probabilities.join(" "), `the temperature at place ${place} changed no probability`);
      assert.deepEqual(now.labels, before.labels, `the temperature at place ${place} changed a label`);
    }
    assert.equal(await first.locator(".turbo-dials output").nth(0).textContent(), "0.25");
    assert.equal(await first.locator("table.turbo-verdicts th[scope=col]").last().textContent(), "probability at T = 0.25");
    // A row with no label says so in its label cell.
    // The threshold's top is 0.6. The tiny test models give cosines above it, so here a row keeps its label
    // exactly when its best cosine reaches the threshold; on the real model no row does (learn-centroids-numbers.test.ts).
    const most = (await threshold.getAttribute("max")) ?? "";
    assert.equal(most, "0.6");
    await threshold.fill(most);
    assert.equal(await first.locator(".turbo-dials output").nth(1).textContent(), "0.60");
    const top = await verdicts(first);
    assert.deepEqual(top.map((r) => r.label === "no label"), top.map((r) => Math.max(...r.cosines.map(Number)) < 0.6), "at the threshold's top a row has no label exactly when its best cosine is below 0.6");
    assert.equal(await first.locator("table.turbo-verdicts td.verdict .turbo-under").count(), top.filter((r) => r.label === "no label").length);
    await threshold.fill("0");
    assert.equal(await first.locator("table.turbo-verdicts td.verdict .turbo-under").count(), 0, "at a threshold of 0 every row has a label");
    assert.equal(await first.locator(".turbo-dials output").nth(1).textContent(), "0.00");
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

// The counter changes at once. A new dot joins the globe on the first
// animation frame with positive elapsed time, even after a seek.
async function showNewSentences(first: Locator): Promise<void> {
  await seek(first, FRAMES - 1);
  const rows = await first.locator("table.turbo-verdicts tr:has(td)").count();
  await first.locator('.turbo-globe svg g.dot[aria-label^="Text "]').nth(rows - 1).waitFor({ state: "attached" });
}

test("pointing at a row lights its dot, a dot reached with Tab reads its sentence, and the globe turns by drag and by keys", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 1280, height: 900 }, errors);
    const { first } = await lesson(page, BASE);
    await run(first);
    // On the last frame every new sentence has its dot.
    await showNewSentences(first);
    const pointed = first.locator(".turbo-stage .turbo-pointed");
    // Where Run was pressed the mouse may have a row under it once the page has scrolled.
    await page.mouse.move(1, 1);
    const idle = (await pointed.textContent()) ?? "";
    const rows = first.locator("table.turbo-verdicts tr:has(td)");
    const text = (await verdicts(first))[1].text;
    await rows.nth(1).hover();
    const lit = first.locator(".turbo-globe svg g.dot.lit");
    assert.equal(await lit.count(), 1);
    assert.equal(await rows.nth(1).getAttribute("class"), "lit");
    const reads = (await pointed.textContent()) ?? "";
    assert.ok(reads.startsWith(`Text 2: "${text}"`), reads);
    assert.equal(await lit.getAttribute("aria-label"), reads, "the lit dot is the row's");
    // Leaving the row puts the line back.
    await page.mouse.move(2, 2);
    assert.equal(await pointed.textContent(), idle);
    assert.equal(await first.locator(".turbo-globe svg g.dot.lit").count(), 0);
    // Tab from the globe walks its marks, the three centroids first and then the dots: each lights and reads as it is reached.
    const ball = first.locator(".turbo-globe");
    await ball.focus();
    const reached: string[] = [];
    for (let i = 0; i < 5 && !reached.some((r) => r.startsWith("An example of ")); i++) {
      await page.keyboard.press("Tab");
      const focused = first.locator(".turbo-globe svg g:focus");
      assert.equal(await focused.count(), 1, `Tab ${i + 1} from the globe reaches no mark of it`);
      assert.match((await focused.getAttribute("class")) ?? "", /^(dot|pin) lit$/);
      const label = (await focused.getAttribute("aria-label")) ?? "";
      assert.equal(await pointed.textContent(), label);
      reached.push(label);
    }
    assert.match(reached[0], /^The \S+ centroid: the average of 4 examples/);
    assert.match(reached[reached.length - 1], /^An example of \S+: "/, `Tab reached no dot: ${reached.join(" | ")}`);
    await ball.focus();
    // Dragging the globe moves its marks.
    const from = await still(first);
    const box = await ball.boundingBox();
    if (!box) throw new Error("the globe has no box");
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width / 2 + 80, box.y + box.height / 2 + 30, { steps: 8 });
    await page.mouse.up();
    const dragged = await marks(first);
    assert.notEqual(dragged.join("|"), from.join("|"), "dragging the globe moved no dot");
    // So do the arrow keys, when the globe itself has the focus.
    await ball.focus();
    await page.keyboard.press("ArrowLeft");
    const keyed = await marks(first);
    assert.notEqual(keyed.join("|"), dragged.join("|"), "an arrow key on the globe moved no dot");
    await page.keyboard.press("ArrowUp");
    assert.notEqual((await marks(first)).join("|"), keyed.join("|"));
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("the circle figure's sentence follows its points, from the lesson's four angles to all the way round and back", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 1280, height: 900 }, errors);
    const { circle } = await lesson(page, BASE);
    const says = circle.locator(".turbo-stage > p.turbo-says");
    const button = (name: string): Locator => circle.locator(".turbo-circle-buttons button", { hasText: name });
    const handles = circle.locator("svg g.handle");
    const table = async (): Promise<string[][]> =>
      circle.locator("table.turbo-circle-table tbody tr").evaluateAll((rows) => rows.map((r) => [...r.children].map((c) => c.textContent ?? "")));
    // The sentence changes while the points travel, so what is returned is the text that was found and not the one a moment later.
    const saying = async (part: string): Promise<string> => {
      const found = await page.waitForFunction(
        ([e, p]) => {
          const text = (e as Element).textContent ?? "";
          return text.includes(p as string) ? text : "";
        },
        [await says.elementHandle(), part] as const,
        { timeout: 15000 },
      );
      return (await found.jsonValue()) as string;
    };
    // The lesson's own four angles: the sea examples' length and their mean cosine, as the lesson says.
    assert.deepEqual((await circle.getAttribute("data-set-angle"))?.split("\n"), ["10", "60", "90", "145"]);
    const own = (await says.textContent()) ?? "";
    assert.match(own, /^The average of 4 points has length 0\.674\. The points' cosines to each other average 0\.273\./);
    assert.ok(LESSON_TEXT.includes("| sea | 4 | 0.273 | 0.674 |"), "the lesson's sea row is the circle's");
    assert.deepEqual((await table()).slice(0, 4).map((r) => r[1]), ["10\u00b0", "60\u00b0", "90\u00b0", "145\u00b0"]);
    assert.equal(await button("The lesson's own").isVisible(), false);
    // An arrow key on a focused handle moves that point and its slider value.
    await handles.nth(0).focus();
    await page.keyboard.press("ArrowRight");
    assert.equal(await handles.nth(0).getAttribute("aria-valuenow"), "15");
    assert.equal((await table())[0][1], "15\u00b0");
    assert.notEqual(await says.textContent(), own);
    assert.equal(await button("The lesson's own").isVisible(), true);
    await button("The lesson's own").click();
    await button("The lesson's own").waitFor({ state: "hidden" });
    // The points travel back, and the sentence follows them: wait for it to arrive.
    assert.equal(await saying("has length 0.674. The points' cosines to each other average 0.273."), own);
    assert.equal(await handles.nth(0).getAttribute("aria-valuenow"), "10");
    // All the way round: the points cancel, and there is no centroid.
    await button("All the way round").click();
    assert.match(await saying("length 0.000,"), /^The points cancel: their average has length 0\.000, too short to have a direction\./);
    const none = (await table()).find((r) => r[0] === "centroid");
    assert.deepEqual(none, ["centroid", "none: no direction"]);
    assert.equal(await circle.locator("svg g.centroid").isVisible(), false);
    assert.ok(LESSON_TEXT.includes("**All the way round**"));
    // Close together: the points agree, and the average almost reaches the circle.
    await button("Close together").click();
    assert.match(await saying("length 0.981"), /^The average of 4 points has length 0\.981\./);
    assert.ok(LESSON_TEXT.includes("so the average has length\n0.981"), "the lesson says 0.981 for Close together");
    // Add stops at the most points the figure allows, Remove at one.
    for (let n = 5; await button("Add a point").isEnabled(); n++) {
      await button("Add a point").click();
      await page.waitForFunction(([c, want]) => document.querySelectorAll(c as string).length === want, ["figure[data-turbo-name=centroid-circle] svg g.handle", n] as const);
    }
    assert.equal(await handles.count(), 8);
    for (let n = 7; await button("Remove a point").isEnabled(); n--) {
      await button("Remove a point").click();
      assert.equal(await handles.count(), n);
    }
    assert.equal(await handles.count(), 1);
    assert.equal(await says.textContent(), "One point is its own average: length 1.");
    // The lesson's own brings the four angles back.
    await button("The lesson's own").click();
    await button("The lesson's own").waitFor({ state: "hidden" });
    // The points travel back, and the sentence follows them: wait for it to arrive.
    assert.equal(await saying("has length 0.674. The points' cosines to each other average 0.273."), own);
    assert.deepEqual((await table()).slice(0, 4).map((r) => r[1]), ["10\u00b0", "60\u00b0", "90\u00b0", "145\u00b0"]);
    assert.equal(await button("The lesson's own").isVisible(), false);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("the k-means block plays a seed the reader types, refuses one that is not whole, sets the clusters and compares 50 seeds", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 1280, height: 900 }, errors);
    const { kmeans } = await lesson(page, BASE);
    await run(kmeans);
    const caption = kmeans.locator("table.turbo-cells caption");
    assert.match((await caption.textContent()) ?? "", /^Seed 4: /);
    // It plays.
    assert.equal(await kmeans.locator(".turbo-clock button.turbo-play").textContent(), "Pause");
    const frames = Number(await scrubber(kmeans).getAttribute("max")) + 1;
    assert.equal(await ticked(page, kmeans, `Frame 1 of ${frames}`, 20000), `Frame 2 of ${frames}`);
    const [seed, clusters] = [kmeans.locator(".turbo-seed-row input[type=number]").nth(0), kmeans.locator(".turbo-seed-row input[type=number]").nth(1)];
    const play = kmeans.locator("button.turbo-seed-run");
    const bad = kmeans.locator(".turbo-seed-row .turbo-error");
    // A seed typed and played: the table names it, and the new run plays from its start.
    await seed.fill("7");
    await play.click();
    assert.match((await caption.textContent()) ?? "", /^Seed 7: /);
    assert.equal(await bad.textContent(), "");
    assert.match((await counter(kmeans).textContent()) ?? "", /^Frame 1 of \d+$/);
    assert.equal(await kmeans.locator(".turbo-clock button.turbo-play").textContent(), "Pause");
    // A seed that is not a whole number is refused beside the box, and nothing plays.
    await seed.fill("2.5");
    await play.click();
    assert.equal(await bad.textContent(), " A seed is a whole number, 0 or more.");
    assert.match((await caption.textContent()) ?? "", /^Seed 7: /);
    // Two clusters: a key of two.
    await seed.fill("7");
    await clusters.fill("2");
    await play.click();
    assert.equal(await bad.textContent(), "");
    const key = await kmeans.locator(".turbo-legend span").allTextContents();
    assert.deepEqual(key.filter((k) => k.startsWith("cell_")), ["cell_0", "cell_1"]);
    assert.match((await caption.textContent()) ?? "", /^Seed 7: clusters of \d+ and \d+, mean cosine /);
    // Fifty seeds side by side.
    await kmeans.locator("button.turbo-seed-many").click();
    const bars = kmeans.locator(".turbo-seed-bars button.turbo-seed");
    await bars.first().waitFor();
    assert.equal(await bars.count(), 50);
    assert.ok((await kmeans.locator(".turbo-seed-bars button.turbo-seed.best").count()) >= 1, "a bar is marked best");
    assert.equal(await kmeans.locator(".turbo-seed-bars button.turbo-seed.now").count(), 1);
    assert.match((await kmeans.locator(".turbo-seed-bars button.turbo-seed.now").getAttribute("aria-label")) ?? "", /^Seed 7: /);
    assert.match((await kmeans.locator(".turbo-seeds p.turbo-note").textContent()) ?? "", /^Of the 50 seeds, \d+ reach(es)? the best mean cosine, \d\.\d{3}: seeds? .*\. The lowest is -?\d\.\d{3}\./);
    // Pressing a bar plays its seed.
    await bars.nth(11).click();
    assert.match((await caption.textContent()) ?? "", /^Seed 12: /);
    assert.equal(await seed.inputValue(), "12");
    assert.match((await kmeans.locator(".turbo-seed-bars button.turbo-seed.now").getAttribute("aria-label")) ?? "", /^Seed 12: /);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("a row chosen before its dot arrives stays lit as the dot comes in", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 1280, height: 900 }, errors);
    const { first } = await lesson(page, BASE);
    await run(first);
    await page.mouse.move(1, 1);
    // Stop on the regions, then take the step that adds the first new sentence.
    await seek(first, 5);
    await still(first);
    const advance = await byHand(first);
    await first.locator("div.turbo-scroll:has(> table.turbo-verdicts)").focus();
    await page.keyboard.press("ArrowDown");
    const dot = first.locator('.turbo-globe svg g.dot[aria-label^="Text 1:"]');
    const row = first.locator("table.turbo-verdicts tr:has(td)").first();
    const line = first.locator(".turbo-stage .turbo-pointed");
    const reads = (await line.textContent()) ?? "";
    assert.ok(reads.startsWith('Text 1: "'));
    assert.equal(await row.getAttribute("class"), "lit");
    assert.equal(await dot.count(), 0);
    await advance(32);
    assert.equal(await dot.getAttribute("aria-label"), reads);
    assert.equal(await first.locator(".turbo-globe svg g.dot.lit").count(), 1);
    assert.ok(await dot.evaluate((g) => g.classList.contains("lit")));
    assert.equal(await row.getAttribute("class"), "lit");
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("the table of new sentences and the table of clusters are each one Tab stop whose arrow keys walk the rows, lighting each row's dot", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 1280, height: 900 }, errors);
    const { first, kmeans } = await lesson(page, BASE);
    await run(first);
    await showNewSentences(first);
    const box = first.locator("div.turbo-scroll:has(> table.turbo-verdicts)");
    await oneTableStop(page, box, "new sentences");
    const line = first.locator(".turbo-stage .turbo-pointed");
    // Where Run was pressed the mouse may have a row under it once the page has scrolled.
    await page.mouse.move(1, 1);
    const idle = (await line.textContent()) ?? "";
    const texts = (await verdicts(first)).map((v) => v.text);
    const rows = first.locator("table.turbo-verdicts tr:has(td)");
    const lit = first.locator(".turbo-globe svg g.dot.lit");
    const walked = async (i: number): Promise<void> => {
      const reads = (await line.textContent()) ?? "";
      assert.ok(reads.startsWith(`Text ${i + 1}: "${texts[i]}"`), `row ${i + 1} walked to, the line reads: ${reads}`);
      assert.equal(await lit.count(), 1);
      assert.equal(await lit.getAttribute("aria-label"), reads, "the lit dot is the row's");
      assert.deepEqual(await rows.evaluateAll((rs) => rs.flatMap((r, k) => (r.classList.contains("lit") ? [k] : []))), [i]);
    };
    await box.focus();
    await page.keyboard.press("ArrowDown");
    await walked(0);
    await page.keyboard.press("ArrowDown");
    await walked(1);
    await page.keyboard.press("End");
    await walked(texts.length - 1);
    await page.keyboard.press("Home");
    await walked(0);
    await page.keyboard.press("Escape");
    assert.equal(await line.textContent(), idle, "Escape lets go");
    assert.equal(await lit.count(), 0);
    assert.equal(await rows.locator(".lit").count(), 0);

    // The clusters of a seed: walked in the table's order, each row lighting its sentence's dot; another seed's table is walked afresh.
    await run(kmeans);
    const kline = kmeans.locator(".turbo-stage .turbo-pointed");
    const klit = kmeans.locator(".turbo-globe svg g.dot.lit");
    for (const seed of ["4", "9"]) {
      if (seed !== "4") {
        await kmeans.locator(".turbo-seed-row input[type=number]").nth(0).fill(seed);
        await kmeans.locator("button.turbo-seed-run").click();
      }
      assert.match((await kmeans.locator("table.turbo-cells caption").textContent()) ?? "", new RegExp(`^Seed ${seed}: `));
      await seek(kmeans, Number(await scrubber(kmeans).getAttribute("max")));
      await page.mouse.move(1, 1);
      const kbox = kmeans.locator("div.turbo-scroll:has(> table.turbo-cells)");
      assert.equal(await kbox.count(), 1, "one table of clusters");
      await oneTableStop(page, kbox, `seed ${seed}'s clusters`);
      const cells = await kmeans.locator("table.turbo-cells tr:has(td)").evaluateAll((rs) => rs.map((r) => [...r.children].map((c) => c.textContent ?? "")));
      const kwalked = async (i: number): Promise<void> => {
        const [cell, cosine, sentence] = cells[i];
        const reads = (await kline.textContent()) ?? "";
        assert.ok(reads.includes(sentence) && reads.endsWith(` In ${cell}, cosine ${cosine} to its centroid.`), `seed ${seed}, row ${i + 1} (${cells[i].join(" | ")}) walked to, the line reads: ${reads}`);
        assert.equal(await klit.count(), 1);
        assert.equal(await klit.getAttribute("aria-label"), reads);
      };
      await kbox.focus();
      await page.keyboard.press("ArrowDown");
      await kwalked(0);
      await page.keyboard.press("ArrowDown");
      await kwalked(1);
      await page.keyboard.press("End");
      await kwalked(cells.length - 1);
      await page.keyboard.press("Home");
      await kwalked(0);
      await page.keyboard.press("Escape");
      assert.equal(await klit.count(), 0, "Escape lets go");
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

for (const [name, width, height] of [["desktop", 1280, 900], ["phone", 390, 844]] as [string, number, number][]) {
  for (const scheme of ["light", "dark"] as const) {
    test(`the centroids lesson does not scroll sideways after every block has run (${name}, ${scheme})`, async () => {
      const browser = await chromium.launch();
      try {
        const errors: string[] = [];
        const page = await open(browser, { width, height, colorScheme: scheme, reducedMotion: "reduce" }, errors);
        const { first, circle, kmeans } = await lesson(page, BASE);
        await run(first);
        await run(kmeans);
        await kmeans.locator("button.turbo-seed-many").click();
        await kmeans.locator(".turbo-seed-bars button.turbo-seed").first().waitFor();
        await first.locator("details.turbo-more summary").click();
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
        if (SHOTS) {
          for (const [part, block] of [["globe", first], ["circle", circle], ["kmeans", kmeans]] as [string, Locator][]) {
            await block.screenshot({ path: `${SHOTS}/learn-centroids-${part}-${name}-${scheme}.png` });
          }
        }
        assert.deepEqual(errors, []);
      } finally {
        await browser.close();
      }
    });
  }
}

test("at a desktop's width no table of the first block scrolls, and on a phone a caption stays in view while its table does", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 1280, height: 900 }, errors);
    const { first } = await lesson(page, BASE);
    await run(first);
    const boxes = first.locator("div.turbo-scroll:has(> table > caption)");
    // The third table is in a fold that opens on a click.
    await first.locator("details.turbo-more summary").click();
    assert.equal(await boxes.count(), 3);
    const over = await boxes.evaluateAll((bs) => bs.map((b) => b.scrollWidth - b.clientWidth));
    assert.ok(over.every((px) => px <= 1), `the tables are ${over.join(", ")} px wider than their boxes`);
    await page.setViewportSize({ width: 390, height: 800 });
    for (const name of await boxes.evaluateAll((bs) => bs.map((b) => b.getAttribute("aria-label") ?? ""))) {
      const box = first.locator(`div.turbo-scroll[aria-label="${name}"]`);
      for (const end of [0, 9999]) {
        const [left, right] = await box.evaluate((b, end) => {
          b.scrollLeft = end;
          const words = document.createRange();
          words.selectNodeContents(b.querySelector("caption")!);
          const [w, r] = [[...words.getClientRects()], b.getBoundingClientRect()];
          return [Math.min(...w.map((x) => x.left)) - r.left, r.right - Math.max(...w.map((x) => x.right))];
        }, end);
        assert.ok(left >= -1 && right >= -1, `"${name}" scrolled ${end ? "to its end" : "to its start"}: its caption starts ${left} px and ends ${right} px inside its box`);
      }
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("with scripts off the centroids lesson reads the same, and each block shows its picture and its caption", async () => {
  const browser = await chromium.launch();
  try {
    const context = await browser.newContext({ javaScriptEnabled: false });
    const page = await context.newPage();
    await page.goto(`${BASE}${LESSON}`);
    assert.equal(await page.locator("article.lesson h1").textContent(), "Centroids");
    const headings = LESSON_TEXT.split("\n").filter((l) => l.startsWith("## ")).map((l) => l.slice(3));
    assert.deepEqual(await page.locator("article.lesson h2").allTextContents(), headings);
    assert.equal(await page.locator(".turbo-live").count(), 0);
    const blocks = page.locator("figure.turbo-block");
    assert.equal(await blocks.count(), 4);
    const captions = [...LESSON_TEXT.matchAll(/^caption: (.*)$/gm)].map((m) => m[1]);
    assert.equal(captions.length, 4);
    for (let i = 0; i < 4; i++) {
      const block = blocks.nth(i);
      const img = block.locator(".turbo-fallback img");
      await img.waitFor();
      await page.waitForFunction((e) => (e as HTMLImageElement).complete, await img.elementHandle());
      assert.ok(await img.evaluate((e) => (e as HTMLImageElement).naturalWidth > 0), `block ${i + 1}'s picture did not load: ${await img.getAttribute("src")}`);
      assert.equal(await img.isVisible(), true);
      assert.equal(await img.getAttribute("alt"), captions[i]);
      const caption = block.locator(":scope > figcaption");
      assert.equal(((await caption.textContent()) ?? "").trim(), captions[i]);
      assert.equal(await caption.isVisible(), true);
    }
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth), true);
  } finally {
    await browser.close();
  }
});
