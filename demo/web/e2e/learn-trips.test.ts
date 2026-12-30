// The lesson "Precision tiers and GPU acceleration" in a real browser,
// its two `run trips` blocks, whose picture has a train for each copy
// and a dot for each round trip: which calls a run makes and which of
// them it counts, what the frames show, where the trains are on their
// way, and what a reader can point at. The page's clock stands still
// but for the milliseconds that a test gives each answer
// (copies-page.ts). learn-tiers.test.ts has the lesson's other two
// blocks and how the lesson opens.

import assert from "node:assert/strict";
import { test } from "node:test";
import type { Locator } from "playwright";
import { byHand, DESK, FAST, int8, LESSON, lessonWith, MODEL, PHONE, picture, read, reading, rowsOf, tableBox, TAGGERS, withGpu, type Answer } from "./copies-page.js";
import { clockButton, counter, htmlTable, litRows, narration, narrations, notePresses, oneTableStop, options, press, restingPointer, run, seek, shownCommand, status, tabStops, widths } from "./lesson-page.js";

const IDLE = "Point at a dot to see its round, or at a train to see all of its round trips.";
const TEXT = (LESSON.runs[1].lines.get("text") ?? [])[0];

/** The round trips of the lesson's two copies in a run of twenty rounds: the second is back first in 9 of them, and both once take 9 ms, longer than the scale is. */
const FIRST = [2, 1.5, 1.8, 2.2, 1.9, 2.1, 1.7, 2.4, 1.6, 2.3, 9, 1.4, 2, 2.6, 1.2, 1.3, 2.5, 1.1, 2.7, 3];
const SECOND = [1, 1.7, 2.1, 2, 2.2, 1.8, 1.8, 2.5, 1.5, 2.6, 2.4, 1.6, 9, 2.3, 1.4, 1.2, 2.9, 1.3, 1, 2.8];
/** The first call of each copy is the one that is not counted: here it takes half a second. */
const trip = (name: string, n: number): Answer => ({ ms: n === 0 ? 500 : (name === MODEL ? FIRST : SECOND)[n - 1] });
const withTrips = lessonWith(trip);

const row = (block: Locator, copy: number): Locator => picture(block).locator(`.tr-row[data-copy="${copy}"]`);
/** Where each dot of a copy's row stands along the scale, in percent, and whether it can be seen. */
const dots = (block: Locator, copy: number): Promise<{ at: number[]; seen: number }> =>
  row(block, copy).locator(".tr-dot").evaluateAll((all) => ({ at: all.map((d) => parseFloat((d as HTMLElement).style.left)), seen: all.filter((d) => getComputedStyle(d).visibility === "visible" && getComputedStyle(d).opacity !== "0").length }));
/** The ends of the lanes: the round and the time that each train shows, or nothing while they are hidden. */
const clocks = (block: Locator): Promise<string[]> =>
  picture(block).locator(".tr-lane").evaluateAll((all) =>
    all.flatMap((l) => {
      const [round, clock] = [l.querySelector(".tr-round"), l.querySelector(".tr-clock")];
      const seen = [round, clock].map((e) => e !== null && getComputedStyle(e).visibility === "visible");
      if (seen[0] !== seen[1]) throw new Error("a round without its time, or a time without its round");
      return seen[0] ? [`${round?.textContent}: ${clock?.textContent}`] : [];
    }),
  );
/** How far each train is from the browser, as a share of its way, which way it faces, and what it carries. */
const trains = (block: Locator): Promise<{ at: number; back: boolean; carries: string[] }[]> =>
  picture(block).locator(".tr-track").evaluateAll((all) =>
    all.map((t) => {
      const move = (t.querySelector(".tr-car") as HTMLElement).style.transform;
      const carries = ["letter", "vector"].filter((load) => getComputedStyle(t.querySelector(`.tr-${load}`) as Element).visibility === "visible");
      return { at: Number(/translateX\((-?[\d.]+)px\)/.exec(move)?.[1]) / t.clientWidth, back: move.includes("scaleX(-1)"), carries };
    }),
  );
/** What the squares of a comparison say of each round: whether the copy was back before the first one. */
const flags = (block: Locator): Promise<string[]> => picture(block).locator(".tr-flags").evaluateAll((all) => all.map((f) => [...f.querySelectorAll(".tr-flag")].map((c) => (c.classList.contains("yes") ? "+" : c.classList.contains("no") ? "-" : "=")).join("")));
const stage = (block: Locator): Promise<string | null> => picture(block).getAttribute("data-stage");

test("a run warms each copy up with a call that is not counted, and every round starts with the next copy", async () => {
  await withTrips(DESK, async (_page, { trips, gpuTrips }, called) => {
    await run(trips);
    const names = called.map(([name]) => name);
    const rounds = Array.from({ length: 20 }, (_, r) => (r % 2 ? [FAST, MODEL] : [MODEL, FAST]));
    assert.deepEqual(names, [MODEL, FAST, ...rounds.flat()]);
    assert.ok(called.every(([, texts]) => texts.length === 1 && texts[0] === TEXT), "every call has the one sentence");
    assert.deepEqual(await tableBox(trips).locator("thead th").allTextContents(), ["copy", "median", "shortest", "longest", `back before ${MODEL}`]);
    // The warm-up took 500 ms, and no time in the table is near that.
    assert.deepEqual(await htmlTable(tableBox(trips).locator("table")), [
      [MODEL, "2.0 ms", "1.1 ms", "9.0 ms", ""],
      [FAST, "1.9 ms", "1.0 ms", "9.0 ms", "9 of 20"],
    ]);
    // The time of the run is that of every call, the two that are not counted too, and is not called a round trip.
    const all = [500, ...FIRST, 500, ...SECOND].reduce((sum, ms) => sum + ms, 0);
    assert.equal(await status(trips).textContent(), `42 inference calls completed in 42 attempts (0 retries). Wall time in this browser was ${(all / 1000).toFixed(1)} s.`);
    const command = await shownCommand(trips);
    assert.ok(command.startsWith("cargo run -p turbo-manual-examples --example trips -- "), command);
    assert.deepEqual(options(command.split(" -- ")[1]), [["models", `${MODEL}, ${FAST}`], ["text", TEXT], ["rounds", "20"]]);
    // Three copies take turns in the same way.
    await run(gpuTrips);
    assert.deepEqual(called.slice(names.length, names.length + 12).map(([name]) => TAGGERS.indexOf(name)), [0, 1, 2, 0, 1, 2, 1, 2, 0, 2, 0, 1]);
    assert.equal(called.length - names.length, 3 + 3 * 20);
  }, (name, n) => (TAGGERS.includes(name) ? { ms: 5 } : trip(name, n)), withGpu);
});

test("a call that a busy server refuses is asked again, and its time and the pause are not counted", async () => {
  await withTrips(DESK, async (_page, { trips }, called) => {
    await run(trips);
    assert.deepEqual(called.slice(0, 5).map(([name]) => name), [MODEL, FAST, MODEL, MODEL, FAST], "the refused call is made again before the next copy's");
    assert.equal(called.length, 2 + 40 + 1);
    assert.equal(await status(trips).textContent(), "42 inference calls completed in 43 attempts (1 retry). Wall time in this browser was 1.1 s.");
    const [first] = await htmlTable(tableBox(trips).locator("table"));
    assert.deepEqual(first, [MODEL, "2.0 ms", "2.0 ms", "2.0 ms", ""]);
  }, (name, n) => (name === MODEL && n === 1 ? { busy: true, ms: 70 } : { ms: n ? 2 : 500 }), int8, /status of 503/);
});

test("a busy model can recover, run out of attempts or be stopped during a pause, with fresh counts on the next Run", async () => {
  let busy = 2;
  await withTrips(DESK, async (page, { trips }, called) => {
    await run(trips);
    assert.match((await status(trips).textContent()) ?? "", /^42 inference calls completed in 44 attempts \(2 retries\)/);
    assert.equal(called.length, 44);
    busy = Infinity;
    await press(trips);
    assert.match((await status(trips).textContent()) ?? "", /1 inference call completed in 9 attempts \(7 retries\)/);
    assert.match(await trips.locator(".turbo-answer").innerText(), /TURBO_E_BUSY/);
    assert.equal(called.length, 53);
    // Cancel while the client is waiting to try again. Freeze the first retry until Stop.
    await page.evaluate(() => {
      const timer = window.setTimeout.bind(window);
      window.setTimeout = ((fn: TimerHandler, ms?: number, ...args: unknown[]) => {
        if (ms === 60) {
          document.body.dataset.waitingForRetry = "yes";
          window.setTimeout = timer;
          return timer(fn, 60_000, ...args);
        }
        return timer(fn, ms, ...args);
      }) as typeof setTimeout;
    });
    await trips.locator("button.turbo-run").click();
    await page.waitForFunction(() => document.body.dataset.waitingForRetry === "yes");
    await trips.locator("button.turbo-stop").click();
    await trips.locator(".turbo-status").filter({ hasText: "Stopped." }).waitFor();
    assert.match((await status(trips).textContent()) ?? "", /^Stopped. 1 inference call completed in 2 attempts \(0 retries\)/);
    assert.equal(called.length, 55);
    busy = 0;
    await run(trips);
    assert.match((await status(trips).textContent()) ?? "", /^42 inference calls completed in 42 attempts \(0 retries\)/);
    assert.equal(called.length, 97);
  }, (name) => (name === FAST && busy-- > 0 ? { busy: true } : { ms: 2 }), int8, /status of 503/);
});

test("the frames show the first round, then all of them on one scale, the medians, and who was back first", async () => {
  await withTrips(DESK, async (_page, { trips }) => {
    await run(trips);
    assert.equal(await counter(trips).textContent(), "Frame 5 of 5", "reduced motion opens on the last frame");
    assert.deepEqual(await narrations(trips), [
      "A train is one call: it takes the sentence to the server and brings the vector back.",
      `Round 1, slowed down about 1,300 times: ${MODEL} is back after 2.0 ms and ${FAST} after 1.0 ms.`,
      "Then 19 more rounds. Each round trip is a dot, and the further right it is, the longer the trip took.",
      "The bar marks the median. Sort the times and take the middle one, or average the middle pair.",
      `${FAST} was back before ${MODEL} in 9 of 20 rounds, the filled squares. A tossed coin can do that too, so these round trips don't tell the two copies apart.`,
    ]);
    // The scale ends at 5 ms, two and a half medians, and a trip of 9 ms is drawn at its end with the time beside it.
    assert.deepEqual(await picture(trips).locator(".tr-tick").allTextContents(), ["0", "1", "2", "3", "4", "5"]);
    for (const [copy, ms] of [FIRST, SECOND].entries()) {
      const { at } = await dots(trips, copy);
      for (const [r, x] of at.entries()) assert.ok(Math.abs(x - Math.min(100, ms[r] * 20)) < 0.01, `the dot of round ${r + 1} of copy ${copy + 1} stands at ${x}% for ${ms[r]} ms`);
      assert.equal(await row(trips, copy).locator(".tr-beyond").textContent(), "9.0 ms");
      assert.equal(await row(trips, copy).locator(".tr-late").count(), 1);
    }
    assert.deepEqual(await flags(trips), [FIRST.map((ms, r) => (SECOND[r] < ms ? "+" : "-")).join("")]);
    // Each bar stands at the middle of its twenty trips, 2.0 ms and 1.9 ms, as a share of the scale.
    const bars = await picture(trips).locator(".tr-row[data-copy]").evaluateAll((all) =>
      all.map((r) => {
        const [plot, bar] = [".tr-plot", ".tr-median"].map((what) => (r.querySelector(what) as Element).getBoundingClientRect());
        return [Math.round((1000 * (bar.left + bar.width / 2 - plot.left)) / plot.width) / 1000, r.querySelector(".tr-mid")?.textContent];
      }),
    );
    assert.deepEqual(bars, [[0.4, "median2.0 ms"], [0.38, "median1.9 ms"]]);
    const sizes = new Set<string>();
    const want: [stage: string, seen: number, clock: string[], medians: boolean, won: boolean][] = [
      ["start", 0, [], false, false],
      ["race", 1, ["round 1: 2.0 ms", "round 1: 1.0 ms"], false, false],
      ["rest", 20, ["round 20: 3.0 ms", "round 20: 2.8 ms"], false, false],
      // Beside the medians the time of the last round would look like a copy's result.
      ["median", 20, [], true, false],
      ["versus", 20, [], true, true],
    ];
    const visible = (what: string): Promise<boolean> => picture(trips).locator(what).first().evaluate((e) => getComputedStyle(e).visibility === "visible" && getComputedStyle(e).opacity !== "0");
    for (const [f, [at, seen, clock, medians, won]] of want.entries()) {
      await seek(trips, f);
      assert.equal(await stage(trips), at);
      for (const copy of [0, 1]) assert.equal((await dots(trips, copy)).seen, seen, `the dots of copy ${copy + 1} in frame ${f + 1}`);
      assert.deepEqual(await clocks(trips), clock, `the times beside the trains in frame ${f + 1}`);
      assert.deepEqual([await visible(".tr-median"), await visible(".tr-flags")], [medians, won], `the medians and the squares in frame ${f + 1}`);
      assert.deepEqual((await trains(trips)).map((t) => t.at), [0, 0], "between two moves every train is at the browser");
      const box = await picture(trips).boundingBox();
      sizes.add(`${box?.width} by ${box?.height}`);
    }
    assert.equal(sizes.size, 1, `the picture keeps its size: ${[...sizes].join(", ")}`);
  });
});

test("the page calls it a difference from 15 of 20 rounds on, and says when two trips took the same time", async () => {
  LESSON.says("With 20 rounds and no ties the page calls it a difference when one copy wins at least 15.");
  const [sure, coin] = ["A tossed coin hardly ever does that.", "A tossed coin can do that too, so these round trips don't tell the two copies apart."];
  /** In how many rounds the second copy is back first, in how many at the same time, and what the last frame says of it. */
  const runs: [before: number, same: number, says: string][] = [
    [15, 0, `${FAST} was back before ${MODEL} in 15 of 20 rounds, the filled squares. ${sure}`],
    [14, 0, `${FAST} was back before ${MODEL} in 14 of 20 rounds, the filled squares. ${coin}`],
    [5, 0, `${FAST} was back after ${MODEL} in 15 of 20 rounds, the empty squares. ${sure}`],
    [20, 0, `${FAST} was back before ${MODEL} in all 20 rounds. ${sure}`],
    [9, 1, `${FAST} was back before ${MODEL} in 9 of 20 rounds, the filled squares, and in one they took the same time. The sign test counts 19 rounds. ${coin}`],
    [6, 14, `${FAST} was back before ${MODEL} in 6 of 20 rounds, the filled squares, and in 14 they took the same time. The sign test counts 6 rounds. ${sure}`],
    [0, 20, `${FAST} and ${MODEL} took the same time in all 20 rounds, as far as this browser's clock can tell. No round had a winner.`],
  ];
  let [before, same] = [0, 0];
  await withTrips(DESK, async (_page, { trips }) => {
    for (const [b, s, says] of runs) {
      [before, same] = [b, s];
      await run(trips);
      await seek(trips, 4);
      assert.equal(await narration(trips).textContent(), says);
    }
  }, (name, n) => {
    // A run is 21 calls to each copy, and the first of them is not counted.
    const round = n % 21;
    return { ms: name === MODEL ? 2 : round <= before ? 1 : round <= before + same ? 2 : 3 };
  });
});

for (const other of [0, 2]) {
  test(`a clock reading zero on the first trip leaves that train home while the other takes ${other} ms`, async () => {
    await withTrips({ ...DESK, reducedMotion: "no-preference" }, async (_page, { trips }) => {
      await run(trips);
      if ((await clockButton(trips, "play").textContent()) === "Pause") await clockButton(trips, "play").click();
      await seek(trips, 0);
      const to = await byHand(trips);
      await to(650);
      assert.equal(await stage(trips), "race");
      const now = await trains(trips);
      assert.deepEqual(now.map((t) => t.back), [true, other === 0]);
      assert.deepEqual(now.map((t) => Math.round(t.at * 100)), [0, other === 0 ? 0 : 50]);
      await to(3200);
      assert.ok((await trains(trips)).every((t) => t.at === 0 && t.back));
      assert.ok(!/NaN|Infinity/.test(await picture(trips).innerHTML()));
    }, (name) => ({ ms: name === MODEL ? 0 : other }));
  });
}

for (const [name, size] of [["at a desk", DESK], ["on a phone", PHONE]] as const) {
  test(`in the first round each train is back after its own round trip, all slowed down alike, ${name}`, async () => {
    await withTrips({ ...size, reducedMotion: "no-preference" }, async (page, { trips }) => {
      await run(trips);
      if ((await clockButton(trips, "play").textContent()) === "Pause") await clockButton(trips, "play").click();
      await seek(trips, 0);
      const to = await byHand(trips);
      // The slower train needs 2,600 ms on the page for its 2.0 ms, so the other needs 1,300 for its 1.0.
      const seen: { ms: number; at: number[]; back: boolean[]; clock: string[] }[] = [];
      for (const ms of [0, 650, 1300, 1950, 2600, 3200]) {
        await to(ms);
        const now = await trains(trips);
        seen.push({ ms, at: now.map((t) => Math.round(t.at * 100) / 100), back: now.map((t) => t.back), clock: (await clocks(trips)).map((c) => c.split(": ")[1]) });
        for (const { back, carries } of now) assert.deepEqual(carries, [back ? "vector" : "letter"], `what a train carries after ${ms} ms`);
        // A train at the server is longer than the server is wide, and the page is no wider for it.
        const [wide, inner] = await widths(page);
        assert.ok(wide <= inner, `after ${ms} ms the page is ${wide} px wide in a window of ${inner} px`);
      }
      assert.deepEqual(seen, [
        { ms: 0, at: [0, 0], back: [false, false], clock: ["0.00 ms", "0.00 ms"] },
        { ms: 650, at: [0.5, 1], back: [false, true], clock: ["0.50 ms", "0.50 ms"] },
        { ms: 1300, at: [1, 0], back: [true, true], clock: ["1.0 ms", "1.0 ms"] },
        { ms: 1950, at: [0.5, 0], back: [true, true], clock: ["1.5 ms", "1.0 ms"] },
        { ms: 2600, at: [0, 0], back: [true, true], clock: ["2.0 ms", "1.0 ms"] },
        { ms: 3200, at: [0, 0], back: [true, true], clock: ["2.0 ms", "1.0 ms"] },
      ]);
    });
  });
}

test("the picture is one stop of the Tab key: left and right walk the rounds, up and down the copies", async () => {
  await withTrips(DESK, async (page, { trips }) => {
    await notePresses(page);
    await run(trips);
    const copies = [
      `${MODEL} runs on the CPU and computes in float32. Its round trips took from 1.1 ms to 9.0 ms, and the longest was in round 11.`,
      `${FAST} runs on the CPU and computes in int8. Its round trips took from 1.0 ms to 9.0 ms, and the longest was in round 13.`,
    ];
    /** What the line says of a round, from 0: the copy that was back first comes first. */
    const round = (r: number): string => {
      const both: [string, number][] = [[MODEL, FIRST[r]], [FAST, SECOND[r]]];
      return `Round ${r + 1}: ${both.sort((a, b) => a[1] - b[1]).map(([name, ms]) => `${name} took ${ms.toFixed(1)} ms`).join(" and ")}.`;
    };
    assert.equal(await tabStops(picture(trips)), 1);
    assert.equal(await read(trips), IDLE);
    await picture(trips).focus();
    for (const [key, want] of [["ArrowRight", round(0)], ["ArrowRight", round(1)], ["End", round(19)], ["ArrowRight", round(19)], ["ArrowLeft", round(18)], ["Home", round(0)], ["ArrowDown", copies[0]], ["ArrowDown", copies[1]], ["ArrowDown", copies[1]], ["ArrowUp", copies[0]]] as [string, string][]) {
      await page.keyboard.press(key);
      assert.equal(await read(trips), want, key);
    }
    assert.deepEqual(await litRows(rowsOf(trips)), [0]);
    // A round lights its dot in every row and its square, and only then do the lanes show times.
    await page.keyboard.press("Home");
    await page.keyboard.press("ArrowRight");
    assert.deepEqual(await picture(trips).locator(".tr-dot.lit, .tr-flag.lit").evaluateAll((all) => all.map((d) => d.getAttribute("data-round"))), ["1", "1", "1"]);
    assert.deepEqual(await clocks(trips), ["round 2: 1.5 ms", "round 2: 1.7 ms"]);
    await page.keyboard.press("Escape");
    assert.deepEqual([await read(trips), await picture(trips).locator(".lit").count(), await clocks(trips)], [IDLE, 0, []]);
    // A mouse on a dot or on a square reads its round, and on a lane its copy.
    for (const r of [0, 10, 19]) {
      for (const what of ['.tr-row[data-copy="1"] .tr-dot', ".tr-flag"]) {
        const at = await picture(trips).locator(`${what}[data-round="${r}"]`).boundingBox();
        if (!at) throw new Error(`there is no ${what} for round ${r + 1}`);
        await page.mouse.move(at.x + at.width / 2, at.y + at.height / 2, { steps: 2 });
        assert.equal(await read(trips), round(r), what);
      }
    }
    await picture(trips).locator('.tr-lane[data-copy="1"] .tr-runs').hover();
    assert.equal(await read(trips), copies[1]);
    await page.mouse.move(1, 1);
    // Before the trains have left there is nothing to read.
    await seek(trips, 0);
    await picture(trips).focus();
    await page.keyboard.press("ArrowRight");
    assert.equal(await read(trips), IDLE);
    await seek(trips, 4);
    const [box, rows, line] = [tableBox(trips), rowsOf(trips), reading(trips)];
    await oneTableStop(page, box, "round trips'");
    await box.focus();
    for (const [key, copy] of [["ArrowDown", 0], ["ArrowDown", 1], ["Home", 0], ["End", 1]] as [string, number][]) {
      await page.keyboard.press(key);
      assert.deepEqual([await read(trips), await litRows(rows)], [copies[copy], [copy]], `${key} on the table`);
    }
    await page.keyboard.press("Escape");
    assert.equal(await line.textContent(), IDLE);
  });
});

test("three copies: each is compared with the first, and a pointer that rests does not change what the keys read", async () => {
  const ms: Record<string, number> = { [TAGGERS[0]]: 24, [TAGGERS[1]]: 5, [TAGGERS[2]]: 4 };
  await withTrips(DESK, async (page, { gpuTrips }) => {
    await notePresses(page);
    await run(gpuTrips);
    const said = await narrations(gpuTrips);
    assert.equal(said.length, 6);
    assert.equal(said[1], `Round 1, slowed down about 110 times: ${TAGGERS[0]} is back after 24 ms, ${TAGGERS[1]} after 5.0 ms and ${TAGGERS[2]} after 4.0 ms.`);
    assert.deepEqual(said.slice(4), TAGGERS.slice(1).map((name) => `${name} was back before ${TAGGERS[0]} in all 20 rounds. A tossed coin hardly ever does that.`));
    for (const place of [".tr-lane", ".tr-row[data-copy]"]) assert.deepEqual(await picture(gpuTrips).locator(`${place} .tr-name`).allTextContents(), TAGGERS, place);
    assert.deepEqual(await picture(gpuTrips).locator(".tr-runs").allTextContents(), ["CPU, float32", "GPU, float32", "GPU, float16"]);
    assert.deepEqual(await flags(gpuTrips), ["+".repeat(20), "+".repeat(20)]);
    // Two copies beat the first in every round, so each row names whom it was back before.
    const won = await picture(gpuTrips).locator(".tr-flags").evaluateAll((all) => all.map((f) => [f.querySelector(".tr-who")?.textContent, f.querySelector(".tr-mid")?.textContent]));
    assert.deepEqual(won, TAGGERS.slice(1).map((name) => [`${name}back before ${TAGGERS[0]}`, "rounds20 of 20"]));
    // The rows come one after the other, each in the frame that is about it.
    for (const [f, seen] of [[3, [false, false]], [4, [true, false]], [5, [true, true]]] as [number, boolean[]][]) {
      await seek(gpuTrips, f);
      assert.deepEqual(await picture(gpuTrips).locator(".tr-flags").evaluateAll((all) => all.map((r) => getComputedStyle(r).visibility === "visible")), seen, `the rows of squares in frame ${f + 1}`);
    }
    await restingPointer(page, tableBox(gpuTrips), rowsOf(gpuTrips), reading(gpuTrips), "three copies'");
  }, (name) => ({ ms: ms[name] ?? 2 }), withGpu);
});

test("dots at one place pile up in their row, on a phone too, and a window of another width piles them again", async () => {
  await withTrips(PHONE, async (page, { trips }) => {
    /** The picture hears of its size in the frame that lays it out, so two frames on the dots are piled. */
    const laidOut = (): Promise<unknown> => page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));
    /** How far up or down in its pile each dot of the two rows stands. */
    const ups = (): Promise<string[]> => picture(trips).locator(".tr-dot").evaluateAll((all) => all.map((d) => (d as HTMLElement).style.getPropertyValue("--up")));
    await run(trips);
    /** The middles of a row's dots, and where the row begins and ends. */
    const pile = (copy: number): Promise<{ at: [number, number][]; top: number; bottom: number }> =>
      row(trips, copy).evaluate((r) => {
        const plot = r.querySelector(".tr-plot")?.getBoundingClientRect();
        return {
          at: [...r.querySelectorAll(".tr-dot")].map((d): [number, number] => {
            const b = d.getBoundingClientRect();
            return [b.left + b.width / 2, b.top + b.height / 2];
          }),
          top: plot?.top ?? 0,
          bottom: plot?.bottom ?? 0,
        };
      });
    for (const width of [390, 700, 330]) {
      await page.setViewportSize({ width, height: 844 });
      await laidOut();
      for (const copy of [0, 1]) {
        const { at, top, bottom } = await pile(copy);
        for (const [i, [x, y]] of at.entries()) {
          assert.ok(y >= top - 1 && y <= bottom + 1, `at ${width} px the dot of round ${i + 1} of copy ${copy + 1} is in its row`);
          for (const [k, [x2, y2]] of at.slice(0, i).entries()) assert.ok(Math.hypot(x - x2, y - y2) > 3, `at ${width} px the dots of rounds ${k + 1} and ${i + 1} of copy ${copy + 1} are ${Math.hypot(x - x2, y - y2).toFixed(1)} px apart`);
        }
      }
      const [wide, inner] = await widths(page);
      assert.ok(wide <= inner, `the page is ${wide} px wide in a window of ${inner} px`);
      // The same round trips, drawn at this width from the start, are piled up alike.
      const resized = await ups();
      await run(trips);
      await laidOut();
      assert.deepEqual(await ups(), resized, `the piles at ${width} px`);
    }
  }, (name, n) => trip(name, n % 21));
});
