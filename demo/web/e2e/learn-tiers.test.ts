// The lesson "Precision tiers and GPU acceleration" in a real browser,
// its two `run tiers` blocks, whose picture is a pocket watch for each
// vector: how the lesson opens, when a block is off, what a run sends,
// where the hands stand in every frame, and what a reader can point at.
// copies-page.ts says how a test gives the vectors. learn-trips.test.ts
// has the two blocks with the trains. A tap is held in
// learn-taps.test.ts, as in every lesson.

import assert from "node:assert/strict";
import { test } from "node:test";
import type { Locator, Page } from "playwright";
import { DeviceBackend } from "../src/gen/turbo_analysis_pb.js";
import { byHand, capable, DESK, FAST, int8, LESSON, lessonWith, MODEL, onLesson, PHONE, picture, read, reading, rowsOf, SMALL, stackOf, tableBox, TAGGERS, whereOf, whyOff, withGpu, type Answer } from "./copies-page.js";
import { counter, firstScreen, frameCount, htmlTable, lineBoxes, litRows, narrations, notePresses, oneTableStop, options, outsideBlocks, resets, restingPointer, run, scrubber, seek, shownCommand, status, tabStops, walkTable, widths } from "./lesson-page.js";

const IDLE = "Point at a watch, or at a row, to see the numbers behind it.";
const [TEXT, OTHER] = ["text", "other"].map((key) => (LESSON.runs[0].lines.get(key) ?? [])[0]);

/** How far apart the lesson's own models put the vectors, in degrees: the first sentence's direction, and how much further the second's is. */
const ANGLES: Record<string, [number, number]> = { [MODEL]: [0, 24.157325], [FAST]: [0.4893637, 24.177311], [TAGGERS[0]]: [0, 7.008195], [TAGGERS[1]]: [0.000061, 7.0082], [TAGGERS[2]]: [0.0999343, 6.997364] };
const lessons = (name: string): Answer => ({ at: ANGLES[name], ms: name === MODEL ? 1.64 : 12.4 });
const withCopies = lessonWith(lessons);

/** Puts the mouse on the face of a watch, beside its hands. */
async function onWatch(page: Page, block: Locator, i: number): Promise<void> {
  const at = await picture(block).locator(`[data-watch="${i}"] .tw-face`).boundingBox();
  if (!at) throw new Error(`there is no watch ${i + 1}`);
  await page.mouse.move(at.x + at.width * 0.3, at.y + at.height / 2, { steps: 2 });
}

/** Where the hands of each watch stand, in degrees after twelve: the minute hand, the hour hand and the seconds hand. */
const hands = (block: Locator): Promise<number[][]> =>
  picture(block).locator("[data-watch]").evaluateAll((all) =>
    all.map((w) => ["minutes", "hours", "seconds"].map((hand) => Number(/rotate\((-?[\d.]+)/.exec(w.querySelector(`.tw-${hand}`)?.getAttribute("transform") ?? "rotate(0")?.[1]))),
  );
/** The angle under each watch, or "" while the watch has none. */
const angles = (block: Locator): Promise<string[]> => picture(block).locator("[data-watch]").evaluateAll((all) => all.map((w) => (w.classList.contains("set") ? (w.querySelector(".tw-read")?.textContent ?? "") : "")));
/** How many degrees of each watch's two dials are coloured, from twelve on, or NaN when the colour does not begin there. */
const coloured = (block: Locator): Promise<number[][]> =>
  picture(block).locator("[data-watch]").evaluateAll((all) =>
    all.map((w) =>
      [...w.querySelectorAll<SVGPathElement>(".tw-gone")].map((slice) => {
        const on = Array.from({ length: 360 }, (_, i) => ((i + 0.5) * Math.PI) / 180).map((turn) => slice.isPointInFill({ x: 10 * Math.sin(turn), y: -10 * Math.cos(turn) }));
        const count = on.filter(Boolean).length;
        return on.lastIndexOf(true) + 1 === count ? count : NaN;
      }),
    ),
  );
/** The watches that the light is on, while it is not on all of them. */
const lit = (block: Locator): Promise<number[]> => picture(block).evaluate((p) => (p.classList.contains("tw-lit") ? [...p.querySelectorAll("[data-watch]")].flatMap((w, i) => (w.classList.contains("lit") ? [i] : [])) : []));

/** Holds that a hand stands within a hundredth of a degree of where `degrees` puts it. */
function near(got: number, want: number, what: string): void {
  assert.ok(Math.abs(got - want) < 0.011, `${what} stands at ${got}°, not at ${want}°`);
}

test("the lesson has two blocks for the CPU and the same two for a GPU, and its commands pass and serve what they need", () => {
  assert.deepEqual(LESSON.runs.map((r) => [r.name, r.lines.get("models"), r.lines.get("device")]), [
    ["tiers", [`${MODEL}, ${FAST}`], undefined],
    ["trips", [`${MODEL}, ${FAST}`], undefined],
    ["tiers", [TAGGERS.join(", ")], ["gpu"]],
    ["trips", [TAGGERS.join(", ")], ["gpu"]],
  ]);
  for (const r of LESSON.runs) assert.deepEqual(r.lines.get("text"), [TEXT], "every block has the same sentence");
  // The two programs' commands have the settings of the first two blocks.
  const typed = LESSON.fences("Optional: run it from a terminal", "sh").map((command) => options(command.replaceAll("\\\n", " ").split(" -- ")[1]));
  for (const [k, pairs] of typed.entries()) assert.deepEqual(pairs, [...LESSON.runs[k].lines].filter(([key]) => !["caption", "image"].includes(key)).map(([key, [value]]) => [key, value]));
  // Each command that starts a server names every model of its blocks, and the second has the first one's models too.
  const served = (heading: string): string[] => [...LESSON.fences(heading, "sh")[0].matchAll(/--model (\S+)/g)].map((m) => m[1]);
  const named = (spec: string): string => /name=([^,]+)/.exec(spec)?.[1] ?? /bundle=[^,]*\/([^,/]+)/.exec(spec)?.[1] ?? "";
  const [cpu, gpu] = [served("Serve one model twice"), served("Move a model to a GPU")];
  assert.deepEqual([cpu.map(named), gpu.map(named)], [[MODEL, FAST], [MODEL, FAST, ...TAGGERS]]);
  assert.deepEqual(gpu.slice(0, 2), cpu);
  assert.deepEqual([...cpu, ...gpu.slice(2)].map((m) => /precision=(\w+)/.exec(m)?.[1] ?? ""), ["", "PRECISION_FASTEST", "", "", "PRECISION_FASTEST"]);
});

for (const [name, width, height] of [["desktop", 1280, 800], ["phone", 390, 844]] as [string, number, number][]) {
  for (const colorScheme of ["light", "dark"] as const) {
    test(`every block of the lesson runs, with no error and no sideways scroll (${name}, ${colorScheme})`, async () => {
      await withCopies({ width, height, colorScheme }, async (page, { tiers, trips, gpuTiers, gpuTrips }) => {
        assert.equal(await page.locator("article.lesson h1").textContent(), "Precision tiers and GPU acceleration");
        const blocks = [tiers, trips, gpuTiers, gpuTrips];
        for (const block of blocks) await run(block);
        // The pictures still move, and a train at the server reaches past its block, unseen. So each block is measured in its last frame.
        for (const block of blocks) await seek(block, (await frameCount(block)) - 1);
        const [wide, inner] = await widths(page);
        assert.ok(wide <= inner, `the page is ${wide} px wide in a window of ${inner} px`);
        assert.deepEqual(await outsideBlocks(page), []);
      }, lessons, withGpu);
    });
  }
}

for (const [width, height] of [[1280, 800], [390, 844]] as const) {
  test(`the first Run button is on the first screen with the Models menu at ${width} by ${height}`, async () => {
    await withCopies({ width, height }, async (page, { tiers }) => {
      const button = await tiers.locator("button.turbo-run").boundingBox();
      assert.ok(button && button.y >= 0 && button.y + button.height <= height, JSON.stringify(button));
      const at = await firstScreen(page, tiers);
      assert.equal(at.scrollY, 0);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, `the first Run button runs from ${at.top} to ${at.bottom} px, with ${at.room} px for the devices' line, in a window ${at.high} px high`);
    }, lessons, withGpu);
  });
}

test("a block says what the server lacks for it, and keeps its picture and the lesson's words", async () => {
  const { url } = await stackOf({ models: SMALL });
  const cpuOnly = "Off: This server is built for the CPU alone. This lesson has the command that builds it for a GPU.";
  const nobody = (names: string): string => `Off: The server has no embedding model under the ${names}. This lesson has the command that serves ${names.startsWith("names") ? "them" : "it"}.`;
  /** What the four blocks say on a server that `change` makes of the test's own. */
  const reasons = async (change: Parameters<typeof capable>[1]): Promise<string[]> => {
    let said: string[] = [];
    await onLesson(url, DESK, async (_page, { tiers, trips, gpuTiers, gpuTrips }) => {
      const blocks = [tiers, trips, gpuTiers, gpuTrips];
      said = await Promise.all(blocks.map(async (b) => ((await b.getAttribute("data-turbo-live")) === "on" ? "on" : whyOff(b))));
      for (const [k, block] of blocks.entries()) {
        if (said[k] === "on") continue;
        assert.equal(await block.locator("button.turbo-run").isDisabled(), true);
        const kept = block.locator(".turbo-fallback");
        assert.ok(((await kept.textContent()) ?? "").includes(LESSON.captions[k]), `block ${k + 1} keeps its caption`);
        assert.equal(await kept.locator("img").evaluate((i) => (i as HTMLImageElement).naturalWidth > 0), true, `block ${k + 1} keeps its picture`);
      }
    }, (page) => capable(page, change));
    return said;
  };
  assert.deepEqual(await reasons(int8), ["on", "on", cpuOnly, cpuOnly]);
  // The workbench of "Your first call" has the model once.
  const once = nobody(`name ${FAST}`);
  assert.deepEqual(await reasons((s) => void (s.bundles = s.bundles.filter((b) => b.name === MODEL))), [once, once, cpuOnly, cpuOnly]);
  // A GPU without the lesson's second start command, and one that the server cannot use.
  const taggers = nobody(`names ${TAGGERS.slice(0, 2).join(", ")} and ${TAGGERS[2]}`);
  assert.deepEqual(await reasons((s) => (withGpu(s), void (s.bundles = s.bundles.filter((b) => !TAGGERS.includes(b.name))))), ["on", "on", taggers, taggers]);
  const broken = "Off: The server cannot use the GPU through CUDA: the driver is too old";
  assert.deepEqual(await reasons((s) => (withGpu(s), void Object.assign(s.backends.find((b) => b.backend === DeviceBackend.CUDA) ?? {}, { devices: 0, probeFailure: "the driver is too old" }))), ["on", "on", broken, broken]);
});

test("a run sends both sentences to each copy in one call, one copy after the other", async () => {
  await withCopies(DESK, async (_page, { tiers }, called) => {
    await run(tiers);
    assert.deepEqual(called, [[MODEL, [TEXT, OTHER]], [FAST, [TEXT, OTHER]]]);
    assert.match(await whereOf(tiers), /^Both run on one device: CPU, .+\.$/);
    // The two calls took 1.64 and 12.4 ms by the page's clock, which stood still otherwise.
    // The time is that of both calls together, and is not called a round trip.
    assert.equal(await status(tiers).textContent(), "2 inference calls completed in 2 attempts (0 retries). Wall time in this browser was 14 ms.");
    const command = await shownCommand(tiers);
    assert.ok(command.startsWith("cargo run -p turbo-manual-examples --example tiers -- "), command);
    assert.deepEqual(options(command.split(" -- ")[1]), [["models", `${MODEL}, ${FAST}`], ["text", TEXT], ["other", OTHER]]);
    // A changed sentence is what the next run sends, on one line, and the button beside its box brings the lesson's own back.
    await lineBoxes(tiers).nth(1).fill("  The cat   sat on the mat. ");
    await run(tiers);
    assert.deepEqual(called.slice(2), [[MODEL, [TEXT, "The cat sat on the mat."]], [FAST, [TEXT, "The cat sat on the mat."]]]);
    await resets(tiers).nth(1).click();
    assert.equal(await lineBoxes(tiers).nth(1).inputValue(), OTHER);
    await lineBoxes(tiers).nth(0).fill(" ");
    assert.deepEqual([await tiers.locator("button.turbo-run").isDisabled(), await status(tiers).textContent()], [true, "Write at least one line to run."]);
  });
});

test("each vector gets a watch, and the minute hand is as far from twelve as the vector is from the first one", async () => {
  await withCopies(DESK, async (_page, { tiers }) => {
    await run(tiers);
    assert.equal(await counter(tiers).textContent(), "Frame 5 of 5", "reduced motion opens on the last frame");
    assert.deepEqual(await narrations(tiers), [
      "The first sentence goes to two copies of one model, and each answers with a vector.",
      `The first vector comes from ${MODEL}. Its direction is 12 o'clock.`,
      `The vector from ${FAST} is 0.49° away from the first. Look at the small dial, where the hand turns 60 times as far.`,
      `Now the second sentence. Its vector from ${MODEL} is 24.16° away from the first.`,
      "The two copies are 0.49° apart. The two sentences are 24.16° apart, 49 times as far.",
    ]);
    const [copy, second] = [ANGLES[FAST][0], ANGLES[MODEL][1]];
    /** The angles that the watches of each frame show, and the watches the frame is about. */
    const frames: [shown: number[], on: number[]][] = [[[], [0, 1]], [[0], [0]], [[0, copy], [1]], [[0, copy, second], [2]], [[0, copy, second], []]];
    const sizes = new Set<string>();
    for (const [f, [shown, on]] of frames.entries()) {
      await seek(tiers, f);
      const at = await hands(tiers);
      for (const i of [0, 1, 2]) {
        const degrees = shown[i] ?? 0;
        near(at[i][0], degrees, `the minute hand of watch ${i + 1} in frame ${f + 1}`);
        near(at[i][1], degrees / 12, `the hour hand of watch ${i + 1} in frame ${f + 1}`);
        near(at[i][2] % 360, (degrees * 60) % 360, `the seconds hand of watch ${i + 1} in frame ${f + 1}`);
      }
      assert.deepEqual((await angles(tiers)).filter(Boolean), ["0°", "0.49°", "24.16°"].slice(0, shown.length));
      assert.deepEqual(await lit(tiers), on, `the watches that frame ${f + 1} is about`);
      const box = await picture(tiers).boundingBox();
      sizes.add(`${box?.width} by ${box?.height}`);
    }
    assert.equal(sizes.size, 1, `the picture keeps its size: ${[...sizes].join(", ")}`);
    assert.deepEqual(await picture(tiers).locator("mark").allTextContents(), ["watch", "coin"], "the word that differs is marked in both sentences");
    assert.deepEqual(await htmlTable(tableBox(tiers).locator("table")), [
      [MODEL, "1.000000", "0°"],
      [FAST, "0.999964", "0.49°"],
      [MODEL, "0.912425", "24.16°"],
      [FAST, "0.912282", "24.18°"],
    ]);
    // The table's head names its columns, and each half says what it compares.
    assert.deepEqual(await tableBox(tiers).locator("thead th").allTextContents(), ["copy", "cosine", "angle"]);
    assert.deepEqual(await tableBox(tiers).locator("tbody").evaluateAll((all) => all.map((half) => [half.querySelector(".tw-group")?.textContent, half.querySelectorAll("tr:has(td)").length])), [
      [`The first sentence: each copy against ${MODEL}`, 2],
      ["The second sentence against the first, both from the same copy", 2],
    ]);
  });
});

test("both dials are coloured from twelve to where their hands stand, past half a turn too", async () => {
  const [copy, second] = [4.2, 100.9];
  await withCopies(DESK, async (_page, { tiers }) => {
    await run(tiers);
    // The small hand turns 60 times as far: 252° for the copy, and for the second sentence 16 whole turns and 294°.
    assert.deepEqual(await coloured(tiers), [[0, 0], [4, 252], [101, 294]]);
  }, (name) => ({ at: [name === MODEL ? 0 : copy, second] }));
});

test("on a server with a GPU, no hand moves for a float32 copy, and the models in the menu are those served more than once", async () => {
  await withCopies(DESK, async (_page, { tiers, gpuTiers }, called) => {
    await run(gpuTiers);
    assert.deepEqual(called.map(([name]) => name), TAGGERS);
    assert.match(await whereOf(gpuTiers), /^tagger-cpu runs on CPU, .+\. tagger-gpu and tagger-gpu-fast run on CUDA, Test GPU\.$/);
    const said = await narrations(gpuTiers);
    assert.equal(said.length, 6);
    assert.equal(said[0], "The first sentence goes to three copies of one model, and each answers with a vector.");
    assert.match(said[2], /^The vector from tagger-gpu is 0\.0000\d+° away from the first, far too little to move a hand\.$/);
    assert.equal(said[3], "The vector from tagger-gpu-fast is 0.10° away from the first. Look at the small dial, where the hand turns 60 times as far.");
    assert.equal(said[5], "No copy is more than 0.10° from the first. The two sentences are 7.01° apart, 70 times as far.");
    assert.deepEqual(await gpuTiers.locator(".tw-name").allTextContents(), [...TAGGERS, TAGGERS[0]]);
    assert.deepEqual(await gpuTiers.locator(".tw-runs").allTextContents(), ["CPU, float32", "GPU, float32", "GPU, float16", "sentence 2"]);
    // Each block starts with its own names and offers the other model's.
    const menu = (block: Locator): Locator => block.locator("label.turbo-pick", { hasText: "Models" }).locator("select");
    const [pair, trio] = [`${MODEL} and ${FAST}`, `${TAGGERS[0]}, ${TAGGERS[1]} and ${TAGGERS[2]}`];
    assert.deepEqual([await menu(tiers).locator("option").allTextContents(), await menu(gpuTiers).locator("option").allTextContents()], [[pair, trio], [trio, pair]]);
    await menu(tiers).selectOption({ label: trio });
    await run(tiers);
    assert.deepEqual(called.slice(3).map(([name]) => name), TAGGERS);
    assert.equal(await picture(tiers).locator("[data-watch]").count(), 4);
  }, lessons, withGpu);
});

test("vectors that are equal, and sentences that are, are said to be", async () => {
  await withCopies(DESK, async (_page, { tiers }) => {
    await run(tiers);
    const said = await narrations(tiers);
    assert.equal(said[2], `${FAST} gives the same vector, number for number. Its watch stays at 12.`);
    assert.equal(said[4], "The copies give the same vector. The two sentences are 24.16° apart.");
    await lineBoxes(tiers).nth(1).fill(TEXT);
    await run(tiers);
    assert.equal(await picture(tiers).locator("mark").count(), 0, "no word differs");
  }, () => ({ at: [0, ANGLES[MODEL][1]] }));
});

test("the small hand ticks its way to a small angle, a large one is one sweep, and no hand passes its place", async () => {
  await withCopies({ ...DESK, reducedMotion: "no-preference" }, async (_page, { tiers }) => {
    await run(tiers);
    const play = tiers.locator(".turbo-clock .turbo-play");
    if ((await play.textContent()) === "Pause") await play.click();
    for (const [frame, i, degrees] of [[1, 1, ANGLES[FAST][0]], [2, 2, ANGLES[MODEL][1]]] as [number, number, number][]) {
      await seek(tiers, frame);
      const to = await byHand(tiers);
      const way: number[] = [];
      for (let ms = 0; ms <= 3200; ms += 40) {
        await to(ms);
        way.push((await hands(tiers))[i][0]);
      }
      assert.equal(way[0], 0, "the hand starts at twelve");
      near(way[way.length - 1], degrees, "the hand, at the end of its move,");
      for (const [k, at] of way.entries()) assert.ok(at >= (way[k - 1] ?? 0) - 1e-9 && at <= degrees + 0.011, `watch ${i + 1}: after ${way[k - 1]}° the hand stands at ${at}°`);
      // A tick stands still between two seconds, and a sweep does not.
      const still = way.filter((at, k) => k > 0 && at === way[k - 1] && at > 0.01 && at < degrees - 0.01).length;
      if (i === 1) assert.ok(still > 10, `the seconds are ticked off: ${still} times the hand stood`);
      else assert.ok(still < 3, `the hand goes on in one sweep: ${still} times it stood`);
    }
  });
});

test("the watches are one stop of the Tab key, and the arrow keys walk them", async () => {
  await withCopies(DESK, async (page, { tiers }) => {
    await run(tiers);
    const reads = [
      `${MODEL} runs on the CPU and computes in float32. Its vector for the first sentence is 12 o'clock on every watch.`,
      `${FAST} runs on the CPU and computes in int8. The cosine between its vector and the first one is 0.999964, and none of its 32 numbers is off by more than 0.0085.`,
      `The cosine of the two sentences is 0.912425 with ${MODEL} and 0.912282 with ${FAST}.`,
    ];
    assert.equal(await tabStops(picture(tiers)), 1);
    assert.equal(await read(tiers), IDLE);
    await picture(tiers).focus();
    for (const [key, i] of [["ArrowRight", 0], ["ArrowRight", 1], ["ArrowRight", 2], ["ArrowRight", 2], ["ArrowLeft", 1], ["Home", 0], ["End", 2]] as [string, number][]) {
      await page.keyboard.press(key);
      assert.equal(await read(tiers), reads[i], `${key} walks to watch ${i + 1}`);
      assert.deepEqual([await lit(tiers), await litRows(rowsOf(tiers))], [[i], [i]], `${key} lights watch ${i + 1} and its row`);
    }
    await page.keyboard.press("Escape");
    assert.deepEqual([await read(tiers), await lit(tiers), await litRows(rowsOf(tiers))], [IDLE, [], []]);
    // The mouse reads the same, and the second sentence's watch only when it is there.
    for (const i of [0, 1, 2]) {
      await onWatch(page, tiers, i);
      assert.equal(await read(tiers), reads[i]);
    }
    await page.mouse.move(1, 1);
    assert.equal(await read(tiers), IDLE);
    await seek(tiers, 1);
    await onWatch(page, tiers, 2);
    assert.equal(await read(tiers), IDLE, "there is nothing to read where the second sentence's watch will be");
    await page.mouse.move(1, 1);
    await picture(tiers).focus();
    await page.keyboard.press("End");
    assert.equal(await read(tiers), reads[1], "before the second sentence comes, the last watch is the second copy's");
  });
});

test("the table is one stop of the Tab key, and walking or pointing at a row lights its watch", async () => {
  await withCopies(DESK, async (page, { tiers }) => {
    await notePresses(page);
    await run(tiers);
    const [box, rows, line] = [tableBox(tiers), rowsOf(tiers), reading(tiers)];
    await restingPointer(page, box, rows, line, "watches'");
    await oneTableStop(page, box, "watches'");
    await walkTable(page, box, rows, line, "watches'");
    for (const [row, at] of [[0, 0], [1, 1], [2, 2], [3, 2]]) {
      await rows.nth(row).hover();
      assert.deepEqual(await lit(tiers), [at], `row ${row + 1} is about watch ${at + 1}`);
    }
  });
});

test("on a phone the watches stand in the window, none is over another, and the tables show every row", async () => {
  await withCopies(PHONE, async (page, { tiers, gpuTiers }) => {
    await run(tiers);
    await run(gpuTiers);
    for (const block of [tiers, gpuTiers]) {
      const hidden = await tableBox(block).evaluate((e) => [e.scrollWidth - e.clientWidth, e.scrollHeight - e.clientHeight]);
      assert.deepEqual(hidden, [0, 0], "px of the table that can only be scrolled to");
    }
    const at = await gpuTiers.locator(".tw-one").evaluateAll((all) => all.map((w) => w.getBoundingClientRect()).map((b) => [b.left, b.right, b.top, b.bottom]));
    assert.equal(at.length, 4);
    for (const [i, [left, right, top, bottom]] of at.entries()) {
      assert.ok(left >= 0 && right <= 390, `watch ${i + 1} runs from ${left} to ${right} px`);
      for (const [l, r, t, b] of at.slice(i + 1)) assert.ok(r <= left + 0.5 || l >= right - 0.5 || b <= top + 0.5 || t >= bottom - 0.5, `watch ${i + 1} is over another one`);
    }
    // The angle under each watch is on one line.
    const lines = await gpuTiers.locator(".tw-read").evaluateAll((all) => all.map((e) => e.getClientRects().length));
    assert.deepEqual(lines, [1, 1, 1, 1]);
    await scrubber(gpuTiers).fill("0");
    assert.deepEqual(await widths(page), [390, 390]);
  }, lessons, withGpu);
});
