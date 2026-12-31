// The lesson "Loading models" in a real browser: the page, Run, an
// install watched message by message, one card at a time, and motion,
// on a test catalog of the test's own (models-page.ts): the lesson's four
// ids with the repository's tiny test bundles as their files, in a
// file:// store, on a server each test starts with nothing installed and
// stops. Nothing here can fetch from the network or record an agreement
// anywhere but in that server's own catalog folder. The lesson needs no
// model of its own, so nothing here is skipped.
// learn-models-clicks.test.ts holds the agreement, the restart and the
// keyboard, learn-models-answers.test.ts what the models answer,
// learn-models-states.test.ts servers that allow less and failures, and
// learn-models-numbers.test.ts the lesson's numbers.

import assert from "node:assert/strict";
import { after, test } from "node:test";
import { fromBinary } from "@bufbuild/protobuf";
import { chromium, type Locator, type Page } from "playwright";
import { ModelInferRequestSchema, ModelInferResponseSchema } from "../src/gen/open_inference_grpc_pb.js";
import { AnalysisService, DeviceKind, LoadBundleResponseSchema } from "../src/gen/turbo_analysis_pb.js";
import { cosine, vectorsOf } from "../src/vectors.js";
import { answers, calls, firstScreen, open, openLesson, sent } from "./lesson-page.js";
import {
  analyses,
  ANALYSIS,
  bars,
  built,
  card,
  cards,
  catalogAnswers,
  CATALOG,
  clientOf,
  DESK,
  drop,
  folded,
  goButton,
  goButtons,
  hold,
  holdFiles,
  IDS,
  installCard,
  installStreams,
  LESSON,
  logRows,
  MODELS,
  notices,
  onFresh,
  overlap,
  PATH,
  reaches,
  READS,
  runBlock,
  says,
  serving,
  states,
  testCatalog,
  watch,
  watched,
  why,
} from "./models-page.js";

const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";
const SHOTS = process.env.TURBO_E2E_SHOTS ?? "";
const CATALOG_FILE = testCatalog();
after(() => drop(CATALOG_FILE));

const QUESTION = "How much money did he bet?";

// ---------------------------------------------------------------------
// The page

for (const [name, width, height] of [["desktop", 1280, 800], ["phone", 390, 844]] as [string, number, number][]) {
  for (const colorScheme of ["light", "dark"] as const) {
    test(`the lesson opens with its one run block on, the lesson's caption under it, nothing drawn before Run, and no error (${name}, ${colorScheme})`, async () => {
      const browser = await chromium.launch();
      try {
        const errors: string[] = [];
        const page = await open(browser, { width, height, colorScheme }, errors);
        const find = await openLesson(page, BASE, PATH, 1);
        const block = find("models");
        assert.equal(await page.locator("article.lesson h1").textContent(), "Loading models");
        assert.deepEqual(LESSON.runs.map((r) => r.name), ["models"]);
        assert.ok(!/^needs:/m.test(LESSON.text), "the lesson names no needs");
        assert.equal(await page.locator(".need-why, ul.lesson-missing, .unmet").count(), 0);
        assert.equal(await block.getAttribute("data-turbo-live"), "on");
        assert.equal(await block.locator("button.turbo-run").isDisabled(), false);
        assert.equal(await block.locator(".turbo-answer").evaluate((a) => a.childElementCount), 0, "nothing is drawn before Run");
        const caption = block.locator(":scope > figcaption");
        assert.equal(((await caption.textContent()) ?? "").trim(), LESSON.captions[0]);
        assert.equal(await caption.isVisible(), true);
        const img = block.locator(".turbo-fallback img");
        assert.equal(await img.getAttribute("src"), `/learn/${LESSON.runs[0].lines.get("image")?.[0]}`);
        assert.equal(await img.getAttribute("alt"), LESSON.captions[0]);
        assert.equal(await img.isVisible(), false, "a block that runs shows its controls, not its picture");
        if (SHOTS) await page.screenshot({ path: `${SHOTS}/learn-models-${name}-${colorScheme}.png`, fullPage: true });
        assert.deepEqual(errors, []);
      } finally {
        await browser.close();
      }
    });
  }
}

test("with no script the block shows its picture, loaded, over the lesson's caption", async () => {
  const browser = await chromium.launch();
  try {
    const page = await (await browser.newContext({ javaScriptEnabled: false, viewport: { width: 1280, height: 900 } })).newPage();
    await page.goto(`${BASE}${PATH}`);
    assert.deepEqual(await page.locator("article.lesson h2").allTextContents(), LESSON.headings);
    const block = page.locator("figure.turbo-block");
    assert.equal(await block.count(), 1);
    const img = block.locator(".turbo-fallback img");
    await page.waitForFunction((e) => (e as HTMLImageElement).complete, await img.elementHandle());
    assert.ok(await img.evaluate((e) => (e as HTMLImageElement).naturalWidth > 0), `the picture did not load: ${await img.getAttribute("src")}`);
    assert.equal(await img.isVisible(), true);
    assert.equal(await img.getAttribute("alt"), LESSON.captions[0]);
    assert.equal(((await block.locator(":scope > figcaption").textContent()) ?? "").trim(), LESSON.captions[0]);
  } finally {
    await browser.close();
  }
});

for (const [width, height] of [[1280, 800], [390, 844]]) {
  test(`the Run button is on the first screen at ${width} by ${height}`, async () => {
    const browser = await chromium.launch();
    try {
      const errors: string[] = [];
      const page = await open(browser, { width, height }, errors);
      const find = await openLesson(page, BASE, PATH, 1);
      const at = await firstScreen(page, find("models"));
      assert.equal(at.scrollY, 0);
      assert.ok(at.top >= 0 && at.bottom + at.room <= at.high, `the Run button runs from ${at.top} to ${at.bottom} px, with ${at.room} px for the devices' line, in a window ${at.high} px high`);
      assert.deepEqual(errors, []);
    } finally {
      await browser.close();
    }
  });
}

// ---------------------------------------------------------------------
// Run

test("Run: the four calls in order, nothing served, the sample with its three numbers and its marks, the lesson's four rows of what needs no model, four cards in the block's order, and no notice", async () => {
  await onFresh(CATALOG_FILE, DESK, async (page, block) => {
    const names = sent(page);
    await runBlock(block);
    assert.deepEqual(names, READS, "nothing but the four calls left the page");
    const rows = await logRows(block);
    assert.deepEqual(rows.map((r) => r[1]), READS);
    assert.deepEqual(rows.map((r) => r[2]), READS.map(() => "Run"));
    assert.deepEqual(rows.map((r) => r[3]), [`${CATALOG_FILE.entries.length} entries`, "reader has agreed to nothing yet", "serving no model", "3 sentences, 3 places, 2 dates, 1 amount of money"]);
    LESSON.says("It starts with the four that **Run** made: one read the catalog, one read what you have agreed to so far, one asked which models the server serves now, and one ran the sample through the steps that need no model.");
    LESSON.says("None of them changes anything on the server.");
    assert.equal(await folded(serving(block)), "Serving now: nothing yet.");

    const text = block.locator("p.ms-text");
    assert.deepEqual(await text.locator(".ms-no").allTextContents(), ["1", "2", "3"]);
    const marks = await text.locator(".ms-spot").evaluateAll((ms) =>
      ms.map((m) => {
        const copy = m.cloneNode(true) as Element;
        copy.querySelectorAll(".ms-kind").forEach((k) => k.remove());
        return [m.getAttribute("data-in") ?? "", copy.textContent ?? ""];
      }),
    );
    assert.deepEqual(marks, [["place", "London"], ["date", "2 October 1872"], ["money", "\u00a320,000"], ["date", "in eighty days"], ["place", "Bombay"], ["place", "Calcutta"]]);

    const found = await built(block).locator("table.ms-found tr").evaluateAll((rs) => rs.map((r) => [...r.children].map((c) => c.textContent ?? "")));
    assert.deepEqual(found, LESSON.table("Before any download", 0).map((r) => r.slice(0, 2)), "the first card's rows are the lesson's table");

    assert.equal(MODELS.length, 4);
    assert.deepEqual(await cards(block).evaluateAll((cs) => cs.map((c) => c.getAttribute("data-id"))), IDS);
    assert.deepEqual(await cards(block).evaluateAll((cs) => cs.map((c) => c.getAttribute("data-kind"))), MODELS.map((m) => m.kind));
    assert.deepEqual(await cards(block).locator("h3.ms-title").allTextContents(), ["Embeddings", "Part of speech", "Dependencies", "Lemmas"]);
    assert.deepEqual(await cards(block).locator("p.ms-what").allTextContents(), MODELS.map((m) => m.sentence));
    assert.deepEqual(await states(block), IDS.map(() => "absent"));
    assert.equal(await notices(block).count(), 0, "a server that may do everything shows no notice");
  });
});

// ---------------------------------------------------------------------
// Install

/** A cosine as the table writes it: three decimals, a zero with no sign. */
const three = (c: number): string => c.toFixed(3).replace("-0.000", "0.000");

test("Install on Embeddings: a bar for each file, forward only and ticked together; the states and the reading line; the table against the network; the model served; the files on disk; and the scores of the model's own vectors", async () => {
  await onFresh(CATALOG_FILE, DESK, async (page, block, stack) => {
    const catalog = catalogAnswers(page);
    const streams = installStreams(page);
    const loads = answers(page, `${ANALYSIS}/LoadBundle`);
    const infers = answers(page, "ModelInfer");
    const asked = calls(page, "ModelInfer");
    const analysis = analyses(page);
    await runBlock(block);
    const entry = (await catalog.read()).find((e) => e.id === IDS[0]);
    if (!entry) throw new Error(`the catalog has no ${IDS[0]}`);
    const names = sent(page);
    await watch(block);
    const first = card(block, IDS[0]);
    assert.equal(await goButton(first).textContent(), "Install");
    LESSON.says("Otherwise click **Install** on the **Embeddings** card.");
    await installCard(block, IDS[0]);
    const seen = await watched(block);

    LESSON.says("The card draws one bar for each of the model's four files. A bar fills when its file has arrived, and all four get a tick once the server has checked them.");
    assert.equal(entry.files.length, 4);
    assert.deepEqual(await bars(first).locator(".ms-path").allTextContents(), entry.files.map((f) => f.path));
    const order = ["empty", "asked", "arrived", "checked"];
    const drawn = seen.bars[IDS[0]] ?? [];
    assert.ok(drawn.length > entry.files.length, `the bars were drawn ${drawn.length} times`);
    for (let k = 0; k < entry.files.length; k++) {
      const steps = drawn.map((d) => order.indexOf(d[k]));
      assert.ok(steps.every((s, i) => s >= 0 && (i === 0 || s >= steps[i - 1])), `bar ${k + 1} only moves forward: ${drawn.map((d) => d[k]).join(", ")}`);
      assert.ok(steps.includes(1) && steps.includes(2), `bar ${k + 1} was asked for and arrived: ${drawn.map((d) => d[k]).join(", ")}`);
    }
    for (const d of drawn) {
      const checked = d.filter((b) => b === "checked").length;
      assert.ok(checked === 0 || checked === d.length, `the ticks come together: ${d.join(", ")}`);
    }
    assert.deepEqual(await bars(first).evaluateAll((ls) => ls.map((l) => l.getAttribute("data-bar"))), entry.files.map(() => "checked"));
    assert.deepEqual(await bars(first).locator(".ms-mark").allTextContents(), entry.files.map(() => "\u2713"));

    assert.deepEqual(seen.states[IDS[0]], ["absent", "installing", "loading", "trying", "loaded"]);
    assert.equal(await folded(first.locator(".ms-state")), "\u2713Loaded");
    for (const id of IDS.slice(1)) assert.deepEqual(seen.states[id], ["absent"], `${id} did not move`);

    assert.ok(seen.says.length >= 2 * entry.files.length + 4, `the reading line changed ${seen.says.length} times`);
    for (const [i, line] of seen.says.entries()) {
      assert.notEqual(line.trim(), "", `sentence ${i + 1} of the reading line is not empty`);
      if (i > 0) assert.notEqual(line, seen.says[i - 1], `sentence ${i + 1} of the reading line is not the one before it: ${line}`);
    }

    const [stream] = await streams.read();
    assert.ok(stream, "the page got one InstallModel stream");
    const total = entry.files.reduce((t, f) => t + f.size, 0n);
    const rows = await logRows(block);
    assert.deepEqual(rows.map((r) => r[1]), [...READS, "InstallModel", "LoadBundle", "ModelInfer"]);
    assert.deepEqual(names, ["InstallModel", "LoadBundle", "ModelInfer"]);
    assert.deepEqual(rows.slice(4).map((r) => r[2]), ["Embeddings", "Embeddings", "Embeddings"]);
    assert.equal(rows[4][3], `${stream.length} messages, ${total.toLocaleString("en-US")} bytes verified`);
    assert.equal(stream.length, 2 * entry.files.length + 3);
    const loaded = fromBinary(LoadBundleResponseSchema, await loads[0]).capabilities;
    const ex = loaded?.execution;
    assert.equal(loaded?.name, MODELS[0].name);
    const cpu = ex?.kind === DeviceKind.CPU;
    assert.equal(rows[5][3], `serves as ${MODELS[0].name} on ${cpu ? "the CPU" : ex?.deviceName}`);
    const line = cpu ? `Loaded as ${MODELS[0].name} on the CPU (${ex?.deviceName}).` : `Loaded as ${MODELS[0].name} on ${ex?.deviceName}.`;
    assert.equal(await folded(first.locator(".ms-now")), line.replace(/\s+/g, " "), "the card names the device");
    LESSON.says("The server answers with what the model can do and the device it runs on, and the card names the device.");

    assert.equal(MODELS[0].name, "potion-base-8M");
    LESSON.says("names the model: `potion-base-8M`, the name the other lessons call it by. It answers calls from this moment.");
    assert.equal(await folded(serving(block)), `Serving now: ${MODELS[0].name}.`);
    const served = await clientOf(AnalysisService, stack.url).capabilities({});
    assert.deepEqual(served.bundles.map((b) => b.name), [MODELS[0].name], "the server serves potion-base-8M, and nothing else");

    const installed = stream[stream.length - 1].update;
    assert.equal(installed.case, "installed");
    if (installed.case !== "installed") return;
    assert.equal(installed.value.id, IDS[0]);
    assert.deepEqual(installed.value.files, entry.files.map((f) => `${installed.value.dir}/${f.path}`), "the install names each file in the catalog's order");
    holdFiles(installed.value.dir, entry);
    holdFiles(installed.value.dir, CATALOG_FILE.entry(IDS[0]));

    // The scores: the question first, then the sample's sentences, and the cosines of the vectors that came back.
    LESSON.says(`the page asks it one question about the sample: **${QUESTION}**`);
    const input = fromBinary(ModelInferRequestSchema, asked.bodies[0]).inputs[0].contents;
    const texts = (input?.bytesContents ?? []).map((b) => new TextDecoder().decode(b));
    const [built_] = await analysis.read();
    const bytes = new TextEncoder().encode(built_.rawText);
    const sentences = (built_.layers.find((l) => l.id === "turbo:sentences")?.annotations ?? []).map((a) => new TextDecoder().decode(bytes.subarray(a.spans[0].start, a.spans[a.spans.length - 1].end)));
    assert.equal(sentences.length, 3);
    assert.deepEqual(texts, [QUESTION, ...sentences]);
    const [q, ...rest] = vectorsOf(fromBinary(ModelInferResponseSchema, await infers[0]), texts.length);
    const scores = rest.map((v) => cosine(q, v));
    const best = three(Math.max(...scores));
    const closest = scores.flatMap((s, i) => (three(s) === best ? [i + 1] : []));
    const table = first.locator("table.ms-scores tbody tr");
    assert.equal(await table.count(), 3);
    for (const [i, s] of scores.entries()) {
      const row = table.nth(i);
      const words = await folded(row.locator("td").first());
      assert.ok(words.startsWith(`${i + 1} `) && sentences[i].startsWith(words.slice(2).replace(/\u2026$/, "")), `row ${i + 1} names its sentence: ${words}`);
      assert.equal(await row.locator(".ms-cos").textContent(), three(s), `the score of sentence ${i + 1}`);
      assert.equal(await row.locator(".ms-closest").count(), closest.includes(i + 1) ? 1 : 0, `whether sentence ${i + 1} is marked closest`);
    }
    const named = closest.length === 1 ? `sentence ${closest[0]}` : `sentences ${closest.slice(0, -1).join(", ")} and ${closest.at(-1)}`;
    assert.equal(await first.locator("section.ms-result p.ms-line").textContent(), `"${QUESTION}" is closest to ${named}.`);
    assert.equal(rows[6][3], `4 vectors of ${q.length} numbers`);
  });
});

// ---------------------------------------------------------------------
// One card at a time

test("a click on a second card while the first is at work puts it in line: Waiting, one InstallModel open at a time, Run, Reset and the boxes off with the reason said, and all on again at the end", async () => {
  await onFresh(CATALOG_FILE, DESK, async (page, block) => {
    await runBlock(block);
    const run = block.locator("button.turbo-run");
    const resets = block.locator("button.turbo-reset");
    const boxes = block.locator(".turbo-lines textarea, .turbo-lines input");
    const off = async (): Promise<[boolean, boolean[], boolean[]]> => [
      await run.isDisabled(),
      await resets.evaluateAll((bs) => bs.map((b) => (b as HTMLButtonElement).disabled)),
      await boxes.evaluateAll((bs) => bs.map((b) => (b as HTMLTextAreaElement).readOnly)),
    ];
    assert.deepEqual(await off(), [false, [false, false], [false, false]]);
    const streams = overlap(page, `${CATALOG}/InstallModel`);
    const release = await hold(page, "InstallModel");
    await goButton(card(block, IDS[0])).click();
    await reaches(block, IDS[0], "installing");
    await goButton(card(block, IDS[1])).click();
    await reaches(block, IDS[1], "waiting");
    LESSON.says("The server installs one model at a time: if you click a second card while the first is busy, it reads **Waiting** and takes its turn.");
    assert.equal(await folded(card(block, IDS[1]).locator(".ms-state")), "Waiting");
    assert.equal(await goButtons(card(block, IDS[1])).count(), 0, "a card in line has no button");
    assert.equal(await folded(says(block).locator("span").first()), "Part of speech: this card waits its turn. The page works on one card at a time.");
    assert.equal(streams.count(), 1, "the second install has not been asked for");
    assert.deepEqual(await off(), [true, [true, true], [true, true]]);
    const reason = "Run and the two boxes are off while a card is at work.";
    assert.equal(await why(block).textContent(), reason);
    assert.equal(await run.getAttribute("aria-describedby"), await why(block).getAttribute("id"));
    release();
    await reaches(block, IDS[0], "loaded");
    await reaches(block, IDS[1], "loaded");
    assert.equal(streams.count(), 2);
    assert.equal(streams.most(), 1, "never two InstallModel streams at once");
    assert.deepEqual((await logRows(block)).filter((r) => r[1] === "InstallModel").map((r) => r[2]), ["Embeddings", "Part of speech"]);
    await run.and(page.locator(":enabled")).waitFor();
    assert.deepEqual(await off(), [false, [false, false], [false, false]]);
    assert.equal(await why(block).textContent(), "");
    assert.equal(await run.getAttribute("aria-describedby"), null);
  });
});

// ---------------------------------------------------------------------
// Motion, and every state

/** Each element under `root` that has a transition or an animation. */
function moving(root: Locator): Promise<string[]> {
  return root.evaluate((f) =>
    [f, ...f.querySelectorAll("*")].flatMap((e) => {
      const s = getComputedStyle(e);
      const moves = s.transitionDuration.split(",").some((d) => parseFloat(d) > 0) || (s.animationName !== "none" && s.animationName !== "");
      return moves ? [`${e.tagName.toLowerCase()}.${e.getAttribute("class") ?? ""}: ${s.transitionDuration} ${s.animationName}`] : [];
    }),
  );
}

/** The word of a card's state chip, without its glyph. */
const word = async (c: Locator): Promise<string> => (await folded(c.locator(".ms-head .ms-state"))).replace(/^[^\p{L}]+/u, "");

for (const reducedMotion of ["no-preference", "reduce"] as const) {
  test(`with ${reducedMotion === "reduce" ? "prefers-reduced-motion, nothing moves" : "motion allowed, the bars move"}, and every state of a card still shows`, async () => {
    await onFresh(CATALOG_FILE, { width: 1280, height: 900, reducedMotion }, async (page: Page, block, stack, errors) => {
      await runBlock(block);
      const answer = block.locator(".turbo-answer");
      const still = async (when: string): Promise<void> => {
        if (reducedMotion === "reduce") assert.deepEqual(await moving(answer), [], `nothing moves ${when}`);
      };
      const [first, second, third] = [card(block, IDS[0]), card(block, IDS[1]), card(block, IDS[2])];
      const shows = async (c: Locator, state: string, words: string): Promise<void> => {
        await c.and(page.locator(`[data-state="${state}"]`)).waitFor();
        assert.equal(await word(c), words);
        assert.equal(await c.locator(".ms-head .ms-state").isVisible(), true);
        await still(`while a card is ${words}`);
      };
      await shows(first, "absent", "Not installed");
      const install = await hold(page, "InstallModel");
      const load = await hold(page, "LoadBundle");
      const infer = await hold(page, "ModelInfer");
      await goButton(first).click();
      await shows(first, "installing", "Installing");
      await goButton(second).click();
      await shows(second, "waiting", "Waiting");
      install();
      await shows(first, "loading", "Loading");
      assert.deepEqual(await bars(first).evaluateAll((ls) => ls.map((l) => l.getAttribute("data-bar"))), ["checked", "checked", "checked", "checked"]);
      for (const mark of await bars(first).locator(".ms-mark").all()) assert.ok(await mark.isVisible(), "every tick shows");
      if (reducedMotion !== "reduce") assert.ok((await moving(first.locator("ul.ms-bars"))).length > 0, "the bars have a transition or an animation");
      load();
      await shows(first, "trying", "Trying it on the sample");
      infer();
      await shows(first, "loaded", "Loaded");
      await shows(second, "loaded", "Loaded");

      // A call that is cut off ends its card as Failed.
      await page.unrouteAll({ behavior: "wait" });
      await page.route((url) => url.pathname.endsWith("/RecordLicenceAcceptance"), (route) => route.abort());
      const before = errors.length;
      await goButton(third).click();
      await third.locator("button.ms-agree").click();
      await shows(third, "failed", "Failed");
      for (const line of errors.splice(before)) assert.match(line, /^console: Failed to load resource\b/);

      await stack.stopServer();
      await stack.startServer();
      await runBlock(block);
      await shows(first, "installed", "Installed");
    });
  });
}
