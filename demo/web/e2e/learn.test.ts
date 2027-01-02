// The Learn area in a real browser against a real server
// (scripts/e2e-web.sh): a lesson's run block sends its texts and draws
// the answer, Stop ends a call still open, "Show the call" lists what is
// sent, the page says what hardware the server found, and a lesson the
// server cannot run keeps its button off with the reason. Nothing is
// stubbed but one answer: the test of a server still loading holds
// back "ready", since the test's own server loads in an instant.

import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { spawn } from "node:child_process";
import { test } from "node:test";
import { chromium, type Browser, type Page } from "playwright";
import { choose } from "./lesson-page.js";
import { Stack } from "./stack.js";

const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";
const SHOTS = process.env.TURBO_E2E_SHOTS ?? "";
const SCALE = Number(process.env.TURBO_E2E_SCALE ?? "1");
const LESSON = "/learn/start/first-call";
// A folder of the real bundles the lessons name, each under its model's
// name. Lessons are written about real models (docs/manual.md, Writing
// rules), so what a lesson says is checked on them, where they are.
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";
const DEVICE = process.env.TURBO_E2E_DEVICE ?? "0";
const TEXTS = "The cat sat on the mat.\nA kitten rested on the rug.";
// The run block as a Rust program, as the manual carries it.
const PROGRAM = new TextDecoder().decode(readFileSync("manual/examples/embed.rs"));
/** The command a block shows for these texts and this model. */
const command = (texts: string[], model?: string): string =>
  `cargo run -p turbo-manual-examples --example embed --${texts.map((t) => ` --text '${t}'`).join("")}${model ? ` --model '${model}'` : ""}`;

const BIN = process.env.TURBO_E2E_BIN ?? "";
const LESSON_TEXT = new TextDecoder().decode(readFileSync("manual/start/first-call.md"));

/**
 * What the command a block shows prints, typed into a shell as a
 * reader would: the built example stands in for `cargo run`, and the
 * test's own server for the lessons'.
 */
function typed(shown: string, server: string): Promise<string> {
  const start = "cargo run -p turbo-manual-examples --example embed --";
  assert.ok(shown.startsWith(start), shown);
  const line = `"${BIN}/examples/embed"${shown.slice(start.length)} --server ${server}`;
  return new Promise((resolve, reject) => {
    const child = spawn("sh", ["-c", line], { stdio: ["ignore", "pipe", "pipe"] });
    const [out, err] = [[] as string[], [] as string[]];
    const text = new TextDecoder();
    child.stdout?.on("data", (d) => out.push(text.decode(d)));
    child.stderr?.on("data", (d) => err.push(text.decode(d)));
    child.once("exit", (code) => (code === 0 ? resolve(out.join("")) : reject(new Error(`${line}: exit ${code}: ${err.join("")}`))));
  });
}

/** A page that fails the test on any error of its script or its console. */
async function open(browser: Browser, width: number, height: number, errors: string[]): Promise<Page> {
  const context = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: SCALE });
  const page = await context.newPage();
  page.on("pageerror", (e) => errors.push(`page error: ${e.message}`));
  page.on("console", (m) => m.type() === "error" && errors.push(`console: ${m.text()}`));
  return page;
}

/** The layout faults of a lesson page, each as one line. */
function faults(page: Page): Promise<string[]> {
  return page.evaluate(() => {
    const found: string[] = [];
    const root = document.documentElement;
    if (root.scrollWidth > root.clientWidth) {
      // Name what sticks out: the innermost element past the right edge.
      const out = [...document.querySelectorAll("body *")].filter((e) => e.getBoundingClientRect().right > root.clientWidth + 0.5 && !e.closest(".turbo-scroll, pre, .table"));
      const inner = out.filter((e) => !out.some((o) => o !== e && e.contains(o))).map((e) => `${e.tagName.toLowerCase()}.${e.className}`);
      found.push(`the page scrolls sideways: ${root.scrollWidth} px in ${root.clientWidth} px, past the edge: ${inner.slice(0, 4).join(", ")}`);
    }
    for (const block of document.querySelectorAll("figure.turbo-block")) {
      const b = block.getBoundingClientRect();
      for (const c of block.querySelectorAll("button, select, textarea, .turbo-scroll, details")) {
        const r = c.getBoundingClientRect();
        if (!r.width || !r.height) continue;
        if (r.left < b.left - 0.5 || r.right > b.right + 0.5) found.push(`${c.tagName.toLowerCase()}.${c.className} leaves its block by ${Math.round(Math.max(b.left - r.left, r.right - b.right))} px`);
      }
    }
    return found;
  });
}

/** The matrix now drawn: its cells row by row. */
function cells(page: Page): Promise<string[][]> {
  return page.locator("table.turbo-matrix tr").evaluateAll((rows) =>
    rows.slice(1).map((r) => [...r.querySelectorAll("td.cell")].map((c) => c.textContent ?? "")),
  );
}

for (const [name, width, height] of [["desktop", 1280, 900], ["phone", 390, 844]] as [string, number, number][]) {
  test(`a lesson's run block sends the reader's texts and draws the answer (${name})`, async () => {
    const browser = await chromium.launch();
    try {
      const errors: string[] = [];
      const page = await open(browser, width, height, errors);
      await page.goto(`${BASE}${LESSON}`);
      const block = page.locator("figure.turbo-block[data-turbo-live=on]");
      await block.waitFor();
      // The need is met, and the page says what the server found.
      assert.equal(await page.locator("li.lesson-need.unmet").count(), 0);
      assert.match((await page.locator("details.lesson-hardware summary").textContent()) ?? "", /^This server found \d+ devices?: CPU: /);
      // Leave two lines for the server's device names, however many it has here.
      const run = await block.locator("button.turbo-run").boundingBox();
      const devices = await page.locator(".lesson-server").boundingBox();
      if (!run || !devices) throw new Error("Run or the device list is missing");
      const screen = name === "desktop" ? 800 : height;
      assert.ok(run.y >= 0 && run.y + run.height - devices.height + 70 <= screen, `Run ends at ${run.y + run.height}`);
      // The lesson's words are in the box, in place of the fallback.
      assert.equal(await block.locator("textarea").inputValue(), TEXTS);
      assert.equal(await block.locator(".turbo-fallback").isVisible(), false);
      assert.equal(await block.locator("figcaption").isVisible(), true);
      // The lesson names no model, so the reader may pick among those served.
      const [ask, ...models] = await block.locator("select option").allTextContents();
      assert.equal(ask, "choose a model");
      assert.ok(models.length >= 2 && models.every((m) => / on CPU/.test(m)), models.join(" | "));
      assert.deepEqual(await faults(page), []);

      // Nothing is sent until the reader has chosen.
      assert.equal(await block.locator("button.turbo-run").isDisabled(), true);
      assert.equal(await block.locator(".turbo-status").textContent(), "Choose a model to run.");
      await block.locator("select").selectOption({ index: 1 });
      assert.equal(await block.locator(".turbo-status").textContent(), "Changed. Press Run.");
      await block.locator("button.turbo-run").click();
      await block.locator("table.turbo-matrix").waitFor();
      const first = await cells(page);
      assert.deepEqual([first.length, first[0].length, first[0][0], first[1][1]], [2, 2, "1.000", "1.000"]);
      assert.equal(first[0][1], first[1][0], "the cosine of a pair is the same both ways");
      assert.match((await block.locator(".turbo-status").textContent()) ?? "", /^Answered in \d+(\.\d s| ms), measured in this browser/);
      assert.match((await block.locator(".turbo-where").textContent()) ?? "", new RegExp(`^${models[0].split(" on ")[0]} answered on CPU`));
      assert.equal(await block.locator("td.cell").first().getAttribute("aria-label"), "Text 1 with itself: 1.000");
      // Two texts: each is the other's only neighbour, so nothing is outlined.
      assert.equal(await block.locator("td.best").count(), 0);

      // "Show the call": the method and the request's fields, from the descriptors.
      await block.locator("details.turbo-call summary").click();
      const call = block.locator("details.turbo-call");
      await call.locator("table.turbo-fields").waitFor();
      assert.match((await call.textContent()) ?? "", /Method: inference\.GRPCInferenceService\/ModelInfer.*inference\.ModelInferRequest, sent as binary protobuf/s);
      const rows = await call.locator("table.turbo-fields tr").evaluateAll((trs) => trs.slice(1).map((r) => [...r.querySelectorAll("td")].map((c) => c.textContent ?? "")));
      const field = (n: string): string[] => rows.find((r) => r[0] === n) ?? [];
      assert.deepEqual(field("model_name").slice(1), ["string", `"${models[0].split(" on ")[0]}"`]);
      assert.equal(field("inputs")[1], "repeated InferInputTensor");
      assert.match(field("inputs")[2], /^\[\{name: "texts", datatype: "BYTES", shape: \[2\], contents: \{bytes_contents: \["The cat sat on the mat\.", "A kitten rested on the rug\."\]\}\}\]$/);
      assert.deepEqual(field("id").slice(1), ["string", "not set"]);
      // The same call in Rust, moved into the panel: the program as the manual has it, and the
      // command that runs it with what the block would send now.
      assert.equal(await block.locator(":scope > details.turbo-example").count(), 0);
      const rust = call.locator(".turbo-rust");
      assert.equal(await rust.locator(".turbo-rust-title").textContent(), "The same call in Rust");
      assert.equal(await rust.locator("pre code.language-rust").textContent(), PROGRAM);
      assert.equal(await rust.locator("p code").textContent(), command(TEXTS.split("\n"), models[0].split(" on ")[0]));

      // The reader's own text and model: the call shown follows, and so does the answer.
      await block.locator("textarea").fill(`${TEXTS}\nInterest rates rose again in March.`);
      // The answer drawn was for the old texts: it goes, and the block says so.
      assert.equal(await block.locator("table.turbo-matrix").count(), 0);
      assert.equal(await block.locator(".turbo-status").textContent(), "Changed. Press Run.");
      // With no text there is nothing to send, so Run is off until there is.
      await block.locator("textarea").fill("");
      assert.equal(await block.locator("button.turbo-run").isDisabled(), true);
      assert.equal(await block.locator(".turbo-status").textContent(), "Write at least one line to run.");
      await block.locator("textarea").fill(`${TEXTS}\nInterest rates rose again in March.`);
      assert.equal(await block.locator("button.turbo-run").isDisabled(), false);
      assert.equal(await block.locator("textarea").evaluate((b) => b.scrollHeight <= b.clientHeight + 1), true, "the box grows with its lines");
      await block.locator("select").selectOption({ index: 2 });
      const again = await call.locator("table.turbo-fields tr").evaluateAll((trs) => trs.slice(1).map((r) => [...r.querySelectorAll("td")].map((c) => c.textContent ?? "")));
      assert.equal(again.find((r) => r[0] === "model_name")?.[2], `"${models[1].split(" on ")[0]}"`);
      assert.match(again.find((r) => r[0] === "inputs")?.[2] ?? "", /shape: \[3\], contents: \{bytes_contents: \[.*"Interest rates rose again in March\."\]/);
      assert.equal(await rust.locator("p code").textContent(), command([...TEXTS.split("\n"), "Interest rates rose again in March."], models[1].split(" on ")[0]));
      // Ctrl+Enter in the box runs, so the block is worked from the keyboard.
      await block.locator("textarea").press("Control+Enter");
      await block.locator("table.turbo-matrix tr:nth-child(4)").waitFor();
      assert.equal((await cells(page)).length, 3);
      assert.equal(await block.locator("td.best").count(), 3, "with three texts, each row's closest other text is outlined");
      assert.match((await block.locator(".turbo-where").textContent()) ?? "", new RegExp(`^${models[1].split(" on ")[0]} answered`));
      assert.deepEqual(await faults(page), []);
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/learn-first-call-${name}.png`, fullPage: true });
      // Back to the lesson's own words.
      await block.locator("button.turbo-reset").click();
      assert.equal(await block.locator("textarea").inputValue(), TEXTS);
      assert.equal(await block.locator("button.turbo-reset").isVisible(), false);
      assert.equal(await rust.locator("p code").textContent(), command(TEXTS.split("\n"), models[1].split(" on ")[0]));
      assert.deepEqual(errors, []);
    } finally {
      await browser.close();
    }
  });
}

/**
 * Records, in the page, every pointer and mouse event of a click and
 * where it landed, for whyNoTab. The listeners are on the window in the
 * bubble phase, so they run after the link's own and see whether it
 * cancelled the event.
 */
async function watchClicks(page: Page): Promise<void> {
  await page.evaluate(() => {
    const link = document.querySelector("figure.turbo-block[data-turbo-live=on] p.turbo-open a");
    const seen: string[] = [];
    Object.assign(window, { turboClicks: seen });
    for (const type of ["pointerdown", "mousedown", "pointerup", "mouseup", "auxclick", "click"]) {
      window.addEventListener(type, (event) => {
        const target = event.target as Element | null;
        const on = target === link ? "the link" : target ? `${target.nodeName.toLowerCase()}.${target.getAttribute("class") ?? ""}` : "nothing";
        const button = (event as MouseEvent).button;
        seen.push(`${type} button ${button} on ${on}, prevented ${event.defaultPrevented}, link in the page ${link?.isConnected ?? "none"}`);
      });
    }
  });
}

/** What the page and the browser show after a middle click on "Open in the Embed tab" that opened no tab. */
async function whyNoTab(page: Page, typed: string): Promise<string> {
  const pages = page.context().pages().map((p) => p.url());
  const inPage = await page.evaluate((text) => {
    const links = [...document.querySelectorAll<HTMLAnchorElement>("figure.turbo-block p.turbo-open a")];
    const link = links[0];
    const box = link?.getBoundingClientRect();
    const hit = box ? document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2) : null;
    let kept: string;
    try {
      kept = localStorage.getItem("turbo-demo.input.embed-texts") === text ? "the typed text" : "something else";
    } catch (e) {
      kept = `unreadable (${(e as Error).message})`;
    }
    return [
      `links: ${links.length}, href ${link?.href ?? "none"}`,
      `at the link's centre: ${hit === link ? "the link" : hit ? `${hit.nodeName.toLowerCase()}.${hit.getAttribute("class") ?? ""}` : "nothing"}`,
      `alert beside the link: "${document.querySelector("figure.turbo-block p.turbo-open [role=alert]")?.textContent ?? ""}"`,
      `kept for the Embed tab: ${kept}`,
      `events: ${((window as unknown as { turboClicks?: string[] }).turboClicks ?? []).join("; ") || "none"}`,
    ].join("\n");
  }, typed);
  return `pages open: ${pages.join(", ")}\n${inPage}`;
}

test("a block's texts go with the reader to the tab that takes them further", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, 1280, 900, errors);
    await page.goto(`${BASE}${LESSON}`);
    const block = page.locator("figure.turbo-block[data-turbo-live=on]");
    await block.waitFor();
    const link = block.locator("p.turbo-open a");
    assert.equal(await link.textContent(), "Open in the Embed tab");
    // What the reader typed, not what the lesson wrote, is what goes.
    const mine = "Mine, typed here.\nAnd a second line.";
    // A middle click opens the tab beside the lesson with the same texts.
    const beside = "Opened beside the lesson.";
    await block.locator("textarea").fill(beside);
    await watchClicks(page);
    await link.evaluate((a) => a.addEventListener("auxclick", (e) => a.setAttribute("data-prevented", String(e.defaultPrevented))));
    const [tab] = await Promise.all([page.context().waitForEvent("page"), link.click({ button: "middle" })]).catch(
      async (e: Error) => {
        // Twice now (issues #4941 and #5094) the click opened no tab, and
        // a timeout alone does not say why: the same failure, with what
        // the page saw of the click.
        throw new Error(`${e.message}\n${await whyNoTab(page, beside)}`);
      },
    );
    assert.equal(await link.getAttribute("data-prevented"), "false", "the browser opens the tab");
    await tab.locator("#tab-embed:not([hidden]) #embed-texts").waitFor();
    assert.equal(await tab.locator("#embed-texts").inputValue(), beside);
    await tab.close();
    await block.locator("textarea").fill(mine);
    await link.click();
    await page.waitForURL((u) => u.pathname === "/" && u.hash === "#embed");
    await page.locator("#tab-embed:not([hidden]) #embed-texts").waitFor();
    assert.equal(await page.locator("#embed-texts").inputValue(), mine);
    assert.equal(await page.locator("#tabbtn-embed").getAttribute("aria-selected"), "true");
    // The tab runs them as its own.
    await page.waitForSelector("#embed-models label.model");
    await page.click("#embed-run");
    await page.locator("#embed-results .card table.sim").first().waitFor();
    assert.equal(await page.locator("#embed-results .card table.sim").first().locator("tr").count(), 3, "a header and the two lines typed in the lesson");
    // A page that names no workbench has no tab to send the reader to.
    const alone = await open(browser, 1280, 900, errors);
    await alone.route((u) => u.pathname === LESSON, async (route) => {
      const answer = await route.fetch();
      const html = (await answer.text()).replace(/<a class="manual-workbench"[^>]*>[^<]*<\/a>/, "");
      await route.fulfill({ response: answer, body: html });
    });
    await alone.goto(`${BASE}${LESSON}`);
    await alone.locator("figure.turbo-block[data-turbo-live=on] button.turbo-run").waitFor();
    assert.equal(await alone.locator("a.manual-workbench").count(), 0);
    assert.equal(await alone.locator("p.turbo-open").count(), 0);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("Stop ends a call still open, and the block runs again", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, 1280, 900, errors);
    // The call waits at the door until the test lets it through.
    let waiting = 0;
    let through: () => void = () => {};
    const door = new Promise<void>((r) => (through = r));
    await page.context().route((u) => u.pathname.endsWith("GRPCInferenceService/ModelInfer"), async (route) => {
      waiting++;
      await door;
      await route.continue().catch(() => {});
    });
    await page.goto(`${BASE}${LESSON}`);
    const block = page.locator("figure.turbo-block[data-turbo-live=on]");
    await block.waitFor();
    await choose(block);
    const [run, stop, status] = [block.locator("button.turbo-run"), block.locator("button.turbo-stop"), block.locator(".turbo-status")];
    assert.equal(await stop.isVisible(), false);
    await run.click();
    await stop.waitFor();
    for (let i = 0; waiting < 1 && i < 100; i++) await page.waitForTimeout(50);
    assert.equal(waiting, 1, "the call was made");
    assert.equal(await run.isDisabled(), true);
    assert.equal(await block.getAttribute("aria-busy"), "true");
    await page.waitForFunction(() => /^Running, \d/.test(document.querySelector(".turbo-status")?.textContent ?? ""));
    await stop.click();
    await page.waitForFunction(() => document.querySelector(".turbo-status")?.textContent === "Stopped.");
    assert.equal(await run.isDisabled(), false);
    assert.equal(await stop.isVisible(), false);
    assert.equal(await block.getAttribute("aria-busy"), null);
    assert.equal(await block.locator("table.turbo-matrix").count(), 0, "a stopped call draws nothing");
    assert.equal(await block.locator(".turbo-error").count(), 0, "a call the reader stopped is not a failure");
    through();
    await run.click();
    await block.locator("table.turbo-matrix").waitFor();
    assert.match((await status.textContent()) ?? "", /^Answered in /);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("with scripts off a lesson reads the same and shows what its block would send", async () => {
  const browser = await chromium.launch();
  try {
    const context = await browser.newContext({ javaScriptEnabled: false });
    const page = await context.newPage();
    await page.goto(`${BASE}${LESSON}`);
    assert.equal(await page.locator("h1").textContent(), "Your first call");
    assert.equal(await page.locator(".turbo-live").count(), 0);
    const fallback = page.locator("figure.turbo-block .turbo-fallback");
    assert.equal(await fallback.isVisible(), true);
    assert.match((await fallback.textContent()) ?? "", /turbo run embed\ntext: The cat sat on the mat\./);
    const image = fallback.locator("img");
    assert.equal(await image.isVisible(), true);
    assert.match((await image.getAttribute("alt")) ?? "", /potion-base-8M.*0\.400.*1\.000/);
    assert.ok(await image.evaluate((img: HTMLImageElement) => img.complete && img.naturalWidth > 0));
    // The block as a Rust program, closed under what the block would send, with its command.
    const example = page.locator("figure.turbo-block > details.turbo-example");
    assert.equal(await example.locator("summary").textContent(), "The same call in Rust");
    assert.equal(await example.locator("pre").isVisible(), false);
    await example.locator("summary").click();
    assert.equal(await example.locator("pre code.language-rust").textContent(), PROGRAM);
    assert.equal(await example.locator("p code").textContent(), command(TEXTS.split("\n")));
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth), true, "the open program does not widen the page");
  } finally {
    await browser.close();
  }
});

/** A folder of lessons of the test's own, with the repository's table of blocks. */
function lessons(pages: Record<string, string>): string {
  const dir = mkdtempSync(`${tmpdir()}/turbo-e2e-manual-`);
  const names = Object.keys(pages);
  writeFileSync(`${dir}/SUMMARY.md`, `# Summary\n\n# Start\n\n${names.map((n) => `- [${n}](${n.toLowerCase()}.md)`).join("\n")}\n`);
  writeFileSync(`${dir}/blocks.md`, new TextDecoder().decode(readFileSync("manual/blocks.md")));
  for (const n of names) writeFileSync(`${dir}/${n.toLowerCase()}.md`, pages[n]);
  return dir;
}

const BLOCK = "```turbo run embed\ntext: one\ntext: two\n```\n";

test("a lesson the server cannot run keeps its button off and says what is missing", async () => {
  const dir = lessons({
    Needs: `---\ntitle: Needs\nneeds: task embed, task rerank, profile retrieval-v1, step turbo-tagger:dependencies, step turbo-keywords:yake, write TrainVoronoiCentroids\n---\n\n# Needs\n\nA lesson for a larger server.\n\n${BLOCK}`,
    Named: `---\ntitle: Named\nneeds: task embed\n---\n\n# Named\n\nA model nobody serves.\n\n\`\`\`turbo run embed\nmodel: not-served\ntext: one\n\`\`\`\n`,
    Plain: `---\ntitle: Plain\nneeds: task embed\n---\n\n# Plain\n\nNothing missing.\n\n${BLOCK}`,
  });
  const stack = await Stack.start({ manualDir: dir });
  const browser = await chromium.launch();
  try {
    for (const [width, height] of [[1280, 900], [390, 844]]) {
      const errors: string[] = [];
      const page = await open(browser, width, height, errors);
      await page.goto(`${stack.url}/learn/needs`);
      const block = page.locator("figure.turbo-block[data-turbo-live=off]");
      await block.waitFor();
      const needs = await page.locator("li.lesson-need").evaluateAll((items) => items.map((i) => [i.className, i.textContent ?? ""]));
      // The server lists the profile retrieval-v1 whatever is loaded, and its one
      // model gives no sparse terms and has no head. A step of the default
      // pipeline, which no profile lists, is not held back.
      assert.deepEqual(needs, [
        ["lesson-need", "Needs task embed"],
        ["lesson-need unmet", "Needs task rerank (missing)"],
        ["lesson-need unmet", "Needs profile retrieval-v1 (missing)"],
        ["lesson-need unmet", "Needs step turbo-tagger:dependencies (missing)"],
        ["lesson-need", "Needs step turbo-keywords:yake"],
        ["lesson-need unmet", "Needs write TrainVoronoiCentroids (missing)"],
      ]);
      // Each reason, with what provides it, under the needs.
      const why = await page.locator(".lesson-server ul.lesson-missing li").allTextContents();
      assert.equal(why.length, 4);
      assert.match(why[0], /^task rerank: No loaded model supports the rerank task\./);
      assert.match(why[1], /^profile retrieval-v1: The profile retrieval-v1 needs an embedding model that gives learned sparse terms \(embed\.sparse\), and none is loaded\./);
      assert.match(why[2], /^step turbo-tagger:dependencies: None of the loaded models supports this operation\. It needs the step turbo-tagger:dependencies\./);
      assert.match(why[3], /^write TrainVoronoiCentroids: The workbench does not forward TrainVoronoiCentroids.*--workbench-allow turbo\.vocabulary\.v1\.TurboVocabularyService\/TrainVoronoiCentroids /);
      // The button is off for the first thing missing, and the lesson's own words stay.
      assert.equal(await block.locator("button.turbo-run").isDisabled(), true);
      assert.match((await block.locator(".turbo-off").textContent()) ?? "", /^Off: No loaded model supports the rerank task\./);
      assert.equal(await block.locator("textarea").count(), 0);
      assert.equal(await block.locator(".turbo-fallback").isVisible(), true);
      assert.deepEqual(await faults(page), []);
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/learn-needs-${width}.png`, fullPage: true });

      // A block's own reason, in a lesson whose needs are met.
      await page.goto(`${stack.url}/learn/named`);
      await page.locator("figure.turbo-block[data-turbo-live=off]").waitFor();
      assert.equal(await page.locator("li.lesson-need.unmet").count(), 0);
      assert.match((await page.locator(".turbo-off").textContent()) ?? "", /^Off: The server does not serve the embedding model not-served\./);
      assert.deepEqual(await faults(page), []);

      // The same server runs a lesson it can.
      await page.goto(`${stack.url}/learn/plain`);
      const plain = page.locator("figure.turbo-block[data-turbo-live=on]");
      await plain.waitFor();
      // One model is served, so there is nothing to pick.
      assert.equal(await plain.locator("select").count(), 0);
      await plain.locator("button.turbo-run").click();
      await plain.locator("table.turbo-matrix").waitFor();
      // This folder carries no programs: the call is shown without one.
      await plain.locator("details.turbo-call summary").click();
      await plain.locator("table.turbo-fields").waitFor();
      assert.equal(await page.locator(".turbo-rust, .turbo-example").count(), 0);
      assert.deepEqual(errors, []);
      await page.context().close();
    }
  } finally {
    await browser.close();
    await stack.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("a lesson opened while the server loads its models waits, and turns on when it is ready", async () => {
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, 1280, 900, errors);
    // The test's server loads in an instant, so its ready answer is held
    // back here: until the test lets go, the page is answered the empty
    // message, which is how the server says "not ready".
    let ready = false;
    let asked = 0;
    await page.context().route((u) => u.pathname.endsWith("GRPCInferenceService/ServerReady"), async (route) => {
      asked++;
      if (ready) await route.continue();
      else await route.fulfill({ status: 200, contentType: "application/proto", body: "" });
    });
    await page.goto(`${BASE}${LESSON}`);
    const off = page.locator("figure.turbo-block[data-turbo-live=off]");
    await off.waitFor();
    assert.match((await page.locator(".lesson-loading").textContent()) ?? "", /^The server is still loading its models\. The Run button will be available/);
    assert.match((await off.locator(".turbo-off").textContent()) ?? "", /^Off: The server is still loading its models\./);
    assert.equal(await off.locator("button.turbo-run").isDisabled(), true);
    assert.equal(await off.locator("p.turbo-open").count(), 0, "a block that cannot run sends nobody on");
    assert.equal(await page.locator(".lesson-missing").count(), 0, "nothing is called missing while the server loads");
    // It asks again by itself.
    for (let i = 0; asked < 2 && i < 100; i++) await page.waitForTimeout(100);
    assert.ok(asked >= 2, `asked ${asked} times`);
    assert.equal(await page.locator("figure.turbo-block").count(), await page.locator("figure.turbo-block .turbo-live").count(), "asking again leaves one set of controls");
    ready = true;
    const on = page.locator("figure.turbo-block[data-turbo-live=on]");
    await on.waitFor();
    await choose(on);
    assert.equal(await page.locator(".lesson-loading").count(), 0);
    assert.equal(await page.locator("li.lesson-need.unmet").count(), 0);
    // The block was set up more than once on the way: its program is still there, once.
    assert.equal(await on.locator("details.turbo-call .turbo-rust pre code.language-rust").textContent(), PROGRAM);
    assert.equal(await page.locator(".turbo-rust, details.turbo-example").count(), 1);
    assert.equal(await on.locator("p.turbo-open a").count(), 1);
    await on.locator("button.turbo-run").click();
    await on.locator("table.turbo-matrix").waitFor();
    // Ready, the page stops asking.
    const then = asked;
    await page.waitForTimeout(2500);
    assert.equal(asked, then);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("a script written into a lesson page does not run", async () => {
  const browser = await chromium.launch();
  try {
    const said: string[] = [];
    const page = await open(browser, 1280, 900, said);
    // What a fault in the rendering would let through: the page as
    // served, policy and all, with a script of its own in it.
    await page.route((u) => u.pathname === LESSON, async (route) => {
      const answer = await route.fetch();
      const html = (await answer.text()).replace("</h1>", `</h1><script>document.title = "ran"</script>`);
      await route.fulfill({ response: answer, body: html });
    });
    await page.goto(`${BASE}${LESSON}`);
    // The listener's own script runs as before: the block comes to life.
    await page.locator("figure.turbo-block[data-turbo-live=on] button.turbo-run").waitFor();
    assert.equal(await page.locator("script:not([src])").count(), 1, "the script was in the page");
    assert.notEqual(await page.title(), "ran");
    assert.ok(said.some((line) => line.includes("Content Security Policy")), said.join("\n"));
  } finally {
    await browser.close();
  }
});

test("a lesson says why it has no answer: a token not entered, or a server that is gone", async () => {
  const stack = await Stack.start({ token: "s3cret", standalone: true });
  const browser = await chromium.launch();
  try {
    const page = await open(browser, 1280, 900, []);
    // Opened by its address, the page has no token to send.
    await page.goto(`${stack.url}${LESSON}`);
    const off = page.locator("figure.turbo-block[data-turbo-live=off]");
    await off.waitFor();
    assert.match((await page.locator(".lesson-down").textContent()) ?? "", /^This workbench requires a bearer token\. Enter it in the Bearer token box/);
    assert.match((await off.locator(".turbo-off").textContent()) ?? "", /^Off: This workbench requires a bearer token\./);
    assert.equal(await page.locator(".need-why, .lesson-missing").count(), 0, "the one reason is said once, not for every need");
    // Entered in the workbench, the token goes with the reader to the lesson.
    await page.goto(`${stack.url}/`);
    await page.fill("#token", "s3cret");
    await page.locator("#token").dispatchEvent("change");
    await page.click("a.learn");
    await page.click("a[href='/learn/start/first-call']");
    const on = page.locator("figure.turbo-block[data-turbo-live=on]");
    await on.waitFor();
    await on.locator("button.turbo-run").click();
    await on.locator("table.turbo-matrix").waitFor();

    // A call that fails shows its gRPC status and the server's words.
    await stack.stopServer();
    await on.locator("button.turbo-run").click();
    await on.locator("p.turbo-error").waitFor();
    assert.match((await on.locator("p.turbo-error").textContent()) ?? "", /^The call failed with UNAVAILABLE: /);
    assert.equal(await on.locator("button.turbo-run").isDisabled(), false);
    // Loaded with the server gone, the lesson still reads and says so.
    await page.reload();
    await off.waitFor();
    assert.match((await page.locator(".lesson-down").textContent()) ?? "", /^The workbench couldn't check which models and features are available\. /);
    assert.equal(await page.locator("article.lesson h1").textContent(), "Your first call");
  } finally {
    await browser.close();
    await stack.close();
  }
});

// This test holds the numbers a lesson shows its reader. It's a rule that
// if your change breaks a lesson's example, you update the lesson in the
// same pull request (docs/manual.md).
test("Your first call says what its block shows, on the model the lesson names", { skip: !BUNDLES }, async () => {
  const stack = await Stack.start({ models: [`bundle=${BUNDLES}/potion-base-8M,device=${DEVICE},sessions=2`] });
  const browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, 1280, 900, errors);
    await page.goto(`${stack.url}${LESSON}`);
    const block = page.locator("figure.turbo-block[data-turbo-live=on]");
    await block.waitFor();
    await block.locator("button.turbo-run").click();
    await block.locator("table.turbo-matrix").waitFor();
    // The lesson: the model is potion-base-8M, and the answer's shape is [2, 256].
    assert.match((await block.locator(".turbo-where").textContent()) ?? "", /^potion-base-8M answered on CPU/);
    assert.match((await block.locator(".turbo-answer .turbo-note").nth(1).textContent()) ?? "", /^2 vectors of 256 numbers each\./);
    // The first comparison in the lesson rounds to 0.40.
    const alike = (await cells(page))[0][1];
    assert.equal(Number(alike).toFixed(2), "0.40", `the cat and the kitten: cosine ${alike}`);
    if (SHOTS) await block.screenshot({ path: `${SHOTS}/learn-first-call-real.png` });
    // The same call in Rust: the command the page shows, typed into a shell, prints what
    // the lesson says it prints, and its cosine is the one drawn.
    const shown = block.locator("details.turbo-call .turbo-rust p code");
    const printed = await typed((await shown.textContent()) ?? "", stack.grpc);
    assert.equal(printed, `potion-base-8M: 2 vectors of 256 numbers\n1.000  ${alike}\n${alike}  1.000\n`);
    assert.ok(LESSON_TEXT.includes("```text\n" + printed + "```"), `the lesson does not print:\n${printed}`);
    // Changing the second sentence to interest rates gives about -0.03.
    await block.locator("textarea").fill("The cat sat on the mat.\nInterest rates rose again in March.");
    await block.locator("button.turbo-run").click();
    // Changing the texts took the old answer away, so the matrix now drawn is the new one.
    await block.locator("table.turbo-matrix").waitFor();
    const apart = (await cells(page))[0][1];
    assert.equal(Number(apart).toFixed(2), "-0.03", `an unrelated sentence: cosine ${apart}`);
    // The cell says so to the eye as well: an unrelated pair is pale, a text with itself is not.
    const alpha = (nth: number): Promise<number> =>
      page.locator("table.turbo-matrix tr:nth-child(2) td.cell").nth(nth).evaluate((c) => Number(/rgba\(.*,\s*([\d.]+)\)/.exec(getComputedStyle(c).backgroundColor)?.[1] ?? "1"));
    assert.ok((await alpha(1)) < 0.1 && (await alpha(0)) > 0.8, `shades ${await alpha(1)} and ${await alpha(0)}`);
    // The command follows the reader's text, and a text with an apostrophe reaches the program whole.
    assert.equal((await typed((await shown.textContent()) ?? "", stack.grpc)).split("\n")[1], `1.000  ${apart}`);
    // Reversing the roles changes the meaning but keeps the same bag of words.
    await block.locator("textarea").fill("The cat sat on the mat.\nThe mat sat on the cat.");
    await block.locator("button.turbo-run").click();
    await block.locator("table.turbo-matrix").waitFor();
    assert.deepEqual(await cells(page), [["1.000", "1.000"], ["1.000", "1.000"]]);
    await block.locator("textarea").fill("The cat's mat.");
    assert.equal((await shown.textContent()) ?? "", "cargo run -p turbo-manual-examples --example embed -- --text 'The cat'\\''s mat.' --model 'potion-base-8M'");
    assert.equal(await typed((await shown.textContent()) ?? "", stack.grpc), "potion-base-8M: 1 vector of 256 numbers\n1.000\n");
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
    await stack.close();
  }
});

test("editing text, resetting it or switching models cancels an outdated result", async () => {
  const browser = await chromium.launch();
  try {
    const page = await open(browser, 1280, 900, []);
    await page.goto(`${BASE}${LESSON}`);
    const block = page.locator("figure.turbo-block[data-turbo-live=on]");
    await choose(block);
    const run = block.locator("button.turbo-run");
    const box = block.locator("textarea");
    for (const edit of [
      () => box.fill("My own sentence."),
      () => block.locator("button.turbo-reset").click(),
      () => block.locator("select").selectOption({ index: 2 }),
    ]) {
      const path = "**/inference.GRPCInferenceService/ModelInfer";
      let release!: () => void;
      const gate = new Promise<void>((resolve) => (release = resolve));
      const waiting = page.waitForRequest(path);
      await page.route(path, async (route) => {
        await gate;
        await route.continue().catch(() => {});
      }, { times: 1 });
      await run.click();
      await waiting;
      try {
        await edit();
      } finally {
        release();
      }
      await block.locator("button.turbo-stop").waitFor({ state: "hidden" });
      assert.equal(await block.locator(".turbo-answer").textContent(), "");
      assert.equal(await block.locator(".turbo-status").textContent(), "Changed. Press Run.");
      assert.equal(await run.isEnabled(), true);
    }
    await run.click();
    await block.locator("table.turbo-matrix").waitFor();
  } finally {
    await browser.close();
  }
});

test("a failed save keeps the reader on the lesson with their edits", async () => {
  const browser = await chromium.launch();
  try {
    const page = await open(browser, 1280, 900, []);
    await page.goto(`${BASE}${LESSON}`);
    const block = page.locator("figure.turbo-block[data-turbo-live=on]");
    const box = block.locator("textarea");
    const edited = "A new sentence.";
    await box.fill(edited);
    await page.evaluate(() => {
      const key = "turbo-demo.input.embed-texts";
      localStorage.setItem(key, "Previous document");
      const write = Storage.prototype.setItem;
      Storage.prototype.setItem = function (name, value) {
        if (name === key) throw new DOMException("Storage full", "QuotaExceededError");
        write.call(this, name, value);
      };
    });
    await block.locator("p.turbo-open a").click();
    assert.equal(new URL(page.url()).pathname, LESSON);
    assert.equal(await box.inputValue(), edited);
    assert.match(await block.locator("p.turbo-open [role=alert]").innerText(), /paste it into the Embed tab/);
    assert.equal(await page.evaluate(() => localStorage.getItem("turbo-demo.input.embed-texts")), "Previous document");
  } finally {
    await browser.close();
  }
});
