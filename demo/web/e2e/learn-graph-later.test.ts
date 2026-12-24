// The lesson "The document graph" in a real browser against the
// runner's own server (scripts/e2e-web.sh): the mechanics of its second
// and third blocks, `run roundtrip` and `run export`, which send the
// graph the first block keeps, and how the three blocks hang together.
// The runner's tiny test models make a graph of another size than the
// lesson's, so no number of the lesson that depends on the model is
// checked here; what does not (the place of a byte in the text, the
// server's refusals, the formats it lists) is. The lesson's numbers are
// held on the real model in learn-graph-numbers.test.ts.

import assert from "node:assert/strict";
import { test } from "node:test";
import { create, fromBinary, toBinary } from "@bufbuild/protobuf";
import { chromium, type Browser, type Locator, type Page } from "playwright";
import { DocumentGraphRequestSchema, DocumentGraphResponseSchema, FormatDocumentRequestSchema, FormatDocumentResponseSchema, ListOutputFormatsResponseSchema, OutputFormatDescriptorProtoSchema } from "../src/gen/turbo_analysis_pb.js";
import { missing } from "../src/learn/desk.js";
import { flipSays } from "../src/viz/tapestory.js";
import {
  answers,
  boxes,
  calls,
  clockButton,
  counter,
  downloaded,
  frameCount,
  htmlTable,
  lessonText,
  lineBoxes,
  litRows,
  narrations,
  oneTableStop,
  open,
  openLesson,
  pointed,
  outsideBlocks,
  pointedRow,
  press,
  run,
  scrubber,
  seek,
  shownCall,
  status,
  tabStops,
  walkTable,
  widths,
  type Find,
  type Opened,
} from "./lesson-page.js";

const BASE = process.env.TURBO_E2E_URL ?? "http://127.0.0.1:8080";
/** A folder for screenshots, when the runner names one. */
const SHOTS = process.env.TURBO_E2E_SHOTS ?? "";
const PATH = "/learn/graph/document-graph";
const LESSON = lessonText(PATH);
const ROUNDTRIP = "turbo.result.v1.AnalysisService/RoundTripDocumentGraph";
const FORMAT = "turbo.result.v1.AnalysisService/FormatDocument";
const NAME = LESSON.runs[1].lines.get("graph")?.[0] ?? "";
const LINES = LESSON.runs[0].lines.get("text") ?? [];
const IDLE = "Point at a part of the strip to see its first bytes.";
const STALE = "The first block has run again since. Run this block again for its new graph.";
/** What the run framework puts in front of a reason a block could not send. */
const NOT_SENT = "This block could not make its call, and nothing was sent: ";
/** What the browser logs for a call the server answers with 400: a refused graph, which is the lesson's own outcome. */
const REFUSED_LOG = /^console: Failed to load resource: the server responded with a status of 400\b/;
/** The six parts before the layers, as the parts table names them. */
const HEAD_PARTS = ["magic", "format version", "source bytes", "source text", "source alignment", "views"];
/** The row of the four bytes that count the layers, between the views and the first layer. */
const COUNT = "layer count";

interface Blocks {
  graph: Locator;
  roundtrip: Locator;
  export: Locator;
}

/**
 * A browser, a page of `o` and the lesson on it. The page records no
 * error by the end of `body`, but for the one line the browser logs for
 * each refused graph, which `refused` takes away as it checks it.
 */
async function onLesson(o: Opened, body: (page: Page, blocks: Blocks, errors: string[]) => Promise<void>): Promise<void> {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, o, errors);
    const find: Find = await openLesson(page, BASE, PATH, 3);
    await body(page, { graph: find("graph"), roundtrip: find("roundtrip"), export: find("export") }, errors);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

/** Runs `roundtrip`, which the server refuses: the browser logs exactly the line of a 400, and nothing else. */
async function refused(roundtrip: Locator, errors: string[]): Promise<void> {
  const before = errors.length;
  await press(roundtrip);
  for (let i = 0; i < 20 && errors.length === before; i++) await roundtrip.page().waitForTimeout(100);
  const fresh = errors.splice(before);
  assert.equal(fresh.length, 1, `one line logged for the refused graph: ${fresh.join(" | ")}`);
  assert.match(fresh[0], REFUSED_LOG);
}

const graphNote = async (graph: Locator): Promise<string> => (await graph.locator(".turbo-answer .turbo-where").textContent()) ?? "";
const change = (roundtrip: Locator): Locator => lineBoxes(roundtrip).nth(0);
const strip = (roundtrip: Locator): Locator => roundtrip.locator(".tp-strip:not(.tp-strip-back)");
const pieces = (roundtrip: Locator): Locator => strip(roundtrip).locator("g.tp-piece");
const partsTable = (roundtrip: Locator): Locator => roundtrip.locator("table.tp-table");
const partsBox = (roundtrip: Locator): Locator => roundtrip.locator('div.turbo-scroll[aria-label="The parts of the graph, one per row"]');
const partRows = (roundtrip: Locator): Locator => partsTable(roundtrip).locator("tr:has(td)");
const lensCaption = async (roundtrip: Locator): Promise<string> => (await roundtrip.locator(".tp-lens-caption").textContent()) ?? "";
const line = async (block: Locator): Promise<string> => (await pointed(block).textContent()) ?? "";
const num = (s: string): number => Number(s.replaceAll(",", ""));
const grouped = (n: number): string => n.toLocaleString("en-US");
const formatNote = async (exp: Locator): Promise<string> => (await exp.locator(".turbo-answer .fc-note").textContent()) ?? "";

/** Runs the first block and gives the graph it saved, from its Save button. */
async function saved(graph: Locator): Promise<Uint8Array> {
  await run(graph);
  return (await downloaded(graph.locator("button.sc-save"))).bytes;
}

test("the lesson's second and third blocks read the graph the first saves, by the same name", () => {
  assert.deepEqual(LESSON.runs.map((r) => r.name), ["graph", "roundtrip", "export"]);
  assert.equal(LESSON.runs[0].lines.get("save")?.[0], NAME);
  assert.equal(NAME, "journey.graph");
  assert.equal(LESSON.runs[2].lines.get("graph")?.[0], NAME);
  assert.equal(LESSON.runs[1].lines.get("change"), undefined, "the box Change byte is empty in the lesson");
  assert.deepEqual(LESSON.runs[2].lines.get("format"), ["tsv"]);
  LESSON.says("It needs the graph of the first block, so run that one first.");
  LESSON.says("It needs the graph of the first block too.");
});

test("on a fresh page Run on roundtrip and on export sends nothing and says to run the first block first, and Show the call says the same", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { roundtrip, export: exp }) => {
    const sent = [calls(page, ROUNDTRIP), calls(page, FORMAT)];
    const sentence = missing(NAME);
    assert.equal(sentence, "Run the first block of this lesson first. This block sends what that block saves as journey.graph.");
    for (const block of [roundtrip, exp]) {
      await press(block);
      assert.equal(await status(block).textContent(), `${NOT_SENT}${sentence}`);
      assert.match((await status(block).getAttribute("class")) ?? "", /turbo-error/);
      assert.equal(await block.locator(".turbo-answer").evaluate((a) => a.textContent ?? ""), "", "nothing is drawn");
      await block.locator("details.turbo-call summary").click();
      // The panel's own box is the first under the summary: the heading of the Rust program after it is a paragraph too.
      const body = block.locator("details.turbo-call > div:first-of-type > p");
      await page.waitForFunction((p) => (p as Element).textContent !== "", await body.elementHandle());
      assert.equal(await body.textContent(), `This block cannot show the call for these settings: ${sentence}`);
    }
    assert.deepEqual(sent.map((s) => s.count()), [0, 0]);
  });
});

test("roundtrip with Change byte empty sends the first block's graph and draws the same bytes back; Show the call lists the graph's size", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { graph, roundtrip }) => {
    const bytes = await saved(graph);
    assert.equal(await change(roundtrip).inputValue(), "");
    const call = await shownCall(roundtrip);
    assert.equal(call.get("graph"), `${bytes.length} bytes`);
    const sent = calls(page, ROUNDTRIP);
    const got = answers(page, ROUNDTRIP);
    await run(roundtrip);
    assert.equal(await status(roundtrip).textContent(), `${grouped(bytes.length)} bytes sent, ${grouped(bytes.length)} came back: every byte is the same.`);
    assert.equal(sent.count(), 1);
    assert.deepEqual(fromBinary(DocumentGraphRequestSchema, sent.bodies[0]).graph, bytes, "the request holds the bytes the first block saved");
    assert.deepEqual(fromBinary(DocumentGraphResponseSchema, await got[0]).graph, bytes, "the answer holds the same bytes");
    assert.equal(await roundtrip.locator(".tp-compare").textContent(), `${grouped(bytes.length)} of ${grouped(bytes.length)} bytes compared the same, byte for byte`);
    assert.equal(await roundtrip.locator(".tp-saved").count(), 0, "no line about a change");
  });
});

for (const motion of ["no-preference", "reduce"] as const) {
  test(`the tape (${motion === "reduce" ? "reduced motion" : "with motion"}): 9 frames with no change and with an accepted change, 8 with a refusal; the narration changes every frame`, async () => {
    await onLesson({ width: 1280, height: 900, reducedMotion: motion }, async (_page, { graph, roundtrip }, errors) => {
      const bytes = await saved(graph);
      const opens = async (frames: number): Promise<void> => {
        await roundtrip.locator(".turbo-clock").waitFor();
        assert.equal(await frameCount(roundtrip), frames);
        assert.equal(await counter(roundtrip).textContent(), motion === "reduce" ? `Frame ${frames} of ${frames}` : `Frame 1 of ${frames}`);
        assert.equal(await clockButton(roundtrip, "play").isVisible(), motion !== "reduce");
        if (motion !== "reduce") await clockButton(roundtrip, "play").click();
        const said = await narrations(roundtrip);
        said.forEach((s, i) => {
          assert.ok(s.length > 0, `frame ${i + 1} says something`);
          if (i) assert.notEqual(s, said[i - 1], `frames ${i} and ${i + 1} say different things`);
        });
      };
      await press(roundtrip);
      await opens(9);
      await change(roundtrip).fill(String(bytes.length - 10));
      await press(roundtrip);
      await opens(9);
      await change(roundtrip).fill("0");
      await refused(roundtrip, errors);
      await opens(8);
    });
  });
}

test("Change byte 0, 4 and 100: the block draws the server's refusal in the words the lesson quotes, with no strip back; the lens shows the byte as it was and as sent", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { graph, roundtrip }, errors) => {
    const bytes = await saved(graph);
    const sent = calls(page, ROUNDTRIP);
    // What the lesson says each change does to its byte, and the part of the server's answer it quotes.
    for (const [at, lessonSays, quote, was, now] of [
      [0, "Byte 0 is the `T` of `TGRF`, and it becomes a `U`.", "not a document graph (bad magic)", "was 54 T", "now 55 U"],
      [4, "That byte holds the version, and the 3 becomes a 2.", "document graph format 2, this build reads 3", "was 03", "now 02"],
      [100, "That byte is a letter of the text: the `s` of `servant` becomes an `r`.", "the source bytes are not the source text's UTF-8", "was 73 s", "now 72 r"],
    ] as [number, string, string, string, string][]) {
      LESSON.says(lessonSays);
      LESSON.says(quote);
      await change(roundtrip).fill(String(at));
      await refused(roundtrip, errors);
      assert.equal(await status(roundtrip).textContent(), "The server refused the graph.", `change ${at}`);
      assert.equal(await roundtrip.locator(".tp-refused-head").textContent(), "The server refused the graph: INVALID_ARGUMENT");
      const message = (await roundtrip.locator(".tp-message").textContent()) ?? "";
      assert.ok(message.includes(quote), `change ${at}: the server says ${message}`);
      assert.ok(!message.startsWith("TURBO_E_"), "the message without its code");
      assert.equal(await roundtrip.locator(".tp-strip-back").count(), 0, "nothing came back, so no second strip");
      // The request held the graph with one bit of that byte flipped.
      const graphSent = fromBinary(DocumentGraphRequestSchema, sent.bodies[sent.bodies.length - 1]).graph;
      assert.equal(graphSent.length, bytes.length);
      assert.equal(graphSent[at], bytes[at] ^ 1);
      assert.deepEqual([...graphSent.slice(0, at), ...graphSent.slice(at + 1)], [...bytes.slice(0, at), ...bytes.slice(at + 1)], "every other byte as saved");
      // The lens is drawn once the picture knows how much room it has.
      await roundtrip.locator(".tp-callout span").nth(1).waitFor();
      const callout = await roundtrip.locator(".tp-callout span").allTextContents();
      assert.equal(callout[0].trim(), was, `change ${at}: the byte as it was`);
      assert.equal(callout[1].trim(), now, `change ${at}: the byte as sent`);
      assert.ok((await lensCaption(roundtrip)).includes(`byte ${at} is outlined`), await lensCaption(roundtrip));
      // The last frame says what the server said, its last part.
      const said = await narrations(roundtrip);
      assert.equal(said[said.length - 1], `The server refused the graph and sent nothing back: ${message.slice(message.lastIndexOf(": ") + 2)}.`);
    }
    LESSON.says("The server answers `INVALID_ARGUMENT` and says why");
    LESSON.says("In all three cases the server gives back only the error.");
  });
});

test("an accepted change: the bytes come back as sent, the change still in them, and the block says which byte differs from the graph saved", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { graph, roundtrip }) => {
    const bytes = await saved(graph);
    // A byte among the numbers of the last vector: the end of the last layer's body.
    const at = bytes.length - 10;
    const sent = calls(page, ROUNDTRIP);
    const got = answers(page, ROUNDTRIP);
    await change(roundtrip).fill(String(at));
    await run(roundtrip);
    const flipped = bytes.slice();
    flipped[at] ^= 1;
    assert.deepEqual(fromBinary(DocumentGraphRequestSchema, sent.bodies[0]).graph, flipped);
    assert.deepEqual(fromBinary(DocumentGraphResponseSchema, await got[0]).graph, flipped, "the bytes come back as sent");
    assert.equal(await status(roundtrip).textContent(), `${grouped(bytes.length)} bytes sent, ${grouped(bytes.length)} came back: every byte is the same.`);
    assert.equal(await roundtrip.locator(".tp-saved").textContent(), `1 byte differs from the graph the first block saved: byte ${at}.`);
    const said = await narrations(roundtrip);
    assert.ok(said[6].startsWith(`The block flipped one bit of byte ${at}, in the body of turbo:embeddings<turbo:chunks>, and sent all ${grouped(bytes.length)} bytes.`), said[6]);
    assert.ok(said[8].endsWith(" Your change is still in them."), said[8]);
  });
});

test("Change byte that is no position (abc, -1, the graph's length) is refused before a send with the block's own sentence; Enter in the box runs", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { graph, roundtrip }) => {
    const bytes = await saved(graph);
    const sent = calls(page, ROUNDTRIP);
    const why = `Change byte must be a whole number from 0 to ${bytes.length - 1}.`;
    await roundtrip.locator("details.turbo-call summary").click();
    for (const bad of ["abc", "-1", String(bytes.length), "1.5"]) {
      await change(roundtrip).fill(bad);
      // Show the call, open, follows the box: no request, the same reason.
      assert.equal(await roundtrip.locator("details.turbo-call > div > p").first().textContent(), `This block cannot show the call for these settings: ${why}`, `Show the call for ${bad}`);
      await press(roundtrip);
      assert.equal(await status(roundtrip).textContent(), `${NOT_SENT}${why}`, `Change byte ${bad}`);
      assert.equal(sent.count(), 0, `nothing is sent for ${bad}`);
    }
    // Enter in the box runs.
    await change(roundtrip).fill(String(bytes.length - 1));
    await change(roundtrip).press("Enter");
    await roundtrip.locator(".tp-figure").waitFor();
    await page.waitForFunction((b) => !(b as Element).hasAttribute("aria-busy"), await roundtrip.elementHandle());
    assert.equal(sent.count(), 1, "Enter sent the graph");
    assert.equal(fromBinary(DocumentGraphRequestSchema, sent.bodies[0]).graph[bytes.length - 1], bytes[bytes.length - 1] ^ 1);
  });
});

/** The parts table of a roundtrip that ran, and the graph it sent. */
async function parts(graph: Locator, roundtrip: Locator): Promise<{ bytes: Uint8Array; layers: string[]; rows: string[][] }> {
  const bytes = await saved(graph);
  const layers = (await htmlTable(graph.locator("table.sc-layers"))).map((r) => r[0]);
  await run(roundtrip);
  return { bytes, layers, rows: await htmlTable(partsTable(roundtrip)) };
}

test("the parts table: the six parts before the layers, the count of the layers, then one row per layer in the first block's order; each part starts where the one before it ends", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { graph, roundtrip }) => {
    const { bytes, layers, rows } = await parts(graph, roundtrip);
    assert.deepEqual(await partsTable(roundtrip).locator("th[scope=col]").allTextContents(), ["part", "starts at", "bytes", "share", "annotation bytes"]);
    assert.deepEqual(rows.map((r) => r[0]), [...HEAD_PARTS, COUNT, ...layers]);
    let at = 0;
    for (const [k, [name, start, size, share, items]] of rows.entries()) {
      // Between the views and the first layer stand the 4 bytes of the layers' count, a row of their own.
      if (k === HEAD_PARTS.length) assert.deepEqual([name, size], [COUNT, "4"]);
      assert.equal(Number(start), at, `${name} starts where the part before it ends`);
      at += num(size);
      assert.equal(share, `${((num(size) / bytes.length) * 100).toFixed(1)}%`, `${name}'s share`);
      if (HEAD_PARTS.includes(name) || name === COUNT) assert.equal(items, "", `${name} has no annotations`);
      else assert.ok(num(items) > 0 && num(items) < num(size), `${name}: ${items} of ${size} bytes are its annotations`);
    }
    assert.equal(at, bytes.length, "the last layer ends at the graph's end");
    assert.deepEqual(rows.slice(0, 2).map((r) => r[2]), ["4", "2"]);
    assert.deepEqual([...bytes.slice(0, 4)].map((b) => String.fromCharCode(b)).join(""), "TGRF");
  });
});

// The rows once left out the 4 bytes of the layers' count and added up to 4
// bytes less than the graph, while the tape's own narration counted them.
test("the parts table's sizes add up to the graph's size", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { graph, roundtrip }) => {
    const { bytes, rows } = await parts(graph, roundtrip);
    assert.equal(rows.reduce((s, r) => s + num(r[2]), 0), bytes.length, "the rows of the parts table add up to the graph");
  });
});

test("the strip is one Tab stop: Right and Left walk its parts, Home and End, Escape lets go; the line, the lens and the table follow, and pointing at a part or a row reads the same", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { graph, roundtrip }) => {
    const bytes = await saved(graph);
    await run(roundtrip);
    assert.equal(await tabStops(strip(roundtrip)), 1);
    assert.equal(await strip(roundtrip).getAttribute("role"), "group");
    assert.equal(await strip(roundtrip).getAttribute("aria-label"), `The ${grouped(bytes.length)} bytes that were sent, cut into their parts. Use the arrow keys to walk the parts.`);
    const table = await htmlTable(partsTable(roundtrip));
    const n = await pieces(roundtrip).count();
    assert.ok(n >= table.length, `${n} pieces for ${table.length} parts`);
    // The strip is drawn to scale: each piece is as wide as its share of the bytes.
    const scale = await strip(roundtrip).locator("svg.tp-strip-svg").evaluate((svg, total) => {
      const w = Number(svg.getAttribute("width"));
      return [...svg.querySelectorAll("g.tp-piece")].map((g) => {
        const m = /bytes (\d+) to (\d+)/.exec(g.getAttribute("aria-label") ?? "");
        const rect = g.querySelector("rect.base");
        return { want: m ? ((Number(m[2]) - Number(m[1])) / total) * w : NaN, got: Number(rect?.getAttribute("width")), label: g.getAttribute("aria-label") };
      });
    }, bytes.length);
    for (const p of scale) assert.ok(Math.abs(p.got - p.want) < 1, `${p.label} is ${p.got} px wide, not ${p.want} px`);
    await strip(roundtrip).focus();
    assert.equal(await line(roundtrip), IDLE);
    const piece = async (i: number): Promise<string> => (await pieces(roundtrip).nth(i).getAttribute("aria-label")) ?? "";
    for (const [key, i] of [["ArrowRight", 0], ["ArrowRight", 1], ["ArrowLeft", 0], ["End", n - 1], ["Home", 0], ["ArrowDown", 1], ["ArrowUp", 0]] as [string, number][]) {
      await page.keyboard.press(key);
      const want = await piece(i);
      assert.equal(await line(roundtrip), want, `${key}: the line reads piece ${i + 1}`);
      // The lens moves to the piece's first bytes.
      const [a] = /bytes (\d+) to/.exec(want)?.slice(1).map(Number) ?? [NaN];
      assert.ok((await lensCaption(roundtrip)).startsWith(`Bytes ${Math.min(a, bytes.length - 16)} to ${Math.min(a, bytes.length - 16) + 16}`), `${key}: ${await lensCaption(roundtrip)} for ${want}`);
    }
    // Piece 1 is the magic, the first row.
    assert.deepEqual(await litRows(partRows(roundtrip)), [0]);
    assert.match(await line(roundtrip), /^The magic: bytes 0 to 4, 4 bytes, [\d.]+% of the graph\.$/);
    await page.keyboard.press("Escape");
    assert.equal(await line(roundtrip), IDLE, "Escape lets go");
    assert.deepEqual(await litRows(partRows(roundtrip)), []);
    // Pointing at a row reads the part, lights it and puts the ring on the strip.
    for (const [k, [name, start, size, share]] of table.entries()) {
      const said = await pointedRow(page, partRows(roundtrip), k, pointed(roundtrip));
      const head = HEAD_PARTS.includes(name) || name === COUNT ? `The ${name}` : `The layer ${name}`;
      assert.equal(said, `${head}: bytes ${start} to ${Number(start) + num(size)}, ${size} bytes, ${share} of the graph.`, `row ${k + 1}`);
      assert.deepEqual(await litRows(partRows(roundtrip)), [k]);
      assert.equal(await roundtrip.locator(".tp-ring.on").count(), 1);
      assert.ok((await lensCaption(roundtrip)).startsWith(`Bytes ${Math.min(Number(start), bytes.length - 16)} to `), await lensCaption(roundtrip));
    }
    await page.mouse.move(1, 1);
    assert.equal(await line(roundtrip), IDLE);
    // Pointing at a piece of the strip reads it, and lights its part's row.
    const last = pieces(roundtrip).nth(n - 1);
    await last.hover();
    assert.equal(await line(roundtrip), await piece(n - 1));
    assert.deepEqual(await litRows(partRows(roundtrip)), [table.length - 1]);
    await page.mouse.move(1, 1);
    // The table: one Tab stop, walked as pointing does.
    await oneTableStop(page, partsBox(roundtrip), "parts");
    await walkTable(page, partsBox(roundtrip), partRows(roundtrip), pointed(roundtrip), "parts");
    // The lens at rest on the finished frame, and every field of the graph under the table.
    await roundtrip.locator("details.tp-fields summary").click();
    await roundtrip.locator("details.tp-fields .tp-wire").waitFor();
    assert.equal(await roundtrip.locator("details.tp-fields .turbo-error").count(), 0);
  });
});

// The strip once named its piece as `tpN-pK` while the pieces were drawn with
// the ids `tpN-a-pK`, so the active descendant a screen reader follows named
// no element.
test("the strip's aria-activedescendant names the piece the keys hold, and at rest its idle mark", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { graph, roundtrip }) => {
    await saved(graph);
    await run(roundtrip);
    const named = async (): Promise<string | null> => {
      const id = (await strip(roundtrip).getAttribute("aria-activedescendant")) ?? "";
      return roundtrip.locator(`[id="${id}"]`).count().then((n) => (n === 1 ? roundtrip.locator(`[id="${id}"]`).getAttribute("aria-label") : null));
    };
    assert.equal(await named(), "No part of the strip chosen");
    await strip(roundtrip).focus();
    await page.keyboard.press("ArrowRight");
    assert.equal(await named(), await pieces(roundtrip).nth(0).getAttribute("aria-label"), "ArrowRight names the first piece");
    await page.keyboard.press("End");
    assert.equal(await named(), await pieces(roundtrip).last().getAttribute("aria-label"), "End names the last piece");
  });
});

test("export with the lesson's tsv: the note, the file as a table whose first lines are the lesson's, and Save gives the file under its name", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { graph, export: exp }) => {
    await saved(graph);
    const call = await shownCall(exp);
    assert.equal(call.get("format_id"), '"tsv"');
    assert.equal(call.get("doc_id"), '"lesson"');
    const sent = calls(page, FORMAT);
    const got = answers(page, FORMAT);
    await run(exp, ".fc-card");
    assert.equal(fromBinary(FormatDocumentRequestSchema, sent.bodies[0]).formatId, "tsv");
    const answer = fromBinary(FormatDocumentResponseSchema, await got[0]);
    const note = await formatNote(exp);
    assert.match(note, /^journey\.tsv: [\d,]+ bytes, [\d,]+ lines, text\/tab-separated-values; charset=utf-8\.$/);
    assert.equal(num(/: ([\d,]+) bytes/.exec(note)?.[1] ?? ""), answer.content.length);
    // The file's first lines, as the lesson prints them, are the table's head and first row.
    const fence = LESSON.fences("The graph in other formats", "text")[0].trimEnd().split("\n").map((l) => l.split("\t"));
    const head = await exp.locator("table.fc-table th").allTextContents();
    const rows = await htmlTable(exp.locator("table.fc-table"));
    assert.deepEqual(head, fence[0]);
    assert.deepEqual(rows[0], fence[1]);
    assert.equal(rows.length + 1, num(/, ([\d,]+) lines/.exec(note)?.[1] ?? ""), "a row a line after the head");
    assert.equal(await exp.locator(".fc-name").textContent(), "journey.tsv");
    const file = await downloaded(exp.locator("button.fc-save"));
    assert.equal(await exp.locator("button.fc-save").textContent(), "Save journey.tsv");
    assert.equal(file.name, "journey.tsv");
    assert.deepEqual(file.bytes, answer.content);
    // A place name's cell is bold; an O is not.
    const london = rows.findIndex((r) => r[4] === "London");
    assert.ok(london >= 0);
    assert.equal(await exp.locator("table.fc-table tr:has(td)").nth(london).locator("td.fc-marked b").count(), 1);
    assert.equal(await exp.locator("table.fc-table tr:has(td)").nth(0).locator("td.fc-marked").count(), 0);
    await oneTableStop(page, exp.locator("div.fc-box"), "file");
  });
});

test("export's Format offers the seven formats of the lesson's table; each runs and draws its file under the extension the lesson gives", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { graph, export: exp }) => {
    await saved(graph);
    const lessonFormats = LESSON.table("The graph in other formats");
    const ids = lessonFormats.map((r) => r[0].replaceAll("`", ""));
    assert.deepEqual(ids, ["brat", "conllu", "csv", "jsonld", "markdown", "tsv", "warc"]);
    // The block's own first, then the others in the server's order, which is the lesson's.
    const offered = await exp.locator("select option").evaluateAll((os) => os.map((o) => (o as HTMLOptionElement).value));
    assert.deepEqual(offered, ["tsv", ...ids.filter((f) => f !== "tsv")]);
    const labels = await exp.locator("select option").allTextContents();
    assert.ok(labels.every((l, i) => l.startsWith(`${offered[i]}: `)), labels.join(" | "));
    for (const [k, id] of ids.entries()) {
      const ext = lessonFormats[k][1].replaceAll("`", "").replace(/^\./, "");
      await exp.locator("select").selectOption(id);
      await run(exp, ".fc-card");
      const note = await formatNote(exp);
      assert.match(note, new RegExp(`^journey\\.${ext}: [\\d,]+ bytes?, [\\d,]+ lines?, [^,]+.*\\.$`), `${id}: ${note}`);
      // The table of formats is the lesson's, format and file, with the one on show marked.
      const formats = await htmlTable(exp.locator("table.fc-formats"));
      assert.deepEqual(formats.map((r) => [r[0], r[2]]), lessonFormats.map((r) => [r[0].replaceAll("`", ""), r[1].replaceAll("`", "")]), "the formats table is the lesson's");
      assert.equal(await exp.locator("table.fc-formats tr[aria-current=true] th").textContent(), id);
      assert.equal(await exp.locator(".fc-binary").count(), id === "warc" ? 1 : 0, `${id}: the line that says the file is binary`);
      const lines = num(/, ([\d,]+) lines?/.exec(note)?.[1] ?? "");
      if (id === "tsv" || id === "csv") assert.equal((await exp.locator("table.fc-table tr:has(td)").count()) + 1, lines, `${id}: a row a line`);
      else assert.equal(await exp.locator(".fc-text .fc-line").count(), lines, `${id}: the lines numbered`);
      const file = await downloaded(exp.locator("button.fc-save"));
      assert.equal(file.name, `journey.${ext}`);
      assert.equal(file.bytes.length, num(/: ([\d,]+) bytes?/.exec(note)?.[1] ?? ""), `${id}: the file saved is the size the note gives`);
    }
    await oneTableStop(page, exp.locator("div.fc-formats-box"), "formats");
  });
});

test("a format that needs a layer this graph does not have goes from Format when the first block has run, and the block's own takes its place", async () => {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const page = await open(browser, { width: 1280, height: 900, reducedMotion: "reduce" }, errors);
    // The server's own list, and one more format, which needs a layer that no step of the lesson writes.
    await page.route("**/ListOutputFormats", async (route) => {
      const response = await route.fetch();
      const { formats } = fromBinary(ListOutputFormatsResponseSchema, await response.body());
      const more = create(OutputFormatDescriptorProtoSchema, { formatId: "letters", displayName: "Letters", fileExtension: "txt", requiredLayers: ["turbo:tokens", "turbo:letters"] });
      await route.fulfill({ response, body: Buffer.from(toBinary(ListOutputFormatsResponseSchema, create(ListOutputFormatsResponseSchema, { formats: [more, ...formats] }))) });
    });
    const find: Find = await openLesson(page, BASE, PATH, 3);
    const [graph, exp] = [find("graph"), find("export")];
    const format = exp.locator("select");
    const offered = (): Promise<string[]> => format.locator("option").evaluateAll((os) => os.map((o) => (o as HTMLOptionElement).value));
    assert.deepEqual((await offered()).slice(0, 2), ["tsv", "letters"], "every format of the server until there is a graph");
    await format.selectOption("letters");
    await run(graph);
    const fitting = await offered();
    assert.ok(!fitting.includes("letters") && fitting.includes("csv"), fitting.join(" "));
    assert.equal(await format.inputValue(), "tsv");
    assert.equal(await status(exp).textContent(), "Changed. Press Run.");
    await run(exp, ".fc-card");
    assert.match(await formatNote(exp), /^journey\.tsv: /, "the run sends the format on show");
    assert.deepEqual((await htmlTable(exp.locator("table.fc-formats"))).map((r) => r[0]).sort(), [...fitting].sort(), "the table under the file has the same formats");
    // A choice that the next graph can be written to as well stays.
    await format.selectOption("csv");
    await run(exp, ".fc-card");
    await run(graph);
    assert.deepEqual([await format.inputValue(), await offered()], ["csv", fitting]);
    assert.match(await formatNote(exp), /^journey\.csv: /, "the answer on show stays too");
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("running the first block again puts one line over the answers of roundtrip and export, and each line goes with that block's next run", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { graph, roundtrip, export: exp }) => {
    await run(graph);
    await run(roundtrip);
    await run(exp, ".fc-card");
    const stale = (block: Locator): Locator => block.locator(".turbo-answer > p.turbo-stale");
    assert.deepEqual([await stale(roundtrip).count(), await stale(exp).count()], [0, 0]);
    await run(graph);
    for (const block of [roundtrip, exp]) {
      assert.equal(await stale(block).count(), 1);
      assert.equal(await stale(block).textContent(), STALE);
      assert.equal(await stale(block).getAttribute("role"), "note");
    }
    // Once more: still one line each.
    await run(graph);
    assert.deepEqual([await stale(roundtrip).count(), await stale(exp).count()], [1, 1]);
    await run(roundtrip);
    assert.equal(await stale(roundtrip).count(), 0, "roundtrip's next run takes its line away");
    assert.equal(await stale(exp).count(), 1, "export keeps its own until it runs");
    await run(exp, ".fc-card");
    assert.equal(await stale(exp).count(), 0);
  });
});

test("a changed text in the first block makes a new graph, and roundtrip then sends the new graph's bytes", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { graph, roundtrip }) => {
    const first = await saved(graph);
    await boxes(graph).fill(LINES.slice(0, 4).join("\n"));
    const second = await saved(graph);
    assert.notEqual(second.length, first.length, "another text, another graph");
    assert.ok((await graphNote(graph)).includes(`The graph is ${grouped(second.length)} bytes.`));
    const sent = calls(page, ROUNDTRIP);
    await run(roundtrip);
    assert.deepEqual(fromBinary(DocumentGraphRequestSchema, sent.bodies[0]).graph, second);
    assert.equal(await status(roundtrip).textContent(), `${grouped(second.length)} bytes sent, ${grouped(second.length)} came back: every byte is the same.`);
  });
});

// A finger cannot point: a reading once showed only while the finger was
// down, since a lifted finger leaves the part it pressed, and a tap on a
// row of the table did nothing.
test("on a touch screen at 390 px a tap holds the strip's widest part, and a second later still; a tap on a row holds that row; a tap elsewhere and Escape let go", async () => {
  const browser: Browser = await chromium.launch();
  try {
    const errors: string[] = [];
    const context = await browser.newContext({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true, reducedMotion: "reduce", colorScheme: "dark" });
    const page = await context.newPage();
    page.on("pageerror", (e) => errors.push(`page error: ${e.message}`));
    page.on("console", (m) => m.type() === "error" && errors.push(`console: ${m.text()}`));
    const find = await openLesson(page, BASE, PATH, 3);
    const [graph, roundtrip] = [find("graph"), find("roundtrip")];
    await run(graph);
    await run(roundtrip);
    const table = await htmlTable(partsTable(roundtrip));
    const lit = (): Promise<number[]> => litRows(partRows(roundtrip));
    const centre = async (l: Locator): Promise<[number, number]> => {
      await l.scrollIntoViewIfNeeded();
      const b = await l.boundingBox();
      if (!b) throw new Error("no box to tap");
      return [b.x + b.width / 2, b.y + b.height / 2];
    };
    // The widest part of the strip (on the lesson's model the body of the vectors; on the runner's tiny models another).
    const drawn = await pieces(roundtrip).evaluateAll((gs) => gs.map((g) => Number(g.querySelector("rect.base")?.getAttribute("width"))));
    const widest = drawn.indexOf(Math.max(...drawn));
    const want = (await pieces(roundtrip).nth(widest).getAttribute("aria-label")) ?? "";
    assert.match(want, /^The body of turbo:[^:]+: bytes \d+ to \d+, /);
    await page.touchscreen.tap(...(await centre(pieces(roundtrip).nth(widest))));
    assert.equal(await line(roundtrip), want, "a tap on the strip reads the part");
    await page.waitForTimeout(1000);
    assert.equal(await line(roundtrip), want, "and a second later the reading is still there");
    const layer = /^The body of (\S+): /.exec(want)?.[1];
    assert.deepEqual(await lit(), [table.findIndex((r) => r[0] === layer)], "its layer's row is lit");
    assert.equal(await roundtrip.locator(".tp-ring.on").count(), 1);
    if (SHOTS) await roundtrip.locator(".tp-figure").screenshot({ path: `${SHOTS}/graph-tape-held-390.png` });
    // On a machine with a mouse as well, the browser sends a mouse that has not moved an enter when the page moves under it. That is no pointing, and the finger's part stays.
    const other = pieces(roundtrip).nth(widest === 3 ? 4 : 3);
    await page.mouse.move(5, 5);
    await page.touchscreen.tap(...(await centre(pieces(roundtrip).nth(widest))));
    await other.dispatchEvent("pointerenter", { pointerType: "mouse", clientX: 5, clientY: 5 });
    assert.equal(await line(roundtrip), want, "a mouse at rest does not take the finger's part away");
    await other.dispatchEvent("pointerenter", { pointerType: "mouse", clientX: 50, clientY: 50 });
    assert.equal(await line(roundtrip), await other.getAttribute("aria-label"), "a mouse that moves points as ever");
    await other.dispatchEvent("pointerleave", { pointerType: "mouse", clientX: 50, clientY: 50 });
    assert.equal(await line(roundtrip), want, "and when it leaves, the finger's part is back");
    // A tap on a row of the table holds that row.
    for (const k of [2, 6]) {
      const [name, start, size, share] = table[k];
      await page.touchscreen.tap(...(await centre(partRows(roundtrip).nth(k))));
      await page.waitForTimeout(1000);
      assert.equal(await line(roundtrip), `The ${name}: bytes ${start} to ${Number(start) + num(size)}, ${size} bytes, ${share} of the graph.`, `a tap on row ${k + 1}, a second later`);
      assert.deepEqual(await lit(), [k]);
    }
    // A tap elsewhere lets go.
    await page.touchscreen.tap(...(await centre(page.locator("h2").filter({ hasText: "The graph as bytes" }))));
    assert.equal(await line(roundtrip), IDLE, "a tap away from the strip and the table lets go");
    assert.deepEqual(await lit(), []);
    assert.equal(await roundtrip.locator(".tp-ring.on").count(), 0);
    // Escape lets go too.
    await page.touchscreen.tap(...(await centre(pieces(roundtrip).nth(widest))));
    assert.equal(await line(roundtrip), want);
    await page.keyboard.press("Escape");
    assert.equal(await line(roundtrip), IDLE, "Escape lets go");
    // At 390 px nothing leaves its block and the page does not scroll sideways.
    const [page_, window_] = await widths(page);
    assert.ok(page_ <= window_, `the page is ${page_} px wide in a window of ${window_}`);
    assert.deepEqual(await outsideBlocks(page), []);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("the mouse still points: entering a part reads it and leaving lets go, with nothing held after", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { graph, roundtrip }) => {
    await run(graph);
    await run(roundtrip);
    await page.mouse.move(1, 1);
    const last = pieces(roundtrip).last();
    await last.hover();
    assert.equal(await line(roundtrip), await last.getAttribute("aria-label"));
    await page.mouse.click(1, 1);
    assert.equal(await line(roundtrip), IDLE, "the mouse leaving lets go; a click does not hold");
  });
});

test("Show the call with a number in Change byte says which bit of which byte the block flips, and follows the box", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { graph, roundtrip }) => {
    const bytes = await saved(graph);
    const flip = roundtrip.locator("details.turbo-call .tp-call-flip");
    await shownCall(roundtrip);
    assert.equal(await flip.count(), 0, "no line with Change byte empty");
    for (const at of [100, 4, bytes.length - 1]) {
      await change(roundtrip).fill(String(at));
      const call = await shownCall(roundtrip);
      assert.equal(call.get("graph"), `${bytes.length} bytes`);
      assert.equal(await flip.count(), 1, `one line for ${at}`);
      assert.equal(await flip.textContent(), flipSays(at, bytes[at]));
    }
    await change(roundtrip).fill("100");
    assert.equal(await flip.textContent(), "Before it sends the graph, the block flips the lowest bit of byte 100: 73 s becomes 72 r.");
    if (SHOTS) await roundtrip.locator("details.turbo-call").screenshot({ path: `${SHOTS}/graph-roundtrip-call-change.png` });
    await change(roundtrip).fill("abc");
    assert.equal(await flip.count(), 0, "no line for a box that names no byte");
    await change(roundtrip).fill("");
    await shownCall(roundtrip);
    assert.equal(await flip.count(), 0);
  });
});

// An open "Show the call" once kept the sentence that no graph was kept
// after the first block had run, until a setting changed.
test("an open Show the call on roundtrip and export follows the graph the first block saves", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { graph, roundtrip, export: exp }) => {
    // The panel's own box is the first box under the summary; the Rust program's comes after it.
    const panel = (block: Locator): Locator => block.locator("details.turbo-call > div:first-of-type > p");
    const sentence = `This block cannot show the call for these settings: ${missing(NAME)}`;
    for (const block of [roundtrip, exp]) {
      await block.locator("details.turbo-call summary").click();
      await block.page().waitForFunction((p) => (p as Element).textContent !== "", await panel(block).elementHandle());
      assert.equal(await panel(block).textContent(), sentence);
    }
    const first = await saved(graph);
    for (const block of [roundtrip, exp]) {
      await block.locator("details.turbo-call table.turbo-fields").waitFor();
      assert.equal((await htmlTable(block.locator("details.turbo-call table.turbo-fields"))).find((r) => r[0] === "graph")?.[2], `${first.length} bytes`);
      assert.equal(await panel(block).count(), 0, "the sentence is gone");
    }
    // A new graph: the open panels list its size.
    await boxes(graph).fill(LINES.slice(0, 4).join("\n"));
    const second = await saved(graph);
    assert.notEqual(second.length, first.length);
    for (const block of [roundtrip, exp]) assert.equal((await htmlTable(block.locator("details.turbo-call table.turbo-fields"))).find((r) => r[0] === "graph")?.[2], `${second.length} bytes`);
  });
});

test("the box Change byte has its label as its accessible name, and the tape's slider reads as its counter", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (_page, { graph, roundtrip }) => {
    const named = roundtrip.getByRole("textbox", { name: "Change byte", exact: true });
    assert.equal(await named.count(), 1);
    assert.ok(await named.evaluate((b, other) => b === other, await change(roundtrip).elementHandle()), "the box named Change byte is the box");
    await run(graph);
    await run(roundtrip);
    const frames = await frameCount(roundtrip);
    for (const k of [frames - 1, 0, Math.floor(frames / 2)]) {
      if (k !== frames - 1) await seek(roundtrip, k);
      const words = (await counter(roundtrip).textContent()) ?? "";
      assert.equal(words, `Frame ${k + 1} of ${frames}`);
      assert.equal(await scrubber(roundtrip).getAttribute("aria-valuetext"), words, `the slider at frame ${k + 1}`);
    }
  });
});

test("the parts table, with its layer count row, is no wider than its box at 1280 px", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce", colorScheme: "light" }, async (page, { graph, roundtrip }) => {
    await run(graph);
    await run(roundtrip);
    const [table, box] = await Promise.all([partsTable(roundtrip).boundingBox(), partsBox(roundtrip).boundingBox()]);
    assert.ok(table && box && table.width <= box.width + 0.5, `the table is ${table?.width} px in a box of ${box?.width}`);
    assert.equal((await htmlTable(partsTable(roundtrip)))[6][0], COUNT);
    if (SHOTS) await partsBox(roundtrip).screenshot({ path: `${SHOTS}/graph-parts-table-1280.png` });
    assert.deepEqual(await outsideBlocks(page), []);
  });
});

// A layer's name under two or three cells of the lens once ran out of the
// figure and made the page wider than a phone.
test("at 390 px the lens keeps a layer's name under its own cells: wherever the changed byte lies in the last record's first bytes, the page does not scroll sideways", async () => {
  await onLesson({ width: 390, height: 844, reducedMotion: "reduce", colorScheme: "dark" }, async (page, { graph, roundtrip }, errors) => {
    await run(graph);
    await run(roundtrip);
    const table = await htmlTable(partsTable(roundtrip));
    const [name, start] = table[table.length - 1];
    let named = 0;
    for (let at = Number(start) - 12; at < Number(start) + 12; at += 2) {
      await change(roundtrip).fill(String(at));
      await press(roundtrip);
      const labels = roundtrip.locator(".tp-bracket span.tp-name");
      for (let i = 0; i < (await labels.count()); i++) {
        if ((await labels.nth(i).getAttribute("title")) !== name) continue;
        named++;
        const [label, cells] = await labels.nth(i).evaluate((l) => [l.getBoundingClientRect().right, l.parentElement?.getBoundingClientRect().right ?? 0]);
        assert.ok(label <= cells + 0.5, `byte ${at}: the name ends at ${label} px, its cells at ${cells}`);
      }
      const [wide, high] = await widths(page);
      assert.ok(wide <= high, `byte ${at}: the page is ${wide} px wide in a window of ${high}`);
      assert.deepEqual(await outsideBlocks(page), [], `byte ${at}`);
    }
    // The server refuses some of these graphs, and the browser logs a line for each; nothing else is logged.
    assert.deepEqual(errors.splice(0).filter((e) => !REFUSED_LOG.test(e)), []);
    assert.ok(named >= 2, `the lens named the last layer ${named} times`);
  });
});

test("a graph replaced during a call marks the late answer as stale", async () => {
  await onLesson({ width: 1280, height: 900, reducedMotion: "reduce" }, async (page, { graph, roundtrip, export: exp }) => {
    await run(graph);
    for (const [method, block] of [[ROUNDTRIP, roundtrip], [FORMAT, exp]] as const) {
      await page.route("**/" + method, async (route) => {
        await boxes(graph).fill(method === ROUNDTRIP ? "Fogg left London." : "Fogg reached Suez.");
        await run(graph);
        await route.continue();
      }, { times: 1 });
      await press(block);
      assert.deepEqual(await block.locator(".turbo-stale").allTextContents(), [STALE]);
      await press(block);
      assert.equal(await block.locator(".turbo-stale").count(), 0);
    }
  });
});
