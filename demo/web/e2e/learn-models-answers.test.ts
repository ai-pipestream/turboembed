// What the four models of the lesson "Loading models" answer, as their
// cards show it, held to the answers the page got by rules written here;
// another question and another sample; and the block on a phone. The
// models are the repository's tiny test bundles (models-page.ts), whose
// answers mean nothing: what is held is that the card shows them.

import assert from "node:assert/strict";
import { after, test } from "node:test";
import { fromBinary } from "@bufbuild/protobuf";
import type { Locator, Page } from "playwright";
import { ModelInferRequestSchema } from "../src/gen/open_inference_grpc_pb.js";
import { AnalyzePipelineRequestSchema } from "../src/gen/turbo_analysis_pb.js";
import type { TypedDocumentResult } from "../src/gen/turbo_typed_annotations_pb.js";
import { calls, changed, message, outsideBlocks, widths } from "./lesson-page.js";
import {
  analyses,
  built,
  card,
  DESK,
  drop,
  folded,
  goButton,
  IDS,
  installAll,
  installCard,
  legal,
  LESSON,
  logBox,
  logRows,
  MODELS,
  notNowButton,
  onFresh,
  runBlock,
  terms,
  testCatalog,
} from "./models-page.js";

const CATALOG_FILE = testCatalog();
after(() => drop(CATALOG_FILE));

interface Word {
  text: string;
  sentence: number;
}

/** The words of an answer, each with the number of the sentence whose bytes hold it. */
function wordsOf(typed: TypedDocumentResult): Word[] {
  const bytes = new TextEncoder().encode(typed.rawText);
  const spans = (id: string): [number, number][] => (typed.layers.find((l) => l.id === id)?.annotations ?? []).map((a) => [a.spans[0].start, a.spans[a.spans.length - 1].end]);
  const sentences = spans("turbo:sentences").sort((a, b) => a[0] - b[0]);
  return spans("turbo:tokens").map(([start, end]) => ({ text: new TextDecoder().decode(bytes.subarray(start, end)), sentence: sentences.findIndex(([s, e]) => s <= start && end <= e) + 1 }));
}

const annotations = (typed: TypedDocumentResult, id: string) => typed.layers.find((l) => l.id === id)?.annotations ?? [];

interface Arc {
  head: number | null;
  relation: string;
}

function arcsOf(typed: TypedDocumentResult): Map<number, Arc> {
  return new Map(annotations(typed, "turbo:dependencies").flatMap((a) => (a.value.case === "dependency" ? [[a.value.value.targetIndex, { head: a.value.value.headIndex ?? null, relation: a.value.value.relation }] as [number, Arc]] : [])));
}

/** Whether the first `n` words hang as one tree: one root, every word an arc to a word among them, and no circle. */
function isTree(n: number, arcs: Map<number, Arc>): boolean {
  let roots = 0;
  for (let i = 0; i < n; i++) {
    let at: number | null = i;
    for (let steps = 0; at !== null; steps++) {
      const arc: Arc | undefined = arcs.get(at);
      if (!arc || steps > n || (arc.head !== null && arc.head >= n)) return false;
      at = arc.head;
    }
    if (arcs.get(i)?.head === null) roots++;
  }
  return roots === 1;
}

/** The rows of "Every word", the rows that name a sentence left out. */
function everyWord(c: Locator): Promise<string[][]> {
  return c.locator("details.ms-every tbody tr:not(.ms-sentence)").evaluateAll((rs) => rs.map((r) => [...r.children].map((d) => d.textContent ?? "")));
}

/** Holds a drawn tree to its arcs: every word of the sentence once, each one branch step under the word it depends on. */
async function holdTree(c: Locator, words: string[], arcs: Map<number, Arc>): Promise<void> {
  const lines = ((await c.locator("pre.ms-tree").textContent()) ?? "").split("\n");
  assert.equal(lines.length, words.length, "one line a word");
  const open: number[] = [];
  const placed = new Set<number>();
  for (const text of lines) {
    const [, branch, word, label] = /^([\u2502\u251c\u2514\u2500 ]*)(\S+)\s+(\S+)$/.exec(text) ?? [];
    assert.ok(word, `a line of the tree: "${text}"`);
    const depth = branch.length / 3;
    const parent = depth ? open[depth - 1] : null;
    const i = words.findIndex((w, k) => w === word && !placed.has(k) && arcs.get(k)?.head === parent && arcs.get(k)?.relation === label);
    assert.ok(i >= 0, `"${text}" stands under the word it depends on`);
    placed.add(i);
    open.length = depth;
    open.push(i);
  }
  assert.equal(placed.size, words.length);
}

const NO_TREE = "The model's answer for this sentence is not a tree.";

test("the tags, the tree and the lemmas are the answers' own, and Every word has all 42 words", async () => {
  await onFresh(CATALOG_FILE, DESK, async (page, block) => {
    const analysis = analyses(page);
    await runBlock(block);
    await installAll(block);
    const [, pos, deps, lemmas] = await analysis.read();
    LESSON.says("**Every word** has all 42.");

    const tagged = wordsOf(pos);
    assert.equal(tagged.length, 42);
    const tags = new Map(annotations(pos, "turbo:pos").flatMap((a) => (a.value.case === "posTag" ? [[a.value.value.targetIndex, a.value.value.tag] as [number, string]] : [])));
    const second = card(block, IDS[1]);
    const firstSentence = tagged.flatMap((w, i) => (w.sentence === 1 ? [[w.text, tags.get(i) ?? ""]] : []));
    assert.equal(firstSentence.length, 12);
    assert.deepEqual(await second.locator("ol.ms-pairs li").evaluateAll((ls) => ls.map((l) => [l.querySelector(".ms-word")?.textContent ?? "", l.querySelector(".ms-tag")?.textContent ?? ""])), firstSentence);
    assert.deepEqual(await second.locator("table.ms-key tbody td:first-child").allTextContents(), [...new Set(firstSentence.map((p) => p[1]).filter(Boolean))]);
    assert.deepEqual((await everyWord(second)).map((r) => [r[1], r[2]]), tagged.map((w, i) => [w.text, tags.get(i) ?? ""]));

    const parsed = wordsOf(deps);
    const arcs = arcsOf(deps);
    const third = card(block, IDS[2]);
    const sentence = parsed.filter((w) => w.sentence === 1).map((w) => w.text);
    if (isTree(sentence.length, arcs)) await holdTree(third, sentence, arcs);
    else {
      assert.equal(await third.locator("pre.ms-tree").count(), 0);
      assert.equal(await third.locator("section.ms-result p.ms-line").textContent(), NO_TREE);
    }
    assert.deepEqual(
      (await everyWord(third)).map((r) => [r[1], r[2], r[3]]),
      parsed.map((w, i) => {
        const arc = arcs.get(i);
        return [w.text, !arc ? "" : arc.head === null ? "none" : `${parsed[arc.head].text} (${arc.head + 1})`, arc?.relation ?? ""];
      }),
    );

    const read = wordsOf(lemmas);
    const lemma = new Map(annotations(lemmas, "turbo:lemmas").flatMap((a) => (a.value.case === "lemma" ? [[a.value.value.targetIndex, a.value.value.lemma] as [number, string]] : [])));
    const fourth = card(block, IDS[3]);
    const differ = read.flatMap((w, i) => (lemma.get(i) && lemma.get(i)?.toLowerCase() !== w.text.toLowerCase() ? [[w.text, lemma.get(i) ?? ""]] : []));
    assert.deepEqual(await fourth.locator("table.ms-lemmas tbody tr").evaluateAll((rs) => rs.map((r) => [...r.children].map((d) => d.textContent ?? ""))), differ);
    assert.deepEqual((await everyWord(fourth)).map((r) => [r[1], r[2]]), read.map((w, i) => [w.text, lemma.get(i) ?? ""]));
  });
});

test("an answer that is a tree is drawn as one, each word under the word it depends on", async () => {
  await onFresh(CATALOG_FILE, DESK, async (page, block) => {
    // The server's answer for the dependencies card, its arcs replaced by a known tree: the third word at the root, the others in chains of two under it.
    const arcs = new Map<number, Arc>();
    await changed(
      page,
      (typed) => {
        for (const a of annotations(typed, "turbo:dependencies")) {
          if (a.value.case !== "dependency") continue;
          const i = a.value.value.targetIndex;
          const head = i === 2 ? undefined : i % 2 === 0 || i === 1 ? 2 : i - 1;
          a.value.value.headIndex = head;
          a.value.value.relation = head === undefined ? "root" : head === 2 ? "obl" : "case";
          arcs.set(i, { head: head ?? null, relation: a.value.value.relation });
        }
      },
      (request) => request.steps.includes("turbo-tagger:dependencies"),
    );
    const analysis = analyses(page);
    await runBlock(block);
    await goButton(card(block, IDS[2])).click();
    await card(block, IDS[2]).locator("button.ms-agree").click();
    await card(block, IDS[2]).locator("pre.ms-tree").waitFor();
    const [, deps] = await analysis.read();
    const words = wordsOf(deps).filter((w) => w.sentence === 1).map((w) => w.text);
    await holdTree(card(block, IDS[2]), words, arcs);
    const third = card(block, IDS[2]);
    assert.equal(await third.locator("section.ms-result p.ms-line").textContent(), "The first sentence as a tree: each word under the word it depends on.");
    assert.deepEqual(await third.locator("table.ms-key tbody td:first-child").allTextContents(), ["root", "obl", "case"]);
  });
});

test("another question, then another sample: the model gets the new question first and the sample's sentences after it, and two lines of the sample are sent as one text", async () => {
  await onFresh(CATALOG_FILE, DESK, async (page, block) => {
    await runBlock(block);
    await installCard(block, IDS[0]);
    const first = card(block, IDS[0]);
    const asked = calls(page, "ModelInfer");
    const analysed = calls(page, "AnalyzeDocumentProgressive");
    const texts = (i: number): string[] => (fromBinary(ModelInferRequestSchema, asked.bodies[i]).inputs[0].contents?.bytesContents ?? []).map((b) => new TextDecoder().decode(b));
    const sample = (i: number): string => fromBinary(AnalyzePipelineRequestSchema, message(analysed.bodies[i], true)).text;
    const tried = async (): Promise<void> => {
      await runBlock(block);
      await first.locator("section.ms-result").waitFor();
    };
    const question = "Who was waiting in India?";
    LESSON.says(`Type **${question}** into the box above the sample and click **Run**.`);
    await block.locator(".turbo-lines input").fill(question);
    await tried();
    assert.equal(texts(0)[0], question);
    assert.equal(texts(0).length, 4);
    assert.equal(texts(0)[2], "He had bet \u00a320,000 that he would be back in eighty days.");
    assert.ok((await folded(first.locator("section.ms-result p.ms-line"))).startsWith(`"${question}" is closest to `));

    await block.locator(".turbo-lines textarea").fill("Fix was a detective.\nHe waited in Bombay.");
    await tried();
    assert.equal(sample(1), "Fix was a detective. He waited in Bombay.");
    assert.deepEqual(texts(1), [question, "Fix was a detective.", "He waited in Bombay."]);
    assert.equal(await first.locator("table.ms-scores tbody tr").count(), 2);
    assert.deepEqual(await block.locator("p.ms-text .ms-no").allTextContents(), ["1", "2"]);
    assert.equal(MODELS[0].kind, "embeddings");
  });
});

test("a sample with people in it: the list has an Alice and a Mary, and only Paris is a place, in the text, on the first card and in the table of the calls", async () => {
  await onFresh(CATALOG_FILE, DESK, async (page, block) => {
    LESSON.says("Change the sample. It is a box too, so every card can run on a sentence of your own.");
    const answered = analyses(page);
    await block.locator(".turbo-lines textarea").fill("Alice was beginning to get very tired of reading. Mary Ann left Paris.");
    await runBlock(block);
    // The server's answer has all three, two of them with a low score.
    const [typed] = await answered.read();
    const names = typed.layers.flatMap((l) => l.annotations).filter((a) => a.value.case === "entity" && a.value.value.tagset === "turbo-geo:names");
    assert.deepEqual(names.map((a) => [typed.rawText.slice(a.spans[0].start, a.spans[0].end), a.probability]), [["Alice", 0.15], ["Mary", 0.15], ["Paris", 0.8]]);
    // A mark has the name of its kind under it.
    assert.deepEqual(await block.locator("p.ms-text .ms-spot").evaluateAll((ms) => ms.map((m) => [m.getAttribute("data-in"), m.textContent])), [["place", "Parisplace"]]);
    assert.deepEqual(await built(block).locator("table.ms-found tr").evaluateAll((rs) => rs.map((r) => [...r.children].map((c) => c.textContent))), [["Sentences", "2"], ["Places", "Paris"], ["Dates", "none in this sample"], ["Money", "none in this sample"]]);
    assert.equal((await logRows(block))[3][3], "2 sentences, 1 place, 0 dates, 0 amounts of money");
  });
});

/** What a phone must hold of the block: no sideways scroll, every control inside it, and buttons a finger can press. */
async function phoneHolds(page: Page, block: Locator, when: string): Promise<void> {
  const [wide, window] = await widths(page);
  assert.ok(wide <= window, `${when}: the page is ${wide} px wide in a window of ${window} px`);
  assert.deepEqual(await outsideBlocks(page), [], `${when}: every control stays inside the block`);
  const low = await block.locator(".turbo-answer button").evaluateAll((bs) =>
    bs.flatMap((b) => {
      const r = b.getBoundingClientRect();
      return r.width && r.height < 44 ? [`${(b.textContent ?? "").trim()} (${r.height} px)`] : [];
    }),
  );
  assert.deepEqual(low, [], `${when}: every button is at least 44 px tall`);
}

/** Holds `box` to be a box of its own that scrolls up and down and ends inside the block. */
async function scrollBox(block: Locator, box: Locator, what: string, taller: boolean): Promise<void> {
  const [overflow, scrolls, right] = await box.evaluate((b) => [getComputedStyle(b).overflowY, b.scrollHeight > b.clientHeight, b.getBoundingClientRect().right] as [string, boolean, number]);
  assert.ok(overflow === "auto" || overflow === "scroll", `${what} scrolls in a box of its own (overflow-y ${overflow})`);
  if (taller) assert.ok(scrolls, `${what} is taller than its box`);
  assert.ok(right <= (await block.evaluate((b) => b.getBoundingClientRect().right)) + 0.5, `${what}'s box ends inside the block`);
}

for (const colorScheme of ["light", "dark"] as const) {
  test(`at 390 px (${colorScheme}), after Run, with the terms open and with all four loaded: no sideways scroll, every control inside the block, and every button in the answer at least 44 px tall`, async () => {
    await onFresh(CATALOG_FILE, { width: 390, height: 844, colorScheme }, async (page, block) => {
      await runBlock(block);
      await phoneHolds(page, block, "after Run");
      const third = card(block, IDS[2]);
      await goButton(third).click();
      await terms(third).waitFor();
      await phoneHolds(page, block, "with the terms open");
      await scrollBox(block, legal(third), "the licence's text", true);
      await notNowButton(third).click();
      await installAll(block);
      await phoneHolds(page, block, "with all four loaded");
      await block.locator("details.ms-log summary").click();
      for (const summary of await block.locator("details.ms-every summary").all()) await summary.click();
      await phoneHolds(page, block, "with the tables open");
      await scrollBox(block, logBox(block), "the table of calls", true);
    });
  });
}
