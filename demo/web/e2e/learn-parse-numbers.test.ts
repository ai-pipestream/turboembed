// What the lesson "Dependency parsing" says, on the real parser it
// names. That is 574.0 MiB with a licence to agree to, so no test fetches
// it or agrees for anybody: TURBO_MANUAL_MODELS_SERVER names a server
// that has it loaded, as for the Rust programs' tests
// (examples/manual/README.md), and this file's page is one in front of
// that server. It only reads and runs the model. Without the variable
// these tests are skipped.

import assert from "node:assert/strict";
import { test } from "node:test";
import type { Locator } from "playwright";
import { CAUGHT, DETECTIVE, MASTS, OLD, STORM, STORY, TELESCOPE, WAS_CAUGHT, type Written } from "../test/treefixture.js";
import { boxes, firstScreen, htmlTable, narrations, press, run } from "./lesson-page.js";
import { LESSON, MODEL, onLesson, parsed, picture, stackOf, textOf, written, type Blocks } from "./trees-page.js";

const SERVER = process.env.TURBO_MANUAL_MODELS_SERVER;
const skip = !SERVER;

const stack = () => stackOf({ running: SERVER });
const lesson = async (body: (blocks: Blocks) => Promise<void>): Promise<void> => onLesson((await stack()).url, { width: 1280, height: 1000, reducedMotion: "reduce" }, (_page, blocks) => body(blocks));
/** The words of a drawn `run parse`: each with its head, by its name alone, and its relation. */
const arcs = async (block: Locator): Promise<{ word: string; head: string; relation: string }[]> => (await htmlTable(block.locator(".dp-table"))).map(([, word, head, relation]) => ({ word, head: head.replace(/ \(\d+\)$/, ""), relation }));
/** The head and the relation of `word`, the first one that is written so. */
const arcOf = async (block: Locator, word: string): Promise<string> => {
  const found = (await arcs(block)).find((a) => a.word === word);
  return `${found?.head} ${found?.relation}`;
};
/** Each row of a drawn `run triples`: who, did, what. */
const triples = async (block: Locator): Promise<string[]> => (await htmlTable(block.locator(".svo-numbers"))).map((r) => `${r[1]} / ${r[3]} / ${r[4]}`);
const send = async (block: Locator, text: string): Promise<void> => {
  await boxes(block).fill(text);
  await run(block);
};

test("the parser gives the trees that the other tests draw", { skip }, async () => {
  const { url } = await stack();
  const texts: (readonly Written[])[] = [[DETECTIVE], [TELESCOPE, MASTS], STORY, [OLD], [CAUGHT, WAS_CAUGHT], [STORM]];
  for (const [n, sentences] of texts.entries()) {
    const text = sentences.map(([sentence]) => sentence).join("\n");
    if (n < 4) assert.equal(textOf(n), text, `the text of block ${n + 1}`);
    assert.deepEqual(written(await parsed(url, MODEL, text)), sentences.map(([, tree]) => tree), text);
  }
});

test("the lesson's four examples show what it says of them", { skip }, async () => {
  await lesson(async ({ detective, telescope, story, old }) => {
    await run(detective);
    assert.deepEqual((await narrations(detective)).slice(3), [
      "Only “arrested” has no head. It is the root of the sentence.",
      "Pick the sentence up by its root, and every other word hangs from its head.",
      "The subject of “arrested” hangs on the arc nsubj: “The detective who followed Fogg”. Its object hangs on obj: “him”.",
    ]);
    // Every relation in the lesson's table, with the words it is said of.
    const said = LESSON.table("How to read the tree").flatMap(([relation, , words]) => [...words.matchAll(/\*(\S+)\* of \*(\S+)\*/g)].map(([, word, head]) => ({ word, head, relation: relation.replaceAll("`", "") })));
    const order = (all: { word: string; head: string; relation: string }[]): string[] => all.map((a) => `${a.word} of ${a.head}: ${a.relation}`).sort();
    assert.deepEqual(order(said), order((await arcs(detective)).filter((a) => a.relation !== "root")), "the lesson's table has every arc of the tree");

    await run(telescope);
    LESSON.says("*Telescope* hangs from *saw* as `obl`");
    LESSON.says("*Masts* hangs from *ship* as `nmod`");
    assert.equal(await arcOf(telescope, "telescope"), "saw obl");
    await telescope.getByRole("tab").nth(1).click();
    assert.equal(await arcOf(telescope, "masts"), "ship nmod");

    await run(story);
    LESSON.says("Five of the seven rows are made this way.");
    LESSON.says("Look for *detective* under **who**, and you have three rows.");
    const rows = await triples(story);
    assert.equal(rows.length, 7);
    assert.equal(rows.filter((r) => /^\w+ detective /.test(r)).length, 3);
    assert.equal(rows[5], "the police / caught / The real robber");

    await run(old);
    LESSON.says("it takes *man* for the noun, makes it the root, and finds no subject and no object.");
    assert.equal(await arcOf(old, "man"), "none root");
    assert.deepEqual(await picture(old).locator(".dp-boxes .dp-box").allTextContents(), ["phrase"]);
  });
});

test("the sentences the lesson has the reader try answer as it says", { skip }, async () => {
  await lesson(async ({ detective, story }) => {
    LESSON.says("Put `Fogg paid the captain with the beard.` in the first example, and the beard hangs from *paid*");
    await send(detective, "Fogg paid the captain with the beard.");
    assert.equal(await arcOf(detective, "beard"), "paid obl");
    LESSON.says("Give it `El detective arrestó a Fogg en Liverpool.`, and you get a tree all the same, but *detective* isn't the subject in it and *Fogg* isn't the object.");
    await send(detective, "El detective arrestó a Fogg en Liverpool.");
    const spanish = await arcs(detective);
    assert.equal(spanish.length, 7);
    assert.ok(!spanish.some((a) => /^(nsubj|obj)/.test(a.relation)), JSON.stringify(spanish));

    LESSON.says("in *Fogg is a gentleman* the root is *gentleman*, and *is* hangs from it.");
    await send(detective, "Fogg is a gentleman.");
    assert.deepEqual([await arcOf(detective, "gentleman"), await arcOf(detective, "is")], ["none root", "gentleman cop"]);
    assert.equal((await narrations(detective)).at(-1), "The subject hangs on the arc nsubj: “Fogg”. The word “is” links it to “gentleman”, the root.");
    LESSON.says("*screen* is the subject of *great* and *battery* is the subject of *died*");
    await send(detective, "The screen is great but the battery died after two days.");
    assert.deepEqual([await arcOf(detective, "screen"), await arcOf(detective, "battery")], ["great nsubj", "died nsubj"]);

    const passive = "Fogg was given a medal.";
    await send(detective, passive);
    assert.deepEqual([await arcOf(detective, "Fogg"), await arcOf(detective, "medal")], ["given nsubj:pass", "given obj"]);
    await boxes(story).fill(passive);
    await press(story);
    assert.equal(await story.locator(".turbo-answer").textContent(), "None of the three patterns matched, so the table stays empty.");
    LESSON.says("Put `Fogg did not rob the bank.` in the box, and the row is *Fogg, rob, the bank*.");
    await send(story, "Fogg did not rob the bank.");
    assert.deepEqual(await triples(story), ["Fogg / rob / the bank"]);
    LESSON.says("You get the same kind of row from `The detective thought that Fogg robbed the bank.`");
    await send(story, "The detective thought that Fogg robbed the bank.");
    assert.deepEqual(await triples(story), ["Fogg / robbed / the bank"]);
    LESSON.says("`Fogg bought the ship.` and `The ship was bought by Fogg.` give two different trees, and the buyer and the purchase are the same in both.");
    await send(story, "Fogg bought the ship. The ship was bought by Fogg.");
    assert.deepEqual((await triples(story)).map((r) => r.toLowerCase()), ["fogg / bought / the ship", "fogg / bought / the ship"]);
    LESSON.says("- `The detective followed Fogg. Fogg followed the detective.` The two sentences from the top, and now they give you two different rows.");
    await send(story, "The detective followed Fogg. Fogg followed the detective.");
    assert.deepEqual(await triples(story), ["The detective / followed / Fogg", "Fogg / followed / the detective"]);
    LESSON.says("- `The police caught the robber. The robber was caught by the police.` Two orders of the words. Who caught whom stays the same.");
    await send(story, "The police caught the robber. The robber was caught by the police.");
    assert.deepEqual((await triples(story)).map((r) => r.toLowerCase()), ["the police / caught / the robber", "the police / caught / the robber"]);
  });
});

test("the tuned parser is ready on the first screen of a phone", { skip }, async () => {
  await onLesson((await stack()).url, { width: 390, height: 844, reducedMotion: "reduce" }, async (page, { detective }) => {
    const at = await firstScreen(page, detective);
    assert.ok(at.top >= 0 && at.bottom + at.room <= at.high);
    await run(detective);
    assert.equal(await arcOf(detective, "detective"), "arrested nsubj");
  });
});
