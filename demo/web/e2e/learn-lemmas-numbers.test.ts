// What the lesson "Stemming, lemmas and stopwords" says about lemmas, on
// the real model it names. That is 618.5 MiB with a licence to agree to,
// so no test fetches it or agrees for anybody: TURBO_MANUAL_MODELS_SERVER
// names a server that has it loaded, as for the Rust programs' tests
// (examples/manual/README.md), and this file's page is one in front of
// that server. It only reads and runs the model. Without the variable
// these tests are skipped.

import assert from "node:assert/strict";
import { test } from "node:test";
import type { Locator, Page } from "playwright";
import { boxes, htmlTable, narrations, run } from "./lesson-page.js";
import { LESSON, onLesson, stackOf } from "./stems-page.js";

const SERVER = process.env.TURBO_MANUAL_MODELS_SERVER;
const skip = !SERVER;

const lesson = async (body: (page: Page, lemmas: Locator) => Promise<void>): Promise<void> => {
  const stack = await stackOf({ running: SERVER });
  await onLesson(stack.url, { width: 1280, height: 1000, reducedMotion: "reduce" }, (page, { lemmas }) => body(page, lemmas));
};
/** The table's row for each word: the word, its part of speech, its stem and its lemma. */
const table = (block: Locator): Promise<string[][]> => htmlTable(block.locator(".lm-table"));

test("the lesson's text has one stem with two lemmas and one lemma with three stems", { skip }, async () => {
  await lesson(async (_page, lemmas) => {
    await run(lemmas);
    assert.deepEqual(await narrations(lemmas), [
      "30 words, of which 15 are stopwords. The other 15 are listed in the order of the text.",
      "The stemmer cuts endings off. It looks at one word at a time and makes 14 stems of the 15 words.",
      "The model reads whole sentences. In one place “left” is a verb, in another an adjective.",
      "It also gives each word its lemma, the form that a dictionary lists it under: 13 lemmas.",
      "The stem “left” belongs to 2 different words here, “leave” and “left”. A search by stem cannot tell them apart.",
      "“went”, “gone” and “goes” have 3 stems and one lemma, “go”. A search by lemma finds them all.",
    ]);
    const rows = await table(lemmas);
    // The program's printout in the lesson has the same rows, with the tags as the model names them.
    const printed = LESSON.fences("Optional: run it from a terminal", "text")[1].split("\n").slice(3, 3 + rows.length).map((line) => line.split(/\s+/));
    assert.deepEqual(printed.map(([word, , stem, lemma]) => [word, stem, lemma]), rows.map(([word, , stem, lemma]) => [word, stem, lemma]));
    LESSON.says("so it can call the first *left* a verb with the lemma *leave* and the second an adjective with the lemma *left*.");
    LESSON.says("*Held* becomes *hold*, and *money* stays *money*, so you can show lemmas to people. The stem `monei` would only puzzle them.");
    assert.deepEqual([rows.find((r) => r[0] === "held")?.[3], rows.find((r) => r[0] === "money")?.slice(2)], ["hold", ["monei", "money"]]);
  });
});

test("the texts the lesson has the reader try answer as it says", { skip }, async () => {
  const tries: [text: string, says: string, rows: string[][]][] = [
    [
      "They were better players and they played better.",
      "The first *better* is an adjective with the lemma *good*, and the second an adverb with the lemma *well*. The model often gets the adverb wrong: try `The team played better than ever.`",
      [["better", "adjective", "better", "good"], ["better", "adverb", "better", "well"]],
    ],
    [
      "He found that the city was founded by sailors.",
      "Both verbs have the stem `found`, but their lemmas are *find* and *found*.",
      [["found", "verb", "found", "find"], ["founded", "verb", "found", "found"]],
    ],
    [
      "The cat caught the mice.",
      "The model leaves *mice* as it is. Now try `I saw three mice in the kitchen.`, and it makes *mouse* of it. It knows the edit, but doesn't always pick it.",
      [["cat", "noun", "cat", "cat"], ["caught", "verb", "caught", "catch"], ["mice", "noun", "mice", "mice"]],
    ],
    [
      "He left London.",
      "This is the first sentence of the example, without *at night*, and now the model gets it wrong. It still sees that *left* is a verb, but the lemma it gives is *left*, not *leave*.",
      [["left", "verb", "left", "left"]],
    ],
  ];
  await lesson(async (_page, lemmas) => {
    for (const [text, says, want] of tries) {
      LESSON.says(`- \`${text}\` ${says}`);
      await boxes(lemmas).fill(text);
      await run(lemmas);
      const rows = await table(lemmas);
      for (const row of want) assert.ok(rows.some((r) => r.join() === row.join()), `${text}: ${JSON.stringify(rows)}`);
    }
    // What the lesson says of the model elsewhere: a text, the word it is about, and the lemma the model gives it.
    const more: [text: string, says: string, word: string, lemma: string][] = [
      ["The team played better than ever.", "try `The team played better than ever.`", "better", "good"],
      ["cities", "a search for *cities* becomes `city`,", "cities", "city"],
      ["I saw three mice in the kitchen.", "`I saw three mice in the kitchen.`, and it makes *mouse* of it", "mice", "mouse"],
      ["They fled the city.", "so in `They fled the city.` the model cuts off only the *d*, and the lemma is `fle`.", "fled", "fle"],
      ["She was running home.", "In `She was running home.` it makes *run* of *running*,", "running", "run"],
      ["Running is fun.", "and in `Running is fun.` it makes `runne`.", "Running", "runne"],
      ["She was running home", "take the full stop off `She was running home.`, and you get `runne` there too.", "running", "runne"],
      ["went", "Send it *went* by itself and you get *went* back.", "went", "went"],
      ["running shoes", "Send it *running shoes* and you get `runne` and `shoes`.", "running", "runne"],
      ["running shoes", "Send it *running shoes* and you get `runne` and `shoes`.", "shoes", "shoes"],
    ];
    for (const [text, says, word, lemma] of more) {
      LESSON.says(says);
      await boxes(lemmas).fill(text);
      await run(lemmas);
      assert.equal((await table(lemmas)).find((r) => r[0] === word)?.[3], lemma, says);
    }
  });
});
