// Who did what (viz/triplestory.ts): the rows that dependency trees
// give, the frames that fill a table with them, and what is read of a row.

import assert from "node:assert/strict";
import { test } from "node:test";
import { subtree } from "../src/viz/deptree.js";
import { plain } from "../src/viz/sentence.js";
import { HEADINGS, arcsOf, cells, phraseAt, reads, rowOf, story, triplesOf } from "../src/viz/triplestory.js";
import { CAUGHT, DETECTIVE, OLD, STORY, WAS_CAUGHT, madeUp, mulberry32, treesOf, type Written } from "./treefixture.js";

const rowsOf = (...sentences: Written[]): string[] => {
  const parses = treesOf(...sentences);
  return triplesOf(parses).map((t) => Object.values(rowOf(parses, t)).join(" / ") + ` (${t.how})`);
};

test("the lesson's six sentences make seven rows", () => {
  assert.deepEqual(rowsOf(...STORY), [
    "Phileas Fogg / bet / half his fortune (own)",
    "A detective / took / him (own)",
    "A detective / followed / him (shared)",
    "Passepartout / rescued / a young widow, Aouda (own)",
    "The detective / arrested / Fogg (own)",
    "the police / caught / The real robber (passive)",
    "Aouda / married / Fogg (own)",
  ]);
});

test("the same event told from both sides makes the same row", () => {
  const rows = rowsOf(CAUGHT, WAS_CAUGHT).map((r) => r.toLowerCase());
  assert.deepEqual(rows, ["the police / caught / the robber (own)", "the police / caught / the robber (passive)"]);
});

test("a verb inside another one's phrase has a row of its own", () => {
  assert.deepEqual(rowsOf(DETECTIVE), ["who / followed / Fogg (own)", "The detective who followed Fogg / arrested / him (own)"]);
});

test("a joined verb takes the subject of the one it is joined to, unless it has its own", () => {
  // The first verb is passive, so its subject is the one that was carried off, and the second one has a subject.
  assert.deepEqual(rowsOf(["Passepartout was carried off by the raiders, and Fogg rescued him.", "3/nsubj:pass 3/aux:pass 0/root 3/compound:prt 7/case 7/det 3/obl:agent 10/cc 10/nsubj 3/conj 10/obj"]), ["the raiders / carried / Passepartout (passive)", "Fogg / rescued / him (own)"]);
  // The verb it is joined to need not be the root: Fogg left the town, not Fix.
  assert.deepEqual(rowsOf(["Fix thought that Fogg took the money and left the town.", "2/nsubj 0/root 5/mark 5/nsubj 2/ccomp 7/det 5/obj 9/cc 5/conj 11/det 9/obj"]), ["Fogg / took / the money (own)", "Fogg / left / the town (shared)"]);
  // A verb that hangs from another one by any other arc shares nothing.
  assert.deepEqual(rowsOf(["Fogg wanted to buy a ship.", "2/nsubj 0/root 4/mark 2/xcomp 6/det 4/obj"]), []);
  // One who was arrested can go on to do something.
  assert.deepEqual(rowsOf(["Fogg was arrested and lost the bet.", "3/nsubj:pass 3/aux:pass 0/root 5/cc 3/conj 7/det 5/obj"]), ["Fogg / lost / the bet (shared)"]);
  // Two nouns joined by "and" are not two verbs with one subject.
  assert.deepEqual(rowsOf(["Fogg and Aouda left.", "4/nsubj 3/cc 1/conj 0/root"]), []);
});

test("a row leaves out that something did not happen, or that someone only thought so", () => {
  assert.deepEqual(rowsOf(["Fogg did not rob the bank.", "4/nsubj 4/aux 4/advmod 0/root 6/det 4/obj"], ["The detective thought that Fogg robbed the bank.", "2/det 3/nsubj 0/root 6/mark 6/nsubj 3/ccomp 8/det 6/obj"]), ["Fogg / rob / the bank (own)", "Fogg / robbed / the bank (own)"]);
});

test("a verb with two objects, or with a subject of each kind, has one row", () => {
  assert.deepEqual(rowsOf(["Fogg paid him gold.", "2/nsubj 0/root 2/obj 2/obj"]), ["Fogg / paid / him (own)"]);
  // In "Fogg was given a medal by the queen" the row leaves out the medal.
  assert.deepEqual(rowsOf(["Fogg was given a medal by the queen.", "3/nsubj:pass 3/aux:pass 0/root 5/det 3/obj 8/case 8/det 3/obl:agent"]), ["the queen / given / Fogg (passive)"]);
  // The parser can give a verb both subjects. Without an agent the verb is not taken for a passive.
  assert.deepEqual(rowsOf(["him Fogg saw ships", "3/nsubj:pass 3/nsubj 0/root 3/obj"]), ["Fogg / saw / ships (own)"]);
});

test("a verb without both has no row", () => {
  assert.deepEqual(rowsOf(OLD), []);
  assert.deepEqual(rowsOf(["Fogg slept.", "2/nsubj 0/root"], ["Arrest him!", "0/root 1/obj"], ["Fogg was arrested.", "3/nsubj:pass 3/aux:pass 0/root"]), []);
});

test("a phrase in the table leaves out the preposition it opens with, and no other", () => {
  const [parse] = treesOf(["He was seen by the captain of the ship.", "3/nsubj:pass 3/aux:pass 0/root 6/case 6/det 3/obl:agent 9/case 9/det 6/nmod"]);
  assert.deepEqual(subtree(parse.words, 5), [3, 4, 5, 6, 7, 8]);
  assert.deepEqual(phraseAt(parse.words, 5), [4, 5, 6, 7, 8]);
  assert.equal(rowOf([parse], triplesOf([parse])[0]).who, "the captain of the ship");
  // A mark after its word, as the 's of an owner, stays.
  const [owner] = treesOf(["Fogg 's servant", "3/nmod:poss 1/case 0/root"]);
  assert.deepEqual(phraseAt(owner.words, 0), [0, 1]);
});

test("the frames fill the table one kind of row after the other, and end with the word that has the most rows", () => {
  const parses = treesOf(...STORY);
  const frames = story(parses, triplesOf(parses));
  assert.deepEqual(frames.map((f) => [f.stage, f.rows.join(""), plain(f.says)]), [
    ["text", "", "The text has 6 sentences, and the parser has a tree for each. Which verbs say who did what?"],
    ["verbs", "0123456", "There are 7 of them, and each gets a row."],
    ["own", "01346", "The subject hangs on the arc nsubj and goes under “who”. The object hangs on obj and goes under “what”."],
    ["shared", "2", "“followed” has no subject of its own. The arc conj joins it to “took”, so its row gets the subject of “took”."],
    ["passive", "5", "“caught” is passive, so its two phrases change places. “The real robber”, on the arc nsubj:pass, goes under “what”, and “the police”, on obl:agent, goes under “who”."],
    ["ask", "124", "Now the text can be searched like a table. “detective” is under “who” in 3 rows: took him, followed him and arrested Fogg."],
  ]);
});

test("a kind with no row has no frame, and a text where nobody does two things ends with its last row", () => {
  const stages = (...sentences: Written[]): string[] => {
    const parses = treesOf(...sentences);
    return story(parses, triplesOf(parses)).map((f) => f.stage);
  };
  assert.deepEqual(stages(CAUGHT), ["text", "verbs", "own"]);
  assert.deepEqual(stages(WAS_CAUGHT), ["text", "verbs", "passive"]);
  assert.deepEqual(stages(CAUGHT, WAS_CAUGHT), ["text", "verbs", "own", "passive", "ask"]);
  // A word asked for may open one sentence and stand inside another.
  assert.deepEqual(stages(["Sailors saw land.", "2/nsubj 0/root 2/obj"], ["Old sailors love land.", "2/amod 3/nsubj 0/root 3/obj"]).at(-1), "ask");
  // "He" in two rows can be two men, so nobody asks for him.
  assert.deepEqual(stages(["He saw Fogg.", "2/nsubj 0/root 2/obj"], ["He met Aouda.", "2/nsubj 0/root 2/obj"]), ["text", "verbs", "own"]);
  const parses = treesOf(CAUGHT);
  assert.deepEqual(story(parses, triplesOf(parses)).slice(0, 2).map((f) => plain(f.says)), ["The text has 1 sentence, and the parser has a tree for it. Which verbs say who did what?", "There is one, and it gets a row."]);
});

test("a word with many rows has the first three in words and the rest as a number", () => {
  const asked = (n: number): string => {
    const parses = treesOf(...["Aouda", "Passepartout", "Fix", "gold", "land"].slice(0, n).map((what): Written => [`Fogg saw ${what}.`, "2/nsubj 0/root 2/obj"]));
    return plain(story(parses, triplesOf(parses)).at(-1)?.says ?? []);
  };
  assert.equal(asked(4), "Now the text can be searched like a table. “Fogg” is under “who” in 4 rows: saw Aouda, saw Passepartout, saw Fix and saw gold.");
  assert.equal(asked(5), "Now the text can be searched like a table. “Fogg” is under “who” in 5 rows: saw Aouda, saw Passepartout, saw Fix and 2 more.");
});

test("a row is read with the arcs it was made from", () => {
  const parses = treesOf(...STORY);
  const triples = triplesOf(parses);
  const line = (k: number): string => plain(reads(parses, triples[k]));
  assert.equal(line(0), "Sentence 1. The row comes from two arcs of “bet”: nsubj goes to “Phileas Fogg”, and obj to “half his fortune”.");
  assert.equal(line(2), "Sentence 2. “followed” is joined to “took” and shares its subject, “A detective”. Its own arc obj goes to “him”.");
  assert.equal(line(5), "Sentence 5. “caught” is passive: nsubj:pass goes to “The real robber”, the one it was done to, and obl:agent to “the police”, after “by”.");
  assert.deepEqual(HEADINGS, ["sentence", "who", "arc of who", "did", "what", "arc of what"]);
  assert.deepEqual(cells(parses, triples[2]), ["2", "A detective", "nsubj, shared", "followed", "him", "obj"]);
  assert.deepEqual(cells(parses, triples[5]), ["5", "the police", "obl:agent", "caught", "The real robber", "nsubj:pass"]);
});

test("the rows of any trees have a verb each, in the order of the text, and are read without an error", () => {
  const rand = mulberry32(5);
  let seen = 0;
  for (let n = 2; n <= 40; n++) {
    const parses = [madeUp(n, rand)];
    const triples = triplesOf(parses);
    seen += triples.length;
    const verbs = triples.map((t) => t.verb);
    assert.deepEqual(verbs, [...new Set(verbs)].sort((a, b) => a - b));
    for (const t of triples) {
      assert.notEqual(t.who, t.what);
      assert.ok(plain(reads(parses, t)).startsWith("Sentence 1. "));
      const { who, what } = arcsOf(parses, t);
      assert.ok(t.how === "passive" ? what === "nsubj:pass" && who === "obl:agent" : what === "obj" && who.startsWith("nsubj"));
    }
    if (triples.length) assert.equal(story(parses, triples)[1].rows.length, triples.length);
  }
  assert.ok(seen > 20, `${seen} rows`);
});
