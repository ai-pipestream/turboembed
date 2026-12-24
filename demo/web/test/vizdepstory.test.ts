// The story of `run parse` (viz/depstory.ts): what each frame says of a
// sentence, what its last frame marks, and what the reading line and the
// table say of a word.

import assert from "node:assert/strict";
import { test } from "node:test";
import { meaningOf } from "../src/viz/deptree.js";
import { cells, headings, reads, story, treeSays } from "../src/viz/depstory.js";
import { plain } from "../src/viz/sentence.js";
import { DETECTIVE, MASTS, OLD, STORM, TELESCOPE, WAS_CAUGHT, madeUp, mulberry32, treeOf, treesOf, type Written } from "./treefixture.js";

const says = (sentence: Written): string[] => story(treeOf(sentence)).map((f) => plain(f.says));
const last = (sentence: Written) => {
  const frames = story(treeOf(sentence));
  const { stage, says: said, marked } = frames[frames.length - 1];
  return [stage, plain(said), marked.map((m) => `${m.role} ${m.head}`)];
};

test("the frames of the lesson's first sentence", () => {
  assert.deepEqual(says(DETECTIVE), [
    "The sentence has 9 words. For each one the parser looks for its head, the word it belongs to.",
    "An arc goes from each head to the word that belongs to it. Here 5 words belong to a neighbour, such as “The” to “detective” and “who” to “followed”.",
    "The other 3 arcs are longer. The longest joins “arrested” and “detective”, with 3 words in between.",
    "Only “arrested” has no head. It is the root of the sentence.",
    "Pick the sentence up by its root, and every other word hangs from its head.",
    "The subject of “arrested” hangs on the arc nsubj: “The detective who followed Fogg”. Its object hangs on obj: “him”.",
  ]);
  assert.deepEqual(story(treeOf(DETECTIVE)).map((f) => f.stage), ["words", "near", "far", "root", "tree", "phrases"]);
  assert.deepEqual(last(DETECTIVE)[2], ["subject 1", "object 6"]);
});

test("two sentences with the same words in front end with different objects", () => {
  assert.deepEqual(last(TELESCOPE), ["phrases", "The subject of “saw” hangs on the arc nsubj: “Fogg”. Its object hangs on obj: “the ship”.", ["subject 0", "object 3"]]);
  assert.deepEqual(last(MASTS), ["phrases", "The subject of “saw” hangs on the arc nsubj: “Fogg”. Its object hangs on obj: “the ship with two masts”.", ["subject 0", "object 3"]]);
});

test("in a passive sentence the subject is the one it was done to", () => {
  assert.deepEqual(last(WAS_CAUGHT), ["phrases", "“caught” is passive. Its subject, on the arc nsubj:pass, is the one it was done to: “The robber”. The one who did it is on obl:agent: “by the police”.", ["passive subject 1", "agent 6"]]);
  assert.deepEqual(last(["Fogg was arrested.", "3/nsubj:pass 3/aux:pass 0/root"]), ["phrases", "“arrested” is passive. Its subject, on the arc nsubj:pass, is the one it was done to: “Fogg”.", ["passive subject 0"]]);
});

test("with a form of be the root is what is said of the subject", () => {
  assert.deepEqual(last(["Fogg is a gentleman.", "4/nsubj 4/cop 4/det 0/root"]), ["phrases", "The subject hangs on the arc nsubj: “Fogg”. The word “is” links it to “gentleman”, the root.", ["subject 0"]]);
});

test("in a column the tree does not hang, it grows to the right", () => {
  assert.equal(plain(treeSays(true)), says(DETECTIVE)[4]);
  assert.equal(plain(treeSays(false)), "Each word moves to the right of its head, and the root stays at the left.");
});

test("a root with no subject and no object ends with its longest phrase, and one with nothing long under it with the tree", () => {
  assert.deepEqual(last(OLD), ["phrases", "A word and all that hangs under it make a phrase. The longest one under “man” is “the boats”.", ["phrase 4"]]);
  assert.deepEqual(last(["Run fast.", "0/root 1/advmod"]), ["tree", "Pick the sentence up by its root, and every other word hangs from its head.", []]);
  assert.deepEqual(last(["They won.", "2/nsubj 0/root"])[1], "The subject of “won” hangs on the arc nsubj: “They”.");
  assert.deepEqual(last(["Arrest Fogg!", "0/root 1/obj"])[1], "The object of “Arrest” hangs on the arc obj: “Fogg”.");
});

test("a frame with nothing to show is left out", () => {
  assert.deepEqual(says(["Stop!", "0/root"]), ["The sentence has one word. It is the root, and nothing hangs from it."]);
  assert.deepEqual(says(["They won.", "2/nsubj 0/root"]).slice(1, 3), ["An arc goes from each head to the word that belongs to it. One word belongs to its neighbour: “They” to “won”.", "Only “won” has no head. It is the root of the sentence."]);
  // Two are all there are, so they are no example, and of two arcs as long as each other none is the longest.
  assert.deepEqual(says(OLD).slice(1, 3), ["An arc goes from each head to the word that belongs to it. Here 2 words belong to a neighbour: “old” to “man” and “the” to “boats”.", "The other 2 arcs are longer. One of them joins “man” and “The”, with 1 word in between."]);
  assert.equal(says(STORM)[2], "The other 4 arcs are longer. One of the longest joins “seen” and “Never”, with 2 words in between.");
  assert.equal(says(["Fogg slept there.", "2/nsubj 0/root 1/x"])[2], "The last arc is longer. It joins “Fogg” and “there”, with 1 word in between.");
  // No word is next to its head: the first arcs are the long ones.
  assert.deepEqual(says(["one two three four", "0/root 4/x 1/x 1/x"]).slice(1, 2), ["An arc goes from each head to the word that belongs to it. The longest joins “one” and “four”, with 2 words in between."]);
});

test("the reading line says what a word is to its head and which words hang under it", () => {
  const parse = treeOf(DETECTIVE);
  const line = (i: number): string => plain(reads(parse, i));
  assert.equal(line(1), "“detective” belongs to “arrested” by the relation nsubj: the subject. With the words under it: “The detective who followed Fogg”.");
  assert.equal(line(6), "“him” belongs to “arrested” by the relation obj: the object.");
  assert.equal(line(5), "“arrested” is the root. It has no head, and every other word hangs under it.");
  assert.equal(plain(reads(treeOf(["Stop!", "0/root"]), 0)), "“Stop” is the root and the only word.");
  const odd = treeOf(["Stop now", "0/root=VERB 1/odd=ADV"]);
  assert.equal(plain(reads(odd, 1)), "“now”, adverb, belongs to “Stop” by the relation odd.", "a relation the page has no words for has only its name");
});

test("the table numbers the words from 1, and has a part of speech when the model gives one", () => {
  const parse = treeOf(DETECTIVE);
  assert.deepEqual(headings(false), ["#", "word", "head", "relation", "meaning"]);
  assert.deepEqual(cells(parse, 1, false), ["2", "detective", "arrested (6)", "nsubj", "the subject"]);
  assert.deepEqual(cells(parse, 5, false).slice(2, 4), ["none", "root"]);
  assert.deepEqual(headings(true)[2], "part of speech");
  const tagged = treesOf(["He won.", "2/nsubj=PRON 0/root=VERB"], ["Fogg paid.", "2/nsubj=PROPN 0/root=VERB"])[1];
  assert.deepEqual(cells(tagged, 0, true), ["1", "Fogg", "proper noun", "paid (2)", "nsubj", "the subject"], "a word is numbered in its own sentence");
});

/** The 51 relations that the lesson's parser gives, as its manifest lists them. */
const RELATIONS = "acl acl:relcl advcl advcl:relcl advmod amod appos aux aux:pass case cc cc:preconj ccomp compound compound:prt conj cop csubj csubj:outer csubj:pass dep det det:predet discourse dislocated expl fixed flat goeswith iobj list mark nmod nmod:desc nmod:poss nmod:unmarked nsubj nsubj:outer nsubj:pass nummod obj obl obl:agent obl:unmarked orphan parataxis punct reparandum root vocative xcomp".split(" ");

test("the page has words for every relation that the parser can give", () => {
  assert.equal(RELATIONS.length, 51);
  assert.deepEqual(RELATIONS.filter((r) => !meaningOf(r)), []);
});

test("any tree has a story that marks at most two phrases and reads every word", () => {
  const rand = mulberry32(21);
  for (let n = 1; n <= 30; n++) {
    const parse = madeUp(n, rand);
    const frames = story(parse);
    assert.equal(frames[0].stage, "words");
    frames.forEach((f, k) => {
      assert.ok(plain(f.says).endsWith("."), plain(f.says));
      assert.ok(f.marked.length <= 2 && (k === frames.length - 1 || !f.marked.length));
    });
    parse.words.forEach((_, i) => assert.ok(plain(reads(parse, i)).startsWith(`“${parse.words[i].written}”`)));
  }
});
