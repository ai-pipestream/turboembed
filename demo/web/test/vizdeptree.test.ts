// The arithmetic of a dependency tree (viz/deptree.ts): what is under a
// word, how deep it hangs, how high its arc goes, and where the arrow
// keys take a reader.

import assert from "node:assert/strict";
import { test } from "node:test";
import { childBy, dependents, depths, keyFrom, levels, meaningOf, phraseOf, rootOf, subtree, textOf, type DepWord } from "../src/viz/deptree.js";
import { DETECTIVE, MASTS, STORY, TELESCOPE, madeUp, mulberry32, treeOf, treesOf } from "./treefixture.js";

const heads = (...all: (number | null)[]): DepWord[] => all.map((head, i) => ({ start: i * 2, end: i * 2 + 1, written: "abcdefgh"[i], tag: "", head, relation: head === null ? "root" : "dep" }));

test("a word's phrase is the text of all the words under it", () => {
  const detective = treeOf(DETECTIVE);
  assert.deepEqual(dependents(detective.words), [[], [0, 3], [], [2, 4], [], [1, 6, 8], [], [], [7]]);
  assert.deepEqual(subtree(detective.words, 1), [0, 1, 2, 3, 4]);
  assert.equal(phraseOf(detective, 1), "The detective who followed Fogg");
  assert.equal(phraseOf(detective, 8), "in Liverpool");
  assert.equal(phraseOf(detective, 5), "The detective who followed Fogg arrested him in Liverpool");
  // The same five words in front, and another object.
  assert.equal(phraseOf(treeOf(TELESCOPE), 3), "the ship");
  assert.equal(phraseOf(treeOf(MASTS), 3), "the ship with two masts");
  // A comma inside a phrase is part of it, and the places are those of the whole text.
  assert.equal(phraseOf(treesOf(...STORY)[2], 6), "a young widow, Aouda");
});

test("a phrase with a gap has three dots where words are left out", () => {
  const words = heads(1, null, 0, 1);
  const parse = { text: "a b c d", start: 0, end: 7, words };
  assert.deepEqual(subtree(words, 0), [0, 2]);
  assert.equal(phraseOf(parse, 0), "a … c");
  assert.equal(textOf({ text: "a\n  b", start: 0, end: 5, words: [{ ...words[0] }, { ...words[1], start: 4, end: 5 }] }, [0, 1]), "a b", "a line break in a phrase is a space");
});

test("a sentence is a tree when one word is the root and every other one leads to it", () => {
  assert.equal(rootOf(treeOf(DETECTIVE).words), 5);
  assert.equal(rootOf(heads(null)), 0);
  assert.equal(rootOf(heads(null, null)), null, "two roots");
  assert.equal(rootOf(heads(1, 0)), null, "no root");
  assert.equal(rootOf(heads(null, 2, 1)), null, "two words that are each other's heads");
  assert.equal(rootOf(heads(null, -1)), null, "a head outside the sentence");
  assert.equal(rootOf(heads(null, 7)), null);
  assert.equal(rootOf([]), null);
});

test("an arc goes over the arcs under it", () => {
  const { words } = treeOf(DETECTIVE);
  assert.deepEqual(depths(words), [2, 1, 3, 2, 3, 0, 1, 2, 1]);
  // Next to its head: 1. "followed" has the arc of "who" under it. "detective" has that one and the arc of "followed".
  assert.deepEqual(levels(words), [1, 3, 1, 2, 1, 0, 1, 1, 2]);
  const rand = mulberry32(9);
  for (let n = 1; n <= 24; n++) {
    const parse = madeUp(n, rand);
    const [high, deep] = [levels(parse.words), depths(parse.words)];
    assert.notEqual(rootOf(parse.words), null);
    parse.words.forEach((w, i) => {
      if (w.head === null) return assert.deepEqual([high[i], deep[i]], [0, 0]);
      assert.equal(deep[i], deep[w.head] + 1);
      assert.ok(subtree(parse.words, w.head).includes(i));
      const [from, to] = [Math.min(i, w.head), Math.max(i, w.head)];
      parse.words.forEach((o, k) => {
        if (o.head === null || k === i || Math.min(k, o.head) < from || Math.max(k, o.head) > to) return;
        assert.ok(high[k] !== high[i], "no arc lies on one that it goes over");
      });
    });
  }
});

test("a dependent is found by its relation", () => {
  const { words } = treeOf(DETECTIVE);
  assert.equal(childBy(words, 5, "nsubj"), 1);
  assert.equal(childBy(words, 3, "obj"), 4);
  assert.equal(childBy(words, 5, "det"), null);
  assert.equal(childBy(words, 5, "iobj", "obj", "nsubj"), 1, "the first in the sentence");
});

test("a relation has a meaning in plain words, or none", () => {
  assert.equal(meaningOf("nsubj"), "the subject");
  assert.equal(meaningOf("conj"), "joined to its head by “and”, “or” or “but”");
  assert.equal(meaningOf("no-such-relation"), "");
  assert.equal(meaningOf("constructor"), "");
});

test("the arrow keys go along the sentence, up to a head and down to the first word under it", () => {
  const { words } = treeOf(DETECTIVE);
  const row = (at: number | null, key: string) => keyFrom(words, at, key, true);
  assert.deepEqual(["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End"].map((k) => row(3, k)), [2, 4, 1, 2, 0, 8]);
  // Turned by a quarter when the sentence goes down the page.
  assert.deepEqual(["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].map((k) => keyFrom(words, 3, k, false)), [2, 4, 1, 2]);
  // At an end, at the root and at a word with nothing under it, a key stays.
  assert.deepEqual([row(0, "ArrowLeft"), row(8, "ArrowRight"), row(5, "ArrowUp"), row(0, "ArrowDown")], [0, 8, 5, 0]);
  // From nowhere an arrow starts at the first word, and Escape has nothing to let go of.
  assert.deepEqual([row(null, "ArrowRight"), row(null, "ArrowUp"), row(null, "Escape"), row(3, "Escape"), row(3, "a")], [0, 0, undefined, null, undefined]);
  assert.equal(keyFrom([], null, "Home", true), undefined);
});
