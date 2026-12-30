// Where the words, the labels and the arcs of a dependency tree stand
// (viz/deplayout.ts), in a row and in a column, on lines and as a tree.

import assert from "node:assert/strict";
import { test } from "node:test";
import { LABEL, WORD, between, climbed, columnOf, phraseBox, rowOf, type Curve, type Layout, type View, type Widths } from "../src/viz/deplayout.js";
import { depths, subtree, type Parse } from "../src/viz/deptree.js";
import { DETECTIVE, MARRIED, MASTS, OLD, STORM, TELESCOPE, WON, madeUp, mulberry32, treeOf, type Written } from "./treefixture.js";

/** About as wide as the page's fonts set them. */
const widthsOf = ({ words }: Parse): Widths => ({ words: words.map((w) => 10 + w.written.length * 8), labels: words.map((w) => 8 + w.relation.length * 7) });
/** A phrase that another word stands in the middle of. */
const ARRIVED: Written = ["A detective arrived who followed Fogg.", "2/det 3/nsubj 0/root 5/nsubj 2/acl:relcl 5/obj"];
const SENTENCES: readonly Written[] = [DETECTIVE, TELESCOPE, MASTS, OLD, STORM, WON, MARRIED, ARRIVED];
const ROOM = 636;

/** The boxes of a picture's words and labels: left, top, right, bottom. */
type Rect = readonly [number, number, number, number];
const wordsAt = (view: View, w: Widths): Rect[] => view.words.map((p, i) => [p.x, p.y, p.x + w.words[i], p.y + WORD]);
const labelsAt = (view: View, w: Widths): Rect[] => view.labels.map((p, i) => [p.x, p.y, p.x + w.labels[i], p.y + LABEL]);
const touch = (a: Rect, b: Rect): boolean => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
function apart(all: readonly Rect[], what: string): void {
  all.forEach((a, i) => all.slice(i + 1).forEach((b, k) => assert.ok(!touch(a, b), `${what}: ${i} and ${i + 1 + k} touch, ${a} and ${b}`)));
}
function within(all: readonly Rect[], { width, height }: Layout, what: string): void {
  for (const [l, t, r, b] of all) assert.ok(l >= -0.5 && t >= -0.5 && r <= width + 0.5 && b <= height + 0.5, `${what}: ${[l, t, r, b].map(Math.round)} is outside of ${width} by ${height}`);
}

test("in a row no word and no label touches another, and all of them are inside the picture", () => {
  for (const sentence of SENTENCES) {
    const parse = treeOf(sentence);
    const w = widthsOf(parse);
    const layout = rowOf(parse.words, w, ROOM, false) ?? rowOf(parse.words, w, ROOM, false, true);
    if (!layout) throw new Error(`${sentence[0]} has no row`);
    assert.deepEqual([layout.row, layout.width], [true, ROOM]);
    for (const [name, view] of [["line", layout.line], ["tree", layout.tree]] as const) {
      const all = [...wordsAt(view, w), ...labelsAt(view, w)];
      apart(all, `${sentence[0]} ${name}`);
      within(all, layout, `${sentence[0]} ${name}`);
    }
  }
});

test("a word goes only up or down from the row to the tree, and hangs under its head", () => {
  const { words } = treeOf(DETECTIVE);
  const { line, tree } = rowOf(words, widthsOf(treeOf(DETECTIVE)), ROOM, false) as Layout;
  assert.deepEqual(tree.words.map((p) => p.x), line.words.map((p) => p.x));
  assert.equal(new Set(line.words.map((p) => p.y)).size, 1);
  const deep = depths(words);
  const drop = tree.words[1].y - tree.words[5].y;
  assert.ok(drop > WORD + LABEL, "room for a label between two levels");
  tree.words.forEach((p, i) => assert.ok(Math.abs(p.y - tree.words[5].y - deep[i] * drop) < 1e-9));
  // The row stands in the middle of the picture, from side to side.
  const [left, right] = [Math.min(...line.words.map((p) => p.x)), ROOM - Math.max(...line.words.map((p, i) => p.x + widthsOf(treeOf(DETECTIVE)).words[i]))];
  assert.ok(Math.abs(left - right) < 12, `${left} and ${right}`);
});

test("an arc starts at its head and ends at its word, and its label stands halfway", () => {
  for (const sentence of SENTENCES) {
    const parse = treeOf(sentence);
    const w = widthsOf(parse);
    const { line, tree } = (rowOf(parse.words, w, ROOM, false) ?? rowOf(parse.words, w, ROOM, false, true)) as Layout;
    const middle = (view: View, i: number): number => view.words[i].x + w.words[i] / 2;
    parse.words.forEach(({ head }, i) => {
      for (const view of [line, tree]) {
        const [from, , , to] = view.arcs[i];
        assert.ok(Math.abs(to.x - middle(view, i)) < 12, "it ends over its word");
        assert.ok(head === null || Math.abs(from.x - middle(view, head)) < 12, "it starts at its head");
      }
      assert.equal(line.arcs[i][3].y, line.words[i].y);
      assert.equal(tree.arcs[i][3].y, tree.words[i].y - (head === null ? 0 : LABEL));
      const label = line.labels[i].x + w.labels[i] / 2;
      if (head !== null) assert.ok(label > Math.min(middle(line, i), middle(line, head)) && label < Math.max(middle(line, i), middle(line, head)));
    });
  }
});

test("a sentence too long for a row has none, and closer words make room for some more", () => {
  const parse = treeOf(DETECTIVE);
  const w = widthsOf(parse);
  const least = (close: boolean): number => {
    for (let room = 200; room < 1200; room += 5) if (rowOf(parse.words, w, room, false, close)) return room;
    return Infinity;
  };
  assert.ok(least(true) < least(false) && least(false) <= ROOM, `${least(true)} and ${least(false)}`);
  assert.equal(rowOf(parse.words, w, 300, false, true), null);
});

test("in a column every word has a line of its own, and a deep tree still fits a phone", () => {
  const rand = mulberry32(4);
  const made = Array.from({ length: 12 }, (_, k) => madeUp(3 + 2 * k, rand));
  for (const parse of [...SENTENCES.map(treeOf), ...made]) {
    const w = widthsOf(parse);
    const layout = columnOf(parse.words, w, 312, false);
    assert.equal(layout.row, false);
    for (const [name, view] of [["line", layout.line], ["tree", layout.tree]] as const) {
      const all = [...wordsAt(view, w), ...labelsAt(view, w)];
      apart(all, `${parse.text} ${name}`);
      if (parse.words.length < 12) within(all, layout, `${parse.text} ${name}`);
      assert.deepEqual(view.words.map((p) => p.y), layout.line.words.map((p) => p.y));
    }
    const deep = depths(parse.words);
    parse.words.forEach((word, i) => word.head !== null && assert.ok(layout.tree.words[i].x > layout.tree.words[word.head].x, "a word is moved in further than its head"));
    assert.equal(Math.max(...layout.tree.words.map((p) => p.x)), layout.tree.words[deep.indexOf(Math.max(...deep))].x);
  }
});

test("the box of a phrase holds its words and their labels and no other word", () => {
  for (const sentence of SENTENCES) {
    const parse = treeOf(sentence);
    const w = widthsOf(parse);
    const row = (rowOf(parse.words, w, ROOM, false) ?? rowOf(parse.words, w, ROOM, false, true)) as Layout;
    for (const layout of [row, columnOf(parse.words, w, 312, false)]) {
      parse.words.forEach((_, head) => {
        const box = phraseBox(parse.words, w, layout, "tree", head, false);
        const its = new Set(subtree(parse.words, head));
        // "arrived" stands higher than the rest of its detective in a row. In a column it is in between.
        if (sentence === ARRIVED && head === 1 && !layout.row) return assert.equal(box, null);
        if (!box) throw new Error(`${sentence[0]}: no box round the phrase of ${head}`);
        const rect: Rect = [box.x, box.y, box.x + box.width, box.y + box.height];
        wordsAt(layout.tree, w).forEach((at, i) => {
          if (its.has(i)) assert.ok(rect[0] < at[0] && rect[1] < at[1] && at[2] < rect[2] && at[3] < rect[3], `${sentence[0]}: ${i} is in the box of ${head}`);
          else if (layout.row) assert.ok(!touch(rect, at), `${sentence[0]}: ${i} is not in the box of ${head}`);
        });
        labelsAt(layout.tree, w).forEach((at, i) => its.has(i) && assert.ok(touch(rect, at)));
      });
    }
  }
});

test("a phrase has no box where the box would hold a word that is not in it", () => {
  const parse = treeOf(ARRIVED);
  const w = widthsOf(parse);
  const layout = rowOf(parse.words, w, ROOM, false) as Layout;
  // In the line "arrived" stands between "A detective" and "who followed Fogg". In the tree they are all under it.
  assert.equal(phraseBox(parse.words, w, layout, "line", 1, false), null);
  assert.ok(phraseBox(parse.words, w, layout, "tree", 1, false));
  for (const [head, view] of [[4, "line"], [4, "tree"], [2, "line"]] as const) assert.ok(phraseBox(parse.words, w, layout, view, head, false), `${head} in the ${view}`);
  // "a" and "d" have "b" and "c" between them, and "c" is as deep as "a".
  const wide = treeOf(["a b c d", "2/x 0/root 2/x 1/x"]);
  const its = widthsOf(wide);
  assert.equal(phraseBox(wide.words, its, rowOf(wide.words, its, ROOM, false) as Layout, "tree", 0, false), null);
});

test("arcs that meet at a word are apart, those to words before it on one side and those to words after it on the other", () => {
  for (const sentence of SENTENCES) {
    const parse = treeOf(sentence);
    const { words } = parse;
    const w = widthsOf(parse);
    const row = (rowOf(words, w, ROOM, false) ?? rowOf(words, w, ROOM, false, true)) as Layout;
    for (const layout of [row, columnOf(words, w, 312, false)]) {
      const along = (k: number, end: 0 | 3): number => layout.line.arcs[k][end][layout.row ? "x" : "y"];
      words.forEach((word, i) => {
        const [before, after] = [words.flatMap((o, k) => (o.head === i && k < i ? [along(k, 0)] : [])), words.flatMap((o, k) => (o.head === i && k > i ? [along(k, 0)] : []))];
        const all = [...before, ...(word.head === null ? [] : [along(i, 3)]), ...after].sort((a, b) => a - b);
        all.forEach((x, k) => assert.ok(k === 0 || x - all[k - 1] >= 3, `${sentence[0]}: two arcs meet at ${word.written}`));
        assert.ok(Math.max(-Infinity, ...before) < Math.min(Infinity, ...after), `${sentence[0]}: the arcs of ${word.written} cross`);
      });
    }
  }
});

test("in a tree of any depth every word starts on the line and ends in the tree, and none is ahead of its head", () => {
  for (let deepest = 0; deepest < 32; deepest++) {
    const deep = Array.from({ length: deepest + 1 }, (_, d) => d);
    let before = climbed(deep, 0);
    assert.deepEqual(before, deep.map(() => 0), `${deepest} deep, at the start`);
    for (let step = 1; step <= 50; step++) {
      const now = climbed(deep, step / 50);
      now.forEach((share, d) => assert.ok(share >= before[d] && share <= (d ? now[d - 1] : 1), `${deepest} deep, the word at ${d}, step ${step} of 50: ${share}`));
      before = now;
    }
    assert.deepEqual(before, deep.map(() => 1), `${deepest} deep, at the end`);
  }
});

test("tags under the words make the picture taller", () => {
  const parse = treeOf(DETECTIVE);
  const w = widthsOf(parse);
  const [plain, tagged] = [false, true].map((t) => (rowOf(parse.words, w, ROOM, t) as Layout).height);
  assert.ok(tagged > plain);
  assert.ok(columnOf(parse.words, w, 312, true).height > columnOf(parse.words, w, 312, false).height);
});

test("a curve between two others is the first at 0 and the second at 1, each end in its own time", () => {
  const curve = (x: number): Curve => [{ x, y: 0 }, { x, y: 1 }, { x: x + 1, y: 1 }, { x: x + 1, y: 0 }];
  const [a, b] = [curve(0), curve(10)];
  assert.deepEqual(between(a, b, 0, 0), a);
  assert.deepEqual(between(a, b, 1, 1), b);
  assert.deepEqual(between(a, b, 0.5, 0).map((p) => p.x), [5, 5, 1, 1]);
});
